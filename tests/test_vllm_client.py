import httpx
import pytest

from rbs.core import Item, Request
from rbs.models import VLLMModel
from rbs.models.vllm import _Chunk, _Segments
from stub_server import StubServer

ITEM = Item(id="a", dataset="t", question="What is 6 times 3?", gold="18")
THOUGHT = "six times three is eighteen because 9 + 9 is 18"  # 11 tokens


def is_direct(body) -> bool:
    return not body.get("stream")


def plain(body):
    return ("", "Final answer: 18") if is_direct(body) else (THOUGHT, "\nFinal answer: 18")


def tags(body):
    if is_direct(body):
        return "", "18"
    return f"<think> {THOUGHT} </think>", "Final answer: 18"


def parsed(body):
    return ("", "Final answer: 18") if is_direct(body) else (THOUGHT, "Final answer: 18")


def ask(srv, cap=100, stop=None, answer_cap=20, **kw):
    model = VLLMModel(base_url=srv.base_url, backoff=0.001, **kw)
    new_stop = (lambda: stop) if stop else None
    return model.generate(Request(ITEM, cap, answer_cap, new_stop))


def test_uses_the_first_served_model_when_none_is_named(monkeypatch) -> None:
    monkeypatch.delenv("RBS_MODEL", raising=False)
    with StubServer(plain) as srv:
        assert VLLMModel(base_url=srv.base_url).name == "served-model"


def test_plain_model_reasoning_ends_at_the_marker() -> None:
    with StubServer(plain) as srv:
        g = ask(srv)
        assert len(srv.requests) == 1
        assert srv.requests[0]["stream_options"]["continuous_usage_stats"] is True
    assert (g.answer, g.stop_reason, g.forced) == ("18", "finished", False)
    assert g.completion_tokens == 14
    assert g.reasoning.strip() == THOUGHT


def test_reasoning_parser_deltas_are_the_reasoning_segment() -> None:
    with StubServer(parsed, parser=True) as srv:
        g = ask(srv)
    assert (g.answer, g.reasoning_tokens, g.answer_tokens) == ("18", 11, 3)
    assert g.stop_reason == "finished"


def test_think_tags_are_detected_and_removed() -> None:
    with StubServer(tags) as srv:
        g = ask(srv)
    assert g.answer == "18"
    assert g.reasoning.strip() == THOUGHT


@pytest.mark.parametrize("tokens_per_chunk", [1, 3])
def test_cap_counts_tokens_not_chunks(tokens_per_chunk) -> None:
    with StubServer(parsed, parser=True, tokens_per_chunk=tokens_per_chunk) as srv:
        g = ask(srv, cap=6)
        assert len(srv.requests) == 2
    assert (g.stop_reason, g.forced, g.reasoning_tokens) == ("cap", True, 6)
    assert g.answer == "18"
    assert g.answer_tokens == 3


def test_followup_sends_the_partial_reasoning_and_disables_thinking() -> None:
    with StubServer(parsed, parser=True) as srv:
        ask(srv, cap=3)
        body = srv.requests[1]
    assert body["messages"][-2] == {"role": "assistant", "content": "six times three "}
    assert body["messages"][-1]["role"] == "user"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_continue_closes_the_thinking_block_and_continues_the_message() -> None:
    with StubServer(tags) as srv:
        g = ask(srv, cap=4, force="continue")
        body = srv.requests[1]
    last = body["messages"][-1]
    assert last["role"] == "assistant"
    assert last["content"] == "<think>\nsix times three\n</think>\n\nFinal answer:"
    assert body["continue_final_message"] is True
    assert body["add_generation_prompt"] is False
    assert g.answer == "18"


def test_stop_rule_ends_the_stream() -> None:
    with StubServer(plain) as srv:
        g = ask(srv, stop=lambda text, n: "saw-it" if "eighteen" in text else None)
    assert (g.stop_reason, g.reasoning_tokens, g.forced) == ("saw-it", 5, True)


def test_plain_model_that_never_writes_the_marker_is_read_from_its_text() -> None:
    with StubServer(lambda _: ("", "the total comes to 18")) as srv:
        g = ask(srv)
    assert (g.answer, g.stop_reason, g.forced) == ("18", "eos", False)


def test_long_answer_segment_without_an_answer_is_forced() -> None:
    def rambling(body):
        return ("", "Final answer: 18") if is_direct(body) else (THOUGHT, "well " * 50)

    with StubServer(rambling, parser=True) as srv:
        g = ask(srv, answer_cap=5)
    assert g.forced and g.answer == "18"
    assert g.reasoning_tokens == 11
    assert g.answer_tokens == 5 + 3


def test_retries_a_busy_server_a_limited_number_of_times() -> None:
    with StubServer(plain, fail_first=1) as srv:
        assert ask(srv).answer == "18"
        assert len(srv.requests) == 2
    with StubServer(plain, fail_first=5) as srv, pytest.raises(httpx.HTTPStatusError):
        ask(srv, max_tries=2)


def test_self_rating_reads_a_digit_and_reports_its_cost() -> None:
    with StubServer(lambda _: ("", "I would say 4.")) as srv:
        rating = VLLMModel(base_url=srv.base_url).estimate_difficulty(ITEM)
    assert (rating.value, rating.tokens) == (4.0, 4)


def test_vllm_enforces_the_budget_when_asked() -> None:
    def server_side(body):
        kept = THOUGHT.split()[: body["thinking_token_budget"]]
        return " ".join([*kept, "Time", "is", "up."]), "Final answer: 18"

    with StubServer(server_side, parser=True) as srv:
        request = Request(ITEM, reasoning_cap=6, answer_cap=20, server_cap=True)
        g = VLLMModel(base_url=srv.base_url).generate(request)
        assert len(srv.requests) == 1  # no second request to get the answer
        assert srv.requests[0]["thinking_token_budget"] == 6
    assert (g.answer, g.stop_reason, g.forced) == ("18", "cap", False)
    assert g.reasoning_tokens == 9  # the closing words cost tokens too


def test_the_budget_field_is_only_sent_when_asked() -> None:
    with StubServer(plain) as srv:
        ask(srv)
        assert "thinking_token_budget" not in srv.requests[0]


@pytest.mark.parametrize(
    ("text", "mode", "reasoning", "answer"),
    [
        ("<think>\na < b\n</think>\nFinal answer: 18", "tags", "\na < b\n", "\nFinal answer: 18"),
        ("  <think>x</think>y", "tags", "x", "y"),
        ("3 + 4 = 7\nFINAL answer: 7", "plain", "3 + 4 = 7\n", "FINAL answer: 7"),
        ("< 5 so\nFinal answer: 4", "plain", "< 5 so\n", "Final answer: 4"),
    ],
)  # fmt: skip
def test_the_split_does_not_depend_on_how_the_stream_is_cut(text, mode, reasoning, answer) -> None:
    for size in range(1, len(text) + 1):
        seg = _Segments("auto")
        for i in range(0, len(text), size):
            seg.feed(_Chunk(content=text[i : i + size]))
        found = seg.reasoning.lstrip(" ").removeprefix("<think>")
        assert (seg.mode, found, seg.answer, seg.in_answer) == (mode, reasoning, answer, True), size


def test_a_cut_thinking_block_loses_its_opening_tag() -> None:
    with StubServer(tags) as srv:
        assert ask(srv, cap=4).reasoning.strip() == "six times three"
