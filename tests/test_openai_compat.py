from fake_server import FakeServer
from rbs.core import Item, Request
from rbs.models.openai_compat import OpenAICompatModel

ITEM = Item(id="a", dataset="t", question="What is 6 times 3?", gold="18")


def plain_script(messages):
    if messages[-1]["role"] == "user" and messages[-1]["content"].startswith("Stop reasoning"):
        return "", "Final answer: 18"
    return "six times three is eighteen because 3 + 3 + 3 + 3 + 3 + 3 is 18 ", "\nFinal answer: 18"


def test_plain_model_reads_marker_and_counts_segments() -> None:
    with FakeServer(plain_script) as srv:
        m = OpenAICompatModel(base_url=srv.base_url, model="x", think="auto")
        g = m.generate(Request(item=ITEM, reasoning_cap=100, answer_cap=20))
    assert g.answer == "18"
    assert g.stop_reason == "marker"
    assert not g.forced
    assert g.raw["mode"] == "plain"
    assert g.reasoning_tokens == 20  # 19 words plus one marker token
    assert g.answer_tokens >= 1
    assert g.reported_completion_tokens == 22  # 20 reasoning chunks, "Final answer:" and "18"


def test_cap_closes_stream_and_forces_answer_with_followup() -> None:
    with FakeServer(plain_script) as srv:
        m = OpenAICompatModel(base_url=srv.base_url, model="x", think="plain", force="followup")
        g = m.generate(Request(item=ITEM, reasoning_cap=5, answer_cap=20))
        assert len(srv.requests) == 2
        force = srv.requests[1]
    assert g.stop_reason == "cap"
    assert g.forced and g.requests == 2
    assert g.reasoning_tokens == 5
    assert g.answer == "18"
    assert force["messages"][-1]["role"] == "user"
    assert force["messages"][-2]["role"] == "assistant"
    assert force["max_tokens"] == 20


def test_stop_rule_fires_mid_stream() -> None:
    with FakeServer(plain_script) as srv:
        m = OpenAICompatModel(base_url=srv.base_url, model="x", think="plain")
        rule = lambda text, n: "saw-eighteen" if "eighteen" in text else None  # noqa: E731
        g = m.generate(Request(item=ITEM, reasoning_cap=100, answer_cap=20, stop=rule))
    assert g.stop_reason == "saw-eighteen"
    assert g.reasoning_tokens == 5
    assert g.forced


def tags_script(messages):
    if messages[-1]["role"] == "assistant":  # prefill
        return "", " 18"
    return "<think> let me think 6*3 = 18 </think>", "\nFinal answer: 18"


def test_think_tags_are_detected_and_prefill_forces_answer() -> None:
    with FakeServer(tags_script) as srv:
        m = OpenAICompatModel(base_url=srv.base_url, model="x", think="auto", force="prefill")
        g1 = m.generate(Request(item=ITEM, reasoning_cap=100, answer_cap=20))
        g2 = m.generate(Request(item=ITEM, reasoning_cap=3, answer_cap=20))
        prefill = srv.requests[-1]["messages"][-1]
    assert g1.raw["mode"] == "tags"
    assert g1.answer == "18" and g1.stop_reason == "marker"
    assert "let me think" in g1.reasoning and "<think>" not in g1.reasoning
    assert g2.stop_reason == "cap" and g2.forced and g2.answer == "18"
    assert prefill["role"] == "assistant" and prefill["content"].endswith("Final answer:")


def field_script(messages):
    if messages[-1]["role"] == "user" and messages[-1]["content"].startswith("Stop reasoning"):
        return "", "Final answer: 18"
    return "thinking about six threes", "Final answer: 18"


def test_reasoning_content_field_is_the_reasoning_segment() -> None:
    with FakeServer(field_script, field=True) as srv:
        m = OpenAICompatModel(base_url=srv.base_url, model="x", think="auto")
        g = m.generate(Request(item=ITEM, reasoning_cap=100, answer_cap=20))
    assert g.raw["mode"] == "field"
    assert g.reasoning_tokens == 4
    assert g.answer == "18"


def test_eos_without_marker_falls_back_to_last_number() -> None:
    with FakeServer(lambda _m: ("the total comes to 18", "")) as srv:
        m = OpenAICompatModel(base_url=srv.base_url, model="x", think="plain")
        g = m.generate(Request(item=ITEM, reasoning_cap=100, answer_cap=20))
    assert g.stop_reason == "eos"
    assert g.answer == "18"
    assert not g.forced


def test_self_estimate_parses_a_digit() -> None:
    with FakeServer(lambda _m: ("", "I would say 4.")) as srv:
        m = OpenAICompatModel(base_url=srv.base_url, model="x", think="plain")
        assert m.estimate_difficulty(ITEM) == 4.0
