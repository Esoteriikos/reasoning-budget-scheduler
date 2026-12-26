"""What happens when the server, the connection or the process fails."""

import json

import httpx
import pytest

from rbs import cli
from rbs.batch import BanditPolicy
from rbs.core import Item, Request, UsageError
from rbs.models import VLLMModel
from rbs.policies import AdaptivePolicy, FixedPolicy
from rbs.runner import read_run, run
from scripted import ScriptedModel
from stub_server import StubServer
from word_problems import word_problems

ITEM = Item(id="a", dataset="t", question="What is 6 times 3?", gold="18")
THOUGHT = "first 6 + 6 = 12 then 12 + 6 = 18 ok"  # 13 tokens, with a wrong value early on


def script(body):
    return (THOUGHT, "Final answer: 18") if body.get("stream") else ("", "Final answer: 18")


def client(srv, **kw) -> VLLMModel:
    return VLLMModel(base_url=srv.base_url, backoff=0.001, **kw)


# --- the stream ------------------------------------------------------------------------------


@pytest.mark.parametrize("drop", ["close", "reset", "abort"])
@pytest.mark.parametrize("parser", [True, False])
def test_a_broken_stream_is_retried_and_never_scored(drop, parser) -> None:
    with StubServer(script, parser=parser, drop=drop, drop_after=6, drop_first=2) as srv:
        g = client(srv).generate(Request(ITEM, reasoning_cap=100))
    assert (g.answer, g.stop_reason, g.forced) == ("18", "finished", False)
    assert g.retries == 2
    assert g.completion_tokens == 16
    assert g.wasted_tokens <= 12
    if drop != "reset":  # a reset may discard data the client had not read yet
        assert g.wasted_tokens == 12


def test_a_stream_that_always_breaks_raises() -> None:
    with (
        StubServer(script, drop="close", drop_first=99) as srv,
        pytest.raises(httpx.RemoteProtocolError, match="after 3 tokens"),
    ):
        client(srv, max_tries=3).generate(Request(ITEM, reasoning_cap=100))


def test_a_retry_starts_with_a_fresh_stop_rule() -> None:
    made = []

    def new_stop():
        made.append([])
        return lambda text, n: made[-1].append(n)

    with StubServer(script, drop="close", drop_first=1) as srv:
        client(srv).generate(Request(ITEM, reasoning_cap=100, new_stop=new_stop))
    assert [seen[0] for seen in made] == [1, 1]


def test_a_failed_forced_answer_does_not_repeat_the_reasoning() -> None:
    with StubServer(script, parser=True) as srv:
        model = client(srv)

        def fail_next(body):
            if body.get("stream"):
                srv.failures_left = 1  # the request after this one gets a 503
            return script(body)

        srv.script = fail_next
        g = model.generate(Request(ITEM, reasoning_cap=5))
        assert [bool(b.get("stream")) for b in srv.requests] == [True, False, False]
    assert g.answer == "18" and g.retries == 0


# --- settings that cannot work -----------------------------------------------------------------


def test_a_cap_larger_than_the_context_is_refused_before_any_request() -> None:
    with StubServer(script, max_model_len=4096) as srv:
        client(srv).check_fits(2048)
        with pytest.raises(UsageError, match="max-model-len"):
            client(srv).check_fits(4096)
        assert srv.requests == []


def test_a_model_the_server_does_not_have_is_refused() -> None:
    with StubServer(script) as srv, pytest.raises(UsageError, match="only served-model"):
        client(srv, model="other")


def test_an_unreachable_server_gives_a_message_and_not_a_traceback(tmp_path, capsys) -> None:
    args = ["run", "--policy", "fixed", "--base-url", "http://127.0.0.1:9/v1"]
    assert cli.main([*args, "--out", str(tmp_path)]) == 1
    assert "vLLM server failed" in capsys.readouterr().err


# --- the run -----------------------------------------------------------------------------------


class FailsAfter(ScriptedModel):
    """Answers `good` requests, then loses the server. `good=None` never fails."""

    def __init__(self, good):
        super().__init__()
        self.good, self.calls = good, 0

    def generate(self, request):
        self.calls += 1
        if self.good is not None and self.calls > self.good:
            raise httpx.ConnectError("server went away")
        return super().generate(request)


def go(policy, model, out, concurrency=1):
    return run(policy, model, word_problems(30), out, {}, {"started": model.calls}, concurrency)


@pytest.mark.parametrize("concurrency", [1, 8])
def test_a_run_continues_where_the_server_failed(tmp_path, concurrency) -> None:
    whole = go(AdaptivePolicy(), FailsAfter(None), tmp_path / "whole", concurrency)
    with pytest.raises(httpx.ConnectError):
        go(AdaptivePolicy(), FailsAfter(12), tmp_path / "cut", concurrency)
    assert [p.suffix for p in (tmp_path / "cut").iterdir()] == [".part"]

    again = FailsAfter(None)
    path = go(AdaptivePolicy(), again, tmp_path / "cut", concurrency)
    assert again.calls == 18  # all 12 good results were kept
    assert read_run(path)[1] == read_run(whole)[1]
    assert [p.suffix for p in (tmp_path / "cut").iterdir()] == [".jsonl"]


def test_a_learning_policy_starts_over(tmp_path) -> None:
    with pytest.raises(httpx.ConnectError):
        go(BanditPolicy(150, (32, 64, 128)), FailsAfter(12), tmp_path)
    again = FailsAfter(None)
    go(BanditPolicy(150, (32, 64, 128)), again, tmp_path)
    assert again.calls == 30


def test_a_half_written_last_line_is_dropped(tmp_path) -> None:
    with pytest.raises(httpx.ConnectError):
        go(FixedPolicy(100), FailsAfter(5), tmp_path)
    part = tmp_path / "fixed-100.part"
    part.write_text(part.read_text()[:-20])
    again = FailsAfter(None)
    go(FixedPolicy(100), again, tmp_path)
    assert again.calls == 26
    lines = (tmp_path / "fixed-100.jsonl").read_text().splitlines()
    assert len([json.loads(x) for x in lines]) == 31
