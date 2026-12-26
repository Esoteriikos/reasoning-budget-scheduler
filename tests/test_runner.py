import json

import pytest

from rbs.policies import AdaptivePolicy, BanditPolicy, FixedPolicy
from rbs.runner import environment, read_run, run
from scripted import ScriptedModel
from word_problems import word_problems

DATA = {"dataset": "words", "split": "test", "limit": 30, "seed": 0}


class Counting(ScriptedModel):
    calls = 0

    def generate(self, request):
        self.calls += 1
        return super().generate(request)


def go(policy, model, out, n=30, **kw):
    env = environment(model, "test rig")
    return run(policy, model, word_problems(n), out, DATA, env, **kw)


def test_writes_a_header_and_one_line_per_item_in_order(tmp_path) -> None:
    path = go(FixedPolicy(100), ScriptedModel(), tmp_path, concurrency=4)
    head, records = read_run(path)
    assert path.name == "fixed-100.jsonl"
    assert head["config"] == {"policy": "fixed", "budget": 100}
    assert head["hardware"] == "test rig" and head["command"].startswith("rbs")
    assert [r["item"] for r in records] == [it.id for it in word_problems(30)]
    assert all(r["reasoning_tokens"] <= 100 for r in records)
    assert all(r["correct"] == (r["answer"] == r["gold"]) for r in records)


def test_a_finished_run_is_kept_and_a_changed_one_is_redone(tmp_path) -> None:
    model = Counting()
    go(FixedPolicy(100), model, tmp_path)
    go(FixedPolicy(100), model, tmp_path)
    assert model.calls == 30
    go(FixedPolicy(100), model, tmp_path, n=20)
    assert model.calls == 50


def test_a_failed_run_leaves_no_result_file(tmp_path) -> None:
    class Broken(ScriptedModel):
        def generate(self, request):
            raise RuntimeError("server went away")

    with pytest.raises(RuntimeError, match="went away"):
        go(FixedPolicy(100), Broken(), tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("policy", [AdaptivePolicy(4096), BanditPolicy(150, (32, 64, 128, 256))])
def test_policies_run_with_requests_in_flight(policy, tmp_path) -> None:
    _, records = read_run(go(policy, ScriptedModel(), tmp_path, concurrency=8))
    assert len(records) == 30
    json.dumps(records)
