import json

import pytest

from rbs.batch import BanditPolicy
from rbs.core import UsageError
from rbs.policies import AdaptivePolicy, FixedPolicy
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


def test_a_finished_run_is_kept_and_never_replaced_by_another(tmp_path) -> None:
    model = Counting()
    path = go(FixedPolicy(100), model, tmp_path)
    before = path.read_bytes()
    go(FixedPolicy(100), model, tmp_path)
    assert model.calls == 30
    with pytest.raises(UsageError, match="other settings"):
        go(FixedPolicy(100), model, tmp_path, n=20)
    assert path.read_bytes() == before


@pytest.mark.parametrize("policy", [AdaptivePolicy(4096), BanditPolicy(150, (32, 64, 128, 256))])
def test_policies_run_with_requests_in_flight(policy, tmp_path) -> None:
    _, records = read_run(go(policy, ScriptedModel(), tmp_path, concurrency=8))
    assert len(records) == 30
    json.dumps(records)
