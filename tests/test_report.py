import json

import pytest

from rbs.report import summarize, to_markdown, write_report


def write(path, config, correct, tokens, model="m"):
    head = {
        "name": path.stem, "config": config, "model": model, "n": len(correct),
        "data": {"dataset": "d", "split": "test"}, "concurrency": 1, "rbs": "0", "command": "rbs x",
    }  # fmt: skip
    lines = [head] + [
        {
            "item": str(i),
            "correct": bool(c),
            "tokens": tokens,
            "latency_s": 1.0,
            "stop_reason": "cap",
        }
        for i, c in enumerate(correct)
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines))
    return path


@pytest.fixture
def runs(tmp_path):
    """Fixed budgets reach 40% at 100 tokens and 80% at 300. A policy gets 80% at 200."""
    n = 200
    return [
        write(tmp_path / "fixed-100.jsonl", {"policy": "fixed", "budget": 100},
              [i % 5 < 2 for i in range(n)], 100),
        write(tmp_path / "fixed-300.jsonl", {"policy": "fixed", "budget": 300},
              [i % 5 < 4 for i in range(n)], 300),
        write(tmp_path / "adaptive-k3.jsonl", {"policy": "adaptive"},
              [i % 5 > 0 for i in range(n)], 200),
    ]  # fmt: skip


def test_gain_is_measured_against_the_fixed_curve_at_equal_tokens(runs) -> None:
    rows, _ = summarize(runs)
    assert [r.name for r in rows] == ["fixed-100", "fixed-300", "adaptive-k3"]
    policy = rows[2]
    assert policy.accuracy == pytest.approx(0.8)
    assert policy.gain == pytest.approx(0.8 - 0.6)  # the curve is at 60% halfway
    assert policy.gain_ci[0] < 0.2 < policy.gain_ci[1]
    assert (policy.won, policy.lost) == (40, 40)


def test_no_gain_is_claimed_below_the_cheapest_fixed_budget(runs, tmp_path) -> None:
    cheap = write(tmp_path / "adaptive-k1.jsonl", {"policy": "adaptive"}, [True] * 200, 50)
    rows, heads = summarize([*runs, cheap])
    assert next(r for r in rows if r.name == "adaptive-k1").gain is None
    assert "below the sweep" in to_markdown(rows, heads[0])


def test_a_policy_that_loses_is_named(tmp_path, runs) -> None:
    bad = write(tmp_path / "bandit-200.jsonl", {"policy": "bandit"}, [False] * 200, 200)
    rows, heads = summarize([*runs, bad])
    text = to_markdown(rows, heads[0])
    assert "Worse than fixed at equal tokens: bandit-200" in text
    assert "Better than fixed at equal tokens: adaptive-k3" in text


def test_runs_over_different_items_or_models_are_refused(tmp_path, runs) -> None:
    short = write(tmp_path / "bandit-9.jsonl", {"policy": "bandit"}, [True] * 10, 9)
    with pytest.raises(ValueError, match="different items"):
        summarize([*runs, short])
    other = write(tmp_path / "bandit-8.jsonl", {"policy": "bandit"}, [True] * 200, 9, model="z")
    with pytest.raises(ValueError, match="another model"):
        summarize([*runs, other])


def test_report_needs_a_baseline(runs) -> None:
    with pytest.raises(ValueError, match="baseline"):
        summarize(runs[2:])


def test_write_report_makes_the_table_and_the_plot(runs) -> None:
    out = write_report(runs[0].parent)
    assert "![Accuracy against mean tokens](curve.png)" in out.read_text()
    assert (out.parent / "curve.png").read_bytes()[:4] == b"\x89PNG"
