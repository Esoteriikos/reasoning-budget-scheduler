import json

import pytest

from rbs import cli
from rbs.answers import last_number
from rbs.runner import read_run
from scripted import ScriptedModel
from stub_server import StubServer
from word_problems import word_problems

SMALL = ["--levels", "32,64,128,256", "--limit", "24", "--concurrency", "4"]


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A stub server that reasons like ScriptedModel, over cached GSM8K-format files."""
    items = {}
    for split, seed in (("train", 1), ("test", 2)):
        rows = word_problems(24, seed=seed)
        items |= {it.question: it for it in rows}
        text = "\n".join(
            json.dumps({"question": it.question, "answer": f"#### {it.gold}"}) for it in rows
        )
        (tmp_path / f"gsm8k_{split}.jsonl").write_text(text)
    monkeypatch.setenv("RBS_DATA_DIR", str(tmp_path))
    model = ScriptedModel()

    def script(body):
        messages = body["messages"]
        if len(messages) == 1:
            return "", "3"  # the self-rating request
        if len(messages) > 2:  # a forced answer: the last value written so far
            values = [w for w in messages[2]["content"].split() if w.lstrip("-").isdigit()]
            return "", f"Final answer: {values[-1] if values else 0}"
        it = items[messages[1]["content"]]
        words = model._tokens(it)[: body.get("thinking_token_budget")]
        return " ".join(words), f"Final answer: {last_number(' '.join(words)) or 0}"

    with StubServer(script, parser=True) as srv:
        yield srv


def test_run_writes_a_result_file(server, tmp_path, capsys) -> None:
    out = tmp_path / "out"
    args = ["run", "--policy", "adaptive", "--budget", "512", "--base-url", server.base_url]
    assert cli.main([*args, *SMALL, "--out", str(out)]) == 0
    head, records = read_run(out / "adaptive-k3.jsonl")
    assert head["model"] == "served-model" and head["vllm"] == "0.0-stub"
    assert len(records) == 24 and all(r["correct"] for r in records)


def test_compare_runs_everything_and_reports(server, tmp_path, capsys) -> None:
    pytest.importorskip("torch")
    out = tmp_path / "out"
    args = ["compare", "--base-url", server.base_url, "--calibrate", "24", "--out", str(out)]
    assert cli.main([*args, *SMALL, "--prices", "0.1", "--stable-k", "3",
                     "--batch-budgets", "128"]) == 0  # fmt: skip
    names = {p.stem for p in out.glob("*.jsonl")}
    fixed = {f"{kind}-{b}" for kind in ("fixed", "vllm") for b in (32, 64, 128, 256)}
    others = {"estimated-0.1", "adaptive-k3", "planned-128", "bandit-128", "self-rated"}
    assert names == fixed | others
    assert (out / "calibration" / "estimator.json").exists()
    report = capsys.readouterr().out
    assert "| adaptive-k3 |" in report and (out / "curve.png").exists()

    assert cli.main(["ablate", str(out), "--prices", "0.1", "--batch-budgets", "128"]) == 0
    report = capsys.readouterr().out
    assert "| planned-128, planned once |" in report
    # The stub always answers alike, so live runs must match their replays exactly.
    assert "| estimated-0.1 | 100.0 | +0.0 |" in report

    args[0] = "ablate-stops"
    args[args.index("--calibrate") : args.index("--calibrate") + 2] = []
    assert cli.main([*args, *SMALL]) == 0
    report = capsys.readouterr().out
    for name in ("fixed-256", "adaptive-answered", "adaptive-stable-k3", "adaptive-loop"):
        assert f"| {name} |" in report


@pytest.mark.parametrize("command", [["ablate"], ["ablate-stops", "--out"]])
def test_ablations_say_what_to_run_first(command, tmp_path, capsys) -> None:
    assert cli.main([*command, str(tmp_path)]) == 2
    assert "Run rbs compare first" in capsys.readouterr().err


def test_estimated_without_an_estimator_is_refused(server, tmp_path, capsys) -> None:
    args = ["run", "--policy", "estimated", "--base-url", server.base_url]
    assert cli.main([*args, "--out", str(tmp_path)]) == 2
    assert "needs --estimator" in capsys.readouterr().err


def test_there_is_no_flag_for_the_api_key(capsys) -> None:
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])
    assert "key" not in capsys.readouterr().out.lower()
