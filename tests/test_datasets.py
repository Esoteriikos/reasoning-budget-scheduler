import json

from rbs import datasets
from rbs.core import Item


def test_gsm8k_loader_reads_gold_after_hashes(tmp_path) -> None:
    p = tmp_path / "g.jsonl"
    rows = [
        {"question": "Q1?", "answer": "step one\nstep two\n#### 1,234"},
        {"question": "Q2?", "answer": "only step\n#### 7"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    items = datasets.load("gsm8k", path=p, shuffle=False)
    assert [it.gold for it in items] == ["1234", "7"]
    assert items[0].meta["solution"] == "step one\nstep two"
    assert datasets.grade(items[0], "1234")


def test_math500_loader_uses_latex_grading(tmp_path) -> None:
    p = tmp_path / "m.jsonl"
    row = {
        "problem": "P",
        "solution": "S",
        "answer": "\\frac{1}{2}",
        "subject": "Algebra",
        "level": 3,
        "unique_id": "test/algebra/1.json",
    }
    p.write_text(json.dumps(row), encoding="utf-8")
    (it,) = datasets.load("math500", path=p)
    assert it.meta["answer_format"] == "latex"
    assert datasets.grade(it, "\\boxed{\\dfrac12}")
    assert datasets.grade(it, "0.5")
    assert not datasets.grade(it, "\\frac{1}{3}")


def test_load_applies_shuffle_seed_and_limit(tmp_path) -> None:
    p = tmp_path / "g.jsonl"
    rows = [{"question": f"Q{i}", "answer": f"#### {i}"} for i in range(10)]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    a = datasets.load("gsm8k", path=p, limit=4, seed=1)
    b = datasets.load("gsm8k", path=p, limit=4, seed=1)
    assert len(a) == 4 and [x.id for x in a] == [x.id for x in b]
    assert isinstance(a[0], Item)
