from rbs.core import Item, Request
from scripted import ScriptedModel

MODEL = ScriptedModel(tokens_per_step=10, base_tokens=5, verify_steps=1)
ITEM = Item(id="q", dataset="t", question="q", gold="18", meta={"steps": 3})


def test_finishes_with_the_gold_value() -> None:
    g = MODEL.generate(Request(item=ITEM, reasoning_cap=1000))
    assert (g.answer, g.stop_reason, g.reasoning_tokens) == ("18", "finished", 45)
    assert MODEL.finish_tokens(ITEM) == 45


def test_answer_is_right_only_once_the_cap_covers_the_solution() -> None:
    assert MODEL.solve_tokens(ITEM) == 35
    assert MODEL.generate(Request(item=ITEM, reasoning_cap=35)).answer == "18"
    early = MODEL.generate(Request(item=ITEM, reasoning_cap=30))
    assert early.answer != "18"
    assert early.forced and early.stop_reason == "cap"
