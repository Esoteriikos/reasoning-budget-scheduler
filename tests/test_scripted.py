from rbs.core import Item, Request
from rbs.models.scripted import ScriptedModel


def item(steps: int, gold: str = "18") -> Item:
    return Item(id=f"q{steps}", dataset="synthetic", question="q", gold=gold, meta={"steps": steps})


def test_solves_when_budget_covers_the_needed_tokens() -> None:
    m = ScriptedModel(tokens_per_step=10, base_tokens=5, verify_steps=1)
    it = item(3)
    assert m.solve_tokens(it) == 35
    assert m.marker_tokens(it) == 45
    g = m.generate(Request(item=it, reasoning_cap=1000))
    assert g.answer == "18"
    assert g.stop_reason == "marker"
    assert g.reasoning_tokens == 45
    assert not g.forced


def test_cap_before_solution_gives_the_last_wrong_candidate() -> None:
    m = ScriptedModel(tokens_per_step=10, base_tokens=5, verify_steps=1)
    g = m.generate(Request(item=item(3), reasoning_cap=20))
    assert g.stop_reason == "cap"
    assert g.forced
    assert g.reasoning_tokens == 20
    assert g.answer == "19"  # first intermediate value, gold + 1


def test_cap_after_solution_but_before_marker_is_still_right() -> None:
    m = ScriptedModel(tokens_per_step=10, base_tokens=5, verify_steps=1)
    g = m.generate(Request(item=item(3), reasoning_cap=36))
    assert g.stop_reason == "cap"
    assert g.answer == "18"


def test_stop_rule_can_end_generation_early() -> None:
    m = ScriptedModel(tokens_per_step=10, base_tokens=5, verify_steps=2)
    g = m.generate(
        Request(item=item(2), reasoning_cap=1000, stop=lambda _t, n: "test" if n >= 7 else None)
    )
    assert g.stop_reason == "test"
    assert g.reasoning_tokens == 7


def test_estimate_is_within_scale_and_deterministic() -> None:
    m = ScriptedModel()
    a, b = m.estimate_difficulty(item(4)), m.estimate_difficulty(item(4))
    assert a == b
    assert a is not None and 1.0 <= a <= 5.0
