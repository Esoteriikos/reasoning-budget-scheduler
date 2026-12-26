import numpy as np

from rbs.core import Generation, Item, Rating
from rbs.datasets import grade
from rbs.estimator import BudgetEstimator, features
from rbs.policies import (
    AdaptivePolicy,
    BanditPolicy,
    EstimatedPolicy,
    FixedPolicy,
    SelfRatedPolicy,
)
from scripted import ScriptedModel
from word_problems import word_problems

LEVELS = (32, 64, 128, 256)
N_FEATURES = len(features(Item("a", "t", "q", "1")))


def estimator(level_bias, tokens: float) -> BudgetEstimator:
    """An estimator that predicts the same thing for every item."""
    zeros = np.zeros(N_FEATURES)
    return BudgetEstimator(
        levels=LEVELS,
        mean=zeros,
        scale=np.ones(N_FEATURES),
        solve_weights=zeros,
        level_bias=np.asarray(level_bias, dtype=float),
        length_weights=zeros,
        length_bias=float(np.log2(tokens)),
    )


def play(policy, items, model):
    """Run a policy one item at a time. Returns (mean tokens, accuracy, caps)."""
    policy.begin(items)
    tokens, right, caps = 0, 0, []
    for it in items:
        req = policy.plan(it)
        gen = model.generate(req)
        ok = grade(it, gen.answer)
        policy.observe(req, gen, ok)
        tokens += gen.completion_tokens
        right += ok
        caps.append(req.reasoning_cap)
    return tokens / len(items), right / len(items), caps


def test_fixed_gives_every_item_the_same_cap() -> None:
    assert {FixedPolicy(200).plan(it).reasoning_cap for it in word_problems(5)} == {200}


def test_estimated_buys_a_level_only_when_it_adds_enough_accuracy() -> None:
    item = word_problems(1)[0]
    steep = estimator([-3, -3, 3, 3.1], tokens=1000)  # the third level is the useful one
    assert EstimatedPolicy(steep, price=0.2).plan(item).reasoning_cap == 128
    assert EstimatedPolicy(steep, price=0.0).plan(item).reasoning_cap == 256


def test_estimated_gives_a_hopeless_item_the_smallest_budget() -> None:
    hopeless = estimator([-9, -8.5, -8, -7.5], tokens=1000)
    assert EstimatedPolicy(hopeless, price=0.05).plan(word_problems(1)[0]).reasoning_cap == 32


def test_self_rating_maps_onto_levels_and_its_cost_is_recorded() -> None:
    class Rater:
        name = "rater"

        def __init__(self, value):
            self.value = value

        def estimate_difficulty(self, item):
            return Rating(self.value, tokens=6)

    item = word_problems(1)[0]
    caps = {v: SelfRatedPolicy(Rater(v), LEVELS).plan(item) for v in (1.0, 5.0, None)}
    assert [caps[v].reasoning_cap for v in (1.0, 5.0, None)] == [32, 256, 256]
    assert caps[1.0].overhead_tokens == 6


def test_adaptive_saves_the_checking_steps_without_changing_the_answers() -> None:
    items, model = word_problems(40), ScriptedModel(verify_steps=6)
    full_tokens, full_acc, _ = play(FixedPolicy(4096), items, model)
    tokens, acc, _ = play(AdaptivePolicy(4096, stable_k=3), items, model)
    assert acc == full_acc == 1.0
    assert tokens < 0.8 * full_tokens


def test_adaptive_requests_do_not_share_stop_state() -> None:
    policy = AdaptivePolicy()
    item = word_problems(1)[0]
    request = policy.plan(item)
    assert request.new_stop() is not request.new_stop()


def test_bandit_stays_within_its_total_and_uses_most_of_it() -> None:
    items = word_problems(300, seed=11)
    mean, _, _ = play(BanditPolicy(110, LEVELS), items, ScriptedModel())
    assert 0.8 * 110 <= mean <= 1.02 * 110


def test_bandit_learns_which_level_pays_off() -> None:
    class Threshold:
        """Right exactly when the cap is at least 128. Uses the whole cap."""

        def generate(self, req):
            ok = req.reasoning_cap >= 128
            return Generation("", req.item.gold if ok else "", req.reasoning_cap, 0, 0, "cap")

    _, _, caps = play(BanditPolicy(128, LEVELS), word_problems(400), Threshold())
    assert np.mean([c == 128 for c in caps[200:]]) > 0.8


def test_bandit_reserves_tokens_of_requests_in_flight() -> None:
    items = word_problems(40)
    policy = BanditPolicy(48, LEVELS)
    policy.begin(items)
    policy.price = 0.0  # so that only the reservation limits spending
    reserved = 0
    for it in items:  # nothing comes back while these are planned
        cap = policy.plan(it).reasoning_cap
        reserved += cap
        assert cap == LEVELS[0] or reserved <= 48 * 40
    assert reserved > 0.8 * 48 * 40
