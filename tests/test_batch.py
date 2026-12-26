import numpy as np
import pytest

from outcomes import LEVELS, Batch
from rbs.batch import BanditPolicy, Ledger, PlannedPolicy
from rbs.core import UsageError

BUDGET = 128
SEEDS = range(8)


# --- the ledger ------------------------------------------------------------------------------


def test_ledger_holds_what_waiting_requests_are_owed() -> None:
    ledger = Ledger(total=400, requests=4, floor=50)
    assert ledger.affordable(250) and not ledger.affordable(251)
    ledger.reserve(250)
    assert ledger.affordable(50) and not ledger.affordable(51)
    ledger.settle(250, used=100)  # the 150 it did not use can be spent again
    assert ledger.affordable(200) and not ledger.affordable(201)


def test_a_total_too_small_for_the_smallest_level_is_refused() -> None:
    with pytest.raises(UsageError, match="at least 50 per request"):
        Ledger(total=199, requests=4, floor=50)
    batch = Batch()
    for policy in (PlannedPolicy(31, batch), BanditPolicy(31, LEVELS)):
        with pytest.raises(UsageError):
            policy.begin(batch.items)


def policies(batch, budget):
    return [
        PlannedPolicy(budget, batch),
        PlannedPolicy(budget, batch, replan=False),
        BanditPolicy(budget, LEVELS),
    ]


@pytest.mark.parametrize("budget", [32, 40, BUDGET])
@pytest.mark.parametrize("in_flight", [1, 32, 400])
@pytest.mark.parametrize("length_error", [0.25, 4.0])
def test_the_total_holds_whatever_is_in_flight_or_mispredicted(
    budget, in_flight, length_error
) -> None:
    batch = Batch(length_error=length_error)
    for policy in policies(batch, budget):
        caps, _, tokens = batch.play(policy, in_flight)
        assert tokens.sum() <= budget * len(batch.items), policy.name
        assert caps.min() >= LEVELS[0]
        assert policy.ledger.reserved == policy.ledger.unplanned == 0


# --- does the plan help? Each choice against the same policy without it --------------------------


def mean_accuracy(make, in_flight=32, **batch_args) -> float:
    batches = [Batch(seed=seed, **batch_args) for seed in SEEDS]
    return float(np.mean([b.play(make(b), in_flight)[1].mean() for b in batches]))


def planned(**choices):
    return lambda batch: PlannedPolicy(BUDGET, batch, **choices)


def test_planning_comes_close_to_the_best_possible_plan() -> None:
    bound = np.mean([Batch(seed=s).upper_bound(BUDGET * 400) for s in SEEDS])
    assert mean_accuracy(planned(), in_flight=1) > 0.99 * bound
    assert mean_accuracy(planned(), in_flight=32) > 0.98 * bound


def test_planning_beats_fixed_and_shuffled_budgets_at_equal_tokens() -> None:
    rng = np.random.default_rng(0)
    for seed in SEEDS:
        batch = Batch(seed=seed)
        caps, chance, tokens = batch.play(PlannedPolicy(BUDGET, batch))
        gain = chance.mean() - batch.fixed_at(tokens.mean())
        _, shuffled, spent = batch.judge(rng.permutation(caps))
        assert gain > 0.05
        assert gain > shuffled.mean() - batch.fixed_at(spent.mean()) + 0.05


def test_running_the_largest_budgets_first_helps_with_requests_in_flight() -> None:
    given_order = mean_accuracy(planned(largest_first=False))
    assert mean_accuracy(planned()) > given_order + 0.02


def test_planning_again_helps_when_requests_run_longer_than_predicted() -> None:
    once = mean_accuracy(planned(replan=False), length_error=0.4)
    assert mean_accuracy(planned(), length_error=0.4) > once + 0.05


@pytest.mark.parametrize("length_error", [1.0, 2.5])
def test_planning_again_costs_nothing_when_it_is_not_needed(length_error) -> None:
    once = mean_accuracy(planned(replan=False), length_error=length_error)
    assert mean_accuracy(planned(), length_error=length_error) > once - 0.005


def test_the_price_treats_early_and_late_requests_alike() -> None:
    batch = Batch(n=1000)
    caps, _, _ = batch.play(PlannedPolicy(BUDGET, batch, largest_first=False))
    assert caps[:500].mean() == pytest.approx(caps[500:].mean(), rel=0.2)


def test_sharing_outcomes_between_levels_helps_the_bandit() -> None:
    def bandit(share):
        return lambda batch: BanditPolicy(BUDGET, LEVELS, batch, share=share)

    assert mean_accuracy(bandit(True)) > mean_accuracy(bandit(False))


def test_bandit_uses_most_of_its_budget() -> None:
    batch = Batch()
    _, _, tokens = batch.play(BanditPolicy(BUDGET, LEVELS, batch), in_flight=16)
    assert tokens.mean() > 0.85 * BUDGET
