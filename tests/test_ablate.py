import numpy as np
import pytest

from outcomes import LEVELS, Batch
from rbs import ablate
from rbs.batch import PlannedPolicy
from rbs.core import UsageError
from rbs.policies import EstimatedPolicy, FixedPolicy
from rbs.report import fixed_accuracy_at
from rbs.runner import run


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """A batch, and its fixed sweep as `rbs compare` would have recorded it."""
    out = tmp_path_factory.mktemp("sweep")
    batch = Batch(n=300)
    batch.name, batch.config = "m", dict
    data = {"dataset": "outcomes", "split": "test", "limit": 300, "seed": 0}
    paths = [run(FixedPolicy(lv), batch, batch.items, out, data, {}) for lv in LEVELS]
    return batch, ablate.RecordedModel(paths[::-1]), out


def test_a_replay_gives_what_a_live_run_gives(recorded, tmp_path) -> None:
    batch, model, _ = recorded
    assert model.levels == LEVELS
    live = run(EstimatedPolicy(batch, 0.5), batch, batch.items, tmp_path, {}, {})
    (check,) = ablate.agreement(model, [live])
    assert (check.same_outcome, check.token_difference) == (1.0, 0.0)
    for in_flight in (1, 16):
        picks = ablate.replay(PlannedPolicy(128, batch), model, batch.items, in_flight)
        caps, _, _ = batch.play(PlannedPolicy(128, batch), in_flight)
        assert [LEVELS[p] for p in picks] == list(caps)


def test_agreement_shows_when_live_runs_differ(recorded, tmp_path) -> None:
    batch, model, _ = recorded
    other = Batch(n=300, seed=1)  # the same questions with other outcomes
    other.name, other.config = "m", dict
    live = run(EstimatedPolicy(batch, 0.5), other, batch.items, tmp_path, {}, {})
    (check,) = ablate.agreement(model, [live])
    assert check.same_outcome < 0.9


def test_a_random_deal_is_computed_exactly(recorded) -> None:
    batch, model, _ = recorded
    correct, tokens = model.matrix(batch.items, "correct"), model.matrix(batch.items, "tokens")
    picks = ablate.replay(EstimatedPolicy(batch, 0.5), model, batch.items, 1)
    result = ablate.evaluate("x", picks[None], correct, tokens)

    rng, rows = np.random.default_rng(0), np.arange(len(picks))
    deals = [rng.permutation(picks) for _ in range(4000)]
    acc = np.mean([correct[rows, d].mean() for d in deals])
    tok = np.mean([tokens[rows, d].mean() for d in deals])
    sampled = acc - fixed_accuracy_at(tok, tokens.mean(axis=0), correct.mean(axis=0))
    assert result.dealt_gain == pytest.approx(sampled, abs=0.002)


def test_the_estimators_choice_is_worth_something_and_a_random_one_is_not(recorded) -> None:
    batch, model, _ = recorded
    correct, tokens = model.matrix(batch.items, "correct"), model.matrix(batch.items, "tokens")
    picks = ablate.replay(EstimatedPolicy(batch, 0.5), model, batch.items, 1)
    good = ablate.evaluate("estimated", picks[None], correct, tokens)
    assert good.choice_ci[0] > 0
    assert good.accuracy <= good.ceiling
    shuffled = np.random.default_rng(1).permutation(picks)
    luck = ablate.evaluate("shuffled", shuffled[None], correct, tokens)
    assert luck.choice_ci[0] < 0 < luck.choice_ci[1]


def test_ablate_covers_every_variant(recorded, monkeypatch) -> None:
    batch, model, _ = recorded
    monkeypatch.setattr(ablate, "RESAMPLES", 20)
    monkeypatch.setattr(ablate, "BANDIT_SEEDS", 2)
    results = ablate.ablate(model, batch.items, batch, (0.5,), (128,))
    text = ablate.to_markdown(model, results, [])
    for name in (
        "estimated-0.5",
        "planned-128",
        "planned-128, planned once",
        "planned-128, given order",
        "bandit-128",
        "bandit-128, levels learn alone",
        "bandit-128, grouped by question length",
    ):
        assert f"| {name} |" in text
    batch_128 = [r for r in results if r.name.startswith("planned")]
    assert all(r.accuracy <= r.ceiling + 1e-9 for r in batch_128)


def test_an_estimator_for_other_levels_is_refused(recorded) -> None:
    batch, model, _ = recorded

    class Other:
        levels = (1, 2)

    with pytest.raises(UsageError, match="fitted for levels"):
        ablate.ablate(model, batch.items, Other(), (0.5,), (128,))


def test_a_missing_calibration_says_what_to_run(recorded) -> None:
    batch, _, out = recorded
    with pytest.raises(UsageError, match="rbs compare"):
        ablate.write_ablation(out, batch.items, (0.5,), (128,))
