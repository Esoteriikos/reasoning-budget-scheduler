import numpy as np
import pytest

from rbs.estimator import BudgetEstimator, fit
from scripted import ScriptedModel
from word_problems import word_problems

torch = pytest.importorskip("torch")
LEVELS = (32, 64, 128, 256)


def calibration(n: int, seed: int):
    model, items = ScriptedModel(), word_problems(n, seed=seed)
    solved = np.array([[model.solve_tokens(it) <= lv for lv in LEVELS] for it in items])
    lengths = np.array([min(LEVELS[-1], model.finish_tokens(it)) for it in items])
    return items, solved, lengths


@pytest.fixture(scope="module")
def fitted() -> BudgetEstimator:
    return fit(*(lambda items, s, n: (items, LEVELS, s, n))(*calibration(300, seed=1)))


def test_predicts_unseen_items_better_than_the_level_average(fitted) -> None:
    items, solved, lengths = calibration(200, seed=2)
    p = np.stack([fitted.solve_probability(it) for it in items])
    assert np.mean((p - solved) ** 2) < 0.6 * np.mean((solved.mean(axis=0) - solved) ** 2)
    predicted = np.array([fitted.expected_tokens(it)[-1] for it in items])
    assert np.corrcoef(predicted, lengths)[0, 1] > 0.8


def test_more_budget_never_predicts_less_accuracy(fitted) -> None:
    for it in word_problems(20, seed=3):
        assert (np.diff(fitted.solve_probability(it)) >= 0).all()
        assert (np.diff(fitted.expected_tokens(it)) >= 0).all()


def test_round_trips_through_json(fitted, tmp_path) -> None:
    fitted.save(tmp_path / "e.json")
    back = BudgetEstimator.load(tmp_path / "e.json")
    it = word_problems(1)[0]
    assert back.levels == LEVELS
    assert np.allclose(back.solve_probability(it), fitted.solve_probability(it))


def test_rejects_a_matrix_that_does_not_match_the_items() -> None:
    items, solved, lengths = calibration(10, seed=1)
    with pytest.raises(ValueError, match="solved is"):
        fit(items, LEVELS, solved[:, :2], lengths)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_trains_on_cuda_by_default() -> None:
    items, solved, lengths = calibration(50, seed=1)
    assert fit(items, LEVELS, solved, lengths, steps=5).info["device"] == "cuda"
