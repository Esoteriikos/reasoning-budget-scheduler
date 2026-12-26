"""Predict, from the question text, what each budget level would buy.

Two linear heads share one feature vector:

- solve: P(correct | question, level) = sigmoid(level_bias[level] - difficulty(question)).
  The biases are forced to rise with the level, so more budget never predicts less accuracy.
- length: log2 of the tokens the model would use if it were not cut off.

Together they give the expected accuracy and the expected cost of every level. Training uses
torch, on CUDA when it is available. The fitted model is a small JSON file, and prediction
needs only numpy.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rbs.core import Item

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_LATEX = re.compile(r"\\[a-zA-Z]+")
_WORD = re.compile(r"[a-z]+")
_CUES = (
    ("each", "every", "per"),
    ("twice", "double", "triple", "times", "half", "third", "quarter"),
    ("percent", "percentage", "discount", "interest", "tax"),
    ("ratio", "average", "mean", "rate", "speed"),
    ("remaining", "left", "rest", "fewer", "less", "more"),
    ("if", "then", "after", "before", "when", "until"),
    ("prove", "integer", "integers", "polynomial", "function", "matrix"),
    ("probability", "random", "ways", "arrange", "choose"),
)


def features(item: Item) -> np.ndarray:
    q = item.question
    words = _WORD.findall(q.lower())
    numbers = _NUMBER.findall(q)
    vec = [
        np.log1p(len(words)),
        np.log1p(len(numbers)),
        np.log1p(max((len(n) for n in numbers), default=0)),
        np.log1p(len(_LATEX.findall(q))),
        np.log1p(q.count(".") + q.count("?") + q.count(";")),
        q.count("%") + q.count("/"),
    ]
    vec += [np.log1p(sum(words.count(w) for w in group)) for group in _CUES]
    return np.asarray(vec, dtype=np.float64)


@dataclass
class BudgetEstimator:
    levels: tuple[int, ...]
    mean: np.ndarray
    scale: np.ndarray
    solve_weights: np.ndarray
    level_bias: np.ndarray
    length_weights: np.ndarray
    length_bias: float
    info: dict[str, Any] = field(default_factory=dict)

    def _x(self, item: Item) -> np.ndarray:
        return (features(item) - self.mean) / self.scale

    def difficulty(self, item: Item) -> float:
        """Higher means less likely to be solved at any level."""
        return float(self._x(item) @ self.solve_weights)

    def solve_probability(self, item: Item) -> np.ndarray:
        """P(correct) at each level."""
        return 1.0 / (1.0 + np.exp(self.difficulty(item) - self.level_bias))

    def expected_tokens(self, item: Item) -> np.ndarray:
        """Reasoning tokens at each level: the predicted length, cut off at the cap."""
        length = 2.0 ** float(self._x(item) @ self.length_weights + self.length_bias)
        return np.minimum(np.asarray(self.levels, dtype=np.float64), length)

    def save(self, path: Path) -> None:
        d = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BudgetEstimator:
        d = json.loads(path.read_text(encoding="utf-8"))
        arrays = ("mean", "scale", "solve_weights", "level_bias", "length_weights")
        d.update({k: np.asarray(d[k]) for k in arrays})
        d["levels"] = tuple(d["levels"])
        return cls(**d)


def fit(
    items: list[Item],
    levels: tuple[int, ...],
    solved: np.ndarray,
    lengths: np.ndarray,
    l2: float = 0.01,
    steps: int = 400,
    device: str | None = None,
) -> BudgetEstimator:
    """Fit on a calibration sweep.

    `solved[i, j]` is whether item i was right at levels[j]. `lengths[i]` is the reasoning
    tokens item i used at the largest level.
    """
    import torch
    from torch.nn import functional as F

    if list(levels) != sorted(set(levels)):
        raise ValueError("levels must be in increasing order without repeats")
    if solved.shape != (len(items), len(levels)):
        raise ValueError(f"solved is {solved.shape}, expected {(len(items), len(levels))}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    raw = np.stack([features(it) for it in items])
    mean, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale < 1e-9] = 1.0

    def tensor(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    x = tensor((raw - mean) / scale)
    y = tensor(solved)
    log_len = tensor(np.log2(np.maximum(lengths, 1)))

    solve_w = torch.zeros(x.shape[1], device=device, requires_grad=True)
    length_w = torch.zeros(x.shape[1], device=device, requires_grad=True)
    length_b = log_len.mean().clone().requires_grad_(True)
    first_bias = torch.zeros(1, device=device, requires_grad=True)
    gaps = torch.zeros(len(levels) - 1, device=device, requires_grad=True)

    def level_bias() -> torch.Tensor:
        return torch.cat([first_bias, first_bias + torch.cumsum(F.softplus(gaps), 0)])

    params = [solve_w, length_w, length_b, first_bias, gaps]
    opt = torch.optim.Adam(params, lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        logits = level_bias()[None, :] - (x @ solve_w)[:, None]
        solve_loss = F.binary_cross_entropy_with_logits(logits, y)
        length_loss = F.mse_loss(x @ length_w + length_b, log_len)
        penalty = l2 * (solve_w.square().sum() + length_w.square().sum())
        (solve_loss + length_loss + penalty).backward()
        opt.step()

    def array(t: torch.Tensor) -> np.ndarray:
        return t.detach().double().cpu().numpy()

    return BudgetEstimator(
        levels=tuple(levels),
        mean=mean,
        scale=scale,
        solve_weights=array(solve_w),
        level_bias=array(level_bias()),
        length_weights=array(length_w),
        length_bias=float(length_b),
        info={
            "items": len(items),
            "device": device,
            "solve_loss": float(solve_loss),
            "length_rmse_log2": float(length_loss) ** 0.5,
        },
    )
