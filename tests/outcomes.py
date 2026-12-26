"""A batch with known chances and lengths, to test how well a budget is shared.

Questions differ in difficulty and in natural length, and the two are independent. Outcomes
are drawn once per question: a question solved at one level is solved at every larger one.
"""

from __future__ import annotations

import numpy as np

from rbs.core import Generation, Item, Request

LEVELS = (32, 64, 128, 256, 512)


class Batch:
    """The items, the model that answers them, and the estimator that predicts them."""

    levels = LEVELS
    info: dict = {}

    def __init__(self, n: int = 400, seed: int = 0, length_error: float = 1.0) -> None:
        rng = np.random.default_rng(seed)
        self.items = [Item(f"q{i}", "t", "q" * rng.integers(5, 50), "1") for i in range(n)]
        self._row = {it.id: i for i, it in enumerate(self.items)}
        half = 2.0 ** rng.uniform(4, 10, size=(n, 1))  # the budget that gives half the ceiling
        ceiling = rng.choice([0.1, 0.95], size=(n, 1), p=[0.3, 0.7])
        caps = np.asarray(LEVELS, dtype=float)
        self.chance = ceiling * caps**2 / (caps**2 + half**2)
        self.length = 2.0 ** rng.uniform(5, 10, size=n)
        self.solved = rng.uniform(size=(n, 1)) < self.chance
        self.length_error = length_error

    # the estimator
    def solve_probability(self, item: Item) -> np.ndarray:
        return self.chance[self._row[item.id]]

    def expected_tokens(self, item: Item) -> np.ndarray:
        return np.minimum(LEVELS, self.length[self._row[item.id]] * self.length_error)

    def difficulty(self, item: Item) -> float:
        return -float(self.solve_probability(item).mean())

    # the model
    def generate(self, request: Request) -> Generation:
        i = self._row[request.item.id]
        used = int(min(request.reasoning_cap, self.length[i]))
        right = self.solved[i, LEVELS.index(request.reasoning_cap)]
        return Generation("", "1" if right else "0", used, 0, 0, "cap")

    def play(self, policy, in_flight: int = 1):
        """Returns (caps, chance of a right answer per item, reasoning tokens per item).

        Judging by the known chance instead of the drawn outcome removes the luck.
        """
        caps, waiting = {}, []
        for it in policy.begin(self.items):
            request = policy.plan(it)
            caps[it.id] = request.reasoning_cap
            waiting.append(request)
            if len(waiting) == in_flight:
                self._settle(policy, waiting.pop(0))
        for request in waiting:
            self._settle(policy, request)
        return self.judge([caps[it.id] for it in self.items])

    def _settle(self, policy, request: Request) -> None:
        gen = self.generate(request)
        policy.observe(request, gen, gen.answer == "1")

    def judge(self, caps):
        caps = np.asarray(caps)
        chance = self.chance[np.arange(len(caps)), np.searchsorted(LEVELS, caps)]
        return caps, chance, np.minimum(caps, self.length.astype(int))

    def fixed_at(self, tokens: float) -> float:
        """Accuracy of the fixed-budget curve at a mean spend."""
        points = [self.judge([lv] * len(self.items)) for lv in LEVELS]
        return float(np.interp(tokens, [t.mean() for _, _, t in points],
                               [c.mean() for _, c, _ in points]))  # fmt: skip

    def upper_bound(self, total: float) -> float:
        """No plan that knows every chance and length can be more accurate than this."""
        cost = np.minimum(np.asarray(LEVELS), self.length[:, None])
        prices = np.geomspace(1e-6, 1.0, 2000)
        best = [(self.chance - p * cost).max(axis=1).sum() + p * total for p in prices]
        return min(best) / len(self.items)
