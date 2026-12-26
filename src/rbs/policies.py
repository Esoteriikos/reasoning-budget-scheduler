"""Budget policies. Each one turns an item into a Request.

`plan` runs on worker threads, `observe` on the thread that collects results. Only the bandit
learns while it runs, and it guards its state with a lock.
"""

from __future__ import annotations

import random
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from rbs.core import Generation, Item, Request
from rbs.estimator import BudgetEstimator
from rbs.models import Model
from rbs.stopping import EarlyStop

DEFAULT_LEVELS = (128, 256, 512, 1024, 2048, 4096)


class Policy(Protocol):
    learns: bool  # whether earlier results change later plans

    @property
    def name(self) -> str: ...

    def begin(self, items: list[Item]) -> None: ...

    def plan(self, item: Item) -> Request: ...

    def observe(self, request: Request, gen: Generation, correct: bool) -> None: ...

    def config(self) -> dict[str, Any]: ...


class _Stateless:
    learns = False

    def begin(self, items: list[Item]) -> None:
        pass

    def observe(self, request: Request, gen: Generation, correct: bool) -> None:
        pass


@dataclass
class FixedPolicy(_Stateless):
    """The baseline: one cap for every request."""

    budget: int

    @property
    def name(self) -> str:
        return f"fixed-{self.budget}"

    def plan(self, item: Item) -> Request:
        return Request(item=item, reasoning_cap=self.budget)

    def config(self) -> dict[str, Any]:
        return {"policy": "fixed", "budget": self.budget}


@dataclass
class EstimatedPolicy(_Stateless):
    """Pick the level with the best predicted accuracy minus the price of its tokens.

    `price` is the accuracy one is willing to give up to save 1000 tokens. 0.05 means a
    level must add five points of predicted accuracy for each extra 1000 tokens. An item
    that no level is likely to solve therefore gets a small budget, not a large one.
    """

    estimator: BudgetEstimator
    price: float = 0.05

    @property
    def name(self) -> str:
        return f"estimated-{self.price:g}"

    def plan(self, item: Item) -> Request:
        p = self.estimator.solve_probability(item)
        value = p - self.price * self.estimator.expected_tokens(item) / 1000.0
        best = int(np.argmax(value))
        return Request(
            item=item, reasoning_cap=self.estimator.levels[best], estimate=float(p[best])
        )

    def config(self) -> dict[str, Any]:
        return {"policy": "estimated", "price": self.price, "estimator": self.estimator.info}


@dataclass
class SelfRatedPolicy(_Stateless):
    """Ask the model to rate the item from 1 to 5 and map the rating onto the levels."""

    model: Model
    levels: tuple[int, ...] = DEFAULT_LEVELS

    @property
    def name(self) -> str:
        return "self-rated"

    def plan(self, item: Item) -> Request:
        rating = self.model.estimate_difficulty(item)
        top = len(self.levels) - 1
        index = top if rating.value is None else round((rating.value - 1.0) / 4.0 * top)
        return Request(
            item=item,
            reasoning_cap=self.levels[index],
            estimate=rating.value,
            overhead_tokens=rating.tokens,
        )

    def config(self) -> dict[str, Any]:
        return {"policy": "self-rated", "levels": list(self.levels)}


@dataclass
class AdaptivePolicy(_Stateless):
    """Give every request a large cap and stop when the stream shows it is done."""

    cap: int = 4096
    stable_k: int = 3

    @property
    def name(self) -> str:
        return f"adaptive-k{self.stable_k}"

    def plan(self, item: Item) -> Request:
        return Request(
            item=item,
            reasoning_cap=self.cap,
            new_stop=lambda: EarlyStop(stable_k=self.stable_k),
        )

    def config(self) -> dict[str, Any]:
        return {"policy": "adaptive", "cap": self.cap, "stable_k": self.stable_k}


@dataclass
class BanditPolicy:
    """Spend a total budget of `tokens_per_item * len(items)` over a batch.

    Arms are budget levels and the context is a difficulty bin. Each (bin, arm) keeps a Beta
    posterior of the chance of a right answer and a running mean of the tokens used. Thompson
    sampling picks the arm with the highest sampled chance minus price times cost. The price
    rises when an item costs more than its share of the budget and falls when it costs less,
    which is dual ascent on the budget constraint.

    A longer cap continues the same reasoning, so a success also counts for every larger arm
    and a failure for every smaller one.

    Tokens of requests in flight are reserved, so concurrent requests cannot each spend the
    same remainder. Once the budget is gone, items get the smallest level.
    """

    learns = True

    tokens_per_item: int
    levels: tuple[int, ...] = DEFAULT_LEVELS
    estimator: BudgetEstimator | None = None
    bins: int = 3
    step: float = 0.05
    seed: int = 0
    price: float = field(default=0.2, init=False)
    spent: int = field(default=0, init=False)
    _reserved: int = field(default=0, init=False)
    _bin_of: dict[str, int] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def name(self) -> str:
        return f"bandit-{self.tokens_per_item}"

    def _score(self, item: Item) -> float:
        return self.estimator.difficulty(item) if self.estimator else len(item.question)

    def begin(self, items: list[Item]) -> None:
        self.total = self.tokens_per_item * len(items)
        order = sorted(items, key=self._score)
        self._bin_of = {it.id: i * self.bins // len(order) for i, it in enumerate(order)}
        shape = (self.bins, len(self.levels))
        self._wins = np.ones(shape)
        self._losses = np.ones(shape)
        self._cost_sum = np.tile(np.asarray(self.levels, dtype=float), (self.bins, 1))
        self._cost_n = np.ones(shape)
        self._rng = random.Random(self.seed)

    def plan(self, item: Item) -> Request:
        with self._lock:
            b = self._bin_of[item.id]
            free = self.total - self.spent - self._reserved
            arm, best = 0, float("-inf")
            for a, level in enumerate(self.levels):
                if level > free:
                    break
                chance = self._rng.betavariate(self._wins[b, a], self._losses[b, a])
                cost = self._cost_sum[b, a] / self._cost_n[b, a] / self.tokens_per_item
                if chance - self.price * cost > best:
                    arm, best = a, chance - self.price * cost
            self._reserved += self.levels[arm]
            return Request(item=item, reasoning_cap=self.levels[arm])

    def observe(self, request: Request, gen: Generation, correct: bool) -> None:
        with self._lock:
            b = self._bin_of[request.item.id]
            a = self.levels.index(request.reasoning_cap)
            if correct:
                self._wins[b, a:] += 1
            else:
                self._losses[b, : a + 1] += 1
            used = gen.completion_tokens
            self._cost_sum[b, a] += used
            self._cost_n[b, a] += 1
            self._reserved -= request.reasoning_cap
            self.spent += used
            self.price = max(0.0, self.price + self.step * (used / self.tokens_per_item - 1.0))

    def config(self) -> dict[str, Any]:
        return {
            "policy": "bandit",
            "tokens_per_item": self.tokens_per_item,
            "levels": list(self.levels),
            "bins": self.bins,
            "context": "estimator" if self.estimator else "question length",
            "seed": self.seed,
        }
