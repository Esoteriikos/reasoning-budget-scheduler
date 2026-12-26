"""Policies that share one reasoning token budget over a batch.

Both keep their spending in a `Ledger`, which makes it impossible to go over the total. They
differ in what they know:

- `PlannedPolicy` has an estimator, needs no graded answers, and plans the whole batch.
- `BanditPolicy` starts with no predictions and learns from graded answers as they arrive.
"""

from __future__ import annotations

import random
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rbs.core import Generation, Item, Request, UsageError
from rbs.estimator import BudgetEstimator
from rbs.policies import DEFAULT_LEVELS


class Ledger:
    """Keeps `spent + reserved + floor * unplanned <= total` at every moment.

    A request in flight reserves its whole cap, because it may use all of it. Every request
    not yet planned is owed the smallest level. A larger level is allowed only when both
    still fit, so the total holds in the worst case and no request is left without tokens.
    """

    def __init__(self, total: int, requests: int, floor: int) -> None:
        if total < requests * floor:
            raise UsageError(
                f"{total} tokens cannot give {requests} requests the smallest level of {floor}. "
                f"Use a budget of at least {floor} per request, or a smaller lowest level."
            )
        self.total = total
        self.floor = floor
        self.unplanned = requests
        self.spent = 0
        self.reserved = 0

    def affordable(self, cap: int) -> bool:
        owed = self.floor * (self.unplanned - 1)
        return cap <= self.floor or self.spent + self.reserved + cap + owed <= self.total

    def reserve(self, cap: int) -> None:
        self.reserved += cap
        self.unplanned -= 1

    def settle(self, cap: int, used: int) -> None:
        self.reserved -= cap
        self.spent += used


@dataclass
class PlannedPolicy:
    """Maximize the predicted number of right answers under the total.

    The best plan has one price per token for the whole batch: every request takes the level
    with the highest `P(correct) - price * tokens`, and the price is the lowest one at which
    predicted spending fits. A shared price moves tokens from requests where they add little
    to requests where they add more.

    Predicted lengths are wrong, so the price is solved again for each request, from what is
    really left and for the requests still waiting. Predictions are also scaled by the ratio
    of tokens used to tokens predicted so far.

    Requests with the largest planned level run first. Requests in flight reserve their whole
    cap, so towards the end of a batch there is no room for large levels, whatever they are
    worth. Ties keep the given order. Putting long questions first within a level spends most
    of the budget before the policy has seen how wrong its lengths are.

    `replan=False` keeps the first price and `largest_first=False` keeps the given order. They
    exist to measure what each choice is worth.
    """

    learns = True

    tokens_per_item: int
    estimator: BudgetEstimator
    replan: bool = True
    largest_first: bool = True
    price: float = field(default=0.0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def name(self) -> str:
        variant = ("" if self.replan else "-once") + ("" if self.largest_first else "-unordered")
        return f"planned-{self.tokens_per_item}{variant}"

    def begin(self, items: list[Item]) -> list[Item]:
        self._levels = np.asarray(self.estimator.levels)
        total = self.tokens_per_item * len(items)
        self.ledger = Ledger(total, len(items), int(self._levels[0]))
        self._row = {it.id: i for i, it in enumerate(items)}
        self._chance = np.stack([self.estimator.solve_probability(it) for it in items])
        self._cost = np.stack([self.estimator.expected_tokens(it) for it in items])
        self._waiting = np.ones(len(items), dtype=bool)
        self._in_flight: dict[str, float] = {}
        # One average request at ratio 1, so the first results cannot swing the scale far.
        self._used = self._predicted = float(self.tokens_per_item)
        self.price = self._solve_price()
        if not self.largest_first:
            return items
        first = np.argmax(self._chance - self.price * self._cost, axis=1)
        return [items[i] for i in np.argsort(-first, kind="stable")]

    def _scaled(self, cost: np.ndarray) -> np.ndarray:
        """Predicted tokens, corrected by experience. A request never uses more than its cap."""
        return np.minimum(self._levels, cost * self._used / self._predicted)

    def _solve_price(self) -> float:
        chance = self._chance[self._waiting]
        cost = self._scaled(self._cost[self._waiting])
        left = self.ledger.total - self.ledger.spent - sum(self._in_flight.values())
        rows = np.arange(len(cost))

        def spend(price: float) -> float:
            return float(cost[rows, np.argmax(chance - price * cost, axis=1)].sum())

        if spend(0.0) <= left:
            return 0.0
        low, high = 0.0, 1.0  # at a price of one answer per token, all take the smallest level
        for _ in range(40):
            mid = (low + high) / 2
            low, high = (mid, high) if spend(mid) > left else (low, mid)
        return high

    def plan(self, item: Item) -> Request:
        with self._lock:
            i = self._row[item.id]
            if self.replan:
                self.price = self._solve_price()
            cost = self._scaled(self._cost[i])
            value = self._chance[i] - self.price * cost
            value[[not self.ledger.affordable(int(cap)) for cap in self._levels]] = -np.inf
            best = int(np.argmax(value))
            cap = int(self._levels[best])
            self.ledger.reserve(cap)
            self._waiting[i] = False
            self._in_flight[item.id] = float(cost[best])
            return Request(item=item, reasoning_cap=cap, estimate=float(self._chance[i, best]))

    def observe(self, request: Request, gen: Generation, correct: bool) -> None:
        with self._lock:
            i = self._row[request.item.id]
            self.ledger.settle(request.reasoning_cap, gen.reasoning_tokens)
            del self._in_flight[request.item.id]
            self._used += gen.reasoning_tokens
            self._predicted += self._cost[i, np.searchsorted(self._levels, request.reasoning_cap)]

    def config(self) -> dict[str, Any]:
        return {
            "policy": "planned",
            "tokens_per_item": self.tokens_per_item,
            "replan": self.replan,
            "largest_first": self.largest_first,
            "estimator": self.estimator.info,
        }


@dataclass
class BanditPolicy:
    """Learn which level pays off for which kind of question, while spending the budget.

    Arms are budget levels and the context is a difficulty bin. Each (bin, arm) keeps a Beta
    posterior of the chance of a right answer and a running mean of the tokens used. Thompson
    sampling picks the arm with the highest sampled chance minus price times cost. The price
    rises when a request costs more than its share of the budget and falls when it costs
    less, which is dual ascent on the budget constraint.

    A longer cap continues the same reasoning, so a success also counts for every larger arm
    and a failure for every smaller one. `share=False` turns that off, to measure its worth.
    """

    learns = True

    tokens_per_item: int
    levels: tuple[int, ...] = DEFAULT_LEVELS
    estimator: BudgetEstimator | None = None
    bins: int = 3
    step: float = 0.05
    share: bool = True
    seed: int = 0
    price: float = field(default=0.2, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def name(self) -> str:
        return f"bandit-{self.tokens_per_item}" + ("" if self.share else "-unshared")

    def _score(self, item: Item) -> float:
        return self.estimator.difficulty(item) if self.estimator else len(item.question)

    def begin(self, items: list[Item]) -> list[Item]:
        self.ledger = Ledger(self.tokens_per_item * len(items), len(items), self.levels[0])
        order = sorted(items, key=self._score)
        self._bin_of = {it.id: i * self.bins // len(order) for i, it in enumerate(order)}
        shape = (self.bins, len(self.levels))
        self._wins = np.ones(shape)
        self._losses = np.ones(shape)
        self._cost_sum = np.tile(np.asarray(self.levels, dtype=float), (self.bins, 1))
        self._cost_n = np.ones(shape)
        self._rng = random.Random(self.seed)
        return items

    def plan(self, item: Item) -> Request:
        with self._lock:
            b = self._bin_of[item.id]
            arm, best = 0, float("-inf")
            for a, level in enumerate(self.levels):
                if not self.ledger.affordable(level):
                    break
                chance = self._rng.betavariate(self._wins[b, a], self._losses[b, a])
                cost = self._cost_sum[b, a] / self._cost_n[b, a] / self.tokens_per_item
                if chance - self.price * cost > best:
                    arm, best = a, chance - self.price * cost
            self.ledger.reserve(self.levels[arm])
            return Request(item=item, reasoning_cap=self.levels[arm])

    def observe(self, request: Request, gen: Generation, correct: bool) -> None:
        with self._lock:
            b = self._bin_of[request.item.id]
            a = self.levels.index(request.reasoning_cap)
            if correct:
                self._wins[b, a : None if self.share else a + 1] += 1
            else:
                self._losses[b, 0 if self.share else a : a + 1] += 1
            used = gen.reasoning_tokens
            self._cost_sum[b, a] += used
            self._cost_n[b, a] += 1
            self.ledger.settle(request.reasoning_cap, used)
            self.price = max(0.0, self.price + self.step * (used / self.tokens_per_item - 1.0))

    def config(self) -> dict[str, Any]:
        return {
            "policy": "bandit",
            "tokens_per_item": self.tokens_per_item,
            "levels": list(self.levels),
            "bins": self.bins,
            "share": self.share,
            "context": "estimator" if self.estimator else "question length",
            "seed": self.seed,
        }
