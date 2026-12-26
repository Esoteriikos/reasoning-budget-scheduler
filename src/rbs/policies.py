"""Budget policies. Each one turns an item into a Request.

`plan` runs on worker threads, `observe` on the thread that collects results. The policies
here decide each request on its own. Those that share one budget are in `rbs.batch`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from rbs.core import Generation, Item, Request
from rbs.estimator import BudgetEstimator
from rbs.models import Model
from rbs.stopping import SIGNALS, EarlyStop

DEFAULT_LEVELS = (128, 256, 512, 1024, 2048, 4096)


class Policy(Protocol):
    learns: bool  # whether earlier results change later plans

    @property
    def name(self) -> str: ...

    def begin(self, items: list[Item]) -> list[Item]:
        """Prepare for a batch, and return it in the order to run it."""
        ...

    def plan(self, item: Item) -> Request: ...

    def observe(self, request: Request, gen: Generation, correct: bool) -> None: ...

    def config(self) -> dict[str, Any]: ...


class _Stateless:
    learns = False

    def begin(self, items: list[Item]) -> list[Item]:
        return items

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
class ServerBudgetPolicy(_Stateless):
    """The second baseline: one cap for every request, enforced by vLLM's own budget.

    vLLM forces the end of the thinking block at the cap, and the model goes on to the answer
    in the same request. It needs a server started with a reasoning parser.
    """

    budget: int

    @property
    def name(self) -> str:
        return f"vllm-{self.budget}"

    def plan(self, item: Item) -> Request:
        return Request(item=item, reasoning_cap=self.budget, server_cap=True)

    def config(self) -> dict[str, Any]:
        return {"policy": "vllm", "budget": self.budget}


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
    signals: tuple[str, ...] = SIGNALS

    @property
    def name(self) -> str:
        k = f"k{self.stable_k}" if "stable" in self.signals else ""
        only = "+".join(self.signals) if self.signals != SIGNALS else ""
        return "-".join(filter(None, ["adaptive", only, k]))

    def plan(self, item: Item) -> Request:
        return Request(
            item=item,
            reasoning_cap=self.cap,
            new_stop=lambda: EarlyStop(self.stable_k, self.signals),
        )

    def config(self) -> dict[str, Any]:
        return {
            "policy": "adaptive",
            "cap": self.cap,
            "stable_k": self.stable_k,
            "signals": list(self.signals),
        }
