"""Shared data types: items, requests, generations and stop rules."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

ANSWER_MARKER = "Final answer:"

# A stop rule looks at the reasoning text so far and the number of reasoning tokens
# streamed so far. It returns a short reason string to stop now, or None to continue.
StopRule = Callable[[str, int], str | None]


@dataclass(frozen=True)
class Item:
    """One question with its gold answer."""

    id: str
    dataset: str
    question: str
    gold: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Rating:
    """A model's own difficulty rating (1 to 5, or None) and the tokens it cost."""

    value: float | None
    tokens: int


@dataclass
class Request:
    """What a policy asks the model to do for one item.

    `estimate` and `overhead_tokens` record how the cap was chosen and what choosing it cost.
    """

    item: Item
    reasoning_cap: int
    answer_cap: int = 128
    stop: StopRule | None = None
    estimate: float | None = None
    overhead_tokens: int = 0


@dataclass
class Generation:
    """What came back from the model for one request.

    `stop_reason` is `finished` (the model closed its reasoning), `cap`, `eos`, or the name
    of the stop rule that fired. `forced` means a second request asked for the answer.
    """

    reasoning: str
    answer: str
    reasoning_tokens: int
    answer_tokens: int
    prompt_tokens: int
    stop_reason: str
    forced: bool = False
    latency_s: float = 0.0

    @property
    def completion_tokens(self) -> int:
        return self.reasoning_tokens + self.answer_tokens
