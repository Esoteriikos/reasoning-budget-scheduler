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


@dataclass
class Request:
    """What a policy asks the model to do for one item."""

    item: Item
    reasoning_cap: int
    answer_cap: int = 48
    stop: StopRule | None = None


@dataclass
class Generation:
    """What came back from the model for one request."""

    reasoning: str
    answer: str
    reasoning_tokens: int
    answer_tokens: int
    prompt_tokens: int
    latency_s: float
    stop_reason: str
    forced: bool = False
    requests: int = 1
    reported_completion_tokens: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.reasoning_tokens + self.answer_tokens
