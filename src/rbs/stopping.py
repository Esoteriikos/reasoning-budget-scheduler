"""Rules that end reasoning early, from the text streamed so far."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rbs.answers import last_boxed

# The rules look at the end of the text only, so the cost per check stays constant.
WINDOW_CHARS = 2000

# A number stated as a result. The lookahead needs a character that cannot extend the number,
# because a stream can pause between the digits of "18" or after the point of "3.5".
_STATED = re.compile(
    r"(?:=|\b(?:is|are|gets?|totals?|equals|answer)\b)[\s:*$]*"
    r"(-?\d[\d,]*(?:\.\d+)?)(?=[^\d.,]|[.,][^\d])"
)
# The marker with a value after it. Models also quote the marker when they restate the task.
_ANSWERED = re.compile(r"final answer:[\s*$]*(?:-?\d[\d,.]*[^\d.,]|\\boxed\{)", re.IGNORECASE)


def stated_values(text: str) -> list[str]:
    """Numbers the text states as results, in order."""
    return [m.group(1).replace(",", "") for m in _STATED.finditer(text)]


def is_stable(text: str, k: int) -> bool:
    """True when the last k stated values are equal."""
    values = stated_values(text)
    return len(values) >= k and len(set(values[-k:])) == 1


def is_looping(text: str, repeats: int = 4, min_words: int = 24, max_period: int = 60) -> bool:
    """True when the text ends in one block of words repeated back to back.

    Requires `repeats` copies that together span at least `min_words` words. A phrase that
    merely recurs, as in any word problem, does not count.
    """
    words = text.split()[:-1]  # the last word may be incomplete
    for period in range(1, max_period + 1):
        span = max(period * repeats, min_words)
        if span > len(words):
            break
        tail = words[-span:]
        if all(tail[i] == tail[i - period] for i in range(period, span)):
            return True
    return False


SIGNALS = ("answered", "stable", "loop")


@dataclass
class EarlyStop:
    """A stop rule. Holds the state of one stream, so make a new one per request.

    - `answered`: the reasoning already contains a filled answer marker or a boxed value.
    - `stable`: the last `stable_k` stated values agree.
    - `loop`: the text has started repeating itself.
    """

    stable_k: int = 3
    signals: tuple[str, ...] = SIGNALS
    min_tokens: int = 32
    every: int = 8
    _next_check: int = field(default=0, init=False)

    def __call__(self, text: str, n_tokens: int) -> str | None:
        if n_tokens < max(self.min_tokens, self._next_check):
            return None
        self._next_check = n_tokens + self.every
        tail = text[-WINDOW_CHARS:]
        if "answered" in self.signals and (_ANSWERED.search(tail) or last_boxed(tail)):
            return "answered"
        if "stable" in self.signals and is_stable(tail, self.stable_k):
            return "stable"
        if "loop" in self.signals and is_looping(tail):
            return "loop"
        return None
