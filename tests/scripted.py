"""A deterministic model for testing policy logic without a server.

An item takes a known number of steps. Each step ends in `= <value> ;`. The gold value first
appears at the end of the last step, then `verify_steps` checks repeat it, then the model
finishes. Cut off earlier, it answers with the last value it wrote.
"""

from __future__ import annotations

from itertools import count

from rbs.answers import last_number
from rbs.core import Generation, Item, Rating, Request


def _word(n: int) -> str:
    """A distinct word without digits, so the only numbers in the stream are values."""
    out = ""
    while True:
        n, rem = divmod(n, 26)
        out = chr(ord("a") + rem) + out
        if n == 0:
            return "w" + out


class ScriptedModel:
    name = "scripted"

    def __init__(self, tokens_per_step: int = 24, base_tokens: int = 16, verify_steps: int = 2):
        self.tokens_per_step = tokens_per_step
        self.base_tokens = base_tokens
        self.verify_steps = verify_steps

    def config(self) -> dict:
        return {}

    def solve_tokens(self, item: Item) -> int:
        """Reasoning tokens after which the gold value has been written."""
        return self.base_tokens + self.tokens_per_step * item.meta["steps"]

    def finish_tokens(self, item: Item) -> int:
        return self.solve_tokens(item) + self.tokens_per_step * self.verify_steps

    def estimate_difficulty(self, item: Item) -> Rating:
        return Rating(value=float(min(5, max(1, item.meta["steps"]))), tokens=1)

    def _tokens(self, item: Item) -> list[str]:
        words = (_word(i) for i in count())
        steps = item.meta["steps"]
        toks = [next(words) for _ in range(self.base_tokens)]
        for s in range(1, steps + self.verify_steps + 1):
            value = item.gold if s >= steps else str(int(item.gold) + s)
            toks += [next(words) for _ in range(self.tokens_per_step - 3)] + ["=", value, ";"]
        return toks

    def generate(self, request: Request) -> Generation:
        toks = self._tokens(request.item)
        stop = request.new_stop() if request.new_stop else None
        n = 0
        stop_reason = "finished"
        for n in range(1, len(toks) + 1):
            if n == len(toks):
                break
            if n >= request.reasoning_cap:
                stop_reason = "cap"
                break
            reason = stop(" ".join(toks[:n]), n) if stop else None
            if reason:
                stop_reason = reason
                break
        reasoning = " ".join(toks[:n])
        return Generation(
            reasoning=reasoning,
            answer=last_number(reasoning) or "",
            reasoning_tokens=n,
            answer_tokens=3,
            prompt_tokens=len(request.item.question.split()),
            stop_reason=stop_reason,
            forced=stop_reason != "finished",
        )
