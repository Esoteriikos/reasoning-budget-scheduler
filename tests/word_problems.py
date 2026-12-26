"""Generated word problems whose step count is known, for tests of pure logic."""

from __future__ import annotations

import random

from rbs.core import Item

_NAMES = ["Ava", "Ben", "Chloe", "Dev", "Emma", "Farid", "Grace", "Hugo", "Iris", "Jun"]
_THINGS = ["apples", "marbles", "stickers", "coins", "books", "shells", "pencils", "cards"]


def word_problems(n: int = 200, seed: int = 0, max_steps: int = 8) -> list[Item]:
    """Word problems whose step count is visible in the text, with a known integer answer.

    Difficulty (the number of operations) is drawn so that easy items are common and hard
    ones rare, like real sets.
    """
    rng = random.Random(seed)
    items = []
    for i in range(n):
        steps = min(max_steps, 1 + int(rng.expovariate(1 / 2.2)))
        name = rng.choice(_NAMES)
        thing = rng.choice(_THINGS)
        value = rng.randint(2, 30)
        parts = [f"{name} starts with {value} {thing}."]
        for _ in range(steps):
            op = rng.choice(["add", "sub", "mul", "add", "sub"])
            if op == "mul":
                k = rng.randint(2, 4)
                value *= k
                parts.append(f"Then the number of {thing} is multiplied by {k}.")
            elif op == "sub" and value > 3:
                k = rng.randint(1, value - 1)
                value -= k
                parts.append(f"Then {name} gives away {k}.")
            else:
                k = rng.randint(1, 25)
                value += k
                parts.append(f"Then {name} gets {k} more.")
        parts.append(f"How many {thing} does {name} have now?")
        items.append(
            Item(
                id=f"words-{seed}-{i}",
                dataset="words",
                question=" ".join(parts),
                gold=str(value),
                meta={"steps": steps, "answer_format": "number"},
            )
        )
    return items
