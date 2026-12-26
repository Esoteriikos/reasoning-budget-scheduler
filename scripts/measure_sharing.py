"""Measure how well a token budget is shared across batches with known answers.

The batches come from `tests/outcomes.py`: every question has a known chance of being solved
at each level and a known length, so the best possible plan can be computed. This tests the
allocation method, not a language model.

    uv run python scripts/measure_sharing.py results/sharing/batches.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from outcomes import LEVELS, Batch  # noqa: E402
from rbs.batch import BanditPolicy, PlannedPolicy  # noqa: E402
from rbs.core import Item  # noqa: E402

QUESTIONS, BUDGET, SEEDS = 400, 128, 10


class LongestFirst(PlannedPolicy):
    """A rejected variant: within a planned level, the longest questions run first."""

    def begin(self, items: list[Item]) -> list[Item]:
        super().begin(items)
        level = np.argmax(self._chance - self.price * self._cost, axis=1)
        length = self._cost[np.arange(len(items)), level]
        return [items[i] for i in np.lexsort((-length, -level))]


POLICIES = {
    "planned": lambda b: PlannedPolicy(BUDGET, b),
    "planned, given order": lambda b: PlannedPolicy(BUDGET, b, largest_first=False),
    "planned, longest first (rejected)": lambda b: LongestFirst(BUDGET, b),
    "planned, planned once": lambda b: PlannedPolicy(BUDGET, b, replan=False),
    "bandit": lambda b: BanditPolicy(BUDGET, LEVELS, b),
    "bandit, levels learn alone": lambda b: BanditPolicy(BUDGET, LEVELS, b, share=False),
}


ERRORS = (1.0, 0.4, 2.5)
IN_FLIGHT = (1, 32, 64)


def play(case: tuple[float, int]) -> dict[tuple[str, int], tuple[float, float]]:
    """Every policy on one batch: its share of the best accuracy and of the budget."""
    error, seed = case
    batch = Batch(QUESTIONS, seed, error)
    best = batch.upper_bound(BUDGET * QUESTIONS)
    out = {("fixed", 1): (batch.fixed_at(BUDGET) / best, 1.0)}
    for name, make in POLICIES.items():
        for in_flight in IN_FLIGHT:
            _, chance, tokens = batch.play(make(batch), in_flight)
            out[name, in_flight] = (chance.mean() / best, tokens.mean() / BUDGET)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    cases = [(error, seed) for error in ERRORS for seed in range(SEEDS)]
    with ProcessPoolExecutor() as pool:
        played = list(pool.map(play, cases))
    rows = []
    for error in ERRORS:
        batches = [p for p, (e, _) in zip(played, cases, strict=True) if e == error]
        for name, in_flight in batches[0]:
            values = np.array([b[name, in_flight] for b in batches])
            share, used = values.mean(axis=0)
            rows.append(
                {
                    "policy": name,
                    "predicted_length": error,
                    "in_flight": in_flight,
                    "share_of_best": round(float(share), 4),
                    "standard_error": round(float(values[:, 0].std(ddof=1) / SEEDS**0.5), 4),
                    "budget_used": round(float(used), 4),
                }
            )
    result = {
        "command": "uv run python scripts/measure_sharing.py",
        "source": "generated batches, tests/outcomes.py",
        "questions": QUESTIONS,
        "levels": LEVELS,
        "tokens_per_question": BUDGET,
        "batches": SEEDS,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
