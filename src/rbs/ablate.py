"""What each part of a level-choosing policy is worth, from a finished fixed-budget sweep.

The sweep holds the outcome of every question at every level. A policy that only chooses
levels can therefore be replayed from the files: its choice selects which recorded outcome
counts. No server is needed, and all policies see exactly the same outcomes.

This holds as long as a request with the same cap gives the same result again, which is what
temperature 0 is for. `agreement` checks it against live runs.

Stop rules cannot be replayed, because they end the reasoning between levels.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rbs.batch import BanditPolicy, PlannedPolicy
from rbs.core import Generation, Item, Rating, Request, UsageError
from rbs.datasets import grade
from rbs.estimator import BudgetEstimator
from rbs.policies import EstimatedPolicy, Policy
from rbs.report import RESAMPLES, fixed_accuracy_at, interval, signed_points
from rbs.runner import read_run

BANDIT_SEEDS = 20


class RecordedModel:
    """Answers a request with the recorded result at the same cap."""

    def __init__(self, paths: list[Path]) -> None:
        runs = [read_run(p) for p in paths]
        if not runs:
            raise UsageError("no fixed-budget runs to replay")
        runs.sort(key=lambda run: run[0]["config"]["budget"])
        self.head = runs[0][0]
        self.name = self.head["model"]
        self.levels = tuple(head["config"]["budget"] for head, _ in runs)
        self.by_cap = {
            cap: {r["item"]: r for r in records}
            for cap, (_, records) in zip(self.levels, runs, strict=True)
        }

    def config(self) -> dict[str, Any]:
        return {"replay": True}

    def estimate_difficulty(self, item: Item) -> Rating:
        raise NotImplementedError("a fixed-budget sweep holds no ratings")

    def generate(self, request: Request) -> Generation:
        r = self.by_cap[request.reasoning_cap][request.item.id]
        return Generation(
            reasoning="",
            answer=r["answer"],
            reasoning_tokens=r["reasoning_tokens"],
            answer_tokens=r["answer_tokens"],
            prompt_tokens=r["prompt_tokens"],
            stop_reason=r["stop_reason"],
            forced=r["forced"],
            latency_s=r["latency_s"],
        )

    def matrix(self, items: list[Item], key: str) -> np.ndarray:
        """One recorded value for every item (rows) and level (columns)."""
        rows = [[self.by_cap[cap][it.id][key] for cap in self.levels] for it in items]
        return np.asarray(rows, dtype=float)


def replay(policy: Policy, model: RecordedModel, items: list[Item], in_flight: int) -> np.ndarray:
    """The level index the policy picks for each item, with results arriving in order."""
    chosen: dict[str, int] = {}
    flying: deque[Request] = deque()

    def land() -> None:
        request = flying.popleft()
        gen = model.generate(request)
        policy.observe(request, gen, grade(request.item, gen.answer))

    for item in policy.begin(items):
        if len(flying) == in_flight:
            land()
        request = policy.plan(item)
        chosen[item.id] = model.levels.index(request.reasoning_cap)
        flying.append(request)
    while flying:
        land()
    return np.array([chosen[it.id] for it in items])


@dataclass
class Result:
    """Accuracy and tokens of one policy. `gain` is over the fixed curve at equal tokens."""

    name: str
    accuracy: float
    tokens: float
    gain: float
    gain_ci: tuple[float, float]
    # The same number of requests at each level, but given to questions at random.
    dealt_gain: float
    # How much better the policy's choice of question is than that random deal.
    choice: float
    choice_ci: tuple[float, float]
    # The most any choice of levels could reach with these tokens, knowing every outcome.
    ceiling: float


def _ceiling(correct: np.ndarray, tokens: np.ndarray, mean_tokens: float) -> float:
    """Upper bound on accuracy at a mean spend, from the Lagrangian of the choice problem."""
    prices = np.concatenate([[0.0], np.geomspace(1e-6, 1.0, 400)])
    return min(float((correct - p * tokens).max(axis=1).mean() + p * mean_tokens) for p in prices)


def evaluate(
    name: str, picks: np.ndarray, correct: np.ndarray, tokens: np.ndarray, seed: int = 0
) -> Result:
    """`picks` has one row of level indices per repeat of the policy."""
    n, levels = correct.shape
    rows = np.arange(n)
    acc_i = np.mean([correct[rows, p] for p in picks], axis=0)
    tok_i = np.mean([tokens[rows, p] for p in picks], axis=0)
    # Averaged over all random deals, each level contributes its share of the requests times
    # its mean over all questions. That is exact, so no deals need to be sampled.
    share = np.bincount(picks.ravel(), minlength=levels) / picks.size

    def gains(idx: np.ndarray) -> tuple[float, float]:
        fixed_acc, fixed_tok = correct[idx].mean(axis=0), tokens[idx].mean(axis=0)
        own = acc_i[idx].mean() - fixed_accuracy_at(tok_i[idx].mean(), fixed_tok, fixed_acc)
        dealt = share @ fixed_acc - fixed_accuracy_at(share @ fixed_tok, fixed_tok, fixed_acc)
        return float(own), float(dealt)

    rng = np.random.default_rng(seed)
    samples = np.array([gains(rng.integers(0, n, n)) for _ in range(RESAMPLES)])
    gain, dealt = gains(rows)
    return Result(
        name=name,
        accuracy=float(acc_i.mean()),
        tokens=float(tok_i.mean()),
        gain=gain,
        gain_ci=interval(samples[:, 0]),
        dealt_gain=dealt,
        choice=gain - dealt,
        choice_ci=interval(samples[:, 0] - samples[:, 1]),
        ceiling=_ceiling(correct, tokens, float(tok_i.mean())),
    )


def ablate(
    model: RecordedModel,
    items: list[Item],
    estimator: BudgetEstimator,
    prices: tuple[float, ...],
    budgets: tuple[int, ...],
    in_flight: int = 32,
) -> list[Result]:
    if estimator.levels != model.levels:
        raise UsageError(
            f"the estimator was fitted for levels {estimator.levels}, the sweep has {model.levels}"
        )
    correct, tokens = model.matrix(items, "correct"), model.matrix(items, "tokens")
    results = []

    def add(name: str, *policies: Policy) -> None:
        picks = np.stack([replay(p, model, items, in_flight) for p in policies])
        results.append(evaluate(name, picks, correct, tokens))

    for price in prices:
        policy = EstimatedPolicy(estimator, price)
        add(policy.name, policy)
    for budget in budgets:
        add(f"planned-{budget}", PlannedPolicy(budget, estimator))
        add(f"planned-{budget}, planned once", PlannedPolicy(budget, estimator, replan=False))
        unordered = PlannedPolicy(budget, estimator, largest_first=False)
        add(f"planned-{budget}, given order", unordered)
        for note, args in {
            "": {"estimator": estimator},
            ", levels learn alone": {"estimator": estimator, "share": False},
            ", grouped by question length": {},
        }.items():
            seeds = range(BANDIT_SEEDS)
            add(
                f"bandit-{budget}{note}",
                *(BanditPolicy(budget, model.levels, seed=s, **args) for s in seeds),
            )
    return results


@dataclass
class Agreement:
    """How a live run compares with the recorded result at the same cap."""

    name: str
    same_outcome: float
    token_difference: float


def agreement(model: RecordedModel, paths: list[Path]) -> list[Agreement]:
    out = []
    for path in paths:
        head, records = read_run(path)
        pairs = [
            (r, model.by_cap[r["cap"]][r["item"]]) for r in records if r["cap"] in model.by_cap
        ]
        same = np.mean([a["correct"] == b["correct"] for a, b in pairs])
        live, replayed = (np.mean([p[i]["reasoning_tokens"] for p in pairs]) for i in (0, 1))
        out.append(Agreement(head["name"], float(same), float(live / replayed - 1)))
    return out


def to_markdown(model: RecordedModel, results: list[Result], checks: list[Agreement]) -> str:
    head = model.head
    lines = [
        f"# Choosing levels: {head['model']} on {head['data']['dataset']}, {head['n']} questions",
        "",
        f"Replayed from the fixed-budget runs at {', '.join(map(str, model.levels))} tokens, "
        f"recorded on {head.get('hardware') or 'unrecorded hardware'} with vLLM "
        f"{head.get('vllm') or 'of unrecorded version'} at commit {head.get('commit')}.",
        "",
        "| Policy | Accuracy % | Mean tokens | Gain over fixed | Gain if dealt at random "
        "| Worth of the choice | Most possible % |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {100 * r.accuracy:.1f} | {r.tokens:.0f} "
            f"| {signed_points(r.gain, r.gain_ci)} | {100 * r.dealt_gain:+.1f} "
            f"| {signed_points(r.choice, r.choice_ci)} | {100 * r.ceiling:.1f} |"
        )
    lines += [
        "",
        "- Gains are accuracy points over the fixed curve at equal mean tokens, with 95% "
        "intervals from a bootstrap over questions.",
        "- Dealt at random: as many requests at each level as the policy used, given to "
        "questions at random. The next column is the policy's gain minus this one.",
        "- Most possible: a bound for any choice of levels at these tokens that knows every "
        "outcome in advance.",
        f"- Bandit rows are the mean of {BANDIT_SEEDS} seeds.",
    ]
    if checks:
        lines += [
            "",
            "## Do live runs match the recorded ones?",
            "",
            "| Live run | Same outcome % | Difference in reasoning tokens % |",
            "|---|---|---|",
            *(
                f"| {c.name} | {100 * c.same_outcome:.1f} | {100 * c.token_difference:+.1f} |"
                for c in checks
            ),
        ]
    return "\n".join(lines) + "\n"


def write_ablation(
    run_dir: Path,
    items: list[Item],
    prices: tuple[float, ...],
    budgets: tuple[int, ...],
    in_flight: int = 32,
) -> Path:
    """Write `ablation.md` next to the runs of a finished `compare`."""
    estimator_path = run_dir / "calibration" / "estimator.json"
    if not estimator_path.exists():
        raise UsageError(f"{estimator_path} is missing. Run rbs compare --out {run_dir} first.")
    model = RecordedModel(sorted(run_dir.glob("fixed-*.jsonl")))
    results = ablate(model, items, BudgetEstimator.load(estimator_path), prices, budgets, in_flight)
    live = [
        p for kind in ("estimated", "planned", "bandit") for p in run_dir.glob(f"{kind}-*.jsonl")
    ]
    out = run_dir / "ablation.md"
    text = to_markdown(model, results, agreement(model, sorted(live)))
    out.write_text(text, encoding="utf-8", newline="\n")
    return out
