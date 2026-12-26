"""Accuracy against tokens for a directory of runs: a Markdown report and a plot.

Every run must cover the same items, so all intervals and differences are paired: the
bootstrap resamples items, and each resample uses the same items for every run.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rbs.core import UsageError
from rbs.runner import read_run

RESAMPLES = 2000
FAMILY_TITLES = {
    "vllm": "Fixed, enforced by vLLM",
    "estimated": "Estimated from the question",
    "self-rated": "Rated by the model",
    "adaptive": "Stopped during reasoning",
    "planned": "Planned across the batch",
    "bandit": "Learned across the batch",
}


@dataclass
class Row:
    """One run. Pairs are (low, high) ends of 95% intervals."""

    name: str
    family: str
    accuracy: float
    accuracy_ci: tuple[float, float]
    tokens: float
    tokens_ci: tuple[float, float]
    p50_latency_s: float
    endings: str  # how reasoning ended, such as `finished 80, cap 20`, in percent
    # Compared with the fixed curve at the same mean tokens. None below the sweep's range.
    gain: float | None = None
    gain_ci: tuple[float, float] | None = None
    # Against the largest fixed budget: items only this run, or only the budget, got right.
    won: int = 0
    lost: int = 0


def interval(samples: np.ndarray) -> tuple[float, float]:
    """The 95% interval of bootstrap samples."""
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def fixed_accuracy_at(tokens: float, fixed_tokens: np.ndarray, fixed_acc: np.ndarray) -> float:
    """Accuracy of the fixed curve at a given mean spend.

    The straight line between two budgets is reachable: use one budget for some requests and
    the other for the rest.
    """
    order = np.argsort(fixed_tokens)
    return float(np.interp(tokens, fixed_tokens[order], fixed_acc[order]))


def summarize(paths: list[Path], seed: int = 0) -> tuple[list[Row], list[dict[str, Any]]]:
    runs = [read_run(p) for p in paths]
    heads = [head for head, _ in runs]
    ids = [r["item"] for r in runs[0][1]]
    for path, (head, records) in zip(paths, runs, strict=True):
        if [r["item"] for r in records] != ids or head["model"] != heads[0]["model"]:
            raise UsageError(f"{path} covers different items or another model than {paths[0]}")
    fixed = [i for i, h in enumerate(heads) if h["config"]["policy"] == "fixed"]
    if not fixed:
        raise UsageError("a report needs at least one fixed-budget run as the baseline")
    fixed.sort(key=lambda i: heads[i]["config"]["budget"])

    correct = np.array([[r["correct"] for r in recs] for _, recs in runs], dtype=float)
    tokens = np.array([[r["tokens"] for r in recs] for _, recs in runs], dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(ids), size=(RESAMPLES, len(ids)))
    acc_s = np.stack([row[picks].mean(axis=1) for row in correct])
    tok_s = np.stack([row[picks].mean(axis=1) for row in tokens])
    acc, tok = correct.mean(axis=1), tokens.mean(axis=1)

    rows = []
    others = [i for i in range(len(runs)) if i not in fixed]
    others.sort(key=lambda i: (heads[i]["config"]["policy"], tok[i]))
    for i in fixed + others:
        recs = runs[i][1]
        row = Row(
            name=heads[i]["name"],
            family=heads[i]["config"]["policy"],
            accuracy=float(acc[i]),
            accuracy_ci=interval(acc_s[i]),
            tokens=float(tok[i]),
            tokens_ci=interval(tok_s[i]),
            p50_latency_s=float(np.median([r["latency_s"] for r in recs])),
            endings=", ".join(
                f"{why} {100 * n / len(recs):.0f}"
                for why, n in Counter(r["stop_reason"] for r in recs).most_common()
            ),
        )
        if i in others:
            best = correct[fixed[-1]]
            row.won = int(((correct[i] == 1) & (best == 0)).sum())
            row.lost = int(((correct[i] == 0) & (best == 1)).sum())
            if tok[i] >= tok[fixed].min():
                row.gain = float(acc[i]) - fixed_accuracy_at(tok[i], tok[fixed], acc[fixed])
                row.gain_ci = interval(
                    np.array(
                        [
                            acc_s[i, b]
                            - fixed_accuracy_at(tok_s[i, b], tok_s[fixed, b], acc_s[fixed, b])
                            for b in range(RESAMPLES)
                        ]
                    )
                )
        rows.append(row)
    return rows, heads


def _points(x: float, ci: tuple[float, float], sign: str = "") -> str:
    return f"{100 * x:{sign}.1f} [{100 * ci[0]:{sign}.1f}, {100 * ci[1]:{sign}.1f}]"


def signed_points(x: float, ci: tuple[float, float]) -> str:
    """A difference in accuracy points with its interval."""
    return _points(x, ci, "+")


def to_markdown(rows: list[Row], head: dict[str, Any], plot: str | None = None) -> str:
    data = head["data"]
    lines = [
        f"# {head['model']} on {data['dataset']} ({data['split']}, {head['n']} questions)",
        "",
        f"- Hardware: {head.get('hardware') or 'not recorded, pass --hardware'}",
        f"- vLLM {head.get('vllm') or 'version not recorded'}, rbs {head['rbs']} at commit "
        f"{head.get('commit') or 'unknown'}",
        f"- Requests in flight: {head['concurrency']}",
        f"- Command: `{head['command']}`",
        "",
        "Brackets are 95% intervals from a paired bootstrap over questions.",
        "",
        "| Policy | Accuracy % | Mean tokens | p50 latency s | Reasoning ended by, % "
        "| Gain over fixed at equal tokens, points | Won / lost |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.family == "fixed":
            gain, flips = "baseline", ""
        else:
            gain = signed_points(r.gain, r.gain_ci) if r.gain_ci else "below the sweep"
            flips = f"{r.won} / {r.lost}"
        lines.append(
            f"| {r.name} | {_points(r.accuracy, r.accuracy_ci)} "
            f"| {r.tokens:.0f} [{r.tokens_ci[0]:.0f}, {r.tokens_ci[1]:.0f}] "
            f"| {r.p50_latency_s:.2f} | {r.endings} | {gain} | {flips} |"
        )
    lines += [
        "",
        "Tokens are completion tokens, including the forced answer and any self-rating call.",
        "Won / lost counts questions against the largest fixed budget.",
        "",
    ]
    worse = [r.name for r in rows if r.gain_ci and r.gain_ci[1] < 0]
    better = [r.name for r in rows if r.gain_ci and r.gain_ci[0] > 0]
    lines += [
        f"- Better than fixed at equal tokens: {', '.join(better) or 'none'}",
        f"- Worse than fixed at equal tokens: {', '.join(worse) or 'none'}",
    ]
    if plot:
        lines += ["", f"![Accuracy against mean tokens]({plot})"]
    return "\n".join(lines) + "\n"


def plot(rows: list[Row], path: Path, title: str) -> None:
    """One panel per kind of policy, each over the same fixed-budget curve."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ink, muted, grid, base, accent = "#191919", "#666666", "#e7e7e7", "#8a8a8a", "#257de0"
    fixed = [r for r in rows if r.family == "fixed"]
    families = [f for f in FAMILY_TITLES if any(r.family == f for r in rows)] or ["fixed"]
    fig, axes = plt.subplots(
        1, len(families), figsize=(3.6 * len(families) + 0.6, 3.9), sharey=True, squeeze=False
    )
    for ax, family in zip(axes[0], families, strict=True):
        x = [r.tokens for r in fixed]
        low = [100 * r.accuracy_ci[0] for r in fixed]
        high = [100 * r.accuracy_ci[1] for r in fixed]
        ax.fill_between(x, low, high, color=base, alpha=0.18, linewidth=0)
        ax.plot(x, [100 * r.accuracy for r in fixed], color=base, lw=2, marker="o", ms=5)
        for r in (r for r in rows if r.family == family and family != "fixed"):
            y = 100 * r.accuracy
            yerr = [[y - 100 * r.accuracy_ci[0]], [100 * r.accuracy_ci[1] - y]]
            ax.errorbar(r.tokens, y, yerr=yerr, color=accent, lw=1.2, zorder=3)
            ax.plot(r.tokens, y, "o", color=accent, ms=9, mec="white", mew=2, zorder=4)
            label = r.name.removeprefix(f"{family}-")
            if label != r.name:
                ax.annotate(
                    label, (r.tokens, y), xytext=(7, -13), textcoords="offset points",
                    fontsize=8, color=ink,
                )  # fmt: skip
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(FAMILY_TITLES.get(family, "Fixed"), fontsize=10, color=ink, loc="left")
        ax.set_xlabel("Mean tokens per request", fontsize=9, color=muted)
        ax.tick_params(colors=muted, labelsize=8, length=0, which="both")
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    axes[0][0].set_ylabel("Accuracy, %", fontsize=9, color=muted)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=ink)
    handles = [
        plt.Line2D([], [], color=base, lw=2, marker="o", ms=5, label="Fixed budget, 95% band")
    ]
    if families != ["fixed"]:
        handles.append(
            plt.Line2D([], [], color=accent, lw=1.2, marker="o", ms=7, label="Per-request policy")
        )
    fig.legend(handles=handles, loc="upper right", ncols=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def write_report(run_dir: Path, baseline_dir: Path | None = None) -> Path:
    """Write `report.md` and `curve.png` for the runs in a directory.

    With `baseline_dir`, the fixed-budget runs come from there.
    """
    paths = sorted(run_dir.glob("*.jsonl"))
    if baseline_dir:
        paths = sorted(baseline_dir.glob("fixed-*.jsonl")) + paths
    if not paths:
        raise UsageError(f"no runs in {run_dir}")
    rows, heads = summarize(paths)
    head = heads[-1]
    title = f"{head['model']} on {head['data']['dataset']}, {head['n']} questions"
    plot(rows, run_dir / "curve.png", title)
    out = run_dir / "report.md"
    out.write_text(to_markdown(rows, head, "curve.png"), encoding="utf-8", newline="\n")
    return out
