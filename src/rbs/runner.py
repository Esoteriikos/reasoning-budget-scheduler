"""Run a policy over a dataset and write one JSONL file.

The first line is a `run` object: what was run, on what, and with which command. Every other
line is one item, in dataset order.
"""

from __future__ import annotations

import json
import platform
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

import rbs
from rbs.core import Generation, Item, Request
from rbs.datasets import grade
from rbs.estimator import BudgetEstimator, fit
from rbs.models import Model
from rbs.policies import Policy

Progress = Callable[[str, int, int], None]


def _output(*cmd: str) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def detect_hardware() -> str | None:
    """GPU names from nvidia-smi on this machine, such as `2x NVIDIA H100`."""
    names = (_output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader") or "").splitlines()
    return ", ".join(f"{names.count(n)}x {n}" for n in dict.fromkeys(names)) or None


def environment(model: Model, hardware: str | None = None) -> dict[str, Any]:
    """What a results table has to state about where its numbers came from."""
    return {
        "hardware": hardware or detect_hardware(),
        "vllm": getattr(model, "server_version", lambda: None)(),
        "python": platform.python_version(),
        "rbs": rbs.__version__,
        "commit": _output("git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"),
        "command": shlex.join(["rbs", *sys.argv[1:]]),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _record(req: Request, gen: Generation, correct: bool) -> dict[str, Any]:
    return {
        "item": req.item.id,
        "correct": correct,
        "cap": req.reasoning_cap,
        "tokens": gen.completion_tokens + req.overhead_tokens,
        "reasoning_tokens": gen.reasoning_tokens,
        "answer_tokens": gen.answer_tokens,
        "overhead_tokens": req.overhead_tokens,
        "prompt_tokens": gen.prompt_tokens,
        "latency_s": round(gen.latency_s, 4),
        "stop_reason": gen.stop_reason,
        "forced": gen.forced,
        "estimate": req.estimate,
        "answer": gen.answer,
        "gold": req.item.gold,
    }


def run(
    policy: Policy,
    model: Model,
    items: list[Item],
    out_dir: Path,
    data: dict[str, Any],
    env: dict[str, Any],
    concurrency: int = 1,
    progress: Progress | None = None,
) -> Path:
    """Run every item and write `<out_dir>/<policy name>.jsonl`.

    `data` says which items these are (dataset, split, seed, limit). If the file already
    exists for the same policy, model, data and concurrency, it is kept, so a sweep that was
    interrupted continues where it stopped.
    """
    out = out_dir / f"{policy.name}.jsonl"
    key = {
        "name": policy.name,
        "config": policy.config(),
        "model": model.name,
        "data": data,
        "n": len(items),
        "concurrency": concurrency,
    }
    if out.exists():
        old, _ = read_run(out)
        if {k: old.get(k) for k in key} == json.loads(json.dumps(key)):
            return out

    policy.begin(items)

    def work(item: Item) -> tuple[Request, Generation]:
        req = policy.plan(item)
        return req, model.generate(req)

    records: dict[str, dict[str, Any]] = {}
    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        for future in as_completed([pool.submit(work, it) for it in items]):
            req, gen = future.result()
            correct = grade(req.item, gen.answer)
            policy.observe(req, gen, correct)
            records[req.item.id] = _record(req, gen, correct)
            if progress:
                progress(policy.name, len(records), len(items))
    finally:
        pool.shutdown(cancel_futures=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({**key, **env}) + "\n")
        for item in items:
            f.write(json.dumps(records[item.id]) + "\n")
    tmp.replace(out)
    return out


def read_run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with path.open(encoding="utf-8") as f:
        head, *records = (json.loads(line) for line in f if line.strip())
    return head, records


def fit_from_runs(paths: list[Path], items: list[Item]) -> BudgetEstimator:
    """Fit the estimator on a fixed-budget sweep over `items`."""
    by_budget: dict[int, dict[str, dict[str, Any]]] = {}
    for path in paths:
        head, records = read_run(path)
        if head["config"]["policy"] != "fixed":
            raise ValueError(f"{path} is not a fixed-budget run")
        by_budget[head["config"]["budget"]] = {r["item"]: r for r in records}
    levels = tuple(sorted(by_budget))
    solved = np.array([[by_budget[lv][it.id]["correct"] for lv in levels] for it in items])
    lengths = np.array([by_budget[levels[-1]][it.id]["reasoning_tokens"] for it in items])
    return fit(items, levels, solved, lengths)
