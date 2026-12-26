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
from rbs.core import Generation, Item, Request, UsageError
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
        "retries": gen.retries,
        "wasted_tokens": gen.wasted_tokens,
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

    `data` says which items these are (dataset, split, seed, limit).

    Results are appended to a `.part` file as they arrive. If a request still fails after its
    retries, the run stops: scoring it as wrong would count a server problem against the
    policy. The same call then continues from the `.part` file. A policy that learns starts
    over, because its plans depend on the order in which results came back.

    A finished run with the same settings is kept. One with other settings is never replaced.
    """
    out = out_dir / f"{policy.name}.jsonl"
    part = out.with_suffix(".part")
    key = {
        "name": policy.name,
        "config": policy.config(),
        "model": model.name,
        "client": model.config(),
        "data": data,
        "n": len(items),
        "concurrency": concurrency,
    }
    if out.exists():
        if _same_run(read_run(out)[0], key):
            return out
        raise UsageError(f"{out} holds a run with other settings. Use another --out or move it.")

    head = {**key, **env}
    records: dict[str, dict[str, Any]] = {}
    if part.exists() and not policy.learns:
        old_head, old = read_run(part)
        if _same_run(old_head, key):
            head, records = old_head, {r["item"]: r for r in old}
    order = policy.begin(items)

    def work(item: Item) -> tuple[Request, Generation]:
        req = policy.plan(item)
        return req, model.generate(req)

    out_dir.mkdir(parents=True, exist_ok=True)
    failure: BaseException | None = None
    with part.open("w", encoding="utf-8", newline="\n") as f:
        for line in (head, *records.values()):
            f.write(json.dumps(line) + "\n")
        f.flush()
        pool = ThreadPoolExecutor(max_workers=concurrency)
        futures = [pool.submit(work, it) for it in order if it.id not in records]
        try:
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                if future.exception():
                    # Start nothing new, but keep the results of requests already in flight.
                    failure = failure or future.exception()
                    for other in futures:
                        other.cancel()
                    continue
                req, gen = future.result()
                correct = grade(req.item, gen.answer)
                policy.observe(req, gen, correct)
                records[req.item.id] = record = _record(req, gen, correct)
                f.write(json.dumps(record) + "\n")
                f.flush()
                if progress:
                    progress(policy.name, len(records), len(items))
        finally:
            pool.shutdown(cancel_futures=True)
    if failure:
        raise failure

    done = part.with_suffix(".done")
    with done.open("w", encoding="utf-8", newline="\n") as f:
        for line in (head, *(records[it.id] for it in items)):
            f.write(json.dumps(line) + "\n")
    done.replace(out)
    part.unlink()
    return out


def _same_run(head: dict[str, Any], key: dict[str, Any]) -> bool:
    return {k: head.get(k) for k in key} == json.loads(json.dumps(key))


def read_run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The header and the item records. A last line cut short by a crash is dropped."""
    lines = path.read_text(encoding="utf-8").splitlines()
    objects = []
    for i, line in enumerate(lines):
        try:
            objects.append(json.loads(line))
        except json.JSONDecodeError:
            if i < len(lines) - 1:
                raise
    return (objects[0], objects[1:]) if objects else ({}, [])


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
