"""Datasets: GSM8K, MATH-500 and a synthetic set for the scripted model.

Downloads are cached under `data/` (or `RBS_DATA_DIR`). Both public sets are MIT licensed.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from rbs.answers import latex_match, numeric_match
from rbs.core import Item

GSM8K_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"
    "{split}.jsonl"
)
MATH500_URL = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"

DATASETS = ("synthetic", "gsm8k", "math500")


def cache_dir() -> Path:
    return Path(os.environ.get("RBS_DATA_DIR", "data"))


def download(url: str, dest: Path, retries: int = 4) -> Path:
    """Fetch url to dest once. Writes to a temp file first so a failed download leaves nothing."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
            tmp.replace(dest)
            return dest
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            last = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"could not download {url} after {retries} tries: {last}")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --- GSM8K ----------------------------------------------------------------------------------


def load_gsm8k(split: str = "test", path: Path | None = None) -> list[Item]:
    """GSM8K from openai/grade-school-math. Gold is the number after '####'."""
    if path is None:
        path = download(GSM8K_URL.format(split=split), cache_dir() / f"gsm8k_{split}.jsonl")
    items = []
    for i, row in enumerate(_read_jsonl(path)):
        solution, _, gold = row["answer"].rpartition("####")
        items.append(
            Item(
                id=f"gsm8k-{split}-{i}",
                dataset="gsm8k",
                question=row["question"].strip(),
                gold=gold.strip().replace(",", ""),
                meta={"solution": solution.strip(), "answer_format": "number"},
            )
        )
    return items


# --- MATH-500 -------------------------------------------------------------------------------


def load_math500(path: Path | None = None) -> list[Item]:
    """The 500-problem MATH subset from HuggingFaceH4/MATH-500. Gold is a LaTeX string."""
    if path is None:
        path = download(MATH500_URL, cache_dir() / "math500_test.jsonl")
    items = []
    for i, row in enumerate(_read_jsonl(path)):
        items.append(
            Item(
                id=f"math500-{i}",
                dataset="math500",
                question=row["problem"].strip(),
                gold=str(row["answer"]).strip(),
                meta={
                    "solution": row.get("solution", ""),
                    "subject": row.get("subject", ""),
                    "level": int(row.get("level", 0) or 0),
                    "unique_id": row.get("unique_id", ""),
                    "answer_format": "latex",
                },
            )
        )
    return items


# --- synthetic ------------------------------------------------------------------------------

_NAMES = ["Ava", "Ben", "Chloe", "Dev", "Emma", "Farid", "Grace", "Hugo", "Iris", "Jun"]
_THINGS = ["apples", "marbles", "stickers", "coins", "books", "shells", "pencils", "cards"]


def synthetic(n: int = 200, seed: int = 0, max_steps: int = 8) -> list[Item]:
    """Word problems whose step count is visible in the text, with a known integer answer.

    Difficulty (the number of operations) is drawn so that easy items are common and hard
    ones rare, like real sets. The scripted model reads `steps` from the metadata.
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
                id=f"synthetic-{seed}-{i}",
                dataset="synthetic",
                question=" ".join(parts),
                gold=str(value),
                meta={"steps": steps, "answer_format": "number"},
            )
        )
    return items


# --- common ---------------------------------------------------------------------------------


def load(
    name: str,
    limit: int | None = None,
    seed: int = 0,
    shuffle: bool = True,
    path: Path | None = None,
) -> list[Item]:
    if name == "synthetic":
        items = synthetic(n=limit or 200, seed=seed)
        return items
    if name == "gsm8k":
        items = load_gsm8k(path=path)
    elif name == "math500":
        items = load_math500(path=path)
    else:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    if shuffle:
        random.Random(seed).shuffle(items)
    return items[:limit] if limit else items


def grader(item: Item) -> Callable[[str, str], bool]:
    return latex_match if item.meta.get("answer_format") == "latex" else numeric_match


def grade(item: Item, prediction: str) -> bool:
    if not prediction:
        return False
    return grader(item)(prediction, item.gold)
