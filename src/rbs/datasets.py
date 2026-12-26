"""Datasets: GSM8K and MATH-500, with exact-match graders.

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

DATASETS = ("gsm8k", "math500")
SPLITS = ("train", "test")
MATH500_TRAIN = 150  # MATH-500 ships no train split, so this many questions are held out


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


# --- common ---------------------------------------------------------------------------------


def load(
    name: str,
    split: str = "test",
    limit: int | None = None,
    seed: int = 0,
    path: Path | None = None,
) -> list[Item]:
    """Items in a seeded random order. The train and test splits never share an item."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {SPLITS}")
    if name == "gsm8k":
        items = load_gsm8k(split, path=path)
    elif name == "math500":
        items = load_math500(path=path)
        random.Random(0).shuffle(items)  # the split must not depend on `seed`
        items = items[:MATH500_TRAIN] if split == "train" else items[MATH500_TRAIN:]
    else:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    random.Random(seed).shuffle(items)
    return items[:limit]


def grader(item: Item) -> Callable[[str, str], bool]:
    return latex_match if item.meta.get("answer_format") == "latex" else numeric_match


def grade(item: Item, prediction: str) -> bool:
    if not prediction:
        return False
    return grader(item)(prediction, item.gold)
