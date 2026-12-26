"""Command line entry point: `rbs`."""

from __future__ import annotations

import argparse
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import httpx

from rbs import __version__
from rbs.ablate import write_ablation
from rbs.batch import BanditPolicy, PlannedPolicy
from rbs.core import UsageError
from rbs.datasets import DATASETS, SPLITS, load
from rbs.estimator import BudgetEstimator
from rbs.models import VLLMModel
from rbs.models.vllm import FORCE_MODES, MODES
from rbs.policies import (
    DEFAULT_LEVELS,
    AdaptivePolicy,
    EstimatedPolicy,
    FixedPolicy,
    Policy,
    SelfRatedPolicy,
    ServerBudgetPolicy,
)
from rbs.report import write_report
from rbs.runner import environment, fit_from_runs, read_run, run
from rbs.stopping import SIGNALS


def _ints(text: str) -> tuple[int, ...]:
    return tuple(sorted({int(x) for x in text.split(",")}))


def _floats(text: str) -> tuple[float, ...]:
    return tuple(sorted({float(x) for x in text.split(",")}))


def _progress(name: str, done: int, total: int) -> None:
    end = "\n" if done == total else ""
    print(f"\r{name}: {done}/{total}", end=end, file=sys.stderr, flush=True)


def _items(args: argparse.Namespace, split: str, limit: int) -> tuple[list, dict[str, Any]]:
    items = load(args.dataset, split=split, limit=limit, seed=args.seed)
    data = {"dataset": args.dataset, "split": split, "limit": limit, "seed": args.seed}
    return items, data


def _model(args: argparse.Namespace) -> VLLMModel:
    # The API key comes from RBS_API_KEY only: result files record the command line.
    return VLLMModel(args.base_url, args.model, think=args.think, force=args.force)


def cmd_compare(args: argparse.Namespace) -> None:
    if find_spec("torch") is None:  # say so now, not after an hour of calibration
        raise UsageError("compare fits an estimator, which needs torch: uv sync --extra fit")
    model = _model(args)
    model.check_fits(max(args.levels))
    env = environment(model, args.hardware)

    def sweep(policies: list[Policy], items: list, data: dict[str, Any], out: Path) -> list[Path]:
        return [run(p, model, items, out, data, env, args.concurrency, _progress) for p in policies]

    fixed: list[Policy] = [FixedPolicy(b) for b in args.levels]
    items, data = _items(args, "train", args.calibrate)
    estimator = fit_from_runs(sweep(fixed, items, data, args.out / "calibration"), items)
    estimator.save(args.out / "calibration" / "estimator.json")

    items, data = _items(args, "test", args.limit)
    policies = [
        *fixed,
        *(ServerBudgetPolicy(b) for b in args.levels if args.server_budgets),
        *(EstimatedPolicy(estimator, price) for price in args.prices),
        *(AdaptivePolicy(max(args.levels), k) for k in args.stable_k),
        *(PlannedPolicy(b, estimator) for b in args.batch_budgets),
        *(BanditPolicy(b, args.levels, estimator, seed=args.seed) for b in args.batch_budgets),
        SelfRatedPolicy(model, args.levels),
    ]
    sweep(policies, items, data, args.out)
    print(write_report(args.out).read_text(encoding="utf-8"))


def cmd_run(args: argparse.Namespace) -> None:
    model = _model(args)
    model.check_fits(
        args.budget if args.policy in {"fixed", "vllm", "adaptive"} else max(args.levels)
    )
    estimator = BudgetEstimator.load(args.estimator) if args.estimator else None
    if args.policy in {"estimated", "planned"} and estimator is None:
        raise UsageError(f"--policy {args.policy} needs --estimator")
    policy: Policy = {
        "fixed": lambda: FixedPolicy(args.budget),
        "vllm": lambda: ServerBudgetPolicy(args.budget),
        "estimated": lambda: EstimatedPolicy(estimator, args.price),
        "self-rated": lambda: SelfRatedPolicy(model, args.levels),
        "adaptive": lambda: AdaptivePolicy(args.budget, args.stable_k),
        "planned": lambda: PlannedPolicy(args.budget, estimator),
        "bandit": lambda: BanditPolicy(args.budget, args.levels, estimator, seed=args.seed),
    }[args.policy]()
    items, data = _items(args, args.split, args.limit)
    env = environment(model, args.hardware)
    print(run(policy, model, items, args.out, data, env, args.concurrency, _progress))


def cmd_ablate(args: argparse.Namespace) -> None:
    fixed = sorted(args.run_dir.glob("fixed-*.jsonl"))
    if not fixed:
        raise UsageError(f"no fixed-budget runs in {args.run_dir}. Run rbs compare first.")
    data = read_run(fixed[0])[0]["data"]
    items = load(data["dataset"], split=data["split"], limit=data["limit"], seed=data["seed"])
    out = write_ablation(args.run_dir, items, args.prices, args.batch_budgets, args.concurrency)
    print(out.read_text(encoding="utf-8"))


def cmd_ablate_stops(args: argparse.Namespace) -> None:
    if not any(args.out.glob("fixed-*.jsonl")):
        raise UsageError(f"no fixed-budget runs in {args.out}. Run rbs compare first.")
    model = _model(args)
    cap = max(args.levels)
    model.check_fits(cap)
    env = environment(model, args.hardware)
    items, data = _items(args, "test", args.limit)
    out = args.out / "stops"
    for signals in (*((s,) for s in SIGNALS), SIGNALS):
        policy = AdaptivePolicy(cap, args.stable_k, signals)
        run(policy, model, items, out, data, env, args.concurrency, _progress)
    print(write_report(out, baseline_dir=args.out).read_text(encoding="utf-8"))


def cmd_report(args: argparse.Namespace) -> None:
    print(write_report(args.run_dir).read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rbs", description="Decide the reasoning token budget per request, and measure it."
    )
    parser.add_argument("--version", action="version", version=f"rbs {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(
        add_help=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    server = common.add_argument_group("server")
    server.add_argument("--base-url", help="default: RBS_BASE_URL or http://127.0.0.1:8000/v1")
    server.add_argument("--model", help="default: RBS_MODEL or the first model served")
    server.add_argument("--think", choices=MODES, default="auto", help="how reasoning is marked")
    server.add_argument("--force", choices=FORCE_MODES, default="followup",
                        help="how an answer is requested after a cut")  # fmt: skip
    server.add_argument("--concurrency", type=int, default=32, help="requests in flight")
    server.add_argument("--hardware", help="recorded with results; default: from nvidia-smi")
    common.add_argument("--dataset", choices=DATASETS, default="gsm8k")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--levels", type=_ints, default=DEFAULT_LEVELS, metavar="N,N,...",
                        help="budget levels in tokens")  # fmt: skip
    common.add_argument("--out", type=Path, required=True, help="directory for result files")

    p = sub.add_parser("compare", parents=[common], help="fixed sweep, every policy, and report")
    p.add_argument("--limit", type=int, default=500, help="test questions")
    p.add_argument("--calibrate", type=int, default=500, help="train questions for the estimator")
    p.add_argument("--prices", type=_floats, default=(0.02, 0.05, 0.1), metavar="P,P,...")
    p.add_argument("--stable-k", type=_ints, default=(2, 3, 5), metavar="K,K,...")
    p.add_argument("--batch-budgets", type=_ints, default=(256, 512, 1024), metavar="N,N,...",
                   help="planned and bandit budgets, in mean tokens per request")  # fmt: skip
    p.add_argument("--no-server-budgets", dest="server_budgets", action="store_false",
                   help="skip vLLM's own budget, for a server without a parser")  # fmt: skip
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("run", parents=[common], help="run one policy")
    p.add_argument("--policy", required=True,
                   choices=("fixed", "vllm", "estimated", "self-rated", "adaptive",
                            "planned", "bandit"))  # fmt: skip
    p.add_argument("--budget", type=int, default=1024,
                   help="the cap; for planned and bandit, the mean per request")  # fmt: skip
    p.add_argument("--price", type=float, default=0.05,
                   help="estimated: accuracy given up to save 1000 tokens")  # fmt: skip
    p.add_argument("--stable-k", type=int, default=3)
    p.add_argument("--estimator", type=Path, help="estimator.json written by compare")
    p.add_argument("--split", choices=SPLITS, default="test")
    p.add_argument("--limit", type=int, default=500)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("ablate", help="what each part of choosing levels is worth, no server")
    p.add_argument("run_dir", type=Path, help="the --out directory of a finished compare")
    p.add_argument("--prices", type=_floats, default=(0.02, 0.05, 0.1), metavar="P,P,...")
    p.add_argument("--batch-budgets", type=_ints, default=(256, 512, 1024), metavar="N,N,...")
    p.add_argument("--concurrency", type=int, default=32, help="requests in flight")
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("ablate-stops", parents=[common], help="run each stop rule on its own")
    p.add_argument("--limit", type=int, default=500, help="test questions, as for compare")
    p.add_argument("--stable-k", type=int, default=3)
    p.set_defaults(func=cmd_ablate_stops)

    p = sub.add_parser("report", help="write report.md and curve.png for a directory of runs")
    p.add_argument("run_dir", type=Path)
    p.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except httpx.HTTPError as e:
        print(
            f"\nerror: the vLLM server failed: {e}\n"
            "Results so far are kept. Run the same command again to continue.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
