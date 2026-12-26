"""Measure what the client itself costs: deciding, planning, checking and reading streams.

The model is not involved. A separate process sends prepared streams in vLLM's format as fast
as the client reads them, so the numbers are the client's own limits.

    uv run python scripts/measure_client.py results/client/<machine>.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

import rbs
from rbs.batch import PlannedPolicy
from rbs.core import Generation, Item, Request
from rbs.estimator import BudgetEstimator, features
from rbs.models import VLLMModel
from rbs.policies import DEFAULT_LEVELS, EstimatedPolicy
from rbs.stopping import EarlyStop

WORDS = ("so", "we", "add", "the", "number", "of", "boxes", "to", "get", "what", "each", "has")
STREAM_TOKENS = 2048


def reasoning_words(n: int, seed: int = 0) -> list[str]:
    """Text with a stated value every 25 words, never the same twice, so no stop rule fires."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        out.append(f"= {i}, " if i % 25 == 24 else rng.choice(WORDS) + f"{rng.randrange(100)} ")
    return out


def question(i: int) -> Item:
    text = "Each of 12 boxes holds 7 pens. If 5 boxes are sold, how many pens are left? " * 3
    return Item(f"q{i}", "t", f"{text}{i}", "49")


def an_estimator() -> BudgetEstimator:
    """Any weights will do: the cost of a prediction does not depend on their values."""
    n = len(features(question(0)))
    rng = np.random.default_rng(0)
    return BudgetEstimator(
        levels=DEFAULT_LEVELS,
        mean=np.zeros(n),
        scale=np.ones(n),
        solve_weights=rng.normal(size=n) / 10,
        level_bias=np.linspace(-2, 2, len(DEFAULT_LEVELS)),
        length_weights=rng.normal(size=n) / 10,
        length_bias=9.0,
    )


def serve(port: mp.Queue, field: str) -> None:
    lines = []
    for i, word in enumerate(reasoning_words(STREAM_TOKENS), 1):
        usage = {"prompt_tokens": 100, "completion_tokens": i, "total_tokens": 100 + i}
        choice = {"index": 0, "delta": {field: word}, "finish_reason": None}
        event = {"id": "chatcmpl-0", "object": "chat.completion.chunk", "created": 0,
                 "model": "m", "choices": [choice], "usage": usage}  # fmt: skip
        lines.append(f"data: {json.dumps(event)}\n\n")
    end = {"choices": [{"delta": {"content": "Final answer: 49"}, "finish_reason": "stop"}]}
    body = ("".join(lines) + f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n").encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_GET(self) -> None:  # noqa: N802
            self._send(json.dumps({"data": [{"id": "m"}]}).encode())

        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            self._send(body)

        def _send(self, data: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    class Server(ThreadingHTTPServer):
        request_queue_size = 512

    server = Server(("127.0.0.1", 0), Handler)
    port.put(server.server_port)
    server.serve_forever()


def stream_rate(url: str, streams: int, stop: bool, requests: int) -> dict[str, Any]:
    """Tokens per second read over `streams` connections, median of three rounds."""
    model = VLLMModel(base_url=url, model="m")
    new_stop = EarlyStop if stop else None

    def one(i: int) -> Generation:
        return model.generate(Request(question(i), STREAM_TOKENS * 2, new_stop=new_stop))

    rates = []
    with ThreadPoolExecutor(streams) as pool:
        for _ in range(3):
            t0 = time.perf_counter()
            for gen in pool.map(one, range(requests)):
                assert gen.stop_reason == "finished", gen.stop_reason
            rates.append(requests * STREAM_TOKENS / (time.perf_counter() - t0))
    return {"streams": streams, "stop_rule": stop, "tokens_per_s": round(median(rates))}


def seconds_each(call: Any, repeats: int) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    return median(times)


def plan_time(estimator: BudgetEstimator, batch: int) -> float:
    policy = PlannedPolicy(256, estimator)  # too small for all, so a price has to be found
    order = policy.begin([question(i) for i in range(batch)])
    done = Generation("", "", 128, 0, 0, "cap")
    waiting = iter(order)

    def one() -> None:
        policy.observe(policy.plan(next(waiting)), done, True)
        assert policy.price > 0

    return seconds_each(one, 100)


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--requests", type=int, default=16, help="streams read per round")
    args = parser.parse_args()

    estimator = an_estimator()
    policy = EstimatedPolicy(estimator)
    text = "".join(reasoning_words(4096))
    result: dict[str, Any] = {
        "machine": {
            "processor": cpu_name(),
            "cores": mp.cpu_count(),
            "os": platform.platform(),
            "python": platform.python_version(),
        },  # fmt: skip
        "commit": subprocess.run(
            ["git", "-C", str(Path(rbs.__file__).parent), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "command": "uv run python scripts/measure_client.py",
        "estimate_level_us": round(1e6 * seconds_each(lambda: policy.plan(question(0)), 500), 1),
        "plan_ms": {str(n): round(1e3 * plan_time(estimator, n), 2) for n in (500, 5000)},
        "stop_check_us": round(1e6 * seconds_each(lambda: EarlyStop()(text, 4096), 500), 1),
        "stream_tokens": STREAM_TOKENS,
        "streams": [],
    }
    for field in ("reasoning", "content"):
        port: mp.Queue = mp.Queue()
        server = mp.Process(target=serve, args=(port, field), daemon=True)
        server.start()
        url = f"http://127.0.0.1:{port.get()}/v1"
        for streams, stop in ((1, False), (1, True), (32, False), (32, True), (64, True)):
            row = stream_rate(url, streams, stop, max(streams, args.requests))
            result["streams"].append({"reasoning_in": field, **row})
        server.terminate()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
