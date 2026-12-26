# GPU runbook

Every run that needs a GPU, in order. Each step says which files it writes.

**Hardware:** one GPU with 24 GB or more, Linux, a CUDA driver that vLLM supports. The code was written against vLLM 0.36.0.

**Run times** are upper limits, not measurements. They assume every request uses its whole cap and the server generates 2,000 tokens per second over all requests. Most questions end well before the cap, so expect less. To correct them for your GPU, divide the token limit by the `Avg generation throughput` that vLLM logs.

| Step | Tokens at most | Time at most |
|---|---|---|
| 1. Smoke check | 20 thousand | 2 min, with the download of the questions |
| 2. Checks | 80 thousand | 5 min |
| 3. GSM8K comparison | 30 million | 4 h 15 min |
| 4. MATH-500 comparison | 20 million | 2 h 45 min |
| 5. Replayed ablations | none | 5 min |
| 6. Stop rules one by one | 15 million | 2 h |
| 7. Server restart | 230 thousand | 10 min, mostly starting the server |

## Setup

In one terminal, start the server. The first start downloads about 16 GB of weights.

```bash
pip install vllm==0.36.0
vllm serve Qwen/Qwen3-8B --reasoning-parser qwen3 --max-model-len 8192
```

In another, in this repo:

```bash
uv sync --extra fit
```

`rbs` reads the GPU name from `nvidia-smi` on the machine it runs on. If the server is elsewhere, add `--base-url http://host:8000/v1 --hardware "1x NVIDIA L4"` to every command.

If a run is cut off, repeat the same command. It continues from the results it has. The `planned` and `bandit` policies start their own run over, because their plans depend on the order of results.

## 1. Smoke check

```bash
uv run rbs run --policy fixed --budget 256 --limit 20 --out results/smoke
uv run rbs run --policy vllm --budget 256 --limit 20 --out results/smoke
uv run rbs report results/smoke
```

Look for:

- `fixed-256` uses at most a few tokens over 256 for reasoning. `reasoning_tokens` in `results/smoke/fixed-256.jsonl` shows it per question.
- The report does not list questions without an answer, or only one or two.
- `vllm-256` ends some questions by `cap`. If none do, the server ignores the budget: check that it was started with `--reasoning-parser`.

**Writes:** `results/smoke/fixed-256.jsonl`, `vllm-256.jsonl`, `report.md` and `curve.png`.

## 2. Two checks before the long runs

```bash
uv run pytest -m gpu
uv run rbs run --policy fixed --budget 256 --limit 100 --out results/force-followup
uv run rbs run --policy fixed --budget 256 --limit 100 --force continue --out results/force-continue
uv run rbs report results/force-followup
uv run rbs report results/force-continue
```

The first command trains the estimator on CUDA. The others compare the two ways to ask for an answer after a cut. If `continue` is clearly more accurate or leaves fewer questions without an answer, add `--force continue` to every `compare` and `ablate-stops` command below.

**Writes:** `fixed-256.jsonl`, `report.md` and `curve.png` in `results/force-followup/` and `results/force-continue/`.

## 3. GSM8K comparison

```bash
uv run rbs compare --dataset gsm8k --out results/gsm8k
```

**Writes:** `results/gsm8k/report.md` and `curve.png`, one JSONL file per policy, and the estimator with its training runs in `results/gsm8k/calibration/`.

## 4. MATH-500 comparison

```bash
uv run rbs compare --dataset math500 --calibrate 150 --limit 350 --out results/math500
```

**Writes:** the same files in `results/math500/`.

## 5. Replayed ablations

These read the files of steps 3 and 4 and need no server.

```bash
uv run rbs ablate results/gsm8k
uv run rbs ablate results/math500
```

Read the last table first. If live runs and recorded ones differ in outcome on more than about 5% of questions, the server is not repeatable enough at temperature 0 for a replay, and the first table should not be used.

**Writes:** `results/gsm8k/ablation.md` and `results/math500/ablation.md`.

## 6. Stop rules one by one

```bash
uv run rbs ablate-stops --dataset gsm8k --out results/gsm8k
uv run rbs ablate-stops --dataset math500 --limit 350 --out results/math500
```

**Writes:** `report.md`, `curve.png` and one JSONL file per rule in `results/gsm8k/stops/` and `results/math500/stops/`. The row `adaptive-k3` has all three rules.

## 7. Server restart

```bash
uv run rbs run --policy fixed --budget 1024 --limit 200 --out results/restart
```

When the progress shows about half of the questions, stop vLLM with Ctrl+C. After 8 to 16 seconds the command should end with "the vLLM server failed" and exit code 1. Start vLLM again and repeat the command. It should ask only the remaining questions and leave 201 lines in `results/restart/fixed-1024.jsonl`, one of them the header.

**Writes:** `results/restart/fixed-1024.jsonl`.

## After the runs

1. Commit `results/` with the JSONL files, except `results/smoke`, `results/force-*` and `results/restart`.
2. Add the measured tables to "Results" in `docs/writeup.md` and in the README, each with its hardware, commit and command.
