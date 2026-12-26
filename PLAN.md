# Plan: reasoning-budget-scheduler

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** per-request effort estimate, early stopping, cost and accuracy report.

## The question

How many reasoning tokens does each request actually need, and how much is saved by
deciding the budget per request instead of giving every request the same fixed budget?

"Reasoning tokens" means the tokens a model spends thinking before it commits to an
answer. For a model with a thinking segment (`<think>...</think>` or a `reasoning_content`
field) that is the thinking segment. For a plain instruct model it is everything the model
writes before the `Final answer:` line. Either way the budget is a cap on that segment, and
when the cap is hit the model is forced to answer with what it has.

## The baseline

One fixed thinking budget for every request. Sweeping the budget (64, 128, 256, ... tokens)
gives an accuracy-versus-tokens curve. That curve is the thing to beat: a per-request policy
wins only if, at the same mean tokens, it is more accurate, or at the same accuracy it spends
fewer tokens. Every result table shows the fixed sweep next to the per-request policies.

## The hard problem

1. **Estimating difficulty before or early in generation.** The budget has to be chosen
   before the model has done the work that would reveal how hard the question is. Signals
   available up front are weak: question length, number count, subject tags, or a cheap
   self-estimate from the model. A wrong estimate on a hard question costs accuracy; a wrong
   estimate on an easy one wastes tokens.
2. **Stopping early without hurting accuracy.** Once the model is reasoning, the stream
   carries signals: an answer marker, a candidate answer that has stopped changing, or the
   model looping. Stopping on those saves tokens but a stop that is one step too early
   turns a correct answer into a wrong one.
3. **Allocating a total budget across a batch.** When the total spend is fixed, tokens
   given to one request are taken from another. This is an online allocation problem with
   noisy feedback, which is why a bandit is one of the policies.

## Policies

| Policy | Decides | How |
|---|---|---|
| `fixed` | one cap for all | the baseline, swept over several caps |
| `estimated` | cap per request, before generation | predicts accuracy and tokens at each level from the question text, fitted on a fixed sweep over train questions |
| `self-rated` | cap per request, before generation | the model rates the question 1 to 5 |
| `adaptive` | stop point, during generation | stops on a filled answer, a stable value or a loop, under a hard cap |
| `bandit` | cap per request, across a batch | Thompson sampling over levels per difficulty bin, with a price on tokens that keeps spending on budget |

## Model interface

A vLLM server on a GPU machine, reached through its OpenAI-compatible chat API. Written
against vLLM 0.36.0: `reasoning` deltas, `continuous_usage_stats`, `continue_final_message`.

## Datasets

- GSM8K (MIT), graded by exact match on the number after `####`. Calibration uses the
  train split, results use the test split.
- MATH-500 (MIT), graded by exact match after LaTeX normalisation. 150 questions are held
  out for calibration.

Downloads are cached under `data/` (gitignored).

## Levels and what done means

1. **Works.** `rbs compare` runs the fixed sweep and every policy against a vLLM server and
   writes the runs, the table and the plot. Tests and lint pass in CI.
2. **Measured.** `rbs compare` on Qwen3-8B, at least 200 GSM8K test questions and the
   MATH-500 test questions. Numbers in `results/` and the README, including where the
   per-request policies lose.
3. **Hard part.** Ablations: the estimator against random budgets with the same mean, each
   stop signal on and off, the bandit against the best fixed cap at the same spend, and
   vLLM's own `thinking_token_budget` as a second way to enforce a cap.
4. **Proven.** Failure tests (server drops the stream, batch budget too small), limits,
   write-up.

## Status

2026-12-26:

- Level 1: the code is complete and CI is green. The client has been run only against a
  local stub that copies vLLM's stream format, never against a live vLLM server. Level 1 is
  reached when the README quickstart has run once on a GPU machine.
- Level 2: not started. The commands are in the README and its result rows are empty.

First things to check on the GPU machine:

1. `rbs run --policy fixed --budget 256 --limit 20 --out results/smoke`. In the output file,
   `reasoning_tokens` should be at most a few over 256 and `answer` should not be empty.
2. `uv run pytest -m gpu`.
3. How often `forced` answers are empty with `--force followup` against `--force continue`.

## Decisions

- 2026-12-25: a budget is a cap on reasoning tokens, not on total tokens. The answer
  segment has its own cap. If the answer segment runs out without an answer, one is forced.
- 2026-12-25: `argparse`, `httpx`, `numpy`, `matplotlib`. No `openai` SDK.
- 2026-12-25: when a cap is hit, the default way to get an answer is a follow-up user turn
  containing the partial reasoning, because it works with every chat template.
- 2026-12-26: vLLM only. The model and problem generators used for testing policy logic are
  test doubles under `tests/`.
- 2026-12-26: tokens come from the server's running usage count, not from counting chunks.
- 2026-12-26: the estimator predicts accuracy and cost per level instead of the budget a
  question needs, so unsolvable questions get a small budget. It trains with torch, on CUDA
  when available. torch is an optional extra because prediction needs only numpy.
- 2026-12-26: MATH's human difficulty level is not a feature, since real requests have none.
- 2026-12-26: policies are compared with the fixed curve at equal mean tokens, by linear
  interpolation. No gain is reported below the cheapest fixed budget.
- 2026-12-26: the API key is read from the environment only, because result files record the
  command line.
- 2026-12-26: the bandit uses the dataset's grader as its reward. Replacing it with a
  verifier is level 3 work.
