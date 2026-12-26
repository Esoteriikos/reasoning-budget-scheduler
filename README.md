# reasoning-budget-scheduler

Decides how many reasoning tokens each request gets, and measures how much that saves compared with giving every request the same fixed budget.

It is a client for a [vLLM](https://github.com/vllm-project/vllm) server. It picks a cap before the model starts, or watches the reasoning stream and stops it, then asks for the answer.

## Quickstart

On a GPU machine, serve a reasoning model:

```bash
vllm serve Qwen/Qwen3-8B --reasoning-parser qwen3 --max-model-len 8192
```

Then, in this repo:

```bash
uv sync --extra fit
uv run rbs compare --dataset gsm8k --out results/gsm8k
```

`compare` does four things:

1. Runs fixed budgets of 128 to 4096 tokens on 500 GSM8K train questions, and fits the difficulty estimator on the outcome.
2. Runs the same fixed budgets on 500 test questions. This is the baseline.
3. Runs every per-request policy on the same test questions.
4. Prints a table and writes it to `results/gsm8k/report.md`, with a plot in `curve.png`.

Finished runs are kept, so an interrupted comparison continues where it stopped. Use `--dataset math500 --calibrate 150 --limit 350` for harder questions, and `uv run rbs compare --help` for every option. Server address, model and key can also be set in the environment, see `.env.example`.

## Policies

| Policy | When it decides | How |
|---|---|---|
| `fixed` | never | One cap for every request. The baseline. |
| `estimated` | before reasoning | Predicts accuracy and cost at each level from the question text, and takes the best trade at a set price per token. |
| `self-rated` | before reasoning | Asks the model to rate the question from 1 to 5, and maps the rating to a level. |
| `adaptive` | during reasoning | Stops when the text already contains an answer, keeps stating the same value, or repeats itself. |
| `bandit` | across a batch | Splits a total token budget over the batch, learning which level pays off for which kind of question. |

## Results

GSM8K test, 500 questions, `Qwen/Qwen3-8B`. Each command writes one JSONL file to `results/gsm8k/`. `uv run rbs report results/gsm8k` turns them into the table. The `estimated` and `bandit` rows use the estimator that `compare` fits.

| Policy | Accuracy % | Mean tokens | Gain over fixed at equal tokens | Hardware | Commit | Command, after `uv run rbs run --out results/gsm8k` |
|---|---|---|---|---|---|---|
| fixed-256 (baseline) | | | | | | `--policy fixed --budget 256` |
| fixed-1024 (baseline) | | | | | | `--policy fixed --budget 1024` |
| fixed-4096 (baseline) | | | | | | `--policy fixed --budget 4096` |
| estimated-0.05 | | | | | | `--policy estimated --price 0.05 --estimator results/gsm8k/calibration/estimator.json` |
| self-rated | | | | | | `--policy self-rated` |
| adaptive-k3 | | | | | | `--policy adaptive --stable-k 3 --budget 4096` |
| bandit-512 | | | | | | `--policy bandit --budget 512 --estimator results/gsm8k/calibration/estimator.json` |

How to read the comparison:

- **Tokens** are completion tokens as counted by the server. They include the forced answer and the self-rating call.
- **Gain** is the accuracy difference to the fixed curve at the same mean tokens. The line between two fixed budgets is a fair target, because sending some requests to each budget reaches it.
- **Intervals** in the report are 95%, from a bootstrap that resamples questions and uses the same questions for every policy.
- The report also names every policy that is worse than fixed, and counts the questions each policy loses against the largest budget.

## Design

**The hard problem** is that the evidence arrives too late. Before reasoning starts, the question text says little about how hard it is. During reasoning, a stop that comes one step early turns a right answer into a wrong one.

**Predict the value of each budget, not a difficulty score.** The estimator gives the chance of a right answer and the expected tokens at every level, and the policy buys a larger level only if it adds enough accuracy. An earlier version predicted the budget a question needs. It gave the most tokens to questions the model could not solve at any budget, which is where they are worth least.

**Stop on evidence in the text.**

- A number at the end of the stream is ignored until the next character arrives. A stream can pause between the digits of 18.
- A loop is a block of words repeated back to back. Counting repeated phrases was rejected, because word problems repeat phrases such as "the number of apples" in normal reasoning.
- The answer marker counts only with a value after it, because models quote the marker when they restate the task.

**Count tokens on the server.** One streamed chunk can hold several tokens, so counting chunks gives the wrong cap. The client reads vLLM's running usage count from every chunk.

**Get an answer after a cut.** The stream is closed, which makes vLLM abort the request, and a second short request asks for the answer from the partial reasoning. `--force continue` closes the thinking block and continues the same message instead. It depends on the chat template keeping the reasoning text, so it is not the default.

**Allocate a batch with a price on tokens.** The bandit raises the price when requests cost more than their share and lowers it when they cost less. Tokens of requests in flight are reserved, so concurrent requests cannot spend the same remainder.

## Limits

- Tasks need an answer that can be checked exactly. The estimator needs that for calibration, and the bandit needs it while it runs.
- The estimator is linear over 14 features of the question text. It has to be fitted again for each model and dataset.
- A large fixed budget is already cheap for a model that stops by itself on easy questions. Per-request budgets help most when the model keeps checking an answer it already has, or spends long on questions it gets wrong.
- The `stable` stop rule reads numbers. For answers that are expressions, `adaptive` relies on boxed answers and loop detection.
- A cut adds a second request, so latency can rise even when tokens fall.
- The cap can be exceeded by the tokens of one streamed chunk.
- The bandit gives every request at least the smallest level, so it goes over a total that is too small for that.
- MATH-500 has no train split. 150 of its questions are held out for calibration and never used for testing.

## Development

```bash
uv sync --extra fit
uv run ruff check . && uv run pytest
```

Data: [GSM8K](https://github.com/openai/grade-school-math) and [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), downloaded on first use to `data/`.
