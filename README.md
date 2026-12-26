# reasoning-budget-scheduler

Decides how many reasoning tokens each LLM request gets, and measures how much that saves compared with one fixed budget for every request.

It is a client for a [vLLM](https://github.com/vllm-project/vllm) server. It can pick a budget from the question, stop the reasoning once the answer is there, or share a total token budget over a whole batch.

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

1. Runs fixed budgets of 128 to 4096 tokens on 500 GSM8K train questions, and fits the estimator on the outcome.
2. Runs the same budgets on 500 test questions, enforced by the client and by vLLM's own `thinking_token_budget`. These are the baselines.
3. Runs every per-request policy on the same test questions.
4. Prints a table and writes it to `results/gsm8k/report.md`, with a plot in `curve.png`.

An interrupted comparison continues when the same command is run again. `uv run rbs compare --help` lists every option. Server address, model and key can also be set in the environment, see `.env.example`.

## Policies

| Policy | When it decides | How |
|---|---|---|
| `fixed`, `vllm` | never | One budget for every request, enforced by the client or by vLLM. The baselines. |
| `estimated` | before reasoning | Predicts accuracy and cost at each level from the question text, and takes the best trade at a set price per token. |
| `self-rated` | before reasoning | Asks the model to rate the question from 1 to 5, and maps the rating to a level. |
| `adaptive` | during reasoning | Stops when the text already contains an answer, keeps stating the same value, or repeats itself. |
| `planned` | across a batch | Shares a total budget over the batch, with the estimator and one price for all requests. |
| `bandit` | across a batch | Shares a total budget while learning which level pays off. Suited to batches with few requests in flight. |

## Results

### Sharing a budget over a batch

`planned` gets 99.5% of the best possible accuracy with 32 requests in flight, where one fixed budget at the same spend gets 73.6%. When every length is predicted at 0.4 or 2.5 times its real value, it still gets 90.2% and 97.2%.

| Predicted length | One fixed budget | `planned`, 1 in flight | `planned`, 32 in flight | `planned`, 64 in flight |
|---|---|---|---|---|
| exact | 73.6% | 100.0% | 99.5% | 94.4% |
| 0.4 × real | 73.6% | 97.9% | 90.2% | 82.4% |
| 2.5 × real | 73.6% | 98.0% | 97.2% | 95.4% |

- **Workload:** 10 generated batches of 400 questions with a budget of 128 tokens per question. Each question has a known chance of being solved at each level, so the best possible plan can be computed. The planner is given those chances. This measures the sharing method on its own, apart from any language model.
- **Hardware:** GitHub-hosted runner, 4 cores. The seeds are fixed, so the numbers repeat.
- **Command:** `uv run python scripts/measure_sharing.py results/sharing/batches.json`

### Keeping up with the server

The client reads 162,700 tokens per second over 32 streams, and 47,300 over 64 streams while checking every stream for a reason to stop.

| What | Result |
|---|---|
| Choose a level for one request | 0.11 ms |
| Plan the next request in a batch of 500 | 0.57 ms |
| Plan the next request in a batch of 5,000 | 3.7 ms |
| Read 32 streams | 162,700 tokens/s |
| Read 64 streams with stop rules on | 47,300 tokens/s |

- **Workload:** streams of 2,048 tokens in vLLM's format with a reasoning parser, sent by a second process as fast as they are read.
- **Hardware:** GitHub-hosted runner, 4 cores of an Intel Xeon Platinum 8370C, Python 3.13.
- **Command:** `uv run python scripts/measure_client.py results/client/after.json`

### Policies on a model

`Qwen/Qwen3-8B` on one GPU. [`docs/gpu-runbook.md`](docs/gpu-runbook.md) has the commands in order, with hardware and run times. Gain is the accuracy difference to the fixed budgets at the same mean tokens.

**GSM8K**, 500 test questions: `uv run rbs compare --dataset gsm8k --out results/gsm8k`

**MATH-500**, 350 test questions: `uv run rbs compare --dataset math500 --calibrate 150 --limit 350 --out results/math500`

| Policy | GSM8K accuracy % | GSM8K tokens | GSM8K gain | MATH-500 accuracy % | MATH-500 tokens | MATH-500 gain | Hardware | Commit |
|---|---|---|---|---|---|---|---|---|
| fixed-256 (baseline) | | | | | | | | |
| fixed-1024 (baseline) | | | | | | | | |
| fixed-4096 (baseline) | | | | | | | | |
| vllm-1024 (baseline) | | | | | | | | |
| estimated-0.05 | | | | | | | | |
| self-rated | | | | | | | | |
| adaptive-k3 | | | | | | | | |
| planned-512 | | | | | | | | |
| bandit-512 | | | | | | | | |

**Choosing levels**, what the estimator's choice adds over the same budgets dealt at random: `uv run rbs ablate results/gsm8k`, and the same for `results/math500`

| Policy | GSM8K worth of the choice | MATH-500 worth of the choice | Hardware | Commit |
|---|---|---|---|---|
| estimated-0.05 | | | | |
| planned-512 | | | | |
| planned-512, planned once | | | | |
| planned-512, given order | | | | |

**Stop rules**, each on its own: `uv run rbs ablate-stops --dataset gsm8k --out results/gsm8k`, and `uv run rbs ablate-stops --dataset math500 --limit 350 --out results/math500`

| Rule | GSM8K gain | MATH-500 gain | Hardware | Commit |
|---|---|---|---|---|
| answered | | | | |
| stable | | | | |
| loop | | | | |
| all three | | | | |

Raw numbers are in [`results/`](results/). [`docs/writeup.md`](docs/writeup.md) compares every variant and explains the trade-offs.

## Design

**The hard problem** is that the evidence arrives too late. Before reasoning starts there is only the question text, and once the reasoning shows how hard the question is, the tokens are spent.

**Predict the value of each budget.** The estimator gives the chance of a right answer and the expected tokens at every level, and a larger level is bought only if it adds enough accuracy. This replaced a design that predicted the budget a question needs, which gave the most tokens to questions the model never solves.

**Share a batch at one price.** A plan is best when every request faces the same price per token. `planned` solves for that price again before each request, using how wrong its length predictions have been so far. With lengths predicted at 0.4 of their real value and one request at a time, planning again raises the share of the best accuracy from 61% to 98%.

**Never overspend.** A ledger reserves the full budget of every request in flight and the smallest level for every request still waiting. Predictions decide how well the tokens are used, never whether the total holds.

**Run the largest budgets first.** Small budgets then fill the end of the batch, where reservations leave little room. With exact lengths and 32 requests in flight this raises the share from 94.2% to 99.5%.

**Stop on evidence in the text.** A number counts only after the next character shows it is complete, because a stream can pause between the digits of 18. A loop is a block of words repeated back to back, so normal phrases such as "the number of apples" do not trigger it.

**Trust only complete streams.** A stream without a finish reason is retried and never scored as an answer. Token counts come from the server.

## Development

```bash
uv sync --extra fit
uv run ruff check . && uv run pytest
```

## Licence

The code is under the [MIT licence](LICENSE). [GSM8K](https://github.com/openai/grade-school-math) and [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) are downloaded from their sources on first use, under their own licences.
