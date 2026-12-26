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
| `fixed` | one cap for all | the baseline; swept over several caps |
| `estimated` | cap per request, before generation | small classifier on question text, trained on held-out solve rates from a fixed sweep; or a prompt-based self-estimate |
| `adaptive` | stop point, during generation | streams the reasoning and stops on an answer marker, a stable candidate answer, or a repetition loop; a hard cap backs it up |
| `bandit` | cap per request, across a batch | Thompson sampling over budget levels per difficulty bin, with a price on tokens that is raised or lowered so the batch lands on its total budget |

## Model interface

One `Model` interface with two implementations:

- `openai`: any OpenAI-compatible chat completions endpoint (llama.cpp server, vLLM,
  hosted APIs) with configurable base URL and model name. Streams tokens so the adaptive
  policy can stop mid-stream. When the cap is hit, a short second request forces the
  answer. No API key is required for local servers.
- `scripted`: a deterministic model for tests and for runs with no model available. It
  emits reasoning of a length set by the item's difficulty and answers correctly only if
  the budget covered that length. Every result produced with it is labelled as scripted.

## Datasets

- GSM8K test set (MIT license, from the `openai/grade-school-math` repository), graded by
  exact match on the number after `####`.
- MATH-500 (MIT license, the 500-problem subset of Hendrycks MATH published as
  `HuggingFaceH4/MATH-500`), graded by exact match after the standard LaTeX normalisation.
- A synthetic set for the scripted model, with difficulty visible in the question text so
  the estimator has something to learn.

Downloads are cached under `data/` (gitignored).

## Levels and what done means

1. **Works.** `rbs quickstart` runs the fixed sweep and the three per-request policies over
   the synthetic set with the scripted model, writes `results/*.jsonl`, and prints the
   accuracy-versus-tokens table with bootstrap intervals and a plot. Tests pass in CI.
   README shows the command and its real output, labelled as a scripted run.
2. **Measured.** The same run on a real small model on CPU (Qwen2.5-1.5B-Instruct or a
   small thinking model through llama.cpp) over at least 200 GSM8K questions. Fixed sweep
   versus adaptive and estimated, numbers in `results/` and the README, including where
   the per-request policies lose.
3. **Hard part.** The difficulty estimator and the stopping rule are each tested against
   ablations: estimator versus random budgets of the same mean, each stopping signal on
   and off, bandit versus the best fixed cap at the same total spend.
4. **Proven.** Failure tests (server drops the stream, cap hit on every item, batch budget
   too small), limits stated, write-up.

## Decisions

- 2026-12-25: package name `rbs`, CLI `rbs`. Plain `argparse`, `httpx` for the API client,
  `numpy` for the estimator and bootstrap, `matplotlib` for the plot. No `openai` SDK, no
  `sklearn`: the estimator is a few lines of logistic regression.
- 2026-12-25: a budget is a cap on reasoning tokens, not on total tokens. The answer
  segment gets its own small cap so a forced answer cannot blow the budget.
- 2026-12-25: when the cap is hit, the default way to force an answer is a follow-up user
  turn containing the partial reasoning. Assistant-prefill is offered as an option because
  not every OpenAI-compatible server continues a trailing assistant message.
- 2026-12-25: tokens are counted from the server's `usage` field when it is present, and
  from streamed chunks otherwise. Both numbers are recorded so the gap is visible.
- 2026-12-25: the bandit uses the dataset's grader as its reward. In deployment that
  feedback would come from a verifier or from user signals; `PLAN.md` level 3 covers
  replacing it with a learned verifier.
