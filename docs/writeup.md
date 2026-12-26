# Deciding the reasoning budget per request

## The question

Reasoning models spend most of their tokens thinking before they answer. A server usually gives every request the same limit. How many tokens does each request need, and how much is saved by deciding per request?

A per-request policy is only useful if it beats one fixed limit **at the same average spend**. Spending less and being less accurate is not a result, because a smaller fixed limit does that too. So the baseline here is a curve, not a number: accuracy against mean tokens for fixed budgets from 128 to 4096. Two budgets can be mixed, half the requests on one and half on the other, so the straight line between two points counts as reachable as well. A second baseline is vLLM's own `thinking_token_budget`, swept over the same budgets.

## What makes it hard

**The evidence comes too late.** Before the model starts, there is only the question text. By the time the reasoning shows how hard the question is, the tokens are spent.

**A stop one step early costs an answer.** Stopping is safe only when the model is done and does not know it.

**A budget over a batch couples the requests.** Tokens given to one question are taken from another, requests overlap in time, and nobody knows a request's length until it ends.

## The design

### Before reasoning: price each level

The estimator is a linear model on 14 features of the question text. For every budget level it predicts the chance of a right answer and the tokens used. The chance is forced to rise with the level. The policy then takes the level with the best `chance - price * tokens`.

It is trained on a sweep of fixed budgets over questions that are never used for testing.

### During reasoning: stop on evidence

Three signals end the reasoning: the text already contains an answer in the asked form, the last stated values agree, or the text has started to repeat. Most of the work was in what must not count:

- `= 1` at the end of a stream may be the start of `= 18`. A number counts once the next character shows that it is complete.
- "I must write a line that starts with 'Final answer:'" is the model restating its task, so the marker counts only with a value after it.
- "the number of apples in each box" recurs in normal reasoning. A loop is one block repeated back to back.

### Over a batch: one price, solved again and again

For a fixed total, the best plan gives every request the level with the best `chance - price * tokens`, **with the same price for all**. If two requests faced different prices, moving tokens from one to the other would gain accuracy at no cost. The `planned` policy finds the lowest price at which predicted spending fits.

Three things keep that plan working while the batch runs:

1. **A ledger that cannot be overdrawn.** A request in flight reserves its whole limit. A waiting request is owed the smallest level. A larger level is given only if both still fit. The total therefore holds whatever the predictions say, and a total too small to give everyone the smallest level is refused at the start.
2. **Planning again.** Before each request the price is solved again from what is left, with predicted lengths scaled by how wrong they have been so far.
3. **Largest levels first.** Reservations are what makes the ledger safe, and they have a cost: near the end of a batch they leave no room for large levels. Running the largest planned levels first puts the small ones at the end, where they always fit.

The `bandit` policy is for when there is no estimator but answers can be checked. It learns which level pays off for which kind of question. A right answer at one level also counts for every larger level, and a wrong one for every smaller level.

### After a cut

The client closes the stream, which makes vLLM stop the request, and asks for the answer in a second short request with the partial reasoning.

## What was rejected

- **Predicting the budget a question needs.** The first design did this. A question the model never solves then "needs" the most, so the largest budgets went to the questions where tokens are worth least.
- **Counting chunks as tokens.** One chunk can carry several tokens. The client reads the server's running count.
- **Counting repeated phrases as a loop.** It fired on ordinary word problems.
- **Long questions first within a level.** It spends most of the budget before the policy has seen how wrong its length predictions are. With lengths predicted at 0.4 of their real value, the plan dropped from 97.9% to 66.9% of the best possible, one request at a time. With exact lengths and 64 in flight it dropped from 94.4% to 87.1%.
- **Scoring a failed request as wrong.** It would count a server problem against a policy. A run stops instead, keeps what it has, and continues when the same command is run again.
- **Sampling random budgets for the ablation.** Averaged over all random deals, each level contributes its share of requests times its mean accuracy. That can be computed exactly.

## How each choice is tested

`rbs ablate` replays level choices from the recorded fixed-budget runs: the policy picks a level, and the recorded result at that level counts. All variants see the same outcomes and it costs no tokens. For each policy it reports:

- the gain over the fixed curve at equal tokens
- the gain if the same budgets are dealt to questions at random, which shows whether the estimator's choice of question matters
- a bound for the best choice that knows every outcome, which shows what is left to gain

A replay is only valid if the server gives the same result for the same request. The command checks that by comparing live runs with recorded ones. Stop rules end reasoning between levels, so `rbs ablate-stops` runs each one on the server.

## What happens when things fail

| Failure | Behaviour | Test |
|---|---|---|
| Stream closes cleanly in the middle | No finish reason, so it is retried and never read as an answer | `test_a_broken_stream_is_retried_and_never_scored` |
| Connection reset, or vLLM aborts the request | Retried with growing waits, tokens lost are recorded | same |
| Server busy or restarting | Up to 6 tries over 8 to 16 seconds | `test_retries_a_busy_server_a_limited_number_of_times` |
| Server gone for good | The run stops, results in flight are kept, the same command continues | `test_a_run_continues_where_the_server_failed` |
| Process killed while writing | The half-written line is dropped and that question runs again | `test_a_half_written_last_line_is_dropped` |
| Batch total too small for the smallest level | Refused before any request, with the smallest total that works | `test_a_total_too_small_for_the_smallest_level_is_refused` |
| Lengths predicted 4 times too short or too long, up to 400 requests in flight | The total still holds | `test_the_total_holds_whatever_is_in_flight_or_mispredicted` |
| Limit larger than the server's context | Refused before any request | `test_a_cap_larger_than_the_context_is_refused_before_any_request` |
| Results of another run in the output directory | Refused, never overwritten | `test_a_finished_run_is_kept_and_never_replaced_by_another` |

## Results so far

No policy has been measured on a language model yet. Those runs need a GPU, and `docs/gpu-runbook.md` lists them. What follows measures the sharing method and the client on their own.

### Sharing a budget

Ten generated batches of 400 questions, 128 tokens per question, levels of 32 to 512 tokens. Each question has a known chance of being solved at each level and a known length. The planner is given the chances, so its result is what the method can reach with a perfect accuracy estimate. A real estimator will do worse. Each number is accuracy as a share of an upper bound that no plan can beat. The largest standard error over the batches is 1.7 points for the bandit and 0.9 for the others.

| Policy | Predicted length | 1 in flight | 32 in flight | 64 in flight |
|---|---|---|---|---|
| one fixed budget | any | 73.6 | 73.6 | 73.6 |
| planned | exact | 100.0 | 99.5 | 94.4 |
| planned, given order | exact | 99.7 | 94.2 | 89.3 |
| planned, planned once | exact | 100.0 | 99.5 | 93.7 |
| planned, longest first (rejected) | exact | 100.0 | 96.6 | 87.1 |
| planned | 0.4 × real | 97.9 | 90.2 | 82.4 |
| planned, given order | 0.4 × real | 97.9 | 90.2 | 82.4 |
| planned, planned once | 0.4 × real | 61.2 | 62.6 | 64.5 |
| planned, longest first (rejected) | 0.4 × real | 66.9 | 59.4 | 43.8 |
| planned | 2.5 × real | 98.0 | 97.2 | 95.4 |
| planned, given order | 2.5 × real | 98.1 | 93.3 | 89.3 |
| planned, planned once | 2.5 × real | 97.0 | 97.3 | 97.2 |
| planned, longest first (rejected) | 2.5 × real | 98.0 | 97.2 | 95.4 |
| bandit | not used | 85.0 | 68.0 | 60.3 |
| bandit, levels learn alone | not used | 80.5 | 68.3 | 62.6 |

- Planning again is what makes the policy safe against lengths predicted too short.
- Largest first gives 5 points with exact lengths and 32 or 64 requests in flight. With lengths predicted at 0.4 it changes nothing, because at first every question looks cheap enough for the largest level and there is no order to use.

Command: `uv run python scripts/measure_sharing.py results/sharing/batches.json`. The seeds are fixed, so the numbers repeat. Python 3.13.

### What the client costs

Streams of 2,048 tokens in vLLM's format, sent by a second process on the same 4-core GitHub runner (Intel Xeon Platinum 8370C, Python 3.13). Median of three rounds.

| Reasoning arrives in | Streams | Stop rules | Before, tokens/s | After, tokens/s |
|---|---|---|---|---|
| `reasoning` field | 32 | off | 158,926 | 162,706 |
| `reasoning` field | 64 | on | 47,092 | 47,349 |
| message text | 32 | off | 21,819 | 147,048 |
| message text | 64 | on | 15,884 | 45,034 |

The measurement found a real fault. Without a reasoning parser, the client searched the whole text again for every chunk, so the cost of a stream grew with the square of its length. "After" searches only the new chunk and the few characters before it. Both columns are from the same job on the same machine.

Choosing a level takes 0.11 ms. Planning the next request takes 0.57 ms in a batch of 500 and 3.7 ms in one of 5,000.

Command: `uv run python scripts/measure_client.py results/client/after.json`

## Where it loses

**The bandit loses to one fixed budget when many requests run at once.** With 32 in flight it reaches 68.0% of the best possible against 73.6% for fixed, and 60.3% with 64. It decides many requests before the first results come back, and it leaves 11% to 19% of the budget unused. In one batch of 400 it beats fixed only with few requests in flight. Letting levels learn from each other helps with one request in flight and does not help at 32 or 64. When an estimator can be fitted, `planned` is the better choice.

**Planning again can cost accuracy.** With lengths predicted 2.5 times too long and 64 requests in flight, a plan made once gets 97.2% and planning again gets 95.4%. It is kept because the opposite error costs far more: 82.4% against 64.5%.

**Many requests in flight lower the quality of a plan.** Reservations hold tokens that end up unused. At 64 of 400 in flight, `planned` drops from 100.0% to 94.4%, and to 82.4% when lengths are also predicted too short.

**Stop rules cost client time.** They cut the reading rate to less than a third, from 162,700 to 47,300 tokens per second at 32 streams or more.

**A large fixed budget may already be cheap.** A model that stops by itself on easy questions wastes little. Per-request budgets should help most when the model keeps checking an answer it already has, or spends long on questions it gets wrong. The GPU runs will show how often that is.

## Limits

- Tasks need an answer that can be checked exactly. The estimator needs that for its training data and the bandit needs it while it runs.
- The estimator is linear over 14 features of the question text, and has to be fitted for each model and dataset.
- The `stable` rule reads numbers. For answers that are expressions, `adaptive` relies on the other two rules.
- A cut adds a second request, so latency can rise when tokens fall.
- A cap can be exceeded by the tokens of one streamed chunk, and a batch total by one chunk per request. With `vllm` budgets, the server adds the tokens that close the thinking block.
- The total covers reasoning tokens. Answers have their own cap and are not part of it.
- A replay is valid only if the server repeats itself at temperature 0. `rbs ablate` reports how often it does.
- MATH-500 has no train split. 150 of its questions are held out for the estimator and never used for testing.
