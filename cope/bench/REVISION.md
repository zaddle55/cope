# COPE GPU experiments

## R4 · engine queuing, review and decoder crossover

Before the sweep, check three concurrent reader requests in ordinary V1,
all opted out inside n-gram V1 and a mixed on/off/on batch. Compare post-first
timing, exact tokens, and per-request counts against scheduler totals. Keep
device selection tied to nvidia-smi UUID even if a MIG device has no instances.
Exclude the initial plain-review attempt under excluded-ordinal (physical 3).
For continuation compare R3 11 A and C against ordinary decoding on physical 2,
using identical checkpoints, waits, arrivals and 57.2124 s. This is a cross-run
comparison. Count on-time joint EM, corrections, regressions and review completion.

Full runs use 11 with citation review and the R2 full budget (122.7506 s).
On independent dev 3001, the largest reader bound is 2018 tokens. Four rounded
readers fit in 511 usable 16-token blocks. With cap 4, 00 plain, all 12 dev roots
ready at once, no review, the observed drain rate was 0.195063 roots/s.
Use 50% and 90% of this finite-batch reference across both caps and decoders.
Pair modes on the same GPU within cap and seed (4001–4003). Rotate mode and
load order. These questions were explored in R3. Treat results as descriptive.
Cap 1 here still queues inside V1. Only requests awaiting a tool are promoted.
Protect h at submission, log actual cache hits separately after queueing.
A queued review past its deadline is withdrawn. An unfinished review retains
the original answer. Drain first attempts even when late.

Compare post-first ms per generated token by phase, completed calls with at
least two tokens only. Report censored reviews separately. Screen for an
advantage of at least 5% pooled and a win in at least two of three seeds, with
at least six completed eligible calls per mode per seed. Review comparisons
must use common roots. Consider dynamic selection only if each mode wins
somewhere. End-to-end comparisons always include every arrival. Divide total
on-time joint successes by summed windows in minutes (last arrival + budget).
All timings are wall-clock, with overlapping requests. Actual batch size counts
scheduled requests per V1 step, including prefill, not pending requests.

The earlier serial interaction logs can reconstruct wall time on the last
reader to reach the join and the join itself. Other reader work overlaps
with waiting on that path. Submit-to-first includes host and engine work.
Pure prefill, per-step batches, coverage and acceptance were not logged in
those closed-loop cells. Phase summaries include all requests. An absent
restore or review contributes zero on these runs.

Use the same environment exports as R3 and fresh output paths. Complete both
probe modes and the dev run before starting the formal sweep. The two cap
loops may run on separate devices. Reader arrival order is paired within
each cap. Different physical GPUs limit comparisons between caps.

```bash
out=cope/runs/r4
mkdir -p "$out/probe"
py=cope/.runtime/bin/python
for mode in plain ngram; do
  "$py" -m cope.bench.concurrency_probe "$mode" --gpu 0 --out "$out/probe"
done
"$py" -m cope.bench.batch dev --gpu 0 --cap 4 --out "$out"
"$py" -m cope.bench.r3 plain-review --gpu 2 --out "$out"
for cap in 1 4; do
  gpu=0
  if [ "$cap" = 4 ]; then gpu=3; fi
  "$py" -m cope.bench.batch ngram --gpu "$gpu" --cap "$cap" --out "$out" --seeds 4001
  "$py" -m cope.bench.batch plain --gpu "$gpu" --cap "$cap" --out "$out" --seeds 4001 4002
  "$py" -m cope.bench.batch ngram --gpu "$gpu" --cap "$cap" --out "$out" --seeds 4002 4003
  "$py" -m cope.bench.batch plain --gpu "$gpu" --cap "$cap" --out "$out" --seeds 4003
done
"$py" -m cope.bench.r4_summary review "$out"
"$py" -m cope.bench.r4_summary cross "$out"
"$py" -m cope.bench.time_budget cope/runs/interaction/paired > "$out/roots.csv"
"$py" -m cope.bench.time_budget cope/runs/interaction/paired --phases > "$out/phases.csv"
```


## R3 · reuse under load, draft sources and citation checks

Use the existing 4001–4003 HotpotQA checkpoints. These 36 questions motivated
the experiments, so the results are exploratory. Reuse the R2 continuation
budget of 57.2124 s and example prompt, 512 blocks, greedy Qwen3-4B and fixed
n-gram decoding. One synchronous request at a time. Hold protection and
admission windows at 3 s. Each arm starts cold. Keep the three studies separate.

* **Load.** Cross 0.1, 0.2 and 0.4 roots/s with 00, 10, 01 and 11, rotating
  rate order by seed and policy order by seed and rate. Pair arrivals and tool
  waits within a rate. Separate 24 checkpoint calls, 48 tool returns and 12
  joins per cell. At tool departure query the reusable prefix of the actual
  re-encoded history. At return cap original prompt hits at that prior length.
  This measures available reuse including any re-created blocks. Count requests
  and V1 BlockPool.get_new_blocks allocations strictly between calls, including
  partial blocks. A stored full block event is a different metric. Compare
  10−00 and 11−01 tool-return prefill, queue time, retention and JCT. Restrict a
  diagnostic comparison to identical prior branch outputs and edits. Other
  branches can still differ. Increasing benefit alongside increasing churn
  would motivate testing allocation forecasts. This fixed-decoder sweep alone
  cannot isolate the causal effect of speculation.
* **Draft source.** For the original 57 editable cold reader turns alternate
  short-only and short plus archive. Keep target input IDs identical. Only on
  native misses, try the longest 2–5 token suffix in this reader's removed
  messages, earliest match first, at most three following tokens inside the
  message. Rebuild the private index per request. Charge construction and
  generation, including search, once. Match each draft to the next verification
  step. Report archive proposals, accepted tokens before truncation, delivered
  accepted tokens, total delivered drafts, token identity and elapsed time.
  Separate gross archive contributions from net change against short-only.
* **Review.** Repeat 11 at 0.1 roots/s with single answer A, generic review B
  and citation review C in ABC, BCA, CAB order. C retrieves only predicted
  exact title and zero-based index pairs from this root's supplied documents.
  Deduplicate citations, log invalid or omitted references and bound quoted
  rows to 2000 UTF-8 bytes. Local retrieval and prompt construction count
  against the budget. Both review arms keep the first answer on timeout. Read
  labels after each cell drains. Report timely joint EM, fixes and regressions,
  first and final support EM, extra generation, and first-answer delay vs A on
  roots overlapping another root's review. Overlap is a descriptive subset.

Use the environment exports below. Each GPU command runs on its own free device.

```bash
dir=cope/runs/r3
mkdir -p "$dir"
py=cope/.runtime/bin/python
$py -m cope.bench.r3 load --gpu 3 --out "$dir"
$py -m cope.bench.r3 review --gpu 2 --out "$dir"
$py -m cope.bench.archive --gpu 0 --out "$dir"
for phase in load review archive; do
  cope/.venv/bin/python -m cope.bench.r3_summary "$phase" "$dir"
done
```

## Proposal §6.1 · history edits and speculative decoding

Use one full A800 per comparison. Hold R1/R2 runs apart. Sample three fresh
HotpotQA comparison batches (4001–4003) from the ten-document subset, excluding
the original, R1 and R2 roots. Sampling seed 20261220. The first input attempt
encountered a three-document question before inference. Require ten documents
before sampling. Generate a shared two-document checkpoint per reader once with
ordinary decoding. Keep the R1 example prompt, Qwen3-4B-Instruct-2507, greedy
sampling, 512 blocks, and one active request. Each V1 process uses either ordinary
decoding or native n-gram (2–5 token matches, up to 3 draft tokens).

In vLLM 0.11.2, InprocClient.get_output calls step_fn without the post_step
used by the multiprocessing worker loop. The initial GPU pilot (31 requests,
outside paired/) had zero verified drafts. Exclude it. The n-gram experiment
calls post_step with the actual model-executed flag on the local engine only.
It checks that a nonempty batch produced verified proposals.

**Turn.** For every first resumed reader call with a beneficial legal edit under
the 11 policy and empty cache, replay both histories in each mode. Reset between
calls, require h=0 and 511 free blocks, alternate input order, and time generation
after lookup. Save input and output IDs, TTFT, receipt time, post-first duration,
token counts, draft counts, and KV observations. A restore request ends that
measurement. The closed loop executes restorations. Compute (A−B)−(C−D) in ms
for original plain/ngram and edited plain/ngram, respectively. Report all calls
and both-input token-exact pairs separately. Call-level averages are descriptive.

**Closed.** For each batch and each decoder, run 00 and 11 from scratch and from
the shared checkpoint. Compare single answers only, using R2 budgets, external
rate 0.1 roots/s and 3 s H2E protection. Report extra savings S11−S00 within an
arrival sequence, where S is ordinary minus n-gram mean root latency. Keep the two
scenarios separate. Report joint EM, on-time success, and recovery counts alongside
latencies. The design measures static modes, not dynamic switching.

Use the environment exports below. From a fresh dataset/output location run
`cope/.runtime/bin/python -m cope.bench.interaction_inputs --gpu 0` once. Then:

```bash
dir=cope/runs/interaction/paired
run_interaction() {
  local phase="$1" mode="$2"
  shift 2
  cope/.runtime/bin/python -m cope.bench.interaction "$phase" "$mode" --gpu 0 --out "$dir" --seeds "$@"
}
run_interaction turn ngram 4001
run_interaction turn plain 4001 4002
run_interaction turn ngram 4002 4003
run_interaction turn plain 4003
cope/.venv/bin/python -m cope.bench.interaction_summary turn "$dir"
run_interaction closed plain 4001
run_interaction closed ngram 4001 4002
run_interaction closed plain 4002 4003
run_interaction closed ngram 4003
cope/.venv/bin/python -m cope.bench.interaction_summary closed "$dir"
```

## Revision 2 · paired protection horizons and independent QA calibration

For SWE, repeat the R1 seeds, task IDs, rates, device assignment and tool waits.
Only groups 10 and 11 use protection. For each group and seed we run both 3 s
and 12 s in the same process with a cold KV pool per cell. The two horizons
run adjacently, reversing their order between groups and between odd and even
seeds. Group order reverses on successive seeds of each GPU. Only the rolling
probability window in Runtime.prioritize changes. Both admission reservation
and maximum deferral remain 3 s. No comparison requires a historical R1 timing.

For each group, compute (12 s − 3 s) / 3 s relative changes in prompt prefill and
mean trace time within each seed, then aggregate over ten arrival seeds as in R1.
For pytest-dev__pytest-7571 and django__django-11734, report prompt length, reused
prompt tokens, rewrites and prefill differences separately. Prompt prefill equals
prompt length minus hits capped at prompt length. Changes include downstream
edits to history. A tool's category comes from the recorded assistant text.

QA uses sampling seed 20261219, excluding the original dev and all R1 questions.
Use the R1 example prompt, group 00, single answer and rate 0.1 roots/s. Run three
disjoint batches of 12 comparison questions (3001–3003) from scratch and from
the two-document checkpoint. Per scenario, save the 27th fastest of 36 first
answers, timed from external arrival, in qa/budgets.json. Individual cell P75
and quality fields are diagnostic only. R2 runs no QA evaluation or review and
does not rescore R1.

Run from the root with the environment exports below. Use separate idle devices.

```bash
cope/.venv/bin/python -m cope.bench.prepare --qa-calibration
py=cope/.runtime/bin/python
dir=cope/runs/r2
$py -m cope.bench.live --workload swe --paired-horizons --gpu 3 --seed 1001 1003 1005 1007 1009 --blocks 4096 --rate 0.04 --out "$dir/swe-3"
$py -m cope.bench.live --workload swe --paired-horizons --gpu 2 --seed 1002 1004 1006 1008 1010 --blocks 4096 --rate 0.04 --out "$dir/swe-2"
$py -m cope.bench.quality --gpu 0 --calibration-only --out "$dir/qa"
cope/.venv/bin/python -m cope.bench.r2_summary "$dir"
```

## Revision 1

## SWE fixed-work validation

Keep the original seed 1000 as a discovery case only. Use arrival seeds 1001–1010
with the same 12 development tasks, 615 model calls and 91,198 recorded response
tokens per cell. Tool delays are keyed by (1000, branch, turn), independent of arrival
seed. Root order and exponential interarrival gaps vary at 0.04 roots/s. Run odd
seeds on GPU 3 and even seeds on GPU 2. Rotate 00/10/01/11 by seed and reset KV
before each cell. Each seed stays on a single A800. Use local Qwen3-4B-Instruct-2507,
vLLM 0.11.2, 4,096 blocks of 16 tokens and the same greedy one-token probe as before.

P sums prompt prefill excluding recorded answers. T averages root completion time
under replay with simulated tools. Record per-seed relative changes (11−01)/01 and
(10−00)/00, their sign counts, unweighted mean, and percentile 95% intervals from
10,000 whole-seed paired bootstrap samples (RNG 42). List every root's signed
contribution in tokens. Only a strictly positive lower bound for mean relative P
change supports an average reversal on these tasks. Include all seeds, including
ties. Probe timing measures prefill through the one-token probe, not agent replies.

## QA

Use 12 fresh comparison questions for prompt selection and budget calibration.
Reserve three disjoint batches of 12 other roots (arrival seeds 2001–2003) for
paired evaluation. Exclude the original 12 development questions from both.
Run full sessions and continuations separately. Compare original and one-example
prompts in 00 on the same calibration tasks. Select one common prompt using summed
untimed joint EM across the two calibration scenarios. Prefer the example on ties.
Set B for each scenario to the selected 00 first-answer latency P75 (nearest rank).
If the selected prompt scores zero joint EM for a scenario, withhold that scenario's
quality comparison. Diagnose title errors, malformed outputs, answer and support
mismatches separately. Even valid JSON may contain the wrong facts. Keep the first answers, strict title
matching and original joint exact-match rule. Do not map document IDs for scoring.

Run 00/10/01/11 crossed with single answer and at most one immediate review.
B starts at external arrival. A late first answer fails. A late review leaves
the first answer in force. Report Q (on-time joint successes over all arrivals),
review completion, corrections, regressions, extra generated tokens, and untimed
first-answer EM/F1 for answer, support and joint. Compare review-minus-single
Q gains for 11 against 00 and 01 on matched roots. Resample whole arrival batches
as pairs. With three batches, intervals are descriptive only.

## Timing

Record V1 first_token_ts minus queued_ts on the engine's monotonic clock.
Harness wait measures first nonempty step output minus scheduled readiness,
including time behind other requests. Separate initial reader calls, tool returns,
checkpoint starts, joins, restorations and reviews. Report median and nearest-rank
P95 by phase and count requests missing a first token. Keep root latency separate.
The first call of each QA reader uses root arrival as readiness. A resumed reader
starts in the checkpoint phase. Tool readiness uses the scheduled completion time,
including any time waiting for another generation to end. SWE first-token fields
time only the discarded probe. Report them as such.

## Reproduction

Run from the workspace root. The initial setup uses QA sampling seed 20261218,
calibration arrival seed 2000 and rate 0.1 roots/s. The 512-block pool resets for
each QA cell. Readers generate up to 128 tokens, join and review up to 256.
One example appears in the shared instructions. The join repeats the format
constraint and question. Review receives the same reports and the first answer
with a fixed verification request. Check time at token boundaries. On a late
review retain the original answer, charging the wait up to B. Drain late first
answers for diagnostic accuracy only. Q is meaningful only for evaluation cells.
The calibration P75 is derived after the measured cell, independently by scenario.

```bash
# Prepare once. Use a new output directory for another batch.
cope/.venv/bin/python -m cope.bench.prepare --qa-splits
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN
py=cope/.runtime/bin/python
dir=cope/runs/r1
$py -m cope.bench.live --workload swe --gpu 3 --seed 1001 1003 1005 1007 1009 --blocks 4096 --rate 0.04 --out "$dir/swe-3"
$py -m cope.bench.live --workload swe --gpu 2 --seed 1002 1004 1006 1008 1010 --blocks 4096 --rate 0.04 --out "$dir/swe-2"
$py -m cope.bench.quality --gpu 1 --out "$dir/qa"
$py -m cope.bench.r1_summary swe "$dir"
$py -m cope.bench.r1_summary qa "$dir"
```

The three GPU commands run independently. Each directory contains JSONL events
and per-cell scores. QA budgets and the selected prompt are saved in
`qa/budgets.json` before evaluation. Each summary requires completed paired
cells. Ignore the earlier pilot runs when calculating validation intervals.
