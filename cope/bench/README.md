# COPE experiments

See [GPU experiments](REVISION.md) for the R2 horizon pairs and calibration, and the R1 comparison.

Run from the repository root. The CPU environment under `cope/.venv` uses Python 3.11,
numpy 2.2.6, pyarrow 19.0.1, tokenizers 0.22.1 and pytest 8.4.2. The default tokenizer
and live model directory is `work/models/Qwen3-4B-Instruct-2507`. Choose a fresh run
directory each time. Data, environments and run outputs stay local.

## Development inputs and paired replay

```bash
py=cope/.venv/bin/python
$py -m cope.bench.prepare --count 12 --seed 42
$py -m cope.bench.run --workload swe --rate 0.04 --blocks 4096 --out cope/runs/dev-swe
$py -m cope.bench.run --workload hotpot --rate 1 --blocks 224 --out cope/runs/dev-hotpot
$py -m cope.bench.paired cope/runs/dev-swe cope/runs/dev-hotpot
$py -m pytest -q cope/tests cope/bench
```

- `prepare` caches raw inputs in `cope/data/raw` and writes selected tasks in
  `cope/data/dev`. Reusing the default output replaces the dev selection.
  [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified)
  issue IDs select [public mini-SWE-agent messages](https://github.com/SWE-bench/experiments/tree/main/evaluation/verified/20250803_mini-v1.0.0_qwen2-5-coder-32b-instruct).
  Replay reads the recorded dialogue without executing its commands. Gold patches and
  evaluation tests are excluded from selected inputs.
  [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) uses comparison
  questions from distractor validation. The two readers receive alternating documents,
  five each. The answer and supporting sentences live in a separate labels file.
- Each of seeds 1000, 1001 and 1002 fixes root order and exponential gaps
  (`--rate` in roots/s). Tool waits use per-turn random streams. Each cell starts with
  an empty pool of 16-token blocks. The first bit enables Harness intent for eviction
  and bounded admission delay. The second enables Engine feedback for history choice.
  All four cells protect the reusable prefix, including blind submissions.
- Each `SEED-GROUP.jsonl` records the decisions and root timings. `replay.csv` aggregates
  calls, tokens, evictions, capacity and simulated time. `paired` checks matching inputs,
  accounting and event order. These development settings exercise the code. They are
  uncalibrated. SWE completions stay fixed after edits and QA completions are placeholders.
  Replay cannot measure quality, actual recovery, GPU latency or throughput.

## GPU experiments

Use an idle GPU and an isolated vLLM 0.11.2 environment with transformers 4.57.3 and
the same data libraries. Example rates and deadlines are for development only.

```bash
py=cope/.runtime/bin/python
export HF_HUB_OFFLINE=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES="" $py -m unittest cope.bench.test_v1
$py -m cope.bench.live --gpu 0 --workload swe --blocks 4096 --rate 0.04 --out cope/runs/swe-gpu
$py -m cope.bench.live --gpu 0 --blocks 512 --rate 0.1 --deadline 180 --out cope/runs/qa-live
$py -m cope.bench.live --gpu 0 --blocks 512 --rate 0.1 --deadline 180 --continuation --out cope/runs/qa-resume
```

The adapter uses private in-process V1 APIs for one dense KV group. It reorders free
blocks between synchronous calls. Before measuring, two warm-up calls check that
lookup predicts the actual prefix hit. The in-process KV event publisher counts full
blocks stored and evicted per request. Resident counts include idle cached blocks.
For each seed the four cells share the same root arrivals. The runner checks arrival times,
turn coverage, timing, input token balance and KV block balance before appending a score.
`service_s` sums wall time inside synchronous generate calls, including host overhead.
`peak_cached_blocks` is sampled at request completion and excludes partial blocks.
Tool waits are simulated for both workloads.

### SWE fixed traces

The policy sees only the current prompt when selecting a history. The runner then appends the
recorded assistant response as input, requests one probe token and discards it. This builds real
KV for the next turn. No recorded shell commands run. `prompt_prefill_tok` counts uncached
prompt tokens, while `prefill_tok` includes uncached recorded responses. Compare the former
across groups, confirming the same `recorded_tok` and call count. The model context limit
is the longest unedited trajectory plus one probe token, rounded up to a 16-token block.
`mean_trace_s` and `p90_trace_s` include queue and simulated tool delays. They exclude
autoregressive generation of the recorded responses. This experiment cannot assess patches,
live agent completion times or CRR.

### HotpotQA generation

Each turn may request
one restoration of an earlier record from the same reader. A root passes if the final
JSON has both the normalized answer and the exact supporting sentence set.
`scores.jsonl` keeps the four groups separate. Goodput counts on-time successes per
minute from first arrival through last deadline. Late jobs drain and count as misses.

With `--continuation`, generate two documents' worth of notes per reader once before
timing. Reuse those histories, source records and remaining read budgets in memory
across all four cells. Reset the prefix cache before each cell. CRR counts on-time
successes divided by all selected roots. A missing root invalidates the run.
Keep continuation and from-start results separate.
