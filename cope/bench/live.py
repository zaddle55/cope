"""HotpotQA generation or SWE trace prefill with real V1 cache events and simulated tools."""
from __future__ import annotations

import argparse
import fcntl
import heapq
import json
import math
import random
import re
import time
from dataclasses import asdict
from itertools import count
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from cope.kv import blocks_for_tok
from cope.policy.engine import BranchForecast, reserve_blocks
from cope.policy.harness import CostModel, HarnessConfig, choose_history
from cope.protocol import Intent, ResourceFeedback

from .citations import citation_prompt
from .prepare import DATA
from .run import GROUPS, TOOL_S, Turn, arrivals, eligible, replace, tokens
from .v1 import Runtime
from .workloads import MODEL, Piece, Step, assistant, completion, correct, load_tasks, message


def prepare_turn(runtime, turn, feedback, branch, clock):
    limit = 256 if turn.child == -1 else 128
    original = tokens(turn.history+turn.step.inputs)
    _, hit = runtime.lookup(original)
    b = max(0, runtime.pool.get_num_free_blocks()-hit//16-reserve(runtime, clock()))
    state = (ResourceFeedback(branch, turn.index, hit, b, clock()+0.5)
             if feedback and turn.index else None)
    policy = HarnessConfig(16, limit, CostModel(0.0002, 0.002), 0.90)
    candidate = choose_history(len(original), eligible(turn.history), state, policy).candidate
    # Protect the prefix at submission. Later queue churn can change actual hits.
    rejected = candidate.first_diff_tok < hit or (state is not None and clock()>state.valid_until_s)
    chosen = () if rejected else candidate.replaced
    past = replace(turn.history, chosen)
    active = past + turn.step.inputs
    return active, limit, hit, state, chosen, rejected


def restore_input(turn, active, text):
    restore = re.fullmatch(r"RESTORE\s+(doc\d+)", text.strip())
    if not restore:
        return None
    handle = restore.group(1)
    # Access is limited to already seen records within this child and root.
    earlier = turn.task.paths[turn.child][:turn.index] if turn.child >= 0 else ()
    source = next((p for step in earlier for p in step.inputs if p.handle == handle), None)
    if source is None or source in active:
        return None
    stub = Piece(source.short)
    if stub not in active:
        return None
    return handle, tuple(Piece(source.tokens) if p == stub else p for p in active)


def ask(runtime, tok, turn, feedback, branch, clock, log, ready, phase, due=None):
    """Run one turn. A short record can be restored from this branch's originals."""
    trace = turn.task.join is None
    active, limit, hit, state, chosen, rejected = prepare_turn(runtime, turn, feedback, branch, clock)
    attempts = 0
    while True:
        prompt = tokens(active)
        # The recorded answer is never visible to the policy. Prefill the fixed
        # continuation only after selecting history. Discard the single probe token.
        recorded = turn.step.output if trace else ()
        ids = prompt + recorded
        if attempts:
            phase, ready = "restore", clock()
        started = clock()
        origin = time.monotonic()
        kwargs = {} if due is None else {"stop_at": origin + due - started}
        text, cached, n = runtime.generate(ids, 1 if trace else limit, **kwargs)
        finished = clock()
        if not attempts and cached < hit:
            raise RuntimeError(f"{branch} expected at least {hit} prefix tokens, got {cached}")
        log(dict(event="request", root=turn.task.key, branch=branch, turn=turn.index,
                 start_s=started, finish_s=finished, input_tok=len(ids), output_tok=n,
                 phase=phase, ready_s=ready, queue_s=started-ready,
                 engine_first_s=runtime.ttft_s,
                 ready_to_first_s=(None if runtime.received_at is None else
                                   started-ready+(runtime.received_at-origin)),
                 prompt_tok=len(prompt), recorded_tok=len(recorded),
                 prompt_prefill_tok=max(0, len(prompt)-cached),
                 prefill_tok=len(ids)-cached, cached_tok=cached, original_hit_tok=hit,
                 stored_n=runtime.events.stored, evicted_n=runtime.events.evicted,
                 resident_n=runtime.events.resident,
                 attempt=attempts, selected=chosen if not attempts else (),
                 feedback=asdict(state) if state and not attempts else None, rejected=rejected))
        if trace:
            return active + (Piece(recorded),), None
        restored = None if attempts else restore_input(turn, active, text)
        if restored is None:
            break
        handle, active = restored
        attempts += 1
        log(dict(event="restore", branch=branch, handle=handle, at_s=clock()))
    return active + (Piece(completion(tok, text)),), text


RESERVE_S = 3.0


def reserve(runtime, now):
    forecasts = {k: BranchForecast.from_intent(v[0]) for k, v in runtime.waiting.items()}
    return reserve_blocks(forecasts, dict.fromkeys(forecasts, 8), now, RESERVE_S)


def checkpoints(runtime, tok, tasks):
    """Store the two readers' exact histories after two documents each, before policy use."""
    starts = {}
    for task in tasks:
        turns = []
        for child, path in enumerate(task.paths):
            past = task.common
            for step in path[:2]:
                prompt = past + step.inputs
                text, _, _ = runtime.generate(tokens(prompt), 128)
                past = prompt + (Piece(completion(tok, text)),)
            turns.append(Turn(task, child, 2, past, path[2]))
        starts[task.key] = tuple(turns)
    return starts


def session(runtime, tok, tasks, group, seed, rate, log, read_delay_s=0.5, starts=None,
            review_budget=None, protection_s=3, review_docs=None):
    h2e, e2h = [x == "1" for x in group]
    roots = {}
    notes = {}
    queue = []
    serial = count()

    def push(at, turn):
        heapq.heappush(queue, (at, next(serial), turn))

    for at, task in arrivals(tasks, seed, rate):
        roots[task.key] = at
        notes[task.key] = {}
        if starts is None:
            push(at, Turn(task, 0, 0, task.common, task.paths[0][0]))
        else:
            for turn in starts[task.key]:
                push(at, turn)

    start = time.perf_counter()
    def clock():
        return time.perf_counter() - start

    tool_seed = 1000 if tasks[0].join is None else seed
    while queue:
        at, _, turn = heapq.heappop(queue)
        if (delay := at-clock()) > 0:
            time.sleep(delay)
        task = turn.task
        branch = f"{task.key}/{turn.child}"
        runtime.waiting.pop(branch, None)
        if turn.index == 0 and turn.child == 0:
            need = blocks_for_tok(len(tokens(turn.history+turn.step.inputs))+128, 16)
            if (h2e and not turn.deferred and runtime.waiting and
                    need+reserve(runtime, clock()) > runtime.pool.get_num_free_blocks()):
                log(dict(event="defer", root=task.key, at_s=clock()))
                push(clock()+RESERVE_S, Turn(task, 0, 0, task.common, turn.step, True))
                continue
            for child, path in enumerate(task.paths[1:], 1):
                push(clock(), Turn(task, child, 0, task.common, path[0]))
        if h2e and runtime.waiting:
            now = clock()
            moved = runtime.prioritize(now, protection_s)
            log(dict(event="promotion", branch=branch, blocks_n=moved, at_s=now))
        phase = ("join" if turn.child == -1 else
                 "checkpoint" if starts is not None and turn.index == 2 else
                 "first" if not turn.index else "tool")
        ready = roots[task.key] if phase in ("first", "checkpoint") else at
        past, text = ask(runtime, tok, turn, e2h, branch, clock, log, ready, phase)
        if turn.child == -1:
            arrival = roots[task.key]
            first = clock()
            job = dict(event="job", root=task.key, arrival_s=arrival,
                       first_s=first, first_prediction=text, finish_s=first, prediction=text)
            if review_budget is not None and first < arrival + review_budget:
                if review_docs is None:
                    instruction = ("Check your answer and each supporting sentence "
                                   "against both reports. Correct errors if needed. Return only "
                                   "the same JSON format with the shortest complete answer, exact "
                                   "titles and zero-based sentence numbers.")
                else:
                    instruction, counts = citation_prompt(text, review_docs[task.key])
                    log(dict(event="citations", root=task.key, **counts))
                verify = message(tok, "user", instruction)
                step = Step((verify, assistant(tok)), (), "review")
                review = Turn(task, -1, 1, past, step)
                _, revised = ask(runtime, tok, review, False, branch, clock, log, first,
                                 "review", arrival + review_budget)
                done = clock()
                job.update(review_finish_s=done, review_prediction=revised)
                if done <= arrival + review_budget:
                    job.update(finish_s=done, prediction=revised)
                else:
                    job.update(finish_s=arrival + review_budget)
            log(job)
            continue
        path = task.paths[turn.child]
        index = turn.index+1
        if index < len(path):
            now = clock()
            delay_s = read_delay_s if task.join else TOOL_S[turn.step.tool_kind]
            if h2e:
                remaining = len(path)-index if task.join else 1.0
                intent = Intent(branch, index, eligible(past), now+delay_s*0.5,
                                now+delay_s*1.5, remaining, now)
                runtime.waiting[branch] = intent, tokens(past)
                log(dict(event="intent", **asdict(intent)))
            rng = random.Random(f"{tool_seed}/{branch}/{turn.index}")
            wait = delay_s*rng.lognormvariate(0, 0.5)
            log(dict(event="tool", branch=branch, turn=turn.index, wait_s=wait, ready_s=now+wait))
            push(now+wait,
                 Turn(task, turn.child, index, past, path[index]))
        elif task.join is None:
            log(dict(event="job", root=task.key, arrival_s=roots[task.key], finish_s=clock()))
        else:
            notes[task.key][turn.child] = text
            if len(notes[task.key]) == len(task.paths):
                reports = tuple(message(tok, "user", notes[task.key][i]) for i in range(2))
                push(clock(), Turn(task, -1, 0, task.common+reports, task.join))


def gpu_metrics(events, tasks, seed, rate, blocks, continuation):
    """Check the planned root and turn sets before aggregating any device data."""
    roots = {task.key: at for at, task in arrivals(tasks, seed, rate)}
    expected = {(task.key, f"{task.key}/{child}", i)
                for task in tasks for child, path in enumerate(task.paths)
                for i in range(2 if continuation else 0, len(path))}
    expected.update((task.key, f"{task.key}/-1", 0) for task in tasks if task.join)
    jobs = [e for e in events if e["event"] == "job"]
    requests = [e for e in events if e["event"] == "request"]
    if len(jobs) != len(roots) or {j["root"]: j["arrival_s"] for j in jobs} != roots:
        raise ValueError("incomplete or unpaired arrivals")
    resident = 0
    last_end = 0
    last_key = None
    for r in requests:
        key = r["root"], r["branch"], r["turn"]
        if r["phase"] == "review":
            if r["turn"] != 1 or r["attempt"] or not tasks[0].join:
                raise ValueError("unexpected review")
            last_key = None
        elif r["attempt"] == 0:
            if key not in expected:
                raise ValueError(f"duplicate or unexpected turn {key}")
            expected.remove(key)
            last_key = key
        elif r["attempt"] != 1 or last_key != key or not tasks[0].join:
            raise ValueError(f"invalid restore attempt {key}")
        else:
            last_key = None
        resident += r["stored_n"] - r["evicted_n"]
        if not (0 <= resident == r["resident_n"] < blocks
                and roots[key[0]] <= r["start_s"] <= r["finish_s"]
                and r["start_s"] >= last_end
                and 0 <= r["cached_tok"] <= r["input_tok"]
                and r["input_tok"] == r["prefill_tok"] + r["cached_tok"]
                and r["input_tok"] == r["prompt_tok"] + r["recorded_tok"]
                and r["prompt_prefill_tok"] == max(0, r["prompt_tok"]-r["cached_tok"])):
            raise ValueError(f"invalid request accounting {key}")
        last_end = r["finish_s"]
    if expected:
        raise ValueError(f"missing {len(expected)} turns")
    latencies = [j["finish_s"]-j["arrival_s"] for j in jobs]
    stats = dict(jobs_n=len(jobs), calls_n=len(requests),
                 rewrites_n=sum(bool(r["selected"]) for r in requests),
                 deferred_n=sum(e["event"] == "defer" for e in events),
                 restores_n=sum(e["event"] == "restore" for e in events),
                 service_s=sum(r["finish_s"]-r["start_s"] for r in requests),
                 peak_cached_blocks=max(r["resident_n"] for r in requests))
    for field in ("input_tok", "prompt_tok", "recorded_tok", "prompt_prefill_tok",
                  "output_tok", "prefill_tok", "cached_tok", "stored_n", "evicted_n"):
        stats[field] = sum(r[field] for r in requests)
    stats["no_first_n"] = sum(r["engine_first_s"] is None for r in requests)
    for phase in sorted({r["phase"] for r in requests}):
        rows = [r for r in requests if r["phase"] == phase]
        for field in ("engine_first_s", "ready_to_first_s", "queue_s"):
            values = sorted(r[field] for r in rows if r[field] is not None)
            if values:
                stats[f"{phase}_{field}_p50"] = median(values)
                stats[f"{phase}_{field}_p95"] = values[math.ceil(.95*len(values))-1]
    if not tasks[0].join:
        stats.update(mean_trace_s=sum(latencies)/len(jobs),
                     p90_trace_s=sorted(latencies)[math.ceil(0.9*len(jobs))-1])
    return stats


def score(events: list[dict], labels: dict, deadline_s: float, continuation=False) -> dict:
    if deadline_s <= 0 or not labels:
        raise ValueError("need positive deadline and tasks")
    jobs = [r for r in events if r["event"] == "job"]
    if len(jobs) != len(labels) or {r["root"] for r in jobs} != set(labels):
        raise ValueError("missing, duplicate, or unexpected root")
    latencies = [r["finish_s"]-r["arrival_s"] for r in jobs]
    passed = [correct(r["prediction"], labels[r["root"]]) for r in jobs]
    on_time = sum(ok and t <= deadline_s for ok, t in zip(passed, latencies))
    window = max(r["arrival_s"] for r in jobs) + deadline_s
    stats = dict(passed_n=sum(passed), on_time_n=on_time,
                 timeout_n=sum(t > deadline_s for t in latencies))
    if continuation:
        stats.update(crr=on_time/len(labels), mean_continuation_s=sum(latencies)/len(jobs))
    else:
        stats.update(mean_jct_s=sum(latencies)/len(jobs), p50_jct_s=median(latencies),
                     p90_jct_s=sorted(latencies)[math.ceil(0.9*len(jobs))-1],
                     goodput_per_min=60*on_time/window)
    return stats


def horizon_pairs(seed):
    """Alternate the first policy and counterbalance paired runs on each device."""
    groups = ("10", "11") if seed % 4 in (1, 2) else ("11", "10")
    for i, group in enumerate(groups):
        order = (3, 12) if (seed+i) % 2 else (12, 3)
        for horizon in order:
            yield group, horizon


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA / "dev")
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--seed", type=int, nargs="+", default=[1000])
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--deadline", type=float)
    p.add_argument("--workload", choices=("hotpot", "swe"), default="hotpot")
    p.add_argument("--blocks", type=int, default=512)
    p.add_argument("--paired-horizons", action="store_true",
                   help="SWE sensitivity run with paired 3 s and 12 s H2E protection")
    p.add_argument("--continuation", action="store_true",
                   help="resume from shared two-document checkpoints with a cold KV pool")
    args = p.parse_args()
    trace = args.workload == "swe"
    if args.paired_horizons and not trace:
        p.error("--paired-horizons requires SWE")
    if len(set(args.seed)) != len(args.seed):
        p.error("each arrival seed may only appear once")
    if trace and (args.continuation or args.deadline is not None):
        p.error("SWE fixed replay has no continuation or quality deadline")
    if not trace and (not args.deadline or not math.isfinite(args.deadline) or args.deadline < 0):
        p.error("HotpotQA requires a positive deadline")
    if args.rate <= 0 or not math.isfinite(args.rate):
        p.error("rate must be finite and positive")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tasks = load_tasks(args.data, args.workload, tok)
    max_len = 4096
    if trace:
        longest = max(sum(len(tokens(step.inputs))+len(step.output) for step in task.paths[0])
                      for task in tasks)
        max_len = 16*blocks_for_tok(longest+1, 16)
    (DATA.parent / "runs").mkdir(exist_ok=True)
    with (DATA.parent / "runs" / f"gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.out.exists():
            p.error("output directory already exists")
        runtime = Runtime(args.model, args.gpu, args.blocks, max_len)
        probe = tokens(tasks[0].paths[0][0].inputs if trace else tasks[0].common)[:128]
        runtime.generate(probe, 4)
        _, hit = runtime.lookup(probe)
        _, actual, _ = runtime.generate(probe, 4)
        if hit != (len(probe)-1)//16*16 or hit != actual or not runtime.events.resident:
            raise RuntimeError("prefix lookup, V1 reuse or KV event probe failed")
        starts = checkpoints(runtime, tok, tasks) if args.continuation else None
        args.out.mkdir(parents=True, exist_ok=False)
        for seed in args.seed:
            folder = args.out / str(seed) if len(args.seed) > 1 else args.out
            folder.mkdir(exist_ok=True)
            cells = (horizon_pairs(seed) if args.paired_horizons else
                     ((GROUPS[(seed+i) % 4], 3) for i in range(4)))
            for group, protection_s in cells:
                cell = f"{group}-h{protection_s}" if args.paired_horizons else group
                if runtime.waiting or not runtime.core.scheduler.reset_prefix_cache():
                    raise RuntimeError("failed to reset prefix cache")
                events = []
                with (folder / f"{cell}.jsonl").open("x") as out:
                    def log(row):
                        print(json.dumps(row), file=out, flush=True)
                        events.append(row)
                    log(dict(event="config", group=group, gpu=args.gpu, seed=seed,
                             rate=args.rate, deadline_s=args.deadline, blocks=args.blocks,
                             model=str(args.model), workload=args.workload, max_len=max_len,
                             mode="recorded_prefill" if trace else "generation",
                             tools="simulated", tool_seed=1000 if trace else seed,
                             protection_s=protection_s, reserve_s=RESERVE_S,
                             continuation=args.continuation))
                    session(runtime, tok, tasks, group, seed, args.rate, log, starts=starts,
                            protection_s=protection_s)
                metrics = gpu_metrics(events, tasks, seed, args.rate, args.blocks, args.continuation)
                if not trace:
                    labels = {item["id"]: item for item in
                              map(json.loads, (args.data / "labels.jsonl").read_text().splitlines())}
                    metrics.update(score(events, labels, args.deadline, args.continuation))
                with (folder / "scores.jsonl").open("a") as dest:
                    print(json.dumps(dict(group=group, seed=seed, workload=args.workload,
                                          protection_s=protection_s, reserve_s=RESERVE_S,
                                          continuation=args.continuation, **metrics)), file=dest)
                print(cell, metrics)


if __name__ == "__main__":
    main()
