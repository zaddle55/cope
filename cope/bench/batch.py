"""R4 full HotpotQA arrivals, V1 queues and continuous batches."""
import argparse
import fcntl
import heapq
import json
import random
import time
from collections import defaultdict
from dataclasses import replace
from itertools import count
from pathlib import Path

from tokenizers import Tokenizer

from cope.kv import blocks_for_tok
from cope.protocol import Intent

from .citations import citation_prompt
from .interaction_inputs import INPUT, SEEDS
from .live import RESERVE_S, prepare_turn, reserve, restore_input
from .prepare import DATA
from .quality import grade
from .r1_summary import read
from .run import Turn, arrivals, eligible, tokens
from .v1 import NGRAM, Runtime
from .workloads import MODEL, Piece, Step, assistant, completion, load_tasks, message


def observe_batches(rt):
    """Use scheduled request IDs, including chunked prefill, not the queue depth."""
    scheduler = rt.core.scheduler
    schedule = scheduler.schedule
    steps = []

    def observed():
        result = schedule()
        steps.append(dict(event="step", batch_n=len(result.num_scheduled_tokens),
                          scheduled=result.num_scheduled_tokens.copy(),
                          waiting_n=len(scheduler.waiting)))
        return result

    scheduler.schedule = observed
    return steps


def count_delivered(positions, accepted, emitted):
    # Scheduler acceptance precedes EOS/max_tokens trimming. Only count the
    # accepted prefix that the engine actually returned in this step.
    for i in range(min(accepted, emitted)):
        positions[i] += 1


def run(rt, steps, tok, folder, data, seed, rate, cap, mode, budget, *, scan=False, model=MODEL, suffix=()):
    tasks = load_tasks(data, "hotpot", tok, example=True)
    docs = {}
    for r in read(data/"hotpot.jsonl"):
        c = r["context"]
        docs[r["id"]] = dict(zip(c["title"], c["sentences"], strict=True))
    dev = rate is None
    if rt.in_flight or rt.waiting or not rt.core.scheduler.reset_prefix_cache():
        raise RuntimeError("cache reset failed")
    rt.events.begin()
    steps.clear()
    ready, pending, jobs = [], {}, {}
    notes = defaultdict(dict)
    serial = count()
    rows = [dict(event="config", gpu=rt.gpu, gpu_uuid=rt.gpu_uuid, mode=mode, seed=seed, rate=rate, cap=cap,
                 group="00" if dev else "11", deadline_s=budget, blocks=512, model=str(model))]

    if scan:
        rows[0]["draft_len"] = rt.drafts.k
        delivered = {}
        thought_ids = {tok.token_to_id(t) for t in ("<think>", "</think>")}

    def push(at, turn, phase, restored=None):
        heapq.heappush(ready, (at, next(serial), turn, phase, restored))

    for at, task in arrivals(tasks, seed, rate or 1):
        at = 0. if dev else at
        jobs[task.key] = dict(event="job", root=task.key, arrival_s=at)
        push(at, Turn(task, 0, 0, task.common, task.paths[0][0]), "first")

    origin = time.monotonic()

    def clock():
        return time.monotonic()-origin

    def submit(at, turn, phase, restored):
        task = turn.task
        branch = f"{task.key}/{turn.child}"
        rt.waiting.pop(branch, None)
        original_step = turn.step
        if suffix and restored is None:
            turn = replace(turn, step=replace(original_step, inputs=original_step.inputs+suffix))
        if phase == "first" and turn.child == 0:
            need = blocks_for_tok(len(tokens(turn.history+turn.step.inputs))+128, 16)
            if (not dev and not turn.deferred and rt.waiting and
                    need+reserve(rt, clock()) > rt.pool.get_num_free_blocks()):
                rows.append(dict(event="defer", root=task.key, at_s=clock()))
                push(clock()+RESERVE_S, Turn(task, 0, 0, task.common, original_step, True), phase)
                return
            push(clock(), Turn(task, 1, 0, task.common, task.paths[1][0]), "first")
        if rt.waiting:
            rt.prioritize(clock(), 3.)
        if restored is None:
            active, limit, hit, state, chosen, rejected = prepare_turn(
                rt, turn, not dev and phase != "review", branch, clock)
        else:
            active, limit, state, chosen, rejected = restored, 128, None, (), False
            _, hit = rt.lookup(tokens(active))
        if suffix and active[-1] != suffix[-1]:
            raise RuntimeError("missing non-thinking generation prefix")
        ids = tokens(active)
        job = jobs[task.key]
        deadline = origin+job["arrival_s"]+budget if phase == "review" else None
        if deadline is not None and time.monotonic() >= deadline:
            job.update(review_finish_s=clock(), review_prediction="", finish_s=job["arrival_s"]+budget)
            return
        start = clock()
        gen = rt.submit(ids, limit, deadline=deadline)
        row = dict(event="request", root=task.key, branch=branch, turn=turn.index, phase=phase,
                   rid=gen.request_id, ready_s=job["arrival_s"] if phase=="first" else at,
                   submit_s=start, prompt_tok=len(ids), original_hit_tok=hit, selected=chosen,
                   budget_blocks=state.budget_blocks if state else None, rejected=rejected)
        if scan:
            delivered[gen.request_id] = [0]*rt.drafts.k
        pending[gen.request_id] = turn, active, row

    def finish(gen, end):
        turn, active, row = pending.pop(gen.request_id)
        phase, branch = row["phase"], row["branch"]
        task = turn.task
        job = jobs[task.key]
        metrics = gen.result.metrics if gen.result is not None else None
        scheduled = metrics.scheduled_ts if metrics and metrics.scheduled_ts else None
        row.update(finish_s=end, aborted=gen.aborted, output_tok=len(gen.output_ids),
                   cached_tok=gen.cached_tok, stats=gen.draft_stats, ttft_s=gen.ttft_s,
                   queued_s=metrics.queued_ts-origin if metrics else None,
                   scheduled_s=scheduled-origin if scheduled else None,
                   engine_queue_s=scheduled-metrics.queued_ts if scheduled else None,
                   first_s=gen.received_at-origin if gen.received_at else None,
                   post_s=end-(gen.received_at-origin) if gen.received_at else None)
        if scan:
            row["preemptions"] = gen.preemptions
            row["length_stop"] = bool(gen.result and gen.result.outputs[0].finish_reason == "length")
            row["thought_marker"] = not thought_ids.isdisjoint(gen.output_ids)
            row["stats"]["delivered_by_pos"] = delivered.pop(gen.request_id)
        rows.append(row)
        if phase == "review":
            due = job["arrival_s"]+budget
            job.update(review_finish_s=end, review_prediction=gen.text, finish_s=min(due, end))
            if end <= due and not gen.aborted:
                job["prediction"] = gen.text
            return
        if gen.aborted or gen.received_at is None:
            raise RuntimeError("missing first answer")
        if phase != "restore" and turn.child >= 0:
            restored = restore_input(turn, active, gen.text)
            if restored:
                push(end, turn, "restore", restored[1])
                return
        past = active + (Piece(completion(tok, gen.text)),)
        if phase == "join":
            job.update(first_s=end, first_prediction=gen.text, prediction=gen.text, finish_s=end)
            if not dev and end < job["arrival_s"]+budget:
                prompt, info = citation_prompt(gen.text, docs[task.key])
                step = Step((message(tok, "user", prompt), assistant(tok)), (), "review")
                rows.append(dict(event="citations", root=task.key, **info))
                push(end, Turn(task, -1, 1, past, step), "review")
            return
        path = task.paths[turn.child]
        index = turn.index+1
        if index < len(path):
            if not dev:
                intent = Intent(branch, index, eligible(past), end+.25, end+.75, len(path)-index, end)
                rt.waiting[branch] = intent, tokens(past)
            wait = .5*random.Random(f"{seed}/{branch}/{turn.index}").lognormvariate(0, .5)
            rows.append(dict(event="tool", branch=branch, turn=turn.index, wait_s=wait))
            push(end+wait, Turn(task, turn.child, index, past, path[index]), "tool")
        else:
            notes[task.key][turn.child] = gen.text
            if len(notes[task.key]) == 2:
                reports = tuple(message(tok, "user", notes[task.key][i]) for i in range(2))
                push(end, Turn(task, -1, 0, task.common+reports, task.join), "join")

    while ready or pending:
        if ready and not pending and (delay := ready[0][0]-clock()) > 0:
            time.sleep(delay)
        while ready and ready[0][0] <= clock():
            at, _, turn, phase, restored = heapq.heappop(ready)
            submit(at, turn, phase, restored)
        for gen in list(rt.in_flight.values()):
            if gen.deadline is not None and time.monotonic() >= gen.deadline:
                rt.abort(gen)
                finish(gen, clock())
        if not pending:
            continue
        if scan:
            before = [(gen, gen.drafts.accepted, gen.delivered) for gen in rt.in_flight.values()]
            tick = clock()
        completed = rt.step()
        now = clock()
        steps[-1]["end_s"] = now
        if scan:
            steps[-1]["elapsed_s"] = now-tick
            for gen, accepted, emitted in before:
                count_delivered(delivered[gen.request_id], gen.drafts.accepted-accepted,
                                gen.delivered-emitted)
        for gen in completed:
            finish(gen, now)

    labels = {q["id"]: q for q in read(data/"labels.jsonl")}
    score = grade(list(jobs.values()), labels, budget)
    window = max(j["arrival_s"] for j in jobs.values())+budget
    duration = max(j["finish_s"] for j in jobs.values())
    counts = [r["phase"] for r in rows if r["event"]=="request"]
    if (rt.waiting or rt.in_flight or len(jobs)!=12 or counts.count("first")!=24
            or counts.count("tool")!=96 or counts.count("join")!=12
            or max(s["batch_n"] for s in steps)>cap):
        raise RuntimeError("incomplete batch")
    score.update(event="score", window_s=window, goodput=60*score["success_n"]/window,
                 duration_s=duration, stored=rt.events.stored, evicted=rt.events.evicted)
    if scan:
        if delivered or (rt.drafts.k and not any(
                r["stats"]["proposed"] for r in rows if r["event"] == "request")):
            raise RuntimeError("incomplete draft accounting")
    with folder.open("x") as dest:
        for row in (*rows, *steps, *jobs.values(), score):
            print(json.dumps(row), file=dest)
    print("done", folder, "elapsed", duration, "joint", score["success_n"],
          "max batch", max(s["batch_n"] for s in steps), flush=True)
    return duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "plain", "ngram"))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--cap", type=int, choices=(1, 4), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--draft-len", type=int, choices=(1, 3, 5, 7),
                        help="R4 high-load scan on cap 4, using the existing dev reference")
    args = parser.parse_args()
    if args.draft_len and (args.mode != "ngram" or args.cap != 4):
        parser.error("--draft-len requires ngram and --cap 4")
    runs = DATA.parent/"runs"
    tok = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    budget = json.loads((runs/"r2/qa/budgets.json").read_text())["full"]
    with (runs/f"gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rt = Runtime(MODEL, args.gpu, 512, 4096, ngram=args.mode=="ngram",
                     max_num_seqs=args.cap, draft_len=args.draft_len or NGRAM["num_speculative_tokens"])
        rt.generate(tuple(tok.encode("Repeat this exact sentence. " * 12).ids), 32)
        steps = observe_batches(rt)
        if args.mode == "dev":
            duration = run(rt, steps, tok, args.out/"dev.jsonl", DATA/"r2/3001",
                           3001, None, args.cap, args.mode, budget)
            print("reference roots/s", 12/duration)
            return
        if args.draft_len:
            rate = .9*(12/read(runs/"r4/dev.jsonl")[-1]["duration_s"])
            folder = args.out/f"k{args.draft_len}"
            folder.mkdir(parents=True, exist_ok=True)
            for seed in args.seeds or SEEDS:
                run(rt, steps, tok, folder/f"{seed}.jsonl", INPUT/str(seed), seed,
                    rate, args.cap, args.mode, budget, scan=True)
            return
        ref = 12/read(args.out/"dev.jsonl")[-1]["duration_s"]
        for seed in args.seeds or SEEDS:
            folder = args.out/"cross"/str(args.cap)/args.mode/str(seed)
            folder.mkdir(parents=True)
            levels = [("low", .5*ref), ("high", .9*ref)]
            if (seed % 2 == 0) ^ (args.mode=="ngram"):
                levels.reverse()
            for label, rate in levels:
                run(rt, steps, tok, folder/f"{label}.jsonl", INPUT/str(seed), seed,
                    rate, args.cap, args.mode, budget)


if __name__ == "__main__":
    main()
