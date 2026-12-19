"""Paired open-loop root arrivals, closed-loop tool dependencies, virtual service."""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import random
from dataclasses import asdict, dataclass
from itertools import count
from pathlib import Path
from typing import Callable

from tokenizers import Tokenizer

from cope.kv import blocks_for_tok
from cope.policy.engine import admit
from cope.policy.harness import CostModel, HarnessConfig, choose_history
from cope.protocol import Intent, ResourceFeedback, Span

from .pool import Pool
from .prepare import DATA
from .workloads import MODEL, Piece, Step, Task, Tokens, load_tasks, message

GROUPS = ("00", "10", "01", "11")
# Scenario assumptions only; the public traces have no measured service times.
TOOL_S = {"test": 8.0, "shell": 1.5, "read": 0.5, "join": 0.0}


@dataclass(frozen=True)
class Config:
    blocks: int
    block: int = 16
    prefill_s: float = 0.0002
    decode_s: float = 0.015
    message_s: float = 0.001
    horizon_s: float = 3.0
    prior: float = 0.90
    output_reserve: int = 128

    def __post_init__(self):
        if (self.blocks <= 0 or self.block <= 0 or not 0 <= self.prior <= 1 or
                self.prefill_s <= 0 or self.decode_s <= 0 or self.message_s < 0):
            raise ValueError("invalid replay settings")


def tokens(pieces: tuple[Piece, ...]) -> Tokens:
    return tuple(t for p in pieces for t in p.tokens)


def eligible(history: tuple[Piece, ...]) -> tuple[Span, ...]:
    # Only past observations are in history. Keep enumeration bounded in long traces.
    spans = []
    offset = 0
    for p in history:
        if p.short:
            spans.append(Span(p.handle, offset, offset+len(p.tokens), len(p.short),
                              gen_s=0.003, restore_p_frac=0.1, restore_cost_s=0.2))
        offset += len(p.tokens)
    return tuple(spans[-6:])


def replace(history: tuple[Piece, ...], chosen: tuple[str, ...]) -> tuple[Piece, ...]:
    return tuple(Piece(p.short) if p.handle in chosen else p for p in history)


def arrivals(tasks: list[Task], seed: int, rate: float) -> list[tuple[float, Task]]:
    if rate <= 0 or not math.isfinite(rate):
        raise ValueError("rate must be finite and positive")
    rng = random.Random(seed)
    order = tasks.copy()
    rng.shuffle(order)
    at = 0.0
    result = []
    for task in order:
        result.append((at, task))
        at += rng.expovariate(rate)
    return result


@dataclass(frozen=True)
class Turn:
    task: Task
    child: int
    index: int
    history: tuple[Piece, ...]
    step: Step
    deferred: bool = False


def replay(schedule: list[tuple[float, Task]], group: str, cfg: Config, seed: int,
           tok: Tokenizer, log: Callable[[dict], None]) -> dict:
    if group not in GROUPS:
        raise ValueError(group)
    h2e, e2h = (flag == "1" for flag in group)
    pool = Pool(cfg.blocks, cfg.block, h2e, cfg.horizon_s)
    policy = HarnessConfig(cfg.block, cfg.output_reserve, CostModel(cfg.prefill_s, 0.002),
                           cfg.prior)
    clock = 0.0
    seq = count()
    queue = []
    roots = {}
    reports = {}
    durations = []
    counters = dict(input_tok=0, prefill_tok=0, rebuilt_tok=0, hit_tok=0,
                    evicted_n=0, rewrites_n=0, deferred_n=0, calls_n=0)
    occupied = 0.0
    peak = 0

    def push(at, turn):
        heapq.heappush(queue, (at, next(seq), turn))

    for at, task in schedule:
        roots[task.key] = at
        reports[task.key] = {}
        push(at, Turn(task, 0, 0, task.common, task.paths[0][0]))

    while queue:
        ready, _, turn = heapq.heappop(queue)
        task, step = turn.task, turn.step
        key = task.key
        branch = f"{key}/{turn.child}"
        first = turn.index == 0 and turn.child == 0
        now = max(clock, ready)
        history = turn.history
        original = tokens(history + step.inputs)
        needed = blocks_for_tok(len(original) + cfg.output_reserve, cfg.block)
        allowance = pool.budget(now, branch, blocks_for_tok(cfg.output_reserve, cfg.block))
        # A single bounded deferral per root. Older continuations can run first.
        if (first and h2e and not turn.deferred and pool.forecasts and
                not admit(needed, allowance, 0, 0, 0)):
            counters["deferred_n"] += 1
            log(dict(event="defer", root=key, at_s=now, budget_blocks=allowance))
            push(now + cfg.horizon_s, Turn(task, turn.child, turn.index, history, step, True))
            continue
        if first:
            for child, path in enumerate(task.paths[1:], 1):
                push(now, Turn(task, child, 0, task.common, path[0]))
        pool.forget(branch)
        boundary = pool.hit(original)
        is_return = turn.index > 0
        feedback = (ResourceFeedback(branch, turn.index, boundary,
                                     max(0, allowance-boundary//cfg.block), now+0.5)
                    if is_return and e2h else None)
        spans = eligible(history)
        choice = choose_history(len(original), spans, feedback, policy).candidate
        # Even a blind submission cannot invalidate a hit. It gets no second choice.
        rejected = choice.first_diff_tok < boundary
        chosen = () if rejected else choice.replaced
        edited = replace(history, chosen)
        prompt = tokens(edited + step.inputs)
        if prompt[:boundary] != original[:boundary]:
            raise RuntimeError("lost a reusable prefix")
        before_n = len(pool.used)
        stats = pool.serve(prompt, step.output, now)
        stats["input_tok"] = len(prompt)
        communication = cfg.message_s * (int(feedback is not None) + int(h2e and is_return))
        overhead = communication + sum(s.gen_s for s in spans if s.span_id in chosen)
        finish = (now + overhead + stats["prefill_tok"] * cfg.prefill_s
                  + len(step.output) * cfg.decode_s)
        occupied += (now-clock) * before_n
        occupied += (finish-now) * stats["peak_n"]
        peak = max(peak, stats["peak_n"])
        clock = finish
        counters["calls_n"] += 1
        counters["rewrites_n"] += int(bool(chosen))
        for name in counters.keys() & stats.keys():
            counters[name] += stats[name]
        log(dict(event="request", root=key, branch=branch, turn=turn.index,
                 ready_s=ready, start_s=now, finish_s=finish, original_tok=len(original),
                 output_tok=len(step.output), selected=list(chosen), rejected=rejected,
                 feedback=asdict(feedback) if feedback else None, overhead_s=overhead, **stats))
        if turn.child >= 0:
            path = task.paths[turn.child]
            if turn.index + 1 < len(path):
                past = edited + step.inputs + (Piece(step.output),)
                expected = TOOL_S[step.tool_kind]
                if h2e:
                    intent = Intent(branch, turn.index+1, eligible(past), clock+expected*0.5,
                                    clock+expected*1.5, 1.0, clock)
                    pool.waiting(intent, tokens(past))
                    log(dict(event="intent", **asdict(intent)))
                # Per-turn random numbers are independent of scheduling order.
                rng = random.Random(f"{seed}/{branch}/{turn.index}")
                delay = rng.lognormvariate(math.log(expected), 0.5)
                push(clock+delay, Turn(task, turn.child, turn.index+1, past, path[turn.index+1]))
                continue
            if task.join:
                reports[key][turn.child] = step.output
                if len(reports[key]) < len(task.paths):
                    continue
                notes = tuple(message(tok, "user", tok.decode(list(reports[key][i])))
                              for i in range(len(task.paths)))
                push(clock, Turn(task, -1, 0, task.common+notes, task.join))
                continue
        duration = finish - roots[key]
        durations.append(duration)
        log(dict(event="job", root=key, arrival_s=roots[key], finish_s=finish, jct_s=duration))
    if len(durations) != len(schedule) or peak > cfg.blocks:
        raise RuntimeError("incomplete or over capacity")
    return dict(group=group, seed=seed, jobs_n=len(durations), peak_blocks=peak,
                block_seconds=occupied, mean_jct_s=sum(durations)/len(durations),
                p90_jct_s=sorted(durations)[math.ceil(0.9*len(durations))-1], **counters)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA / "dev")
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workload", choices=["swe", "hotpot"], required=True)
    p.add_argument("--blocks", type=int, required=True)
    p.add_argument("--rate", type=float, required=True, help="root tasks per second")
    p.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    p.add_argument("--prior", type=float, default=0.9)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("duplicate seed")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tasks = load_tasks(args.data, args.workload, tok)
    cfg = Config(args.blocks, prior=args.prior)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "replay.csv").open("x") as summary:
        writer = None
        for seed in args.seeds:
            schedule = arrivals(tasks, seed, args.rate)
            for group in GROUPS:
                with (args.out / f"{seed}-{group}.jsonl").open("x") as events:
                    def log(row):
                        print(json.dumps(row), file=events)
                    log(dict(event="config", workload=args.workload, clock="simulated",
                             rate=args.rate, seed=seed, group=group, **asdict(cfg)))
                    result = replay(schedule, group, cfg, seed, tok, log)
                if writer is None:
                    writer = csv.DictWriter(summary, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
                summary.flush()
                print(seed, group, result["jobs_n"], result["prefill_tok"], flush=True)


if __name__ == "__main__":
    main()
