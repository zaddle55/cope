"""Serial interaction logs. Write per-root time budgets or phase means as CSV."""
import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .interaction_inputs import SEEDS
from .r1_summary import paired_arrivals, read


def split_call(r):
    queue = r["queue_s"]
    first = r["ready_to_first_s"] - queue
    after = r["finish_s"] - r["start_s"] - first
    if min(queue, first, after) < -1e-7:
        raise ValueError(f"inconsistent timestamps at {r['branch']} turn {r['turn']}")
    return queue, first, after


def budget(job, calls, waits):
    # Count only the reader gating the join. Both readers are ready at arrival.
    readers = [r for r in calls if not r["branch"].endswith("/-1")]
    last = max(readers, key=lambda r: r["finish_s"])["branch"]
    join, = [r for r in calls if r["phase"] == "join"]
    path = [r for r in readers if r["branch"] == last] + [join]
    end = job["finish_s"]
    parts = dict(queue_s=0., submit_first_s=0., generation_s=0., tool_s=0.,
                 restore_s=0., review_s=end-job["first_s"], orchestration_s=0.)
    prev = job["arrival_s"]
    for r in path:
        wait = waits[last, r["turn"]-1] if r["phase"] == "tool" else 0.
        gap = r["ready_s"] - prev - wait
        if gap < -1e-7:
            raise ValueError(f"overlapping critical path at {job['root']}")
        parts["orchestration_s"] += gap
        parts["tool_s"] += wait
        if r["phase"] == "restore":
            parts["restore_s"] += r["finish_s"] - r["ready_s"]
        else:
            queue, first, after = split_call(r)
            parts["queue_s"] += queue
            parts["submit_first_s"] += first
            parts["generation_s"] += after
        prev = r["finish_s"]
    parts["orchestration_s"] += job["first_s"] - prev
    jct = end - job["arrival_s"]
    if min(parts.values()) < -1e-7 or not math.isclose(sum(parts.values()), jct, abs_tol=1e-7):
        raise ValueError(f"time budget mismatch at {job['root']}")
    return dict(root=job["root"], last_reader=last, jct_s=jct, **parts)


def analyze(folder, phases):
    totals = defaultdict(Counter)
    for scenario in ("full", "resume"):
        for seed in SEEDS:
            arrivals = None
            for mode in ("plain", "ngram"):
                for group in ("00", "11"):
                    rows = read(folder/"closed"/str(seed)/mode/scenario/f"{group}-A.jsonl")
                    arrivals = paired_arrivals(rows, arrivals)
                    waits = {(e["branch"], e["turn"]): e["wait_s"]
                             for e in rows if e["event"] == "tool"}
                    calls = defaultdict(list)
                    for r in rows:
                        if r["event"] != "request":
                            continue
                        calls[r["root"]].append(r)
                        if phases:
                            q, first, after = split_call(r)
                            totals[scenario, group, mode, r["phase"]].update(
                                n=1, queue=q, first=first, after=after,
                                post_tok=max(0, r["output_tok"]-1))
                    if not phases:
                        for job in rows:
                            if job["event"] == "job":
                                yield dict(scenario=scenario, seed=seed, group=group, mode=mode,
                                           **budget(job, calls[job["root"]], waits))
    for (scenario, group, mode, phase), t in sorted(totals.items()):
        n = t["n"]
        yield dict(scenario=scenario, group=group, mode=mode, phase=phase, calls=n,
                   mean_queue_ms=1000*t["queue"]/n, mean_submit_first_ms=1000*t["first"]/n,
                   mean_generation_ms=1000*t["after"]/n, post_tok=t["post_tok"],
                   ms_per_post_tok=1000*t["after"]/t["post_tok"] if t["post_tok"] else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--phases", action="store_true")
    args = parser.parse_args()
    records = list(analyze(args.folder, args.phases))
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0])
    writer.writeheader()
    writer.writerows(records)
