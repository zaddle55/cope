"""Paired SWE protection-window sensitivity, with prompt and reuse deltas by root."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .r1_summary import interval, paired_arrivals, read

FOCUS = ("pytest-dev__pytest-7571", "django__django-11734")


def by_root(events):
    totals = defaultdict(Counter)
    for e in events:
        if e["event"] == "request":
            # Recorded continuations may also be cached. Count only prompt hits.
            prompt = e["prompt_tok"]
            hit = min(prompt, e["cached_tok"])
            if prompt - hit != e["prompt_prefill_tok"]:
                raise ValueError("inconsistent prompt prefill")
            totals[e["root"]].update(prompt=prompt, hit=hit, prefill=prompt-hit,
                                     rewrites=int(bool(e["selected"])), calls=1)
    return totals


def swe(folder):
    waits = None
    changes = defaultdict(list)
    contributions = defaultdict(Counter)
    for seed in range(1001, 1011):
        gpu = 2 + seed % 2
        run = folder/f"swe-{gpu}"/str(seed)
        scores = read(run/"scores.jsonl")
        cells = {(s["group"], s["protection_s"]): s for s in scores}
        if len(scores) != 4 or set(cells) != {(g, h) for g in ("10", "11") for h in (3, 12)}:
            raise ValueError(f"incomplete SWE seed {seed}")
        roots = None
        totals = {}
        for (group, horizon), score in cells.items():
            rows = read(run/f"{group}-h{horizon}.jsonl")
            c = rows[0]
            if (c["gpu"], c["seed"], c["group"], c["tool_seed"], c["blocks"], c["rate"],
                    c["reserve_s"], c["protection_s"]) != (gpu, seed, group, 1000, 4096, .04,
                                                          3, horizon):
                raise ValueError(f"SWE condition mismatch in {run}")
            roots = paired_arrivals(rows, roots)
            sample = {(r["branch"], r["turn"]): r["wait_s"] for r in rows if r["event"] == "tool"}
            if len(sample) != 603 or waits is not None and sample != waits:
                raise ValueError("changed tool waits")
            waits = sample
            per_root = by_root(rows)
            if (set(per_root) != set(roots) or not set(FOCUS).issubset(roots)
                    or sum(v["calls"] for v in per_root.values()) != 615
                    or score["recorded_tok"] != 91198
                    or sum(v["prefill"] for v in per_root.values()) != score["prompt_prefill_tok"]):
                raise ValueError("unmatched SWE tasks or token accounting")
            totals[group, horizon] = per_root

        for group in ("10", "11"):
            for metric in ("prompt_prefill_tok", "mean_trace_s"):
                delta = cells[group, 12][metric]/cells[group, 3][metric] - 1
                changes[group, metric].append(delta)
                print(seed, group, metric, delta)
            for root in roots:
                diff = totals[group, 12][root].copy()
                diff.subtract(totals[group, 3][root])
                contributions[group, root].update(diff)
                if root in FOCUS:
                    print(seed, group, root, "12s minus 3s", dict(diff))
    for key, values in changes.items():
        print(*key, interval(values))
    for key, totals in sorted(contributions.items()):
        print(*key, "total 12s minus 3s", dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    swe(parser.parse_args().folder)
