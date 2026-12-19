"""Compare paired R4 high-load runs with fixed n-gram draft lengths."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .interaction_inputs import SEEDS
from .r1_summary import paired_arrivals, read
from .r4_summary import speed


def summarize(folder, lengths):
    if len(set(lengths)) < 2 or len(set(lengths)) != len(lengths):
        raise ValueError("supply at least two distinct draft lengths")
    scores = defaultdict(list)
    steps = defaultdict(list)
    queues = defaultdict(list)
    paired = defaultdict(list)
    settings = set()
    for seed in SEEDS:
        arrivals = None
        requests = {}
        for k in lengths:
            path = folder / f"k{k}" / f"{seed}.jsonl"
            rows = read(path)
            cfg, score = rows[0], rows[-1]
            if (cfg["draft_len"], cfg["seed"], cfg["cap"], cfg["mode"], cfg["group"],
                    score["event"]) != (k, seed, 4, "ngram", "11", "score"):
                raise ValueError(f"unexpected configuration or incomplete run: {path}")
            settings.add(tuple(cfg[key] for key in (
                "gpu_uuid", "model", "blocks", "rate", "deadline_s")))
            arrivals = paired_arrivals(rows, arrivals)
            scores[k].append(score)
            steps[k].extend(r for r in rows if r["event"] == "step")
            requests[k] = {}
            for row in rows:
                if row["event"] != "request":
                    continue
                if row["engine_queue_s"] is not None:
                    queues[k].append(row["engine_queue_s"])
                s = row["stats"]
                if (s["k"] != k or sum(s["proposed_by_pos"]) != s["proposed"]
                        or sum(s["accepted_by_pos"]) != s["accepted"]
                        or not all(0 <= d <= a <= p for d, a, p in zip(
                            s["delivered_by_pos"], s["accepted_by_pos"],
                            s["proposed_by_pos"], strict=True))):
                    raise ValueError(f"inconsistent draft statistics in {path}")
                if row["aborted"] or row["output_tok"] <= 1 or row["post_s"] is None:
                    continue
                key = row["branch"], row["turn"], row["phase"]
                if key in requests[k]:
                    raise ValueError(f"duplicate request {key} in {path}")
                requests[k][key] = row
        common = set.intersection(*(set(requests[k]) for k in lengths))
        for key in sorted(common):
            for k in lengths:
                paired[key[2], k].append(requests[k][key])

    if len(settings) != 1:
        raise ValueError("device, model, cache, rate or deadline differs across runs")
    for k in lengths:
        batch = [s["batch_n"] for s in steps[k]]
        successes = sum(s["success_n"] for s in scores[k])
        print("k", k, "JCT_s", [s["mean_delivery_s"] for s in scores[k]],
              "mean_s", mean(s["mean_delivery_s"] for s in scores[k]),
              "goodput/min", 60 * successes / sum(s["window_s"] for s in scores[k]),
              "success_n", successes, "step_ms", 1000 * mean(s["elapsed_s"] for s in steps[k]),
              "scheduled_queue_ms", 1000 * mean(queues[k]),
              "batch_mean/max", mean(batch), max(batch))
    for (phase, k), group in sorted(paired.items()):
        positions = {}
        for field in ("proposed_by_pos", "accepted_by_pos", "delivered_by_pos"):
            counts = [r["stats"][field] for r in group]
            if any(len(c) != k for c in counts):
                raise ValueError(f"wrong number of draft positions for {phase}, k={k}")
            positions[field] = list(map(sum, zip(*counts, strict=True)))
        print(phase, "k", k, "paired_n", len(group), "ms/post", speed(group),
              "preemptions", sum(r["preemptions"] for r in group), positions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=(1, 3, 5))
    args = parser.parse_args()
    summarize(args.folder, args.lengths)
