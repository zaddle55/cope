"""Compare paired draft lengths within each model and load."""
import argparse
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import mean

from .interaction_inputs import SEEDS
from .r1_summary import paired_arrivals, read


def p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1]


def summarize(out):
    base = out / "eval"
    arrivals, rates, models, waits = {}, {}, {}, {}
    settings = set()
    for model in ("4b", "8b"):
        levels = ["L", "H"]
        if model == "8b" and (base / model / "M").is_dir():
            levels.append("M")
        for level in levels:
            times, tails, correct = {}, {}, {}
            for k in ((0, 3, 5, 7) if level == "L" else (5, 7)):
                jobs, readers, queues, batches = {}, [], [], []
                counts = Counter()
                tails[k] = []
                for seed in SEEDS:
                    path = base / model / level / f"k{k}" / f"{seed}.jsonl"
                    rows = read(path)
                    cfg, score = rows[0], rows[-1]
                    if (cfg["seed"], cfg["draft_len"], cfg["group"], cfg["cap"],
                            cfg["blocks"], score["event"]) != (seed, k, "11", 4, 512, "score"):
                        raise ValueError(f"incomplete or unexpected run: {path}")
                    settings.add((cfg["gpu_uuid"], cfg["deadline_s"]))
                    if (len(settings) != 1 or rates.setdefault(level, cfg["rate"]) != cfg["rate"]
                            or models.setdefault(model, cfg["model"]) != cfg["model"]):
                        raise ValueError(f"unpaired settings: {path}")
                    key = level, seed
                    arrivals[key] = paired_arrivals(rows, arrivals.get(key))
                    tools = {(r["branch"], r["turn"]): r["wait_s"]
                             for r in rows if r["event"] == "tool"}
                    if len(tools) != 96 or waits.setdefault(seed, tools) != tools:
                        raise ValueError(f"unpaired tool waits: {path}")
                    for name in ("success_n", "fixed_n", "lost_n", "first_on_time_n",
                                 "review_complete_n", "window_s", "duration_s"):
                        counts[name] += score[name]
                    last = defaultdict(list)
                    for r in rows:
                        if r["event"] == "step":
                            batches.append(r["batch_n"])
                            if r["waiting_n"]:
                                counts["waiting_s"] += r["elapsed_s"]
                        if r["event"] != "request":
                            continue
                        if r["phase"] in ("first", "tool", "restore"):
                            last[r["root"]].append(r["finish_s"])
                        if r["engine_queue_s"] is not None:
                            queues.append(r["engine_queue_s"])
                        counts["preemptions"] += r["preemptions"]
                        if r["aborted"]:
                            continue
                        stats = r["stats"]
                        counts["tokens"] += max(0, r["output_tok"] - 1)
                        counts["steps"] += stats["decode_steps"]
                        for pos in range(6, k + 1):
                            for field in ("proposed_by_pos", "delivered_by_pos"):
                                counts[field, pos] += stats[field][pos - 1]
                    sample = []
                    for j in rows:
                        if j["event"] == "job":
                            root = j["root"]
                            readers.append(max(last[root]) - j["arrival_s"])
                            jobs[seed, root] = j["finish_s"] - j["arrival_s"]
                            sample.append(jobs[seed, root])
                    tails[k].append(p95(sample))
                times[k] = jobs
                correct[k] = counts["success_n"]
                net = counts["fixed_n"] - counts["lost_n"]
                delivery = {}
                for pos in (6, 7):
                    n = counts["proposed_by_pos", pos]
                    delivery[pos] = counts["delivered_by_pos", pos] / n if n else None
                print(model, level, "rate", rates[level], "k", k, "n", len(jobs),
                      "JCT_p95/mean_s", p95(jobs.values()), mean(jobs.values()),
                      "last_reader_p95/mean_s", p95(readers), mean(readers),
                      "queue_p95_s", p95(queues), "batch_mean/max", mean(batches), max(batches),
                      "queue_fraction", counts["waiting_s"] / counts["duration_s"],
                      "preemptions", counts["preemptions"],
                      "post_tokens/request_step", counts["tokens"] / counts["steps"],
                      "delivered/proposed", delivery, "first_on_time", counts["first_on_time_n"],
                      "first_correct_on_time", correct[k] - net, "reviews", counts["review_complete_n"],
                      "fixed/lost/net", counts["fixed_n"], counts["lost_n"], net,
                      "final_correct_on_time", correct[k], "goodput/min",
                      60 * correct[k] / counts["window_s"])
            delta = [b - a for a, b in zip(tails[5], tails[7], strict=True)]
            pairs = [times[7][key] - t for key, t in times[5].items()]
            winner = None
            for candidate, other, sign in ((7, 5, -1), (5, 7, 1)):
                if (p95(times[candidate].values()) <= .95 * p95(times[other].values())
                        and sum(sign * d > 0 for d in delta) >= 2
                        and correct[candidate] >= correct[other]):
                    winner = candidate
            print(model, level, "P95_s(k7-k5) by seed", delta,
                  "pooled", p95(times[7].values()) - p95(times[5].values()),
                  "k7 wins/ties/losses", sum(d < 0 for d in pairs), pairs.count(0),
                  sum(d > 0 for d in pairs), "winner", winner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    summarize(parser.parse_args().out)
