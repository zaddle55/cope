"""Paired continuation quality and full-session decoder crossover summaries."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .interaction_inputs import SEEDS
from .r1_summary import paired_arrivals, read

MODES = ("plain", "ngram")
FIELDS = ("first_on_time_n", "review_attempt_n", "review_complete_n",
          "fixed_n", "lost_n", "success_n")


def add(total, rows, score, arrivals, deadline):
    jobs = [r for r in rows if r["event"] == "job"]
    total.update({k: score[k] for k in FIELDS})
    total.update(n=len(jobs), window=max(arrivals.values())+deadline,
                 jct=sum(r["finish_s"]-r["arrival_s"] for r in jobs))


def report(label, t):
    print(label, {k: t[k] for k in FIELDS}, "n", t["n"], "Q", t["success_n"]/t["n"],
          "JCT", t["jct"]/t["n"], "goodput/min", 60*t["success_n"]/t["window"])


def review(folder):
    totals = defaultdict(Counter)
    for seed in SEEDS:
        arrivals, settings = None, set()
        for mode, base in zip(MODES, (folder/"plain-review", folder.parent/"r3/review")):
            path = base/str(seed)/"0.1"
            scores = read(path/"scores.jsonl")
            for arm in ("A", "C"):
                score, = [s for s in scores if s["arm"] == arm and s["group"] == "11"]
                rows = read(path/f"11-{arm}.jsonl")
                c = rows[0]
                if (c["mode"], c["arm"], c["seed"], c["group"]) != (mode, arm, seed, "11"):
                    raise ValueError(f"wrong review cell {path} {arm}")
                settings.add((c["gpu"], c["deadline_s"], c["rate"], c["model"], c["blocks"]))
                arrivals = paired_arrivals(rows, arrivals)
                add(totals[mode, arm], rows, score, arrivals, c["deadline_s"])
        if len(settings) != 1:
            raise ValueError(f"unpaired review settings {seed}")
    for key, t in totals.items():
        report(key, t)
    for k in FIELDS:
        plain, spec = (totals[m, "C"][k]-totals[m, "A"][k] for m in MODES)
        print(k, "C-A plain", plain, "ngram", spec, "interaction", spec-plain)


def speed(rows):
    post = sum(r["output_tok"]-1 for r in rows)
    return 1000*sum(r["post_s"] for r in rows)/post if post else None


def stages(by_phase, cap, level):
    winners = set()
    for phase in sorted({key[1] for key in by_phase}):
        paired = [[], []]
        for seed in SEEDS:
            groups = [by_phase[m, phase, seed] for m in MODES]
            common = groups[0].keys() & groups[1].keys()
            for i, group in enumerate(groups):
                paired[i].append([group[key] for key in common])
        pooled = [sum(groups, []) for groups in paired]
        for mode, rs in zip(MODES, pooled):
            all_rows = [r for s in SEEDS for r in by_phase[mode, phase, s].values()]
            st = {k: sum(r["stats"][k] for r in all_rows) for k in (
                "drafts", "decode_steps", "accepted", "proposed")}
            print(cap, level, mode, phase, "n", len(all_rows), "ms/post", speed(all_rows),
                  "paired_n", len(rs), "paired ms/post", speed(rs),
                  "coverage", st["drafts"]/st["decode_steps"]
                  if mode=="ngram" and st["decode_steps"] else None,
                  "acceptance", st["accepted"]/st["proposed"] if st["proposed"] else None)
        if min(map(len, paired[0])) < 6:
            continue
        for i, mode in enumerate(MODES):
            wins = sum(speed(a) < speed(b) for a, b in zip(paired[i], paired[1-i]))
            if wins >= 2 and speed(pooled[i]) <= .95*speed(pooled[1-i]):
                winners.add(mode)
                print("stage winner", cap, level, phase, mode, wins)
    return winners


def cross(folder):
    winners = set()
    for cap in (1, 4):
        for level in ("low", "high"):
            by_phase = defaultdict(dict)
            totals, batches = defaultdict(Counter), defaultdict(list)
            for seed in SEEDS:
                arrivals, settings = None, set()
                for mode in MODES:
                    path = folder/"cross"/str(cap)/mode/str(seed)/f"{level}.jsonl"
                    rows = read(path)
                    c, score = rows[0], rows[-1]
                    reqs = [r for r in rows if r["event"] == "request"]
                    if (c["cap"], c["mode"], c["seed"], score["event"]) != (
                            cap, mode, seed, "score") or sum(
                            r["phase"] not in ("review", "restore") for r in reqs) != 132:
                        raise ValueError(f"incomplete cross cell {path}")
                    settings.add((c["gpu_uuid"], c["deadline_s"], c["rate"], c["model"]))
                    arrivals = paired_arrivals(rows, arrivals)
                    add(totals[mode], rows, score, arrivals, c["deadline_s"])
                    batches[mode].extend(r["batch_n"] for r in rows if r["event"]=="step")
                    for r in reqs:
                        if not r["aborted"] and r["post_s"] is not None and r["output_tok"]>1:
                            by_phase[mode, r["phase"], seed][r["branch"], r["turn"]] = r
                if len(settings) != 1:
                    raise ValueError(f"unpaired cross settings {cap} {level} {seed}")
            for mode in MODES:
                report((cap, level, mode), totals[mode])
                print("steps", len(batches[mode]), "batch mean/max", mean(batches[mode]),
                      max(batches[mode]), "late reviews",
                      totals[mode]["review_attempt_n"]-totals[mode]["review_complete_n"])
            winners.update(stages(by_phase, cap, level))
    print("crossover", len(winners) == 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("review", "cross"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (review if args.phase == "review" else cross)(args.folder)
