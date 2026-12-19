"""Paired revision-1 comparisons. A partial set cannot produce an interval."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .run import GROUPS


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def interval(values):
    x = np.asarray(values, dtype=float)
    draws = np.random.default_rng(42).choice(x, size=(10000, len(x)))
    low, high = np.quantile(draws.mean(axis=1), [.025, .975])
    return dict(mean=float(x.mean()), lo=float(low), hi=float(high),
                positive=int((x > 0).sum()), negative=int((x < 0).sum()),
                tied=int((x == 0).sum()))


def paired_arrivals(rows, previous):
    jobs = [r for r in rows if r["event"] == "job"]
    arrivals = {j["root"]: j["arrival_s"] for j in jobs}
    if len(jobs) != 12 or len(arrivals) != 12 or previous is not None and previous != arrivals:
        raise ValueError("unpaired root arrivals")
    return arrivals


def swe(folder):
    changes = {}
    waits = None
    for seed in range(1001, 1011):
        gpu = 2 + seed%2
        run = folder/f"swe-{gpu}"/str(seed)
        scores = read(run/"scores.jsonl")
        by_group = {r["group"]: r for r in scores}
        if len(scores) != 4 or set(by_group) != set(GROUPS):
            raise ValueError(f"incomplete SWE seed {seed}")
        roots, costs = None, {}
        for group, score in by_group.items():
            rows = read(run/f"{group}.jsonl")
            config = rows[0]
            if (config["gpu"], config["seed"], config["group"], config["tool_seed"],
                    config["blocks"], config["rate"]) != (gpu, seed, group, 1000, 4096, .04):
                raise ValueError("SWE condition mismatch")
            roots = paired_arrivals(rows, roots)
            sample = {(r["branch"], r["turn"]):r["wait_s"] for r in rows if r["event"]=="tool"}
            if len(sample) != 603 or waits is not None and waits != sample:
                raise ValueError("changed tool waits")
            waits = sample
            costs[group] = Counter()
            for r in rows:
                if r["event"] == "request":
                    costs[group][r["root"]] += r["prompt_prefill_tok"]
            if (score["calls_n"], score["recorded_tok"], score["prompt_prefill_tok"]) != (
                    615, 91198, sum(costs[group].values())):
                raise ValueError("SWE accounting mismatch")
        for arm, base in (("11", "01"), ("10", "00")):
            name = f"{arm}-{base}"
            for metric in ("prompt_prefill_tok", "mean_trace_s"):
                value = (by_group[arm][metric]-by_group[base][metric])/by_group[base][metric]
                changes.setdefault((name, metric), []).append(value)
                print(seed, name, metric, value)
            for root in sorted(roots):
                print(seed, name, root, "extra_tokens", costs[arm][root]-costs[base][root])
    for key, values in changes.items():
        print(*key, interval(values))


def qa(folder):
    folder = folder/"qa"
    params = json.loads((folder/"budgets.json").read_text())
    for scenario in ("full", "resume"):
        for version in ("original", "example"):
            dev, = read(folder/f"dev-{scenario}-{version}"/"scores.jsonl")
            print(scenario, version, {k: v for k,v in dev.items() if k.startswith("first_")})
        selected = "example" if params["example"] else "original"
        chosen, = read(folder/f"dev-{scenario}-{selected}"/"scores.jsonl")
        if not chosen["first_joint_em"]:
            print(scenario, "no joint success in calibration, quality comparison withheld")
            continue
        differences = {base: [] for base in ("00", "01")}
        for seed in range(2001, 2004):
            run = folder/f"{scenario}-{seed}"
            scores = read(run/"scores.jsonl")
            cells = {(s["group"], s["review"]):s for s in scores}
            if len(scores) != 8 or len(cells) != 8:
                raise ValueError("missing or repeated QA cells")
            roots, gains = None, {}
            for group in GROUPS:
                for review in (False, True):
                    events = read(run/f"{group}-{'B' if review else 'A'}.jsonl")
                    cfg = events[0]
                    if (cfg["seed"], cfg["group"], cfg["review"], cfg["example"],
                        cfg["deadline_s"], cfg["continuation"]) != (
                        seed, group, review, params["example"], params[scenario], scenario=="resume"):
                        raise ValueError("QA condition mismatch")
                    roots = paired_arrivals(events, roots)
                a,b = cells[group,False],cells[group,True]
                gains[group] = b["success_n"]-a["success_n"]
                print(scenario, seed, group, "Q(A,B)", a["q"], b["q"],
                      "review complete", b["review_complete_frac"],
                      "fixed/lost", b["fixed_n"], b["lost_n"],
                      "extra output tokens", b["output_tok"]-a["output_tok"])
            for base in differences:
                delta = (gains["11"]-gains[base])/len(roots)
                differences[base].append(delta)
                print(scenario, seed, "review gain 11 minus", base, delta)
        for base, values in differences.items():
            print(scenario, "review gain 11 minus", base, interval(values), "descriptive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=("swe", "qa"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    {"swe": swe, "qa": qa}[args.workload](args.folder)
