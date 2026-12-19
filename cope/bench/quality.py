"""Paired short-answer calibration, single answer and one budgeted review."""
import argparse
import fcntl
import json
import math
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer

from .live import checkpoints, gpu_metrics, session
from .prepare import CALIBRATION_SEEDS, DATA, prior_questions
from .run import GROUPS, tokens
from .v1 import Runtime
from .workloads import MODEL, load_tasks, qa_scores


def grade(jobs, labels, budget):
    if not jobs or len(jobs) != len(labels) or {j["root"] for j in jobs} != set(labels):
        raise ValueError("incomplete QA batch")
    first, final = [], []
    attempted = completed = fixed = lost = success = ontime = 0
    for j in jobs:
        gold = labels[j["root"]]
        a = qa_scores(j["first_prediction"], gold)
        b = qa_scores(j["prediction"], gold)
        first.append(a)
        final.append(b)
        deadline = j["arrival_s"] + budget
        tried = "review_finish_s" in j
        timely = tried and j["review_finish_s"] <= deadline
        if j["prediction"] != (j["review_prediction"] if timely else j["first_prediction"]):
            raise ValueError("deadline fallback inconsistent with submitted answer")
        attempted += tried
        completed += timely
        fixed += timely and b["joint_em"] > a["joint_em"]
        lost += timely and b["joint_em"] < a["joint_em"]
        ontime += j["first_s"] <= deadline
        success += j["first_s"] <= deadline and b["joint_em"]
    n = len(jobs)
    stats = dict(q=success/n, success_n=success, first_on_time_n=ontime,
                 review_attempt_n=attempted, review_complete_n=completed,
                 review_complete_frac=completed/n, fixed_n=fixed, lost_n=lost,
                 mean_first_s=mean(j["first_s"]-j["arrival_s"] for j in jobs),
                 mean_delivery_s=mean(j["finish_s"]-j["arrival_s"] for j in jobs))
    for name, rows in (("first", first), ("final", final)):
        for field in rows[0]:
            stats[f"{name}_{field}"] = mean(r[field] for r in rows)
    return stats


def p75(values):
    return sorted(values)[math.ceil(.75*len(values))-1]


def run_cell(runtime, tok, tasks, data, out, seed, group, starts, example, budget, review):
    if runtime.waiting or not runtime.core.scheduler.reset_prefix_cache():
        raise RuntimeError("expected empty scheduler before QA cell")
    events = []
    with (out/f"{group}-{'B' if review else 'A'}.jsonl").open("x") as dest:
        def log(event):
            print(json.dumps(event), file=dest, flush=True)
            events.append(event)
        log(dict(event="config", seed=seed, group=group, example=example, review=review,
                 continuation=starts is not None, deadline_s=budget, rate=0.1,
                 gpu=runtime.gpu, model=str(MODEL), blocks=512, tools="simulated"))
        session(runtime, tok, tasks, group, seed, 0.1, log, starts=starts,
                review_budget=budget if review else None)
    stats = gpu_metrics(events, tasks, seed, 0.1, 512, starts is not None)
    jobs = [e for e in events if e["event"] == "job"]
    batch_p75 = p75([j["first_s"]-j["arrival_s"] for j in jobs])
    # Gold is read only after draining this cell.
    labels = {e["id"]: e for e in map(json.loads, (data/"labels.jsonl").read_text().splitlines())}
    stats.update(grade(jobs, labels, batch_p75 if budget is None else budget))
    stats.update(group=group, seed=seed, example=example, review=review,
                 continuation=starts is not None, first_p75_s=batch_p75, deadline_s=budget,
                 review_tok=sum(e["output_tok"] for e in events if e.get("phase")=="review"))
    if stats["review_attempt_n"] != sum(e.get("phase") == "review" for e in events):
        raise ValueError("unmatched review")
    with (out/"scores.jsonl").open("a") as file:
        print(json.dumps(stats), file=file)
    print(out, group, "review", review, "joint EM", stats["first_joint_em"],
          "P75", round(batch_p75, 3), "Q", stats["q"] if budget is not None else "calibration", flush=True)
    return stats


def experiment(runtime, tok, out):
    dev = DATA/"r1"/"dev"
    measured = {}
    for example in (False, True):
        tasks = load_tasks(dev, "hotpot", tok, example)
        for scenario in ("full", "resume"):
            folder = out/f"dev-{scenario}-{'example' if example else 'original'}"
            folder.mkdir()
            starts = checkpoints(runtime, tok, tasks) if scenario == "resume" else None
            measured[example, scenario] = run_cell(runtime, tok, tasks, dev, folder,
                                                    2000, "00", starts, example, None, False)
    example = max((False, True), key=lambda x: (sum(measured[x, s]["first_joint_em"]
                  for s in ("full", "resume")), x))
    budgets = {s: measured[example, s]["first_p75_s"] for s in ("full", "resume")}
    with (out/"budgets.json").open("x") as file:
        json.dump(dict(example=example, **budgets), file)
    for seed in range(2001, 2004):
        data = DATA/"r1"/str(seed)
        tasks = load_tasks(data, "hotpot", tok, example)
        for scenario, budget in budgets.items():
            if not measured[example, scenario]["first_joint_em"]:
                print("No dev joint success; withholding quality comparison", scenario, flush=True)
                continue
            folder = out/f"{scenario}-{seed}"
            folder.mkdir()
            starts = checkpoints(runtime, tok, tasks) if scenario == "resume" else None
            for i in range(4):
                group = GROUPS[(seed+i)%4]
                for j in range(2):
                    review = bool((seed+i+j)%2)
                    run_cell(runtime, tok, tasks, data, folder, seed, group, starts,
                             example, budget, review)


def calibration(runtime, tok, out):
    seen = prior_questions()
    batches = {}
    for seed in CALIBRATION_SEEDS:
        data = DATA/"r2"/str(seed)
        tasks = load_tasks(data, "hotpot", tok, example=True)
        ids = {task.key for task in tasks}
        if len(ids) != 12 or ids & seen:
            raise ValueError(f"invalid or overlapping calibration batch {seed}")
        seen.update(ids)
        batches[seed] = data, tasks

    times = {"full": [], "resume": []}
    for seed, (data, tasks) in batches.items():
        for scenario, values in times.items():
            folder = out/f"{scenario}-{seed}"
            folder.mkdir()
            starts = checkpoints(runtime, tok, tasks) if scenario == "resume" else None
            run_cell(runtime, tok, tasks, data, folder, seed, "00", starts, True, None, False)
            # run_cell has verified all root IDs and arrival times.
            with (folder/"00-A.jsonl").open() as src:
                values.extend(e["first_s"]-e["arrival_s"] for e in map(json.loads, src)
                              if e["event"] == "job")
    budgets = {scenario: p75(values) for scenario, values in times.items()}
    with (out/"budgets.json").open("x") as dest:
        json.dump(dict(example=True, **budgets), dest)
    print("Pooled dev P75 (36 roots per scenario)", budgets, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration-only", action="store_true",
                        help="R2 pooled dev calibration with the R1 example prompt")
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    args.out.mkdir(parents=True, exist_ok=False)
    with (DATA.parent/"runs"/f"gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime = Runtime(MODEL, args.gpu, 512, 4096)
        dev = DATA/"r2"/str(CALIBRATION_SEEDS[0]) if args.calibration_only else DATA/"r1"/"dev"
        probe = tokens(load_tasks(dev, "hotpot", tok)[0].common)
        runtime.generate(probe, 4)
        _, expected = runtime.lookup(probe)
        _, hit, _ = runtime.generate(probe, 4)
        if hit != expected or not hit or not runtime.ttft_s or not runtime.events.resident:
            raise RuntimeError("QA timing/prefix probe failed")
        if args.calibration_only:
            calibration(runtime, tok, args.out)
        else:
            experiment(runtime, tok, args.out)


if __name__ == "__main__":
    main()
