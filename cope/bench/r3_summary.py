"""Paired analysis for the three R3 continuation experiments."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .r1_summary import paired_arrivals, read
from .r3 import GROUPS, RATES, SEEDS


def tool_returns(rows):
    history = defaultdict(list)
    result = {}
    for r in rows:
        if r["event"] != "request" or r["phase"] not in ("checkpoint", "tool", "restore"):
            continue
        past = history[r["branch"]]
        if r["phase"] == "tool":
            key = r["branch"], r["turn"]
            if not past or key in result:
                raise ValueError(f"missing checkpoint or duplicate return {key}")
            if not 0 <= r["kept_prefix_tok"] <= r["previous_prefix_tok"]:
                raise ValueError(f"invalid retained prefix {key}")
            result[key] = (r, tuple(past))
        past.append((r["turn"], r["phase"], tuple(r["selected"]), tuple(r["output_ids"])))
    if len(result) != 48:
        raise ValueError(f"expected 48 tool returns, found {len(result)}")
    return result


def paired(folder, rate, arms):
    settings = set()
    for seed in SEEDS:
        path = folder/str(seed)/str(rate)
        arrivals = waits = None
        scores = read(path/"scores.jsonl")
        if len(scores) != len(arms) or {s["group"]+"-"+s["arm"] for s in scores} != set(arms):
            raise ValueError(f"incomplete arms at {path}")
        batch = []
        for arm in arms:
            rows = read(path/f"{arm}.jsonl")
            c = rows[0]
            if (c["group"]+"-"+c["arm"], c["mode"], c["seed"], c["rate"]) != (
                    arm, "ngram", seed, rate):
                raise ValueError(f"wrong cell at {path}")
            settings.add((c["gpu"], c["deadline_s"], c["blocks"], c["model"]))
            arrivals = paired_arrivals(rows, arrivals)
            sample = {(e["branch"], e["turn"]): e["wait_s"] for e in rows if e["event"]=="tool"}
            if len(sample) != 48 or (waits is not None and waits != sample) or len(settings) != 1:
                raise ValueError(f"unpaired device, budget or waits at {path}")
            waits = sample
            score, = [s for s in scores if s["group"]+"-"+s["arm"] == arm]
            batch.append((rows, score))
        yield seed, batch


def load(folder):
    for rate in RATES:
        cells = {g: {} for g in GROUPS}
        times = defaultdict(list)
        for seed, batch in paired(folder, rate, [g+"-A" for g in GROUPS]):
            for g, (rows, score) in zip(GROUPS, batch, strict=True):
                times[g].append(score["mean_delivery_s"])
                for key, value in tool_returns(rows).items():
                    cells[g][seed, *key] = value
        if any(c.keys() != cells["00"].keys() for c in cells.values()):
            raise ValueError(f"unpaired returns at {rate}")
        print("roots/s", rate)
        for g, cell in cells.items():
            events = [r for r, _ in cell.values()]
            prefix = sum(r["previous_prefix_tok"] for r in events)
            kept = sum(r["kept_prefix_tok"] for r in events)
            print(g, "n", len(events), "retained", kept/prefix if prefix else None,
                  "prefill_total", sum(r["prompt_prefill_tok"] for r in events),
                  "mean JCT", mean(times[g]), "mean per return",
                  {k: round(mean(r[k] for r in events), 3)
                   for k in ("queue_s", "gap_requests", "gap_blocks")})
        for treatment, control in (("10", "00"), ("11", "01")):
            differences, matched = defaultdict(int), []
            for key, (a, prior_a) in cells[treatment].items():
                b, prior_b = cells[control][key]
                change = a["prompt_prefill_tok"] - b["prompt_prefill_tok"]
                differences[key[0]] += change
                if prior_a == prior_b:
                    matched.append(change)
            print(treatment, "-", control, "prefill per seed", dict(differences),
                  "mean delta per return", sum(differences.values())/len(cells[control]),
                  "matched_n", len(matched), "matched mean", mean(matched) if matched else None)


def review(folder):
    arms = ("11-A", "11-B", "11-C")
    totals = defaultdict(list)
    for seed, batch in paired(folder, 0.1, arms):
        reference = {}
        for arm, (rows, score) in zip(arms, batch, strict=True):
            jobs = {r["root"]: r for r in rows if r["event"] == "job"}
            if arm == "11-A":
                reference = jobs
            if arm == "11-C":
                hits = [e["retrieved_n"] for e in rows if e["event"] == "citations"]
                if len(hits) != score["review_attempt_n"]:
                    raise ValueError("review retrieval accounting mismatch")
                print(seed, "reviews with text", sum(n > 0 for n in hits), "of", len(hits))
            # First-answer delay on roots other than the reviewed job itself.
            affected = [job["first_s"]-reference[key]["first_s"] for key, job in jobs.items()
                        if any(r["event"] == "request" and r["phase"] == "review"
                               and r["root"] != key and r["start_s"] < job["first_s"]
                               and r["finish_s"] > job["arrival_s"] for r in rows)]
            print(seed, arm, "overlap_n", len(affected), "first delta vs A",
                  mean(affected) if affected else None)
            totals[arm].append(score)
    for arm, scores in totals.items():
        print(arm, "sums", {k: sum(s[k] for s in scores) for k in (
            "jobs_n", "first_on_time_n", "review_attempt_n", "review_complete_n",
            "fixed_n", "lost_n", "success_n", "review_tok")}, "means",
            {k: mean(s[k] for s in scores) for k in (
                "mean_first_s", "mean_delivery_s", "first_joint_em", "final_joint_em",
                "first_support_em", "final_support_em")})


def archive(folder):
    pairs = defaultdict(dict)
    for row in read(folder/"archive.jsonl"):
        key = row["seed"], row["root"], row["child"]
        if row["archive"] in pairs[key] or row["cached_tok"] or row["free_blocks"] != 511:
            raise ValueError(f"duplicate or non-cold {key}")
        pairs[key][row["archive"]] = row
    if len(pairs) != 57 or any(set(p) != {False, True} for p in pairs.values()):
        raise ValueError("incomplete archive pairs")
    all_pairs = [(p[False], p[True]) for p in pairs.values()]
    for a, b in all_pairs:
        if (a["gpu"] != b["gpu"] or a["input_ids"] != b["input_ids"]
                or a["extra_proposed"] or not 0 <= b["extra_delivered"] <= b["extra_accepted"]
                <= b["extra_proposed"] <= b["stats"]["proposed"]):
            raise ValueError("archive attribution or input mismatch")
    matched = [(a, b) for a, b in all_pairs if a["output_ids"] == b["output_ids"]]
    for name, sample in (("all", all_pairs), ("output exact", matched)):
        print(name, len(sample))
        for group in zip(*sample):
            print("archive", group[0]["archive"], "sums", {k: sum(r[k] for r in group) for k in (
                "extra_proposed", "extra_accepted", "extra_delivered", "delivered_drafts",
                "output_tok", "searches")}, "mean ms", {k: 1000*mean(r[k] for r in group)
                for k in ("build_s", "search_s", "total_s")}, "ms/post token",
                1000*sum(r["post_s"] for r in group)/sum(r["output_tok"]-1 for r in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("load", "review", "archive"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.phase == "archive":
        archive(args.folder)
    else:
        (load if args.phase == "load" else review)(args.folder/args.phase)
