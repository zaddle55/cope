"""Compare §6.1 decoding modes within a turn and across whole arrival sequences."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .interaction_inputs import SEEDS
from .r1_summary import paired_arrivals, read

MODES = ("plain", "ngram")
VARIANTS = ("original", "edit")


def paired_turns(rows):
    groups = defaultdict(dict)
    order = [(v, m) for v in VARIANTS for m in MODES]
    for r in rows:
        key = r["seed"], r["root"], r["child"]
        cell = r["variant"], r["mode"]
        if cell not in order or cell in groups[key] or r["child"] not in (0, 1):
            raise ValueError(f"unexpected or duplicate cell {key} {cell}")
        groups[key][cell] = r
    if not groups:
        raise ValueError("no eligible turns")
    for key, cells in groups.items():
        if set(cells) != set(order):
            raise ValueError(f"incomplete interaction {key}")
        a, b, c, d = (cells[k] for k in order)
        if (len({r["gpu"] for r in cells.values()}) != 1
                or any(r["cached_tok"] or r["free_blocks"] != 511 for r in cells.values())):
            raise ValueError(f"unmatched device or cache state {key}")
        if a["input_ids"] == c["input_ids"]:
            raise ValueError(f"missing edit {key}")
        for left, right in ((a, b), (c, d)):
            if left["input_ids"] != right["input_ids"]:
                raise ValueError(f"unmatched input {key} {left['variant']}")
        yield a, b, c, d


def turns(folder):
    rows = []
    for seed in SEEDS:
        for mode in MODES:
            batch = read(folder/"turn"/str(seed)/mode/"turns.jsonl")
            if any((r["seed"], r["mode"]) != (seed, mode) for r in batch):
                raise ValueError("wrong decoder or seed")
            rows.extend(batch)
    pairs = list(paired_turns(rows))
    matched = []
    for a, b, c, d in pairs:
        if a["output_ids"] == b["output_ids"] and c["output_ids"] == d["output_ids"]:
            matched.append((a, b, c, d))
    print("eligible readers", len(pairs), "of", 24*len(SEEDS))
    for i, variant in enumerate(VARIANTS):
        plain, spec = ([p[j] for p in pairs] for j in (2*i, 2*i+1))
        exact = sum(x["output_ids"] == y["output_ids"] for x, y in zip(plain, spec))
        print(variant, "greedy exact", exact, "/", len(pairs))
        fields = ("drafts", "decode_steps", "proposed", "accepted")
        stats = {k: sum(r["stats"][k] for r in spec) for k in fields}
        print("ngram", stats, "acceptance",
              stats["accepted"]/stats["proposed"] if stats["proposed"] else None,
              "coverage", stats["drafts"]/stats["decode_steps"] if stats["decode_steps"] else None)
        for mode, group in zip(MODES, (plain, spec)):
            post_tokens = sum(max(r["output_tok"]-1, 0) for r in group)
            steps = sum(r["stats"]["decode_steps"] for r in group)
            print(mode, "mean output tokens", mean(r["output_tok"] for r in group),
                  "restore requests", sum(r["restore_request"] for r in group),
                  "ms/post-first token", 1000*sum(r["post_s"] for r in group)/post_tokens
                  if post_tokens else None, "delivered/step", post_tokens/steps if steps else None,
                  "mean peak blocks", mean(r["stats"]["peak_used_blocks"] for r in group))
    # Call-weighted descriptive results. The matched subset is diagnostic only.
    for label, sample in (("all", pairs), ("both exact", matched)):
        if not sample:
            continue
        for metric in ("elapsed_s", "ttft_s", "received_s", "post_s"):
            a, b, c, d = (1000*mean(p[i][metric] for p in sample) for i in range(4))
            print(label, len(sample), metric, "ms",
                  dict(A=a, B=b, C=c, D=d, original_saved=a-b, edit_saved=c-d,
                       interaction=(a-b)-(c-d), edit_net=b-d))


def closed(folder):
    for scenario in ("full", "resume"):
        changes = []
        for seed in SEEDS:
            arrivals, settings, results = None, set(), {}
            for mode in MODES:
                cell = folder/"closed"/str(seed)/mode/scenario
                scores = read(cell/"scores.jsonl")
                if len(scores) != 2 or {s["group"] for s in scores} != {"00", "11"}:
                    raise ValueError("incomplete policy pair")
                for s in scores:
                    g = s["group"]
                    events = read(cell/f"{g}-A.jsonl")
                    c = events[0]
                    if (c["seed"], c["group"], c["review"], c["example"], c["continuation"]) != (
                            seed, g, False, True, scenario == "resume"):
                        raise ValueError("wrong closed-loop configuration")
                    settings.add((c["gpu"], c["model"], c["blocks"], c["rate"], c["deadline_s"]))
                    arrivals = paired_arrivals(events, arrivals)
                    results[g, mode] = s["mean_delivery_s"]
                    print(scenario, seed, g, mode, "JCT", s["mean_delivery_s"], "Q", s["q"],
                          "untimed joint EM", s["first_joint_em"], "restores", s["restores_n"],
                          "prefill", s["prompt_prefill_tok"], "evicted", s["evicted_n"])
            if len(settings) != 1:
                raise ValueError("unmatched device, budget or workload")
            s00, s11 = (results[g, "plain"]-results[g, "ngram"] for g in ("00", "11"))
            changes.append(s11-s00)
            print(scenario, seed, "S00", s00, "S11", s11, "S11-S00", changes[-1])
        print(scenario, "mean extra seconds saved", mean(changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("turn", "closed"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (turns if args.phase == "turn" else closed)(args.folder)
