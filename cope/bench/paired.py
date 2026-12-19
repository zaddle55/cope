"""Validate the four cells before reporting descriptive replay differences."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .run import GROUPS


def read_cell(path: Path, group: str, seed: int):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    cfg = events[0].copy()
    if cfg.pop("group") != group or cfg.pop("seed") != seed or cfg["clock"] != "simulated":
        raise ValueError(f"{path}: config mismatch")
    jobs = {}
    calls = {}
    prefill = 0
    last = 0.0
    for row in events[1:]:
        if row["event"] == "job":
            key = row["root"]
            if key in jobs or row["arrival_s"] > row["finish_s"]:
                raise ValueError(f"{path}: invalid job {key}")
            jobs[key] = row["arrival_s"]
        elif row["event"] == "request":
            key = (row["root"], row["branch"], row["turn"])
            if (key in calls or not max(last, row["ready_s"]) <= row["start_s"] <= row["finish_s"]
                    or row["prefill_tok"] + row["hit_tok"] != row["input_tok"]
                    or not 0 <= row["rebuilt_tok"] <= row["prefill_tok"]
                    or not 0 <= row["resident_n"] <= row["peak_n"] <= cfg["blocks"]
                    or (row["feedback"] and group[1] == "0")):
                raise ValueError(f"{path}: invalid request {key}")
            calls[key] = row["output_tok"]
            last = row["finish_s"]
            prefill += row["prefill_tok"]
        elif row["event"] in {"intent", "defer"} and group[0] == "0":
            raise ValueError(f"{path}: unexpected H2E event")
    if not jobs or {k[0] for k in calls} != jobs.keys():
        raise ValueError(f"{path}: missing requests or completions")
    return (cfg, jobs, calls), prefill


def paired(folder: Path):
    with (folder / "replay.csv").open() as file:
        rows = list(csv.DictReader(file))
    seeds = sorted(set(int(r["seed"]) for r in rows))
    cells = {(int(r["seed"]), r["group"]): r for r in rows}
    if not seeds or len(cells) != len(rows) or set(cells) != {
        (s, g) for s in seeds for g in GROUPS
    }:
        raise ValueError("expected one cell per group and seed")
    for seed in seeds:
        reference = None
        for group in GROUPS:
            run, prefill = read_cell(folder / f"{seed}-{group}.jsonl", group, seed)
            rec = cells[seed, group]
            if (int(rec["prefill_tok"]), int(rec["jobs_n"]), int(rec["calls_n"])) != (
                    prefill, len(run[1]), len(run[2])):
                raise ValueError(f"summary mismatch for {seed}-{group}")
            if reference is not None and reference != run:
                raise ValueError(f"unpaired input at {seed}-{group}")
            reference = run
    return cells, seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        cells, seeds = paired(folder)
        print(folder, "simulated sequences", len(seeds))
        for group in GROUPS:
            values = [cells[seed, group] for seed in seeds]
            changes = [100*(int(row["prefill_tok"])/int(cells[seed, "00"]["prefill_tok"])-1)
                       for seed, row in zip(seeds, values)]
            print(group, "mean prefill per sequence", round(mean(int(r["prefill_tok"]) for r in values)),
                  "paired change vs 00 (%)", [round(d, 1) for d in changes],
                  "deferrals", sum(int(r["deferred_n"]) for r in values))


if __name__ == "__main__":
    main()
