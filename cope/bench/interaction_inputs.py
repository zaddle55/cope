"""Prepare fresh HotpotQA roots and a shared two-document checkpoint per reader."""
import argparse
import fcntl
import json
import random
from dataclasses import asdict
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .live import checkpoints
from .prepare import CALIBRATION_SEEDS, DATA, QA, RAW, prior_questions, write_questions
from .run import Turn, tokens
from .v1 import Runtime
from .workloads import MODEL, Piece, load_tasks

SEEDS = (4001, 4002, 4003)
INPUT = DATA/"interaction"


def sample():
    seen = prior_questions()
    for seed in CALIBRATION_SEEDS:
        path = DATA/"r2"/str(seed)/"hotpot.jsonl"
        seen.update(json.loads(line)["id"] for line in path.read_text().splitlines())
    rows = pq.read_table(RAW/Path(QA).name, columns=[
        "id", "type", "context", "question", "answer", "supporting_facts"])
    candidates = {r["id"]: r for r in rows.to_pylist()
                  if r["type"] == "comparison" and r["id"] not in seen
                  and len(r["context"]["title"]) == len(r["context"]["sentences"]) == 10}
    ids = random.Random(20261220).sample(sorted(candidates), 12*len(SEEDS))
    print("excluded", len(seen), "new roots", len(ids))
    for i, seed in enumerate(SEEDS):
        folder = INPUT/str(seed)
        folder.mkdir(parents=True)
        write_questions(folder, [candidates[k] for k in ids[12*i:12*i+12]])


def load_starts(folder, tasks):
    saved = json.loads((folder/"checkpoints.json").read_text())
    if set(saved) != {task.key for task in tasks}:
        raise ValueError("checkpoint roots differ from tasks")
    starts = {}
    for task in tasks:
        turns = []
        for child, (parts, path) in enumerate(zip(saved[task.key], task.paths, strict=True)):
            past = tuple(Piece(tuple(p["tokens"]), p["handle"], tuple(p["short"])) for p in parts)
            turns.append(Turn(task, child, 2, past, path[2]))
        starts[task.key] = tuple(turns)
    return starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    sample()
    with (DATA.parent/"runs"/f"gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime = Runtime(MODEL, args.gpu, 512, 4096)
        for seed in SEEDS:
            folder = INPUT/str(seed)
            tasks = load_tasks(folder, "hotpot", tok, example=True)
            longest = max(len(tokens(task.common))
                          + sum(len(tokens(step.inputs))+130 for step in path)
                          for task in tasks for path in task.paths)
            if longest > runtime.limit:
                raise ValueError(f"reader requires {longest} tokens")
            starts = checkpoints(runtime, tok, tasks)
            saved = {key: [[asdict(p) for p in turn.history] for turn in turns]
                     for key, turns in starts.items()}
            with (folder/"checkpoints.json").open("x") as dest:
                json.dump(saved, dest)
            if load_starts(folder, tasks) != starts:
                raise ValueError("history changed after serialization")
            print("ready", seed, len(starts), "roots", "max reader budget", longest)


if __name__ == "__main__":
    main()
