"""Make reproducible dev inputs. Never run commands from public trajectories."""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
SOURCE = "20250803_mini-v1.0.0_qwen2-5-coder-32b-instruct"
SWE = "princeton-nlp/SWE-bench_Verified/resolve/main/data/test-00000-of-00001.parquet"
QA = "hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet"


def fetch(url: str, path: Path) -> Path:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--max-time", "240", "--retry", "2",
                        "--proto", "=https", "-o", str(part), url], check=True)
        part.replace(path)
    return path


def trajectory(task_id: str) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", task_id):
        raise ValueError(task_id)
    url = (f"https://swe-bench-submissions.s3.amazonaws.com/bash-only/{SOURCE}"
           f"/trajs/{task_id}/{task_id}.traj.json")
    path = fetch(url, RAW / "trajs" / f"{task_id}.json")
    row = json.loads(path.read_text())
    if row["instance_id"] != task_id or not row["messages"]:
        raise ValueError(f"invalid trajectory for {task_id}")


def write_questions(out, questions):
    with (out / "hotpot.jsonl").open("w") as inputs, (out / "labels.jsonl").open("w") as labels:
        for item in questions:
            if len(item["context"]["title"]) != 10:
                raise ValueError(item["id"])
            gold = {key: item.pop(key) for key in ("answer", "supporting_facts")}
            print(json.dumps(dict(id=item["id"], **gold)), file=labels)
            print(json.dumps(item), file=inputs)


CALIBRATION_SEEDS = (3001, 3002, 3003)


def prior_questions():
    paths = [DATA/"dev"/"hotpot.jsonl"]
    paths.extend(DATA/"r1"/s/"hotpot.jsonl" for s in ("dev", "2001", "2002", "2003"))
    return {json.loads(line)["id"] for path in paths for line in path.read_text().splitlines()}


def qa_splits(calibration=False):
    if calibration:
        prior = prior_questions()
        revision, seed, splits = "r2", 20261219, tuple(map(str, CALIBRATION_SEEDS))
    else:
        prior = {json.loads(line)["id"] for line in (DATA/"dev"/"hotpot.jsonl").read_text().splitlines()}
        revision, seed, splits = "r1", 20261218, ("dev", "2001", "2002", "2003")
    table = pq.read_table(RAW/Path(QA).name, columns=[
        "id", "type", "context", "question", "answer", "supporting_facts"])
    candidates = {row["id"]: row for row in table.to_pylist()
                  if row["type"] == "comparison" and row["id"] not in prior}
    ids = random.Random(seed).sample(sorted(candidates), 12*len(splits))
    for i, split in enumerate(splits):
        out = DATA/revision/split
        out.mkdir(parents=True, exist_ok=False)
        write_questions(out, [candidates[k] for k in ids[12*i:12*i+12]])
        print(split, 12)


def prepare(out: Path, count: int, seed: int) -> None:
    if count <= 0:
        raise ValueError("count must be positive")
    def table(source: str, columns: list[str]):
        file = fetch("https://huggingface.co/datasets/" + source, RAW / Path(source).name)
        return pq.read_table(file, columns=columns).to_pylist()

    swe = table(SWE, ["instance_id", "repo", "base_commit", "problem_statement"])
    qa = table(QA, ["id", "type", "context", "question", "answer", "supporting_facts"])
    qa = [item for item in qa if item["type"] == "comparison"]
    print(f"available SWE={len(swe)}, comparison={len(qa)}", flush=True)
    rng = random.Random(seed)
    issues = rng.sample(sorted(swe, key=lambda item: item["instance_id"]), count)
    questions = rng.sample(sorted(qa, key=lambda item: item["id"]), count)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(trajectory, [item["instance_id"] for item in issues]))
    out.mkdir(parents=True, exist_ok=True)
    write_questions(out, questions)
    with (out / "swe.jsonl").open("w") as inputs:
        for item in issues:
            print(json.dumps(item), file=inputs)
    print(f"selected {count} tasks per workload, seed={seed}, path={out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DATA / "dev")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--qa-splits", action="store_true")
    sampling.add_argument("--qa-calibration", action="store_true")
    args = parser.parse_args()
    if args.qa_splits or args.qa_calibration:
        qa_splits(args.qa_calibration)
    else:
        prepare(args.out, args.count, args.seed)
