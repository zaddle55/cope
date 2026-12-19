"""HotpotQA continuation load sweep and budgeted evidence review with fixed n-gram."""
import argparse
import fcntl
import json
from pathlib import Path

from tokenizers import Tokenizer

from .interaction_inputs import INPUT, SEEDS, load_starts
from .live import gpu_metrics, session
from .prepare import DATA
from .quality import grade
from .r1_summary import read
from .run import GROUPS
from .v1 import Runtime
from .workloads import MODEL, completion, load_tasks

RATES = (0.1, 0.2, 0.4)


class Measured(Runtime):
    def __init__(self, gpu, *, ngram=True):
        super().__init__(MODEL, gpu, 512, 4096, ngram=ngram)
        allocate = self.pool.get_new_blocks

        def count_blocks(num_blocks):
            blocks = allocate(num_blocks)
            self.allocations += len(blocks)
            return blocks

        self.pool.get_new_blocks = count_blocks

    def generate(self, ids, limit, *, stop_at=None):
        self.allocations = 0
        text, hit, n = super().generate(ids, limit, stop_at=stop_at)
        self.ids, self.text = ids, text
        return text, hit, n


class Gaps:
    """Cumulative snapshots taken after the previous request and before this one."""
    def __init__(self):
        self.requests = self.blocks = 0
        self.previous = {}

    def request(self, row, allocations):
        branch = row["branch"]
        row["allocated_n"] = allocations
        if row["phase"] == "tool":
            calls, blocks, prefix, finish = self.previous.pop(branch)
            row.update(gap_requests=self.requests-calls, gap_blocks=self.blocks-blocks,
                       gap_s=row["start_s"]-finish, previous_prefix_tok=prefix,
                       kept_prefix_tok=min(prefix, row["original_hit_tok"]))
        self.requests += 1
        self.blocks += allocations
        self.finish = row["finish_s"]

    def leave(self, branch, prefix):
        self.previous[branch] = self.requests, self.blocks, prefix, self.finish


def cell(rt, tok, tasks, starts, data, folder, seed, group, rate, budget, arm, docs):
    if rt.waiting or not rt.core.scheduler.reset_prefix_cache():
        raise RuntimeError("dirty scheduler")
    events = []
    gaps = Gaps()
    config = dict(seed=seed, group=group, rate=rate, arm=arm, gpu=rt.gpu, gpu_uuid=rt.gpu_uuid,
                  model=str(MODEL), blocks=512, mode="ngram" if rt.drafts.k else "plain", deadline_s=budget,
                  continuation=True, example=True, protection_s=3, reserve_s=3)
    with (folder/f"{group}-{arm}.jsonl").open("x") as dest:
        def log(row):
            if row["event"] == "request":
                row.update(output_ids=rt.output_ids, stats=rt.draft_stats)
                gaps.request(row, rt.allocations)
            elif row["event"] == "tool":
                # Match the exact history the harness will submit. lookup excludes its last ID.
                _, prefix = rt.lookup(rt.ids + completion(tok, rt.text) + (0,))
                gaps.leave(row["branch"], prefix)
            events.append(row)
            print(json.dumps(row), file=dest, flush=True)

        log(dict(event="config", **config))
        session(rt, tok, tasks, group, seed, rate, log, starts=starts,
                review_budget=None if arm == "A" else budget,
                review_docs=docs if arm == "C" else None)
    stats = gpu_metrics(events, tasks, seed, rate, 512, True)
    requests = [e for e in events if e["event"] == "request"]
    if (gaps.previous or sum(e["phase"] == "tool" for e in requests) != 48
            or bool(rt.drafts.k) != bool(sum(r["stats"]["proposed"] for r in requests))
            or not gaps.blocks):
        raise ValueError("incomplete return, allocation or draft tracking")
    jobs = [e for e in events if e["event"] == "job"]
    labels = {row["id"]: row for row in read(data/"labels.jsonl")}
    stats.update(grade(jobs, labels, budget))
    stats.update(config, review_tok=sum(r["output_tok"] for r in requests if r["phase"]=="review"))
    with (folder/"scores.jsonl").open("a") as dest:
        print(json.dumps(stats), file=dest)
    print("done", seed, group, rate, arm, "joint on time", stats["success_n"],
          "JCT", stats["mean_delivery_s"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("load", "review", "plain-review"))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = DATA.parent/"runs"
    tok = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    budget = json.loads((runs/"r2/qa/budgets.json").read_text())["resume"]
    with (runs/f"gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rt = Measured(args.gpu, ngram=args.phase != "plain-review")
        rt.generate(tuple(tok.encode("Read and repeat the following text. " * 10).ids), 32)
        for i, seed in enumerate(SEEDS):
            data = INPUT/str(seed)
            tasks = load_tasks(data, "hotpot", tok, example=True)
            starts = load_starts(data, tasks)
            docs = {}
            if args.phase != "load":
                for row in read(data/"hotpot.jsonl"):
                    c = row["context"]
                    docs[row["id"]] = dict(zip(c["title"], c["sentences"], strict=True))
            rates = RATES[i:]+RATES[:i] if args.phase == "load" else (0.1,)
            for rate in rates:
                folder = args.out/args.phase/str(seed)/str(rate)
                folder.mkdir(parents=True)
                if args.phase == "load":
                    j = (i+RATES.index(rate)) % len(GROUPS)
                    arms = [(g, "A") for g in GROUPS[j:]+GROUPS[:j]]
                else:
                    order = "ABC"[i:]+"ABC"[:i]
                    arms = [("11", arm) for arm in order if arm != "B" or args.phase == "review"]
                for group, arm in arms:
                    cell(rt, tok, tasks, starts, data, folder, seed, group, rate, budget, arm, docs)


if __name__ == "__main__":
    main()
