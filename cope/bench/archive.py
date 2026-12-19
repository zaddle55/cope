"""Paired cold turns with the same verifier input and an optional branch-local draft source."""
import argparse
import fcntl
import json
import time
from pathlib import Path

from tokenizers import Tokenizer

from .interaction import cold_start, measure, variants
from .interaction_inputs import INPUT, SEEDS, load_starts
from .prepare import DATA
from .run import replace, tokens
from .v1 import NGRAM, Runtime
from .workloads import MODEL, load_tasks


def removed_docs(turn, short):
    """Recover the edit mask from the checkpoint's two past tool messages."""
    docs = [p for p in turn.history if p.short]
    for mask in range(1, 1 << len(docs)):
        parts = [p for i, p in enumerate(docs) if (1 << i) & mask]
        past = replace(turn.history, tuple(p.handle for p in parts))
        if tokens(past + turn.step.inputs) == short:
            return [p.tokens for p in parts]
    raise ValueError("unmatched shortened prompt")


def index_docs(docs):
    index = {}
    # Each entry ends inside its source message. Never span a document boundary.
    for ids in docs:
        for n in range(NGRAM["prompt_lookup_min"], NGRAM["prompt_lookup_max"]+1):
            for end in range(n, len(ids)):
                index.setdefault(ids[end-n:end], ids[end:end+NGRAM["num_speculative_tokens"]])
    return index


def lookup(index, ids):
    for n in range(min(len(ids), NGRAM["prompt_lookup_max"]), NGRAM["prompt_lookup_min"]-1, -1):
        draft = index.get(tuple(ids[-n:]))
        if draft:
            return list(draft)
    return []


class ExtraDrafts:
    """Observe the previous step's verification before advancing the source marker."""
    def __init__(self, rt):
        proposer = rt.core.model_executor.driver_worker.worker.model_runner.drafter
        native = proposer.batch_propose
        step = rt.core.step_fn
        self.reset([])

        def propose(count, valid, lengths, cpu_ids):
            result = native(count, valid, lengths, cpu_ids)
            if self.index and valid and not result[0]:
                if count != 1 or valid != [0]:
                    raise ValueError("archive requires serial decoding")
                start = time.perf_counter()
                self.next_ids = lookup(self.index, cpu_ids[0, :lengths[0]])
                self.search_s += time.perf_counter()-start
                self.searches += 1
                result[0] = self.next_ids
            return result

        def observed_step():
            self.next_ids = []
            before = rt.drafts.proposed, rt.drafts.accepted
            outputs, executed = step()
            proposed = rt.drafts.proposed-before[0]
            accepted = rt.drafts.accepted-before[1]
            if proposed:
                delivered = [i for batch in outputs.values() for r in batch.outputs
                             for i in r.new_token_ids]
                count = min(len(delivered), accepted)
                self.delivered += count
                if self.pending:
                    if proposed > len(self.pending) or delivered[:count] != self.pending[:count]:
                        raise ValueError("archive verification step mismatch")
                    self.proposed += proposed
                    self.accepted += accepted
                    self.kept += count
            self.pending = self.next_ids
            return outputs, executed

        proposer.batch_propose = propose
        rt.core.step_fn = observed_step

    def reset(self, docs):
        self.pending = []
        self.proposed = self.accepted = self.kept = self.delivered = self.searches = 0
        self.search_s = 0.
        self.index = index_docs(docs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    with (DATA.parent/"runs"/f"gpu-{args.gpu}.lock").open("a") as lock:
        print("waiting for GPU lock", args.gpu, flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        runtime = Runtime(MODEL, args.gpu, 512, 4096, ngram=True)
        extra = ExtraDrafts(runtime)
        runtime.generate(tuple(tok.encode("Read and repeat the following text. " * 10).ids), 32)
        pairs = 0
        with (args.out/"archive.jsonl").open("x") as dest:
            for seed in SEEDS:
                data = INPUT/str(seed)
                starts = load_starts(data, load_tasks(data, "hotpot", tok, example=True))
                for readers in starts.values():
                    for turn in readers:
                        choices = variants(turn, 511)
                        if not choices:
                            continue
                        short = choices["edit"]
                        docs = removed_docs(turn, short)
                        for enabled in ((True, False) if pairs % 2 else (False, True)):
                            free = cold_start(runtime)
                            start = time.perf_counter()
                            extra.reset(docs if enabled else [])
                            build_s = time.perf_counter()-start
                            row = measure(runtime, short, free)
                            row.update(seed=seed, root=turn.task.key, child=turn.child,
                                       gpu=args.gpu, archive=enabled, build_s=build_s,
                                       total_s=row["elapsed_s"]+build_s, searches=extra.searches,
                                       search_s=extra.search_s, extra_proposed=extra.proposed,
                                       extra_accepted=extra.accepted, extra_delivered=extra.kept,
                                       delivered_drafts=extra.delivered)
                            print(json.dumps(row), file=dest, flush=True)
                        pairs += 1
                print("paired through", seed, pairs, flush=True)
        if pairs != 57:
            raise ValueError(f"expected 57 eligible readers, found {pairs}")


if __name__ == "__main__":
    main()
