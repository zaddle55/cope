"""Check V1 scheduling, per-request draft attribution and opt-out overhead on GPU."""
import argparse
import fcntl
import json
import time
from pathlib import Path

from tokenizers import Tokenizer

from .prepare import DATA
from .run import tokens
from .v1 import Runtime
from .workloads import MODEL, load_tasks


def probe(runtime, inputs, flags):
    scheduler = runtime.core.scheduler
    if not scheduler.reset_prefix_cache():
        raise RuntimeError("busy engine at probe start")
    report = scheduler.make_spec_decoding_stats
    counts = [0, 0, 0]

    def count(spec_decoding_stats, num_draft_tokens, num_accepted_tokens):
        counts[0] += 1
        counts[1] += num_draft_tokens
        counts[2] += num_accepted_tokens
        return report(spec_decoding_stats, num_draft_tokens, num_accepted_tokens)

    scheduler.make_spec_decoding_stats = count
    try:
        requests = [runtime.submit(ids, 64, speculate=flag)
                    for ids, flag in zip(inputs, flags, strict=True)]
        finished = {}
        while runtime.in_flight:
            for gen in runtime.step():
                finished[gen.request_id] = time.monotonic()
    finally:
        scheduler.make_spec_decoding_stats = report
    sums = [sum(g.draft_stats[k] for g in requests) for k in ("drafts", "proposed", "accepted")]
    if counts != sums or bool(counts[0]) != any(flags):
        raise ValueError(f"draft totals {counts} vs {sums}, flags {flags}")
    result = []
    for gen, on in zip(requests, flags, strict=True):
        metrics = gen.result.metrics
        if not metrics.queued_ts <= metrics.scheduled_ts <= metrics.first_token_ts:
            raise ValueError("inconsistent scheduler timestamps")
        if not on and gen.draft_stats["drafts"]:
            raise RuntimeError("draft delivered to opted-out request")
        result.append(dict(ids=gen.output_ids, stats=gen.draft_stats,
                           scheduled=metrics.scheduled_ts, first=metrics.first_token_ts,
                           post_s=finished[gen.request_id]-gen.received_at))
    if max(r["scheduled"] for r in result) > min(r["first"] for r in result):
        raise RuntimeError("probe did not co-schedule all requests")
    print(flags, "scheduler and attributed totals", sums, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plain", "ngram"))
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    tok = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    tasks = load_tasks(DATA/"r2/3001", "hotpot", tok, example=True)
    inputs = [tokens(t.common + t.paths[0][0].inputs) for t in tasks[:3]]
    with (DATA.parent/"runs"/f"gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = args.mode == "ngram"
        rt = Runtime(MODEL, args.gpu, 512, 4096, ngram=spec, max_num_seqs=3)
        rt.generate(tuple(tok.encode("Read and repeat the following text. " * 10).ids), 32)
        disabled = probe(rt, inputs, [False]*3)
        result = dict(gpu=args.gpu, inputs=inputs, disabled=disabled)
        if spec:
            result["mixed"] = probe(rt, inputs, [True, False, True])
            base = json.loads((args.out/"plain.json").read_text())
            if base["gpu"] != args.gpu or base["inputs"] != list(map(list, inputs)):
                raise ValueError("probe inputs differ")
            for name, group in (("plain", base["disabled"]), ("off", disabled)):
                print(name, "ms/post token", 1000*sum(g["post_s"] for g in group)
                      /sum(len(g["ids"])-1 for g in group))
            print("opt-out token equality", [a["ids"] == list(b["ids"])
                                              for a, b in zip(base["disabled"], disabled)])
        with (args.out/f"{args.mode}.json").open("x") as dest:
            json.dump(result, dest)


if __name__ == "__main__":
    main()
