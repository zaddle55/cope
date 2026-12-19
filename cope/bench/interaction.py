"""COPE §6.1. One decoding mode per V1 process, shared cold-start inputs."""
import argparse
import fcntl
import json
import time
from pathlib import Path

from tokenizers import Tokenizer

from cope.policy.harness import CostModel, HarnessConfig, choose_history
from cope.protocol import ResourceFeedback

from .interaction_inputs import INPUT, SEEDS, load_starts
from .prepare import DATA
from .quality import run_cell
from .run import eligible, replace, tokens
from .v1 import Runtime
from .workloads import MODEL, load_tasks


def variants(turn, free_blocks):
    """Keep the ordinary 11 policy for the cold checkpoint, including its cost cutoff."""
    original = tokens(turn.history + turn.step.inputs)
    state = ResourceFeedback(f"{turn.task.key}/{turn.child}", turn.index, 0, free_blocks, 0)
    cfg = HarnessConfig(16, 128, CostModel(.0002, .002), .90)
    chosen = choose_history(len(original), eligible(turn.history), state, cfg).candidate
    if not chosen.replaced:
        return None
    edited = tokens(replace(turn.history, chosen.replaced) + turn.step.inputs)
    if len(edited) != chosen.len_tok or len(edited) >= len(original):
        raise ValueError("invalid cold-history edit")
    return {"original": original, "edit": edited}


def cold_start(runtime):
    if runtime.waiting or not runtime.core.scheduler.reset_prefix_cache():
        raise RuntimeError("failed to clear the preceding request")
    free = runtime.pool.get_num_free_blocks()
    # AllBlocksCleared is queued until the scheduler publishes the next step.
    if free != 511:
        raise RuntimeError(f"inconsistent cold cache, free={free}")
    return free


def measure(runtime, ids, free):
    _, hit = runtime.lookup(ids)
    start = time.monotonic()
    text, cached, n = runtime.generate(ids, 128)
    finish = time.monotonic()
    if runtime.events.resident != runtime.events.stored - runtime.events.evicted:
        raise RuntimeError("previous history leaked into the measured turn")
    if hit or cached or runtime.received_at is None or runtime.ttft_s is None:
        raise RuntimeError("expected cold prompt and first token")
    if not start <= runtime.received_at <= finish or len(runtime.output_ids) != n:
        raise RuntimeError("invalid generation timing or token count")
    return dict(input_ids=ids, output_ids=runtime.output_ids, free_blocks=free,
                cached_tok=cached, ttft_s=runtime.ttft_s,
                received_s=runtime.received_at-start, post_s=finish-runtime.received_at,
                elapsed_s=finish-start, stats=runtime.draft_stats, output_tok=n,
                restore_request=text.strip().startswith("RESTORE "),
                resident_n=runtime.events.resident, evicted_n=runtime.events.evicted)


def turns(runtime, starts, folder, seed, mode):
    count = proposed = 0
    with (folder/"turns.jsonl").open("x") as dest:
        for pair in starts.values():
            for turn in pair:
                free = cold_start(runtime)
                choices = variants(turn, free)
                if choices is None:
                    continue
                items = list(choices.items())
                if count % 2:
                    items.reverse()
                for i, (variant, ids) in enumerate(items):
                    if i:
                        free = cold_start(runtime)
                    result = measure(runtime, ids, free)
                    proposed += result["stats"]["proposed"]
                    print(json.dumps(dict(seed=seed, root=turn.task.key, child=turn.child,
                                          mode=mode, variant=variant, gpu=runtime.gpu,
                                          **result)), file=dest, flush=True)
                count += 1
    if count and mode == "ngram" and not proposed:
        raise RuntimeError("no draft tokens verified across this batch")
    print("eligible readers", seed, mode, count, "of", 2*len(starts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("turn", "closed"))
    parser.add_argument("mode", choices=("plain", "ngram"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    runs = DATA.parent/"runs"
    with (runs/f"gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime = Runtime(MODEL, args.gpu, 512, 4096, ngram=args.mode=="ngram")
        # An unrelated prompt warms the decoder and covers repeated n-grams.
        probe = tuple(tok.encode("Read and repeat the following text. " * 10).ids)
        runtime.generate(probe, 32)
        print("warmup", args.mode, runtime.draft_stats, flush=True)
        for seed in args.seeds:
            data = INPUT/str(seed)
            tasks = load_tasks(data, "hotpot", tok, example=True)
            starts = load_starts(data, tasks)
            folder = args.out/args.phase/str(seed)/args.mode
            folder.mkdir(parents=True)
            if args.phase == "turn":
                turns(runtime, starts, folder, seed, args.mode)
                continue
            budgets = json.loads((runs/"r2"/"qa"/"budgets.json").read_text())
            if not budgets["example"]:
                raise ValueError("calibration requires the example prompt")
            for scenario in ("resume", "full"):
                cell = folder/scenario
                cell.mkdir()
                initial = starts if scenario == "resume" else None
                reverse = (seed % 2 == 0) ^ (scenario == "full") ^ (args.mode == "ngram")
                for group in (("11", "00") if reverse else ("00", "11")):
                    run_cell(runtime, tok, tasks, data, cell, seed, group, initial,
                             True, budgets[scenario], False)


if __name__ == "__main__":
    main()
