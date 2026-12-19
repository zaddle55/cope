"""Single-device HotpotQA load calibration and paired Qwen3 draft-length trials."""
import argparse
import fcntl
import json
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer

from .batch import observe_batches, run
from .interaction_inputs import INPUT, SEEDS
from .prepare import CALIBRATION_SEEDS, DATA
from .r1_summary import read
from .v1 import Runtime
from .workloads import MODEL, Piece, assistant, encode

MODELS = {"4b": MODEL, "8b": Path("work/models/Qwen3-8B")}
RUNS = DATA.parent / "runs"


def pressure(rows):
    """Fraction of wall time in scheduler steps with outstanding waiters."""
    duration = rows[-1]["duration_s"]
    waiting = [r for r in rows if r["event"] == "step" and r["waiting_n"]]
    fraction = sum(r["elapsed_s"] for r in waiting) / duration
    both = {r["end_s"] >= duration / 2 for r in waiting} == {False, True}
    return fraction, fraction >= .25 and both


def prefix(model, tok):
    from transformers import AutoTokenizer

    template = AutoTokenizer.from_pretrained(MODELS[model], local_files_only=True)
    sample = [{"role": "user", "content": "Test"}]
    base = template.apply_chat_template(sample, add_generation_prompt=False, enable_thinking=False)
    full = template.apply_chat_template(sample, add_generation_prompt=True, enable_thinking=False)
    suffix = encode(tok, "<think>\n\n</think>\n\n") if model == "8b" else ()
    if list(full) != [*base, *assistant(tok).tokens, *suffix]:
        raise ValueError("non-thinking prefix differs from local model template")
    return (Piece(suffix),) if suffix else ()


def execute(gpu, model, k, budget, cells):
    path = MODELS[model]
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    rt = Runtime(path, gpu, 512, 4096, ngram=bool(k), max_num_seqs=4, draft_len=k)
    suffix = prefix(model, tok)
    print("device", rt.gpu_uuid, model, "k", k, "non-thinking suffix", suffix, flush=True)
    steps = observe_batches(rt)
    for dest, seed, rate in cells:
        data = DATA / "r2" if seed in CALIBRATION_SEEDS else INPUT
        dest.parent.mkdir(parents=True, exist_ok=True)
        rt.generate(tuple(tok.encode("Repeat this exact sentence. " * 12).ids), 32)
        run(rt, steps, tok, dest, data / str(seed), seed, rate, 4,
            "ngram" if k else "plain", budget, scan=True, model=path, suffix=suffix)
        inspect(dest, model, k, seed, rate, gpu, budget)


def inspect(dest, model, k, seed, rate, gpu, budget):
    rows = read(dest)
    cfg = rows[0]
    if (cfg["model"], cfg["draft_len"], cfg["seed"], cfg["rate"], cfg["gpu"],
            cfg["deadline_s"], cfg["group"], cfg["cap"], cfg["blocks"], rows[-1]["event"]) != (
            str(MODELS[model]), k, seed, rate, gpu, budget, "11", 4, 512, "score"):
        raise ValueError(f"unexpected or incomplete cell {dest}")
    req = [r for r in rows if r["event"] == "request"]
    if any(r["thought_marker"] for r in req):
        raise ValueError(f"unexpected thinking token in {dest}")
    print(dest, "length stops", Counter(r["phase"] for r in req if r["length_stop"]),
          "preemptions", sum(r["preemptions"] for r in req), "queue", pressure(rows), flush=True)


def experiment(out, gpu):
    budget = json.loads((RUNS / "r2/qa/budgets.json").read_text())["full"]
    low = .9 * (12 / read(RUNS / "r4/dev.jsonl")[-1]["duration_s"])

    def launch(model, k, cells):
        todo = []
        for dest, seed, rate in cells:
            if dest.exists():
                inspect(dest, model, k, seed, rate, gpu, budget)
            else:
                todo.append((dest, seed, rate))
        if todo:
            print("starting", model, k, todo, flush=True)
            process = get_context("spawn").Process(target=execute,
                                                   args=(gpu, model, k, budget, todo))
            process.start()
            process.join()
            if process.exitcode:
                raise RuntimeError(f"{model} k={k} exited {process.exitcode}")

    def calibrate(model, rate):
        folder = out / "dev" / model / str(rate)
        cells = [(folder / f"{s}.jsonl", s, rate) for s in CALIBRATION_SEEDS]
        launch(model, 5, cells)
        results = [pressure(read(path)) for path, _, _ in cells]
        print("calibration", model, rate, results, flush=True)
        return mean(f for f, _ in results), sum(ok for _, ok in results) >= 2

    q_low, _ = calibrate("8b", low)
    for high in (.30, .45, .60, .80):
        target, sustained = calibrate("4b", high)
        if sustained:
            break
    q_high, _ = calibrate("8b", high)
    print("L", low, "H", high, "sustained_4b", sustained, "target", target, flush=True)
    rates = {"L": low, "H": high}
    if abs(q_high - target) > .10:
        # Match 8B to 4B at H using only dev queue fractions. Bound extra cost.
        lo, hi = (low, high) if q_high > target else (high, high * 2)
        if q_low > target:
            lo, hi = low / 2, low
        samples = {low: q_low, high: q_high}
        for _ in range(3):
            if min(abs(x - target) for x in samples.values()) <= .10:
                break
            mid = round((lo + hi) / 2, 6)
            samples[mid], _ = calibrate("8b", mid)
            if samples[mid] < target:
                lo = mid
            else:
                hi = mid
        best = min(samples, key=lambda r: abs(samples[r] - target))
        gap = abs(samples[best] - target)
        print("8b closest", best, "gap", gap, "matched", gap <= .10, flush=True)
        if best not in rates.values() and gap <= .10:
            rates["M"] = best

    for i, seed in enumerate(SEEDS):
        order = [0, 5, 3, 7]
        for j, k in enumerate(order[i:] + order[:i]):
            for model in (("4b", "8b") if j % 2 == 0 else ("8b", "4b")):
                cells = [(out / "eval" / model / level / f"k{k}" / f"{seed}.jsonl", seed, rate)
                         for level, rate in rates.items()
                         if (level == "L" or k >= 5) and (level != "M" or model == "8b")]
                launch(model, k, cells[::-1] if (i + (k == 7)) % 2 else cells)
    from .model_summary import summarize
    summarize(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with (RUNS / f"gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        experiment(args.out, args.gpu)
