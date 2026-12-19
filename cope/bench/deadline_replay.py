"""CPU diagnostic for R3 resume decisions. No counterfactual outputs are observed."""
import heapq
from collections import Counter
from math import ceil
from statistics import mean, median

from tokenizers import Tokenizer

from .interaction_inputs import INPUT, SEEDS
from .prepare import DATA
from .r1_summary import paired_arrivals, read
from .workloads import MODEL, load_tasks


def fit(requests, staged):
    # Fit TTFT on the fitting fold, excluding extreme startup latency.
    first = [r["ready_to_first_s"] - r["queue_s"] for r in requests]
    limit = sorted(first)[int(.95 * len(first))]
    points = [(r["prompt_prefill_tok"], t) for r, t in zip(requests, first) if t <= limit]
    x, y = map(mean, zip(*points))
    slope = max(0., sum((a-x)*(b-y) for a, b in points) / sum((a-x)**2 for a, _ in points))
    base = max(0., y-slope*x)
    costs = {}
    for phase in ("checkpoint", "tool", "join"):
        group = [r for r in requests if r["phase"] == phase]
        rates = group if staged else requests
        seconds = sum(r["finish_s"]-r["ready_s"]-r["ready_to_first_s"] for r in rates)
        speed = seconds / sum(r["output_tok"]-1 for r in rates)
        costs[phase] = (base + speed*mean(r["output_tok"]-1 for r in group),
                        mean(r["prompt_prefill_tok"] for r in group))
    return costs, slope


def forecast(current, active, seen, model, prefill, rate):
    """FCFS projection: two readers at turns 2..4, then one join on a serial engine."""
    costs, slope = model
    now, target = current["start_s"], current["root"]
    todo = [(at, root, child, turn) for (root, child), (at, turn) in active.items()
            if f"{root}/{child}" != current["branch"]]
    # Unknown arrivals use mean spacing, never their realized timestamps.
    for i in range(1, 13-seen):
        todo.extend((now+i/rate, f"future{i}", j, 2) for j in (0, 1))
    heapq.heapify(todo)
    root, child, turn = target, int(current["branch"].split("/")[-1]), current["turn"]
    while True:
        phase = "join" if child == -1 else "checkpoint" if turn == 2 else "tool"
        fixed, typical = costs[phase]
        now += fixed + slope*(typical if prefill is None else prefill)
        prefill = None
        if child == -1:
            if root == target:
                return now
        elif turn < 4:
            heapq.heappush(todo, (now+.5, root, child, turn+1))
        elif not any(r == root for _, r, _, _ in todo):
            heapq.heappush(todo, (now, root, -1, 0))
        at, root, child, turn = heapq.heappop(todo)
        now = max(now, at)


def estimate(batch, models):
    cfg, requests, arrivals, savings, finishes = batch
    seen, active = set(), {}
    for r in requests:
        for key, at in arrivals.items():
            if at <= r["start_s"] and key not in seen:
                seen.add(key)
                for child in (0, 1):
                    active[key, child] = (at, 2)
        root, child = r["root"], int(r["branch"].split("/")[-1])
        if r["selected"]:
            delta = sum(savings[root, doc] for doc in r["selected"])
            short = r["prompt_tok"] - r["original_hit_tok"]
            # The policy sees the prefix lookup, not the eventual cache hit.
            estimates = [tuple(forecast(r, active, len(seen), m, size, cfg["rate"])
                               for size in (short, short+delta)) for m in models]
            yield root, r["phase"], arrivals[root]+cfg["deadline_s"], estimates, finishes[root]
        # Only past completions can affect the next decision.
        del active[root, child]
        if child >= 0:
            if r["turn"] < 4:
                active[root, child] = (r["finish_s"]+.5, r["turn"]+1)
            elif (root, 1-child) not in active:
                active[root, -1] = (r["finish_s"], 0)


def count_choices(cases, margins):
    totals, roots = Counter(), set()
    for root, phase, due, forecasts, _ in cases:
        totals[phase] += 1
        # Prefer original when feasible. Otherwise use the faster feasible option.
        # If neither fits, use the faster one (original on a tie).
        short = [long > due and small < long for small, long in forecasts]
        totals["uniform_short"] += short[0]
        totals["stage_short"] += short[1]
        if short[0] == short[1]:
            continue
        totals["changes"] += 1
        roots.add(root)
        i = int(short[1])
        small, long = forecasts[i]
        if small <= due < long:
            totals["stage_only" if i else "uniform_only"] += 1
            if small+margins[i] <= due < long-margins[i]:
                totals["separated"] += 1
    totals["changed_roots"] = len(roots)
    return totals


def main():
    tok = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    batches = []
    for seed in SEEDS:
        rows = read(DATA.parent/"runs"/"r3"/"load"/str(seed)/"0.4"/"11-A.jsonl")
        requests = [r for r in rows if r["event"] == "request"]
        if len(requests) != 84 or rows[0]["mode"] != "ngram" or any(r["attempt"] for r in requests):
            raise ValueError("expected complete R3 n-gram continuations without restores")
        savings = {(t.key, p.handle): len(p.tokens)-len(p.short)
                   for t in load_tasks(INPUT/str(seed), "hotpot", tok, example=True)
                   for path in t.paths for step in path for p in step.inputs if p.short}
        finishes = {r["root"]: r["first_s"] for r in rows if r["event"] == "job"}
        batches.append((rows[0], requests, paired_arrivals(rows, None), savings, finishes))
    if len(set().union(*(b[2] for b in batches))) != 36:
        raise ValueError("overlapping folds")
    totals = Counter()
    for i, test in enumerate(batches):
        train, calibration = batches[(i+1)%3], batches[(i+2)%3]
        models = [fit(train[1], staged) for staged in (False, True)]
        errors = list(estimate(calibration, models))
        # P90 absolute error of the observed short trajectory, reused as a
        # sensitivity margin for both candidates, not a bound on the unseen one.
        margins = [sorted(abs(est[j][0]-actual) for _, _, _, est, actual in errors)
                   [ceil(.9*len(errors))-1] for j in (0, 1)]
        cases = list(estimate(test, models))
        counts = count_choices(cases, margins)
        gaps = [long-small for _, _, _, fs, _ in cases for small, long in fs[1:]]
        print(SEEDS[i], "margin_s", margins, "median_predicted_gap_s", median(gaps), counts)
        totals.update(counts)
    for field in ("checkpoint", "tool", "uniform_short", "stage_short", "changes",
                  "changed_roots", "stage_only", "uniform_only", "separated"):
        print(field, totals[field])


if __name__ == "__main__":
    main()
