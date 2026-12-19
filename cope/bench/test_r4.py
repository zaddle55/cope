from collections import defaultdict

from .batch import count_delivered
from .deadline_replay import count_choices
from .model_load import pressure
from .r4_summary import SEEDS, stages
from .v1 import DraftStats
from .time_budget import budget


def test_sustained_queue_requires_both_halves_and_wall_time():
    steps = [dict(event="step", end_s=t, elapsed_s=1, waiting_n=1) for t in (2, 6)]
    rows = [*steps, dict(event="score", duration_s=8)]
    assert (.25, True) == pressure(rows)
    steps[1]["end_s"] = 3
    assert (.25, False) == pressure(rows)
    steps[0]["waiting_n"] = 0
    assert (.125, False) == pressure(rows)


def test_position_counts_distinguish_truncated_drafts_and_delivery():
    stats = DraftStats(5)
    stats.observe(5, 4)
    stats.observe(2, 1)
    delivered = [0]*5
    count_delivered(delivered, 4, 2)
    count_delivered(delivered, 1, 2)
    assert [2, 2, 1, 1, 1] == stats.summary(5, 2, 1)["proposed_by_pos"]
    assert [2, 1, 1, 1, 0] == stats.by_pos
    assert [2, 1, 0, 0, 0] == delivered


def test_switches_are_distinct_from_robust_deadline_crossings():
    cases = [("a", "tool", 5., [(3., 4.), (6., 7.)], None),
             ("a", "tool", 5., [(3., 4.), (4.9, 5.1)], None),
             ("b", "tool", 5., [(4., 6.), (3., 4.)], None)]
    counts = count_choices(cases, [.5, .5])
    assert (3, 2, 1, 1, 1) == tuple(counts[k] for k in (
        "changes", "changed_roots", "stage_only", "uniform_only", "separated"))


def test_last_reader_path_closes_without_counting_sibling_twice():
    def call(child, ready, begin, end, phase):
        return dict(branch=f"r/{child}", phase=phase, turn=int(phase == "tool"),
                    ready_s=ready, start_s=begin, finish_s=end, queue_s=begin-ready,
                    ready_to_first_s=begin-ready+.25)

    calls = [call(0, 0, 0, 1, "first"), call(1, 0, 1, 3, "first"),
             call(0, 2, 3, 5, "tool"), call(-1, 5, 5, 7, "join")]
    job = dict(root="r", arrival_s=0., first_s=7., finish_s=7.)
    b = budget(job, calls, {("r/0", 0): 1})
    assert "r/0" == b["last_reader"]
    assert (7., 1., 1., .75, 4.25) == tuple(
        b[k] for k in ("jct_s", "tool_s", "queue_s", "submit_first_s", "generation_s"))


def test_crossover_uses_paired_completions_and_multiple_seeds():
    groups = defaultdict(dict)
    for seed in SEEDS:
        for mode in ("plain", "ngram"):
            for phase in ("tool", "review"):
                n = 5 if phase == "review" and mode == "plain" else 6
                for i in range(n):
                    fast = (mode == "ngram") == (phase == "tool")
                    groups[mode, phase, seed][i] = dict(
                        output_tok=3, post_s=.01 if fast else .02,
                        stats=dict(drafts=0, accepted=0, proposed=0, decode_steps=2))
    assert {"ngram"} == stages(groups, 1, "high")
