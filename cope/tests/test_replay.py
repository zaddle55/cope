"""Stage-A replay checks against the hand-computed §1 tables (proposal v0.3)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from cope.kv import History, Segment
from cope.sim.replay import GROUPS, Demand, End, Flags, ToolReturn, ToolStart, _rewrite, replay
from cope.sim.scenarios import section1_example


@pytest.mark.parametrize(
    ("label", "evicted", "miss_a", "miss_b"),
    [
        ("00", ("Z",), 0, 2_000),
        ("10", ("Y",), 2_000, 0),
        ("01", ("Z",), 0, 2_000),
        ("11", ("Y",), 500, 0),
    ],
)
def test_section1_four_groups(label: str, evicted: tuple[str, ...], miss_a: int, miss_b: int) -> None:
    sc = section1_example()
    flags = next(f for f in GROUPS if f.label == label)
    res = replay(sc.histories, sc.last_used_s, sc.events, flags, sc.cfg)
    assert evicted == res.evicted
    assert (miss_a, miss_b) == (res.miss_tok("A"), res.miss_tok("B"))


def test_fusion_choice_replaces_only_y() -> None:
    sc = section1_example()
    res = replay(sc.histories, sc.last_used_s, sc.events, Flags(True, True), sc.cfg)
    a_choice = next(c for c in res.choices if c.branch_id == "A")
    assert (10_000, ("Y",)) == (a_choice.true_hit_tok, a_choice.replaced)


@pytest.mark.parametrize(
    ("demand_tok", "plan", "replaced", "miss_a", "applied"),
    [
        # h = 10,000: the X edit would cut the hit prefix, so the whole plan is dropped.
        (2_000, "all", (), 2_000, False),
        (2_000, "last", ("Y",), 500, True),
        # h = 8,000: both edits start at or after h.
        (4_000, "all", ("X", "Y"), 1_000, True),
        (4_000, "last", ("Y",), 2_500, True),
    ],
)
def test_single_plan_with_h2e(
    demand_tok: int, plan: str, replaced: tuple[str, ...], miss_a: int, applied: bool
) -> None:
    sc = section1_example(demand_tok)
    res = replay(sc.histories, sc.last_used_s, sc.events, Flags(True, False, plan), sc.cfg)
    a_choice = next(c for c in res.choices if c.branch_id == "A")
    assert (replaced, miss_a, applied) == (
        a_choice.replaced,
        a_choice.miss_tok,
        a_choice.plan_applied,
    )
    assert 0 == res.miss_tok("B")


@pytest.mark.parametrize(("demand_tok", "replaced", "miss_a"), [
    (2_000, ("Y",), 500),
    (4_000, ("X", "Y"), 1_000),
])
def test_fusion_matches_the_better_plan_at_each_h(
    demand_tok: int, replaced: tuple[str, ...], miss_a: int
) -> None:
    # No plan fixed before h is known gets both rows: "last" loses 1,500 at h = 8,000 and
    # "all" loses 1,500 at h = 10,000.
    sc = section1_example(demand_tok)
    res = replay(sc.histories, sc.last_used_s, sc.events, Flags(True, True), sc.cfg)
    a_choice = next(c for c in res.choices if c.branch_id == "A")
    assert (replaced, miss_a) == (a_choice.replaced, a_choice.miss_tok)


def test_dropped_plan_costs_nothing_on_a_full_hit() -> None:
    sc = section1_example()  # without H2E, LRU evicts Z and A keeps h = 12,000
    res = replay(sc.histories, sc.last_used_s, sc.events, Flags(False, False, "all"), sc.cfg)
    a_choice = next(c for c in res.choices if c.branch_id == "A")
    assert (False, 0) == (a_choice.plan_applied, a_choice.miss_tok)


def test_plan_flag_excludes_e2h() -> None:
    with pytest.raises(ValueError):
        Flags(True, True, "all")
    assert "1p-last" == Flags(True, False, "last").label


def test_ended_branch_tail_goes_first_only_with_h2e() -> None:
    # B ends before the demand and A returns soon. With H2E the Engine knows Z has no live
    # user, so Z costs nothing to evict while Y would be recomputed by A.
    sc = section1_example()
    events = [
        ToolStart(0.0, "A", 5.0, 10.0, 3),
        End(0.5, "B"),
        Demand(1.0, "new", 2_000),
    ]
    sc_end = replace(sc, last_used_s={**sc.last_used_s, "Z": 0.0, "Y": -5.0})
    with_h2e = replay(sc_end.histories, sc_end.last_used_s, events, Flags(True, False), sc.cfg)
    without = replay(sc_end.histories, sc_end.last_used_s, events, Flags(False, False), sc.cfg)
    assert ("Z",) == with_h2e.evicted
    assert ("Y",) == without.evicted  # LRU only


def test_rewrite_renames_segments_after_first_change() -> None:
    hist = History((Segment("S", 8), Segment("X", 4, 2), Segment("Y", 4, 2)))
    out = _rewrite(hist, ("X",))
    assert ["S", "X~short", "Y~after"] == [s.seg_id for s in out.segments]
    assert 2 == out.segments[2].short_len_tok  # the renamed tail stays replaceable


def test_pool_never_exceeds_capacity() -> None:
    sc = section1_example()
    events = sc.events + [Demand(50.0, "big", 13_000), ToolReturn(60.0, "B")]
    with pytest.raises(ValueError):  # nothing left to evict: B's own segments are pinned
        replay(sc.histories, sc.last_used_s, events, Flags(True, True), sc.cfg)
