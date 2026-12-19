"""Hand-computed cases for Engine eviction, admission and budget (proposal v0.3, §3.2)."""

from __future__ import annotations

import pytest

from cope.policy.engine import (
    BranchForecast,
    TailCandidate,
    admit,
    budget_blocks,
    eviction_loss_s_per_tok,
    informed_victim,
    lru_victim,
    p_return_by,
    plan_applies,
    reserve_blocks,
)

A = BranchForecast("A", return_lo_s=30.0, return_hi_s=60.0, remaining_calls_n=3)
B = BranchForecast("B", return_lo_s=5.0, return_hi_s=10.0, remaining_calls_n=3)
FORECASTS = {"A": A, "B": B}
Y = TailCandidate("Y", 2_000, last_used_s=-1.0, users=("A",), short_len_by_user=(("A", 500),))
Z = TailCandidate("Z", 2_000, last_used_s=-5.0, users=("B",))


@pytest.mark.parametrize(
    ("deadline_s", "p"), [(4.0, 0.0), (5.0, 0.0), (7.5, 0.5), (10.0, 1.0), (99.0, 1.0)]
)
def test_p_return_by_uniform_window(deadline_s: float, p: float) -> None:
    assert p == p_return_by(B, deadline_s)


def test_lru_evicts_oldest_tail() -> None:
    assert "Z" == lru_victim([Y, Z]).seg_id


def test_informed_keeps_tail_of_branch_returning_soon() -> None:
    # Window [1, 21]: B surely returns and needs Z; A cannot return before 30.
    assert "Y" == informed_victim([Y, Z], FORECASTS, 1.0, 20.0, 1e-4).seg_id


def test_loss_uses_short_record_for_shortenable_tail() -> None:
    late = {"A": BranchForecast("A", 0.0, 1.0, 1)}  # A surely returns
    # 500 tok x 1e-4 s / 2,000 freed tok
    assert pytest.approx(500 * 1e-4 / 2_000) == eviction_loss_s_per_tok(Y, late, 0.0, 5.0, 1e-4)


def test_tail_without_users_goes_first() -> None:
    orphan = TailCandidate("old", 2_000, last_used_s=100.0, users=())
    assert "old" == informed_victim([Z, orphan], FORECASTS, 1.0, 20.0, 1e-4).seg_id


def test_branch_with_no_further_calls_needs_nothing() -> None:
    done = {"B": BranchForecast("B", 5.0, 10.0, remaining_calls_n=0)}
    assert 0.0 == eviction_loss_s_per_tok(Z, done, 1.0, 20.0, 1e-4)


def test_reserve_counts_branches_likely_to_return() -> None:
    need = {"A": 40, "B": 30}
    assert 30 == reserve_blocks(FORECASTS, need, now_s=1.0, window_s=20.0)


def test_budget_and_admission() -> None:
    assert 70 == budget_blocks(free=50, reclaimable=40, reserve_others=15, committed=5)
    assert 0 == budget_blocks(free=0, reclaimable=0, reserve_others=10, committed=0)
    assert admit(first_round_blocks=60, free=50, reclaimable=40, reserve=25, committed=5)
    assert not admit(first_round_blocks=61, free=50, reclaimable=40, reserve=25, committed=5)


def test_plan_applies_only_if_hit_ends_at_or_before_first_edit() -> None:
    assert plan_applies(first_diff_tok=10_000, hit_tok=10_000)
    assert not plan_applies(first_diff_tok=8_000, hit_tok=10_000)
