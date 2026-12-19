"""Hand-computed cases for the Harness history choice (proposal v0.3, §1 and §3.1)."""

from __future__ import annotations

import pytest

from cope.policy.harness import (
    CostModel,
    HarnessConfig,
    choose_history,
    enumerate_candidates,
    plan_candidate,
)
from cope.protocol import ResourceFeedback, Span

CFG = HarnessConfig(block_tok=16, out_reserve_tok=0, cost=CostModel(prefill_s_per_tok=1e-4))
# Shared 8,000, then X and Y of 2,000 each; each may become a 500-token record.
SPANS = (Span("X", 8_000, 10_000, 500), Span("Y", 10_000, 12_000, 500))
LEN_TOK = 12_000


def feedback(hit_tok: int, budget_blocks: int = 10_000) -> ResourceFeedback:
    return ResourceFeedback("A", 0, hit_tok, budget_blocks, valid_until_s=0.0)


@pytest.mark.parametrize(
    ("hit_tok", "replaced", "miss_tok"),
    [
        (12_000, (), 0),
        (10_000, ("Y",), 500),
        (8_000, ("X", "Y"), 1_000),
    ],
)
def test_section1_table(hit_tok: int, replaced: tuple[str, ...], miss_tok: int) -> None:
    est = choose_history(LEN_TOK, SPANS, feedback(hit_tok), CFG)
    assert replaced == est.candidate.replaced
    assert miss_tok == est.miss_tok


def test_rewrite_inside_hit_prefix_is_excluded() -> None:
    cands = enumerate_candidates(LEN_TOK, SPANS, hit_tok=10_000)
    assert [(), ("Y",)] == [c.replaced for c in cands]


def test_original_first_diff_is_full_length() -> None:
    original = enumerate_candidates(LEN_TOK, SPANS, hit_tok=0)[0]
    assert (LEN_TOK, LEN_TOK) == (original.len_tok, original.first_diff_tok)


def test_without_feedback_prior_full_hit_keeps_original() -> None:
    est = choose_history(LEN_TOK, SPANS, None, CFG)
    assert () == est.candidate.replaced


def test_expensive_restore_keeps_original() -> None:
    # Replacing Y saves 1,500 tok x 1e-4 s = 0.15 s but expects 0.5 x 1 s of restore.
    spans = (SPANS[0], Span("Y", 10_000, 12_000, 500, restore_p_frac=0.5, restore_cost_s=1.0))
    est = choose_history(LEN_TOK, spans, feedback(10_000), CFG)
    assert () == est.candidate.replaced


def test_over_budget_blocks_add_queue_cost() -> None:
    cfg = HarnessConfig(16, 0, CostModel(prefill_s_per_tok=0.0, queue_s_per_block=1.0))
    # h = 8,000: original misses 4,000 tok = 250 blocks; with b = 100 it pays 150 s.
    est = choose_history(LEN_TOK, SPANS, feedback(8_000, budget_blocks=100), cfg)
    assert ("X", "Y") == est.candidate.replaced  # 1,000 tok = 63 blocks, within budget
    assert 0.0 == est.cost_s


@pytest.mark.parametrize(
    ("mode", "replaced", "first_diff_tok"),
    [("all", ("X", "Y"), 8_000), ("last", ("Y",), 10_000)],
)
def test_plan_candidate_modes(mode: str, replaced: tuple[str, ...], first_diff_tok: int) -> None:
    cand = plan_candidate(LEN_TOK, SPANS, CFG, mode)
    assert (replaced, first_diff_tok) == (cand.replaced, cand.first_diff_tok)


def test_plan_skips_spans_not_worth_rewriting() -> None:
    # Y saves 1,500 tok x 1e-4 s = 0.15 s but takes 0.2 s to rewrite, so "last" picks X.
    spans = (SPANS[0], Span("Y", 10_000, 12_000, 500, gen_s=0.2))
    assert ("X",) == plan_candidate(LEN_TOK, spans, CFG, "last").replaced


def test_span_rejects_non_shortening_record() -> None:
    with pytest.raises(ValueError):
        Span("bad", 0, 100, 100)
