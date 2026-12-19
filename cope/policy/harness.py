"""Harness-side choice of the next history (proposal v0.3, §3.1).

Candidates keep the history as is or replace whole replaceable spans. A candidate is legal
only if its first changed token is not inside the reusable prefix, d_a >= h. Among legal
candidates the Harness picks the smallest estimated cost J(a); ties keep fewer rewrites.
This is the single-round version of J: the future-rounds term is left out until the
development set can estimate it, as the proposal allows.

plan_candidate() is the single-plan comparator: it fixes one rewrite plan before h is
known, and the Engine applies or drops it as a whole (policy.engine.plan_applies).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from cope.kv import blocks_for_tok, floor_to_blocks_tok
from cope.protocol import ResourceFeedback, Span

MAX_ELIGIBLE_SPANS = 12  # 2**12 subsets; more needs a smarter search, not a bigger loop

PlanMode = Literal["all", "last"]


@dataclass(frozen=True)
class CostModel:
    """Seconds charged per unit of work when comparing candidates."""

    prefill_s_per_tok: float
    queue_s_per_block: float = 0.0  # per estimated new block above the budget b


@dataclass(frozen=True)
class HarnessConfig:
    """Fixed knobs of the Harness policy."""

    block_tok: int
    out_reserve_tok: int
    cost: CostModel
    # Without E2H feedback the Harness assumes this fraction of the history is still cached.
    # 1.0 means "assume a full hit", which makes keeping the original the only legal choice.
    prior_hit_frac: float = 1.0


@dataclass(frozen=True)
class Candidate:
    """One way to build the next history from the current one."""

    replaced: tuple[str, ...]  # span ids, in history order
    len_tok: int  # L_a
    first_diff_tok: int  # d_a; equals the full length when nothing is replaced


@dataclass(frozen=True)
class Estimate:
    """Conservative estimate for one candidate under a given h and b."""

    candidate: Candidate
    reuse_tok: int  # H_a
    miss_tok: int  # U_a
    new_blocks: int  # N_a
    cost_s: float  # J(a)


def _replace(len_tok: int, spans: tuple[Span, ...]) -> Candidate:
    """Return the candidate that replaces spans (sorted by start), or the original if none."""
    if not spans:
        return Candidate((), len_tok, len_tok)
    saved = sum(s.saved_tok for s in spans)
    return Candidate(tuple(s.span_id for s in spans), len_tok - saved, spans[0].start_tok)


def enumerate_candidates(len_tok: int, spans: tuple[Span, ...], hit_tok: int) -> list[Candidate]:
    """Return the original plus every subset of spans that starts at or after hit_tok."""
    eligible = sorted((s for s in spans if s.start_tok >= hit_tok), key=lambda s: s.start_tok)
    if len(eligible) > MAX_ELIGIBLE_SPANS:
        raise ValueError(f"{len(eligible)} eligible spans; limit is {MAX_ELIGIBLE_SPANS}")
    return [
        _replace(len_tok, combo)
        for size in range(len(eligible) + 1)
        for combo in combinations(eligible, size)
    ]


def plan_candidate(
    len_tok: int, spans: tuple[Span, ...], cfg: HarnessConfig, mode: PlanMode
) -> Candidate:
    """Return a rewrite plan fixed before h is known (single-plan comparator).

    A span is worth replacing if the prefill time it saves exceeds its rewrite and expected
    restore time, assuming it would otherwise be recomputed. "all" plans every such span;
    "last" plans only the one that starts last, whose first edit lies deepest and so is
    least likely to cut the hit prefix.
    """
    worth = tuple(
        sorted(
            (
                s
                for s in spans
                if s.saved_tok * cfg.cost.prefill_s_per_tok > s.gen_s + s.expected_restore_s
            ),
            key=lambda s: s.start_tok,
        )
    )
    return _replace(len_tok, worth if mode == "all" else worth[-1:])


def estimate(
    cand: Candidate,
    spans_by_id: dict[str, Span],
    hit_tok: int,
    budget_blocks: int | None,
    cfg: HarnessConfig,
) -> Estimate:
    """Return H_a, U_a, N_a and J(a) for one candidate (proposal §3.1)."""
    reuse = floor_to_blocks_tok(min(hit_tok, cand.first_diff_tok), cfg.block_tok)
    miss = cand.len_tok - reuse
    new_blocks = blocks_for_tok(miss + cfg.out_reserve_tok, cfg.block_tok)
    over_budget = 0 if budget_blocks is None else max(0, new_blocks - budget_blocks)
    rewrite_s = sum(
        spans_by_id[sid].gen_s + spans_by_id[sid].expected_restore_s for sid in cand.replaced
    )
    cost = (
        rewrite_s
        + over_budget * cfg.cost.queue_s_per_block
        + miss * cfg.cost.prefill_s_per_tok
    )
    return Estimate(cand, reuse, miss, new_blocks, cost)


def assumed_hit_tok(len_tok: int, feedback: ResourceFeedback | None, cfg: HarnessConfig) -> int:
    """Return h from E2H feedback, or the static prior when feedback is off."""
    if feedback is not None:
        return feedback.hit_tok
    return int(cfg.prior_hit_frac * len_tok)


def choose_history(
    len_tok: int,
    spans: tuple[Span, ...],
    feedback: ResourceFeedback | None,
    cfg: HarnessConfig,
) -> Estimate:
    """Return the estimate of the cheapest legal candidate; ties keep fewer rewrites."""
    hit = assumed_hit_tok(len_tok, feedback, cfg)
    budget = None if feedback is None else feedback.budget_blocks
    by_id = {s.span_id: s for s in spans}
    estimates = [
        estimate(c, by_id, hit, budget, cfg) for c in enumerate_candidates(len_tok, spans, hit)
    ]
    return min(estimates, key=lambda e: (e.cost_s, len(e.candidate.replaced)))
