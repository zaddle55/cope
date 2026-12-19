"""Engine-side eviction, admission and budget (proposal v0.3, §3.2).

Without H2E the Engine only has its own access record and evicts the least recently used
tail. With H2E it also knows which live branches reference a tail, when each branch is
likely to return and whether the Harness may shorten the tail, and evicts the tail with the
smallest expected recompute time per freed token.
"""

from __future__ import annotations

from dataclasses import dataclass

from cope.protocol import Intent


@dataclass(frozen=True)
class TailCandidate:
    """A resident segment that can be evicted without breaking any resident prefix."""

    seg_id: str
    len_tok: int  # unique tokens freed; shared KV is stored once
    last_used_s: float
    users: tuple[str, ...]  # live branches that reference it (known only with H2E)
    short_len_by_user: tuple[tuple[str, int], ...] = ()  # users that may shorten it


@dataclass(frozen=True)
class BranchForecast:
    """What the Engine believes about one waiting branch, taken from its H2E intent."""

    branch_id: str
    return_lo_s: float
    return_hi_s: float
    remaining_calls_n: float

    @classmethod
    def from_intent(cls, intent: Intent) -> BranchForecast:
        """Return the forecast carried by an H2E intent."""
        return cls(
            intent.branch_id, intent.return_lo_s, intent.return_hi_s, intent.remaining_calls_n
        )


def p_return_by(forecast: BranchForecast, deadline_s: float) -> float:
    """Return P(first return <= deadline) for a uniform return window."""
    lo, hi = forecast.return_lo_s, forecast.return_hi_s
    if deadline_s < lo:
        return 0.0
    if deadline_s >= hi:
        return 1.0
    return (deadline_s - lo) / (hi - lo)


def lru_victim(cands: list[TailCandidate]) -> TailCandidate:
    """Return the least recently used tail."""
    if not cands:
        raise ValueError("no evictable tail")
    return min(cands, key=lambda c: (c.last_used_s, c.seg_id))


def eviction_loss_s_per_tok(
    cand: TailCandidate,
    forecasts: dict[str, BranchForecast],
    now_s: float,
    window_s: float,
    prefill_s_per_tok: float,
) -> float:
    """Return expected recompute seconds per freed token if cand is evicted.

    Each user contributes P(return within the window) x P(still needs it) x recompute time.
    P(still needs it) is 0 when no further LLM call is predicted, else 1. A user that may
    shorten the tail would recompute only the short record. Summing over users can
    overestimate, since a later user may reuse the first user's rebuild.
    """
    shorts = dict(cand.short_len_by_user)
    deadline_s = now_s + window_s
    loss_s = 0.0
    for branch_id in cand.users:
        forecast = forecasts.get(branch_id)
        if forecast is None:  # running or unannounced branch: assume it needs the tail now
            weight = 1.0
        else:
            needs = 1.0 if forecast.remaining_calls_n >= 1 else 0.0
            weight = p_return_by(forecast, deadline_s) * needs
        loss_s += weight * shorts.get(branch_id, cand.len_tok) * prefill_s_per_tok
    return loss_s / cand.len_tok


def informed_victim(
    cands: list[TailCandidate],
    forecasts: dict[str, BranchForecast],
    now_s: float,
    window_s: float,
    prefill_s_per_tok: float,
) -> TailCandidate:
    """Return the tail with the smallest loss per freed token; ties go to the LRU tail."""
    if not cands:
        raise ValueError("no evictable tail")
    return min(
        cands,
        key=lambda c: (
            eviction_loss_s_per_tok(c, forecasts, now_s, window_s, prefill_s_per_tok),
            c.last_used_s,
            c.seg_id,
        ),
    )


def reserve_blocks(
    forecasts: dict[str, BranchForecast],
    need_blocks_by_branch: dict[str, int],
    now_s: float,
    window_s: float,
    p_min_frac: float = 0.5,
) -> int:
    """Return blocks held back for idle branches likely to return within the window.

    A conservative first version of the proposal's sampled quantile: a branch counts in
    full once its return probability within the window reaches p_min_frac.
    """
    deadline_s = now_s + window_s
    return sum(
        need_blocks_by_branch.get(branch_id, 0)
        for branch_id, forecast in forecasts.items()
        if p_return_by(forecast, deadline_s) >= p_min_frac
    )


def budget_blocks(free: int, reclaimable: int, reserve_others: int, committed: int) -> int:
    """Return the suggested new-block budget b for one request (never negative)."""
    return max(0, free + reclaimable - reserve_others - committed)


def admit(first_round_blocks: int, free: int, reclaimable: int, reserve: int, committed: int) -> bool:
    """Return whether a new session fits beside the reserve; otherwise it queues."""
    return first_round_blocks + reserve <= free + reclaimable - committed


def plan_applies(first_diff_tok: int, hit_tok: int) -> bool:
    """Return whether the Engine applies a submitted rewrite plan as a whole.

    Single-plan comparator, not cope's own policy: the plan is applied only if the real
    hit prefix ends at or before its first edit, otherwise the original history is used.
    """
    return hit_tok <= first_diff_tok
