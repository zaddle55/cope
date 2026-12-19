"""Controlled event replay for stage A (proposal v0.3, §4.2).

A single KV pool holds segment-granular KV. Each event is applied under one of the four
groups (H2E on/off x E2H on/off). The replay checks that capacity is never exceeded and
that every history keeps a contiguous resident prefix, and records evictions, the history
each returning branch chose and the tokens it had to recompute.

Flags.plan replaces E2H with the single-plan comparator: the Harness fixes one rewrite
plan before h is known and the Engine applies it only if the real hit prefix ends at or
before its first edit, otherwise the original history is submitted.

Simplifications, to be lifted as stage A grows: one block size for all segments, the
budget b is the free pool only (no reclaimable or reserve terms), and admission is not
modelled (Demand events always enter, evicting as needed). Feedback and lookup happen at
the same instant, so E2H feedback is never stale here.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from cope.kv import History, Segment, floor_to_blocks_tok
from cope.policy.engine import (
    BranchForecast,
    TailCandidate,
    informed_victim,
    lru_victim,
    plan_applies,
)
from cope.policy.harness import (
    Candidate,
    HarnessConfig,
    PlanMode,
    choose_history,
    plan_candidate,
)
from cope.protocol import Intent, ResourceFeedback


@dataclass(frozen=True)
class Flags:
    """Which optional direction is switched on; plan selects the single-plan comparator."""

    h2e: bool
    e2h: bool
    plan: PlanMode | None = None

    def __post_init__(self) -> None:
        if self.e2h and self.plan is not None:
            raise ValueError("the single-plan comparator replaces E2H; set e2h=False")

    @property
    def label(self) -> str:
        """Return 00, 10, 01 or 11 as in the proposal, or e.g. 1p-last for a plan group."""
        if self.plan is not None:
            return f"{int(self.h2e)}p-{self.plan}"
        return f"{int(self.h2e)}{int(self.e2h)}"


GROUPS = (Flags(False, False), Flags(True, False), Flags(False, True), Flags(True, True))


@dataclass(frozen=True)
class ToolStart:
    """A branch starts waiting for a tool (H2E sends an intent if on)."""

    t_s: float
    branch_id: str
    return_lo_s: float
    return_hi_s: float
    remaining_calls_n: float


@dataclass(frozen=True)
class Demand:
    """Another session takes len_tok of KV until released."""

    t_s: float
    demand_id: str
    len_tok: int


@dataclass(frozen=True)
class Release:
    """A Demand frees its KV."""

    t_s: float
    demand_id: str


@dataclass(frozen=True)
class ToolReturn:
    """A branch's tool returns and the branch submits its next history."""

    t_s: float
    branch_id: str


@dataclass(frozen=True)
class End:
    """A branch finishes; with H2E the Engine learns that its references are gone."""

    t_s: float
    branch_id: str


Event = ToolStart | Demand | Release | ToolReturn | End


@dataclass(frozen=True)
class ReplayConfig:
    """Pool size, prediction window and the Harness policy settings."""

    capacity_tok: int
    window_s: float
    harness: HarnessConfig


@dataclass(frozen=True)
class Choice:
    """What one returning branch submitted and what it cost."""

    t_s: float
    branch_id: str
    true_hit_tok: int
    replaced: tuple[str, ...]
    miss_tok: int  # tokens actually recomputed for the old history
    plan_applied: bool | None = None  # set only under the single-plan comparator


@dataclass(frozen=True)
class ReplayResult:
    """Outcome of one replay under one group."""

    flags: Flags
    evicted: tuple[str, ...]
    choices: tuple[Choice, ...]

    def miss_tok(self, branch_id: str | None = None) -> int:
        """Return recomputed tokens of one branch, or of all branches."""
        return sum(c.miss_tok for c in self.choices if branch_id in (None, c.branch_id))


class _Replay:
    """Mutable replay state; use replay() instead."""

    def __init__(
        self,
        histories: dict[str, History],
        last_used_s: dict[str, float],
        flags: Flags,
        cfg: ReplayConfig,
    ) -> None:
        self.flags = flags
        self.cfg = cfg
        self.live: dict[str, History] = dict(histories)
        self.retired: list[History] = []  # kept only for prefix structure, not as users
        self.resident: dict[str, Segment] = {}
        self.last_used_s: dict[str, float] = {}
        self.intents: dict[str, Intent] = {}
        self.demands: dict[str, int] = {}
        self.pinned: set[str] = set()
        self.evicted: list[str] = []
        self.choices: list[Choice] = []
        for hist in histories.values():
            for seg in hist.segments:
                self.resident[seg.seg_id] = seg
                self.last_used_s[seg.seg_id] = last_used_s[seg.seg_id]
        self._check()

    # --- pool -------------------------------------------------------------------------

    def used_tok(self) -> int:
        return sum(s.len_tok for s in self.resident.values()) + sum(self.demands.values())

    def free_tok(self) -> int:
        return self.cfg.capacity_tok - self.used_tok()

    def _all_histories(self) -> list[History]:
        return list(self.live.values()) + self.retired

    def _tails(self) -> list[TailCandidate]:
        """Return resident, unpinned segments that no resident later segment depends on."""
        blocked: set[str] = set(self.pinned)
        for hist in self._all_histories():
            segs = hist.segments
            for cur, nxt in pairwise(segs):
                if nxt.seg_id in self.resident:
                    blocked.add(cur.seg_id)
        out = []
        for seg_id, seg in self.resident.items():
            if seg_id in blocked:
                continue
            users = tuple(
                b for b, h in self.live.items() if any(s.seg_id == seg_id for s in h.segments)
            )
            shorts = tuple(
                (b, span.short_len_tok)
                for b, intent in self.intents.items()
                for span in intent.spans
                if span.span_id == seg_id and b in users
            )
            out.append(TailCandidate(seg_id, seg.len_tok, self.last_used_s[seg_id], users, shorts))
        return out

    def _make_room(self, need_tok: int, now_s: float) -> None:
        while self.free_tok() < need_tok:
            cands = self._tails()
            if self.flags.h2e:
                forecasts = {b: BranchForecast.from_intent(i) for b, i in self.intents.items()}
                victim = informed_victim(
                    cands,
                    forecasts,
                    now_s,
                    self.cfg.window_s,
                    self.cfg.harness.cost.prefill_s_per_tok,
                )
            else:
                victim = lru_victim(cands)
            del self.resident[victim.seg_id]
            self.evicted.append(victim.seg_id)

    def _check(self) -> None:
        if self.used_tok() > self.cfg.capacity_tok:
            raise AssertionError(f"pool over capacity: {self.used_tok()}")
        for hist in self._all_histories():
            flags = [s.seg_id in self.resident for s in hist.segments]
            if any(later and not earlier for earlier, later in pairwise(flags)):
                raise AssertionError(f"non-contiguous resident prefix: {hist}")

    # --- events -----------------------------------------------------------------------

    def apply(self, ev: Event) -> None:
        if isinstance(ev, ToolStart):
            self._tool_start(ev)
        elif isinstance(ev, Demand):
            self._make_room(ev.len_tok, ev.t_s)
            self.demands[ev.demand_id] = ev.len_tok
        elif isinstance(ev, Release):
            del self.demands[ev.demand_id]
        elif isinstance(ev, ToolReturn):
            self._tool_return(ev)
        elif isinstance(ev, End):
            self.retired.append(self.live.pop(ev.branch_id))
            self.intents.pop(ev.branch_id, None)
        else:
            raise TypeError(f"unknown event {ev!r}")
        self._check()

    def _tool_start(self, ev: ToolStart) -> None:
        if not self.flags.h2e:
            return
        hist = self.live[ev.branch_id]
        self.intents[ev.branch_id] = Intent(
            ev.branch_id,
            0,
            hist.spans(),
            ev.return_lo_s,
            ev.return_hi_s,
            ev.remaining_calls_n,
            ev.t_s,
        )

    def _tool_return(self, ev: ToolReturn) -> None:
        hcfg = self.cfg.harness
        hist = self.live[ev.branch_id]
        true_hit = hist.resident_prefix_tok(set(self.resident))
        applied = None
        if self.flags.plan is not None:
            cand = plan_candidate(hist.len_tok, hist.spans(), hcfg, self.flags.plan)
            applied = plan_applies(cand.first_diff_tok, true_hit)
            if not applied:
                cand = Candidate((), hist.len_tok, hist.len_tok)
        else:
            feedback = None
            if self.flags.e2h:
                budget = max(0, self.free_tok()) // hcfg.block_tok
                feedback = ResourceFeedback(ev.branch_id, 0, true_hit, budget, ev.t_s)
            cand = choose_history(hist.len_tok, hist.spans(), feedback, hcfg).candidate
        # Charge the true hit, not the assumed one: without E2H the two can differ.
        reuse = floor_to_blocks_tok(min(true_hit, cand.first_diff_tok), hcfg.block_tok)
        self.choices.append(
            Choice(ev.t_s, ev.branch_id, true_hit, cand.replaced, cand.len_tok - reuse, applied)
        )
        new_hist = _rewrite(hist, cand.replaced)
        if new_hist != hist:
            self.retired.append(hist)
        self.live[ev.branch_id] = new_hist
        self.intents.pop(ev.branch_id, None)
        self.pinned = {s.seg_id for s in new_hist.segments}
        missing = [s for s in new_hist.segments if s.seg_id not in self.resident]
        self._make_room(sum(s.len_tok for s in missing), ev.t_s)
        for seg in missing:
            self.resident[seg.seg_id] = seg
        for seg in new_hist.segments:
            self.last_used_s[seg.seg_id] = ev.t_s
        self.pinned = set()


def _rewrite(hist: History, replaced: tuple[str, ...]) -> History:
    """Return the history after replacing spans; segments after the first change get new IDs.

    KV of every token after the first changed position depends on the changed prefix, so
    those segments cannot reuse their old KV even when their text is unchanged.
    """
    if not replaced:
        return hist
    out = []
    changed = False
    for seg in hist.segments:
        if seg.seg_id in replaced:
            assert seg.short_len_tok is not None
            out.append(Segment(f"{seg.seg_id}~short", seg.short_len_tok))
            changed = True
        elif changed:
            out.append(Segment(f"{seg.seg_id}~after", seg.len_tok, seg.short_len_tok))
        else:
            out.append(seg)
    return History(tuple(out))


def replay(
    histories: dict[str, History],
    last_used_s: dict[str, float],
    events: list[Event],
    flags: Flags,
    cfg: ReplayConfig,
) -> ReplayResult:
    """Return the outcome of replaying events in time order under one group."""
    state = _Replay(histories, last_used_s, flags, cfg)
    for ev in sorted(events, key=lambda e: e.t_s):
        state.apply(ev)
    return ReplayResult(flags, tuple(state.evicted), tuple(state.choices))
