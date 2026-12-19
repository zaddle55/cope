"""Hand-checkable replay scenarios (proposal v0.3, §1)."""

from __future__ import annotations

from dataclasses import dataclass

from cope.kv import History, Segment
from cope.policy.harness import CostModel, HarnessConfig
from cope.sim.replay import Demand, Event, Release, ReplayConfig, ToolReturn, ToolStart

BLOCK_TOK = 16
PREFILL_S_PER_TOK = 1e-4  # any positive value; the §1 example only compares token counts


@dataclass(frozen=True)
class Scenario:
    """Initial pool contents, access times, events and settings of one replay."""

    histories: dict[str, History]
    last_used_s: dict[str, float]
    events: list[Event]
    cfg: ReplayConfig


def section1_example(demand_tok: int = 2_000) -> Scenario:
    """Return the §1 example: A and B share 8,000 tokens; A has X, Y and B has Z.

    X and Y may each be replaced by a 500-token record; Z must stay verbatim. Both
    branches wait for tools, B returns first, Z is least recently used, and a new session
    needs demand_tok while the pool is full. The session leaves before either return.
    With H2E, 2,000 evicts Y (A returns to h = 10,000) and 4,000 evicts Y and X (h = 8,000).
    """
    shared = Segment("S", 8_000)
    x = Segment("X", 2_000, short_len_tok=500)
    y = Segment("Y", 2_000, short_len_tok=500)
    z = Segment("Z", 2_000)
    histories = {"A": History((shared, x, y)), "B": History((shared, z))}
    last_used_s = {"S": -1.0, "X": -1.0, "Y": -1.0, "Z": -5.0}
    events: list[Event] = [
        ToolStart(0.0, "A", return_lo_s=30.0, return_hi_s=60.0, remaining_calls_n=3),
        ToolStart(0.0, "B", return_lo_s=5.0, return_hi_s=10.0, remaining_calls_n=3),
        Demand(1.0, "new", demand_tok),
        Release(4.0, "new"),
        ToolReturn(8.0, "B"),
        ToolReturn(40.0, "A"),
    ]
    harness = HarnessConfig(
        block_tok=BLOCK_TOK, out_reserve_tok=0, cost=CostModel(PREFILL_S_PER_TOK)
    )
    cfg = ReplayConfig(capacity_tok=14_000, window_s=20.0, harness=harness)
    return Scenario(histories, last_used_s, events, cfg)
