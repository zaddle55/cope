"""Messages exchanged between the Harness and the Engine (proposal v0.3, §2).

H2E messages (branch events, intents) are switched on in groups 10 and 11. The E2H
resource feedback is switched on in groups 01 and 11. Requests and acks exist in every
group and never count as feedback. All token positions index the serialized prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class BranchEventKind(str, Enum):
    """Lifecycle events that change which branches may reuse a block."""

    FORK = "fork"
    SPAWN = "spawn"
    END = "end"
    REWRITE = "rewrite"


@dataclass(frozen=True)
class Span:
    """A replaceable old tool output at token positions [start_tok, end_tok)."""

    span_id: str
    start_tok: int
    end_tok: int
    short_len_tok: int  # length of the recoverable short record that replaces it
    gen_s: float = 0.0  # time to produce the short record (0 for deterministic records)
    restore_p_frac: float = 0.0  # estimated probability the original is fetched back
    restore_cost_s: float = 0.0  # time to fetch the original back once

    def __post_init__(self) -> None:
        if not 0 <= self.start_tok < self.end_tok:
            raise ValueError(f"bad span bounds [{self.start_tok}, {self.end_tok})")
        if not 0 < self.short_len_tok < self.end_tok - self.start_tok:
            raise ValueError("short record must be non-empty and shorter than the span")
        if not 0.0 <= self.restore_p_frac <= 1.0:
            raise ValueError("restore_p_frac must be in [0, 1]")

    @property
    def len_tok(self) -> int:
        """Return the original length of the span."""
        return self.end_tok - self.start_tok

    @property
    def saved_tok(self) -> int:
        """Return the prompt tokens removed by replacing the span."""
        return self.len_tok - self.short_len_tok

    @property
    def expected_restore_s(self) -> float:
        """Return the expected restore time charged to a candidate that replaces the span."""
        return self.restore_p_frac * self.restore_cost_s


# --- H2E ------------------------------------------------------------------------------


@dataclass(frozen=True)
class BranchEvent:
    """H2E: a branch was forked, spawned, ended or had its history rewritten."""

    branch_id: str
    parent_id: str | None
    version: int
    shared_prefix_end_tok: int  # a hint only; the Engine checks the real token prefix
    kind: BranchEventKind
    ts_s: float


@dataclass(frozen=True)
class Intent:
    """H2E: sent when a branch starts waiting for a tool."""

    branch_id: str
    version: int
    spans: tuple[Span, ...]
    return_lo_s: float  # predicted return window, absolute time
    return_hi_s: float
    remaining_calls_n: float  # predicted further LLM calls of this branch
    ts_s: float

    def __post_init__(self) -> None:
        if self.return_hi_s < self.return_lo_s:
            raise ValueError("return window must satisfy lo <= hi")


# --- E2H ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResourceFeedback:
    """E2H: answer to a Harness query after a tool returns and before the next submit."""

    branch_id: str
    version: int
    hit_tok: int  # h: reusable contiguous prefix of the current history
    budget_blocks: int  # b: suggested new-block budget for this request
    valid_until_s: float


# --- Base messages (all groups) -------------------------------------------------------


@dataclass(frozen=True)
class Request:
    """H->E: the history actually submitted."""

    request_id: str
    branch_id: str
    based_on_version: int  # history version the choice was made against
    version: int  # version of the submitted history
    len_tok: int
    first_diff_tok: int  # d_a: tokens identical to the based-on history from the start


@dataclass(frozen=True)
class Ack:
    """E->H: what the Engine accepted at first allocation."""

    request_id: str
    accepted_version: int
    hit_tok: int
    allocated_blocks: int
