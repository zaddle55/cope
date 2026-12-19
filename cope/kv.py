"""Block arithmetic and the segment model of a branch history (proposal v0.3, §3.1).

A history is an ordered tuple of segments. Branches that share a prefix share the same
segment objects, so one resident segment occupies one copy of KV however many branches
reference it. Segment lengths are assumed block-aligned, as in the proposal's examples.
"""

from __future__ import annotations

from dataclasses import dataclass

from cope.protocol import Span


def floor_to_blocks_tok(tok: int, block_tok: int) -> int:
    """Return tok rounded down to a whole number of blocks, in tokens."""
    if block_tok <= 0:
        raise ValueError("block_tok must be positive")
    return block_tok * (tok // block_tok)


def blocks_for_tok(tok: int, block_tok: int) -> int:
    """Return the number of blocks needed to hold tok tokens."""
    if block_tok <= 0:
        raise ValueError("block_tok must be positive")
    return -(-max(tok, 0) // block_tok)


@dataclass(frozen=True)
class Segment:
    """A block-aligned piece of history whose KV is kept or evicted as one unit."""

    seg_id: str
    len_tok: int
    short_len_tok: int | None = None  # set when the Harness may replace this segment

    def __post_init__(self) -> None:
        if self.len_tok <= 0:
            raise ValueError(f"segment {self.seg_id} must be non-empty")
        if self.short_len_tok is not None and not 0 < self.short_len_tok < self.len_tok:
            raise ValueError(f"segment {self.seg_id}: short record must be shorter")

    @property
    def replaceable(self) -> bool:
        """Return whether the Harness may replace this segment with a short record."""
        return self.short_len_tok is not None


@dataclass(frozen=True)
class History:
    """The serialized history of one branch as an ordered tuple of segments."""

    segments: tuple[Segment, ...]

    @property
    def len_tok(self) -> int:
        """Return the total length L of the history."""
        return sum(seg.len_tok for seg in self.segments)

    def start_tok(self, seg_id: str) -> int:
        """Return the token offset at which seg_id starts."""
        offset = 0
        for seg in self.segments:
            if seg.seg_id == seg_id:
                return offset
            offset += seg.len_tok
        raise KeyError(seg_id)

    def spans(self) -> tuple[Span, ...]:
        """Return the replaceable segments as protocol spans."""
        out = []
        offset = 0
        for seg in self.segments:
            if seg.short_len_tok is not None:
                out.append(Span(seg.seg_id, offset, offset + seg.len_tok, seg.short_len_tok))
            offset += seg.len_tok
        return tuple(out)

    def resident_prefix_tok(self, resident: set[str] | frozenset[str]) -> int:
        """Return the contiguous prefix length whose segments are all resident (h)."""
        hit = 0
        for seg in self.segments:
            if seg.seg_id not in resident:
                break
            hit += seg.len_tok
        return hit
