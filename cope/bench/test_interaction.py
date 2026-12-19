"""Cold checkpoint selection and same-input pair integrity."""
from types import SimpleNamespace

import pytest

from .interaction import variants
from .interaction_summary import paired_turns
from .workloads import Piece


def test_only_past_profitable_observation_is_replaced():
    header = Piece((3,)*16)
    old = Piece((4,)*256, "old", (8,))
    recent = Piece((5,)*256, "new", (9,))
    turn = SimpleNamespace(task=SimpleNamespace(key="q"), child=0, index=2,
                           history=(header, old), step=SimpleNamespace(inputs=(recent,)))
    pair = variants(turn, 511)
    assert header.tokens + old.tokens + recent.tokens == pair["original"]
    assert header.tokens + old.short + recent.tokens == pair["edit"]
    turn.history = (header,)
    assert variants(turn, 511) is None


def test_same_turn_pairs_check_cache_prompt_and_decoder():
    rows = [dict(seed=4001, root="q", child=0, mode=m, variant=v, gpu=0,
                 cached_tok=0, free_blocks=511, input_ids=ids)
            for v, ids in (("original", [1, 2, 3]), ("edit", [1, 3]))
            for m in ("plain", "ngram")]
    assert [tuple(rows)] == list(paired_turns(rows[::-1]))
    with pytest.raises(ValueError, match="incomplete"):
        list(paired_turns(rows[:-1]))
    with pytest.raises(ValueError, match="unmatched input"):
        list(paired_turns(rows[:-1]+[dict(rows[-1], input_ids=[1, 4])]))
    with pytest.raises(ValueError, match="cache state"):
        list(paired_turns(rows[:-1]+[dict(rows[-1], cached_tok=16)]))
