import json

from .archive import index_docs, lookup
from .citations import citation_prompt
from .r3 import Gaps


def test_tool_gap_excludes_both_endpoints_and_caps_reuse():
    gaps = Gaps()
    gaps.request(dict(branch="a", phase="checkpoint", finish_s=1), 11)
    gaps.leave("a", 96)
    gaps.request(dict(branch="b", phase="checkpoint", finish_s=2), 7)
    row = dict(branch="a", phase="tool", start_s=3, finish_s=4, original_hit_tok=128)
    gaps.request(row, 5)
    assert (1, 7, 2, 96) == tuple(row[k] for k in (
        "gap_requests", "gap_blocks", "gap_s", "kept_prefix_tok"))


def test_exact_citations_only():
    docs = {"A": ["first", "hidden"], "B": ["other"], "C": ["x"*2500]}
    refs = [["A", 0], ["A", 0], ["A", -1], ["A", True], ["B", 1], ["a", 0], ["C", 0]]
    prompt, stats = citation_prompt(json.dumps({"support": refs}), docs)
    assert 1 == prompt.count('["A", 0, "first"]')
    assert dict(invalid_n=4, omitted_n=1, retrieved_n=1) == stats
    assert "hidden" not in prompt and "other" not in prompt and "x"*2500 not in prompt
    assert 0 == citation_prompt("invalid", docs)[1]["retrieved_n"]


def test_archive_never_crosses_document_boundaries():
    index = index_docs([(1, 2, 3), (4, 1, 2, 6, 7, 8, 9)])
    assert [3] == lookup(index, (1, 2))
    assert [6, 7, 8] == lookup(index, (4, 1, 2))
    assert [] == lookup(index, (3, 4))
    assert [] == lookup(index, (2,))
