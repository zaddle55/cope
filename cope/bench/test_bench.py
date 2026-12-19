"""Protocol integration tests with tiny token streams and no model downloads."""
import json
from types import SimpleNamespace

import pytest

from cope.protocol import Intent
from .live import checkpoints, gpu_metrics, horizon_pairs, reserve, score, session
from .pool import Pool
from .quality import grade, p75
from .r2_summary import by_root
from .run import Config, GROUPS, TOOL_S, arrivals, replay
from .v1 import CacheEvents, promote
from .workloads import Piece, Step, Task, hotpot, qa_scores


class Codec:
    def encode(self, value, add_special_tokens=False):
        return SimpleNamespace(ids=list(value.encode()))

    def decode(self, ids):
        return bytes(ids).decode()


def test_shared_blocks_and_recomputation():
    pool = Pool(3, 2, False, 1)
    a = (1, 2, 3, 4)
    b = (1, 2, 5, 6)
    pool.serve(a, (), 0)
    pool.serve(b, (), 1)
    assert 3 == len(pool.used)
    assert 2 == pool.hit(a)
    assert 4 == pool.hit(a+(7,))
    pool.serve((8, 9), (), 2)
    assert 2 == pool.hit(a+(7,))
    assert 4 == pool.hit(b+(7,))
    assert 2 == pool.serve(a+(7,), (), 3)["rebuilt_tok"]
    with pytest.raises(ValueError, match="pool has"):
        pool.serve(tuple(range(7)), (), 5)


def test_h2e_can_protect_older_prefix_and_release_it():
    a, b = (1, 2), (3, 4)
    pool = Pool(2, 2, True, 3)
    pool.serve(a, (), 0)
    pool.waiting(Intent("A", 1, (), 1, 2, 1, 0), a)
    pool.serve(b, (), 1)
    pool.serve((5, 6), (), 2)
    assert 2 == pool.hit(a+(9,))
    assert 0 == pool.hit(b+(9,))
    pool.forget("A")
    pool.serve(b, (), 3)
    assert 0 == pool.hit(a+(9,))


def test_blind_request_cannot_destroy_hit():
    past = Piece((3,)*256, "obs", (1,))
    calls = (Step((past,), (4,), "read"), Step((Piece((8,)),), (5,), "read"))
    task = Task("a", (), (calls,))
    for group in GROUPS:
        rows = []
        out = replay([(0, task)], group, Config(100, prior=0), 42, Codec(), rows.append)
        req = [r for r in rows if r["event"] == "request"][-1]
        assert 256 == req["hit_tok"]
        assert (group[1] == "0") == req["rejected"]
        assert 0 == out["rewrites_n"]
        assert out["input_tok"] == out["prefill_tok"] + out["hit_tok"]


def test_admission_deferral_is_bounded_and_keeps_root_arrival():
    step = Step((Piece((1, 2, 3)),), (4,), "read")
    second = Step((Piece((5,)),), (6,), "read")
    schedule = [(0, Task("a", (), ((step, second),))), (0.01, Task("b", (), ((step,),)))]
    rows = []
    result = replay(schedule, "10", Config(4, block=2, output_reserve=4),
                    42, Codec(), rows.append)
    assert 1 == result["deferred_n"]
    job = next(r for r in rows if r["event"] == "job" and r["root"] == "b")
    assert 0.01 == job["arrival_s"]
    assert job["jct_s"] >= 3


def test_priority_never_moves_pinned_blocks():
    blocks = [SimpleNamespace(block_id=i, ref_cnt=int(i==1)) for i in range(4)]
    queue = SimpleNamespace(num_free_blocks=4, remove=blocks.remove, append=blocks.append,
                            get_all_free_blocks=lambda: blocks[:])
    assert 2 == promote(queue, {0: 1, 1: 2, 2: 0.5})
    assert [1, 3, 2, 0] == [b.block_id for b in blocks]


def test_kv_events_count_blocks_across_requests_and_clear_at_cell_boundary():
    events = CacheEvents()
    stored = type("BlockStored", (), {"block_hashes": [1, 2]})
    removed = type("BlockRemoved", (), {"block_hashes": [1]})
    cleared = type("AllBlocksCleared", (), {})
    events.publish(SimpleNamespace(events=[stored(), stored()]))
    assert (4, 0, 4) == (events.stored, events.evicted, events.resident)
    events.begin()
    events.publish(SimpleNamespace(events=[removed()]))
    assert (0, 1, 3) == (events.stored, events.evicted, events.resident)
    events.begin()
    events.publish(SimpleNamespace(events=[cleared(), stored()]))
    assert (2, 0, 2) == (events.stored, events.evicted, events.resident)


class Fake:
    def __init__(self):
        self.waiting = {}
        self.pool = SimpleNamespace(get_num_free_blocks=lambda: 10000)
        self.restored = False
        self.ttft_s = self.received_at = None
        self.events = CacheEvents()

    def lookup(self, ids):
        return [], 0

    def prioritize(self, now, horizon):
        return 0

    def generate(self, ids, limit):
        text = bytes(ids).decode()
        if "RESTORE doc0" in text and not self.restored:
            self.restored = True
            return "RESTORE doc0", 0, 1
        if "Compare both reports" in text:
            return '{"answer":"YES","support":[["document",0]]}', 0, 10
        return "report", 0, 1


def test_protection_pairs_keep_three_second_reservation():
    tok = Codec()
    task = hotpot(tok, dict(id="q", question="?", context={
        "title": [str(n) for n in range(10)], "sentences": [["x"]]*10}))
    for seed in range(1001, 1011):
        assert [("10", 3), ("10", 12), ("11", 3), ("11", 12)] == sorted(horizon_pairs(seed))
    engine = Fake()
    engine.waiting["test"] = (Intent("test", 1, (), 4, 12, 1, 0), ())
    assert 0 == reserve(engine, 0)
    assert 8 == reserve(engine, 5)
    seen = []
    def promote_waiting(now, horizon):
        seen.append(horizon)
        return 0
    engine.prioritize = promote_waiting
    session(engine, tok, [task], "10", 42, .1, lambda row: None, read_delay_s=0, protection_s=12)
    assert {12} == set(seen)


def test_calibration_pools_root_times_before_taking_nearest_rank():
    times = [30]*12 + [10]*12 + [20]*12
    assert 30 == p75(times)
    assert 27 == p75(list(range(36, 0, -1)))


def test_join_restore_and_scoring():
    tok = Codec()
    task = hotpot(tok, dict(id="q", question="?", context={
        "title": [str(n) for n in range(10)], "sentences": [["x"*400]]*10}))
    gold = {"q": {"answer": "yes", "supporting_facts": {"title": ["document"], "sent_id": [0]}}}
    for group in GROUPS:
        rows = []
        session(Fake(), tok, [task], group, 42, 1, rows.append, read_delay_s=0)
        assert len([r for r in rows if r["event"] == "restore"]) == int(group[1])
        assert bool([r for r in rows if r["event"] == "intent"]) == bool(int(group[0]))
        device = gpu_metrics(rows, [task], 42, 1, 512, False)
        assert 11 + int(group[1]) == device["calls_n"]
        assert 0 == device["recorded_tok"]
        assert 1 == score(rows, gold, 60)["passed_n"]
        assert 1 == score(rows, gold, 60)["goodput_per_min"]
        rows[-1]["finish_s"] = 61
        assert 0 == score(rows, gold, 60)["on_time_n"]
        rows[-1]["prediction"] = json.dumps({"answer": "yes", "support": []})
        assert 0 == score(rows, gold, 60)["passed_n"]
        with pytest.raises(ValueError, match="missing"):
            score(rows[:-1], gold, 60)
    assert arrivals([task], 1, 1.0)[0][0] == 0


def test_gpu_swe_uses_recorded_turns_and_rejects_incomplete_metrics(monkeypatch):
    monkeypatch.setitem(TOOL_S, "shell", 0.0)
    first = Step((Piece((65,)),), (66, 67), "shell")
    second = Step((Piece((68,)),), (69,), "shell")
    task = Task("issue", (), ((first, second),))
    for group in GROUPS:
        seen = []
        engine = Fake()
        def generate(ids, limit):
            seen.append((ids, limit))
            return "discard", 0, 1
        engine.generate = generate
        rows = []
        session(engine, Codec(), [task], group, 42, 1, rows.append)
        assert [((65, 66, 67), 1), ((65, 66, 67, 68, 69), 1)] == seen
        stats = gpu_metrics(rows, [task], 42, 1, 4096, False)
        assert 3 == stats["recorded_tok"]
        assert 5 == stats["prompt_prefill_tok"]
        assert "passed_n" not in stats
        request = next(r for r in rows if r["event"] == "request")
        request["resident_n"] = 1
        with pytest.raises(ValueError, match="accounting"):
            gpu_metrics(rows, [task], 42, 1, 4096, False)
        rows.remove(request)
        with pytest.raises(ValueError, match="missing"):
            gpu_metrics(rows, [task], 42, 1, 4096, False)


def test_reused_recorded_tokens_do_not_count_as_prompt_hits():
    r = dict(event="request", root="issue", prompt_tok=20, cached_tok=32,
             prompt_prefill_tok=0, selected=[])
    s = dict(r, prompt_tok=40, cached_tok=16, prompt_prefill_tok=24, selected=["obs1"])
    assert dict(calls=2, rewrites=1, prompt=60, hit=36, prefill=24) == by_root([r, s])["issue"]


def test_review_respects_first_answer_and_time_budget():
    gold = {"q": {"answer": "yes", "supporting_facts": {"title": ["document"], "sent_id": [0]}}}
    good = '{"answer":"yes","support":[["document",0]]}'
    wrong = '{"answer":"no","support":[["Document 0",0]]}'
    job = dict(root="q", arrival_s=10, first_s=12, first_prediction=wrong,
               finish_s=13, prediction=good, review_finish_s=13, review_prediction=good)
    assert 1 == grade([job], gold, 3)["fixed_n"]
    assert 1 == grade([job], gold, 3)["q"]
    job.update(first_prediction=good, prediction=wrong, review_prediction=wrong)
    assert 1 == grade([job], gold, 3)["lost_n"]
    job.update(review_finish_s=14, prediction=good)
    assert 1 == grade([job], gold, 3)["q"]
    assert 0 == grade([job], gold, 1)["q"]
    assert 0 == grade([job], gold, 3)["review_complete_n"]
    assert 1 == qa_scores(wrong, gold["q"])["numbered"]
    assert 0 == qa_scores(wrong, gold["q"])["support_em"]
    assert 0 == qa_scores("invalid", gold["q"])["joint_f1"]


def test_immediate_review_uses_first_answer_and_is_separate():
    tok = Codec()
    task = hotpot(tok, dict(id="q", question="?", context={
        "title": [str(n) for n in range(10)], "sentences": [["x"*40]]*10}), example=True)
    class Reviewer(Fake):
        def generate(self, ids, limit, **kwargs):
            if kwargs:
                assert b"YES" in bytes(ids)
                assert kwargs["stop_at"] > 0
                return "changed", 0, 1
            return super().generate(ids, limit)
    rows = []
    session(Reviewer(), tok, [task], "11", 1, .1, rows.append, read_delay_s=0, review_budget=10)
    assert 12 == gpu_metrics(rows, [task], 1, .1, 512, False)["calls_n"]
    assert "review" == rows[-2]["phase"]
    assert "changed" == rows[-1]["prediction"]
    assert "YES" in rows[-1]["first_prediction"]


def test_shared_continuations_are_scored_separately():
    tok = Codec()
    task = hotpot(tok, dict(id="q", question="?", context={
        "title": [str(n) for n in range(10)], "sentences": [["x"*400]]*10}))
    gold = {"q": {"answer": "yes", "supporting_facts": {"title": ["document"], "sent_id": [0]}}}
    starts = checkpoints(Fake(), tok, [task])
    for group in GROUPS:
        rows = []
        session(Fake(), tok, [task], group, 42, 1, rows.append, read_delay_s=0, starts=starts)
        reads = [(r["branch"], r["turn"]) for r in rows
                 if r["event"] == "request" and not r["attempt"] and r["turn"]]
        assert sorted((f"q/{c}", i) for c in range(2) for i in range(2, 5)) == sorted(reads)
        device = gpu_metrics(rows, [task], 42, 1, 512, True)
        assert 7 + int(group[1]) == device["calls_n"]
        stats = score(rows, gold, 60, continuation=True)
        assert 1 == stats["crr"]
        assert "goodput_per_min" not in stats
        rows[-1]["finish_s"] = 61
        assert 0 == score(rows, gold, 60, continuation=True)["crr"]
