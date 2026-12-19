"""CPU integration with the actual vLLM 0.11.2 allocator. No model or GPU required."""
import json
from importlib.util import find_spec
from types import MethodType, SimpleNamespace
from unittest import TestCase, skipUnless

from .v1 import NGRAM, CacheEvents, DraftStats, Runtime, forward_drafts, promote, track_drafts


def scheduler_like(requests, report):
    """Report drafts the way Scheduler.update_from_output does in vLLM 0.11.2."""
    scheduler = SimpleNamespace(requests=requests, make_spec_decoding_stats=report)

    def update(scheduler_output, accepted):
        agg = None
        for req_id in scheduler_output.num_scheduled_tokens:
            drafts = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            if req_id in scheduler.requests and drafts:
                agg = scheduler.make_spec_decoding_stats(
                    agg, num_draft_tokens=len(drafts), num_accepted_tokens=accepted[req_id])
        return agg

    scheduler.update_from_output = update
    return scheduler


# Three requests scheduled in this order. "c" finished earlier, so it is not reported.
STEP = SimpleNamespace(num_scheduled_tokens={"a": 4, "c": 2, "x": 1, "b": 3},
                       scheduled_spec_decode_tokens={"a": [1, 2, 3], "c": [4], "b": [5, 6]})


def count_reports(agg, num_draft_tokens, num_accepted_tokens):
    return (agg or 0) + 1


def output(request_id, token_ids, finished=False):
    return SimpleNamespace(
        request_id=request_id, finished=finished, num_cached_tokens=16,
        outputs=[SimpleNamespace(token_ids=list(token_ids), text=" ".join(map(str, token_ids)))],
        metrics=SimpleNamespace(queued_ts=1.0, first_token_ts=2.5))


def fake_runtime(steps, k=0):
    """A Runtime whose engine replays scripted step outputs. Needs no model or GPU."""
    rt = Runtime.__new__(Runtime)
    rt.added, rt.aborted = [], []
    script = iter(steps)

    def add(prompt, params):
        rt.added.append(params)
        return str(len(rt.added)-1)

    engine = SimpleNamespace(step=lambda: next(script), abort_request=rt.aborted.extend)
    rt.llm = SimpleNamespace(_add_request=add, llm_engine=engine)
    rt.params = dict
    rt.limit = 64
    rt.pool = SimpleNamespace(num_gpu_blocks=9, get_num_free_blocks=lambda: 5)  # 3 in use
    rt.core = SimpleNamespace(scheduler=SimpleNamespace(requests={}))
    rt.events, rt.drafts, rt.in_flight = CacheEvents(), DraftStats(k), {}
    return rt


class DraftStatsTest(TestCase):
    def test_summary_units(self):
        stats = DraftStats(3)
        stats.observe(3, 2)  # delivers 3 tokens
        stats.observe(1, 0)  # delivers 1 token
        # First token, then 4 decode steps: the two above and two without drafts.
        out = stats.summary(output_tok=7, decode_steps=4, peak_used_blocks=5)
        self.assertEqual((2, 4, 2, [1, 1, 0]),
                         (out["drafts"], out["proposed"], out["accepted"], out["accepted_by_pos"]))
        self.assertEqual((0.5, 0.5, 1.5), (out["coverage"], out["acceptance"], out["tok_per_step"]))
        self.assertEqual(out, json.loads(json.dumps(out)))

    def test_undefined_ratios_are_null(self):
        stats = DraftStats(3)
        self.assertEqual((None, None, None), tuple(
            stats.summary(output_tok=1, decode_steps=0, peak_used_blocks=1)[key]
            for key in ("coverage", "acceptance", "tok_per_step")))
        off = DraftStats(0).summary(output_tok=5, decode_steps=4, peak_used_blocks=2)
        self.assertEqual(("off", 0, None, None, 1.0), (
            off["mode"], off["proposed"], off["coverage"], off["acceptance"], off["tok_per_step"]))

    def test_rejects_impossible_counts(self):
        for proposed, accepted in ((4, 1), (2, 3), (0, 0)):
            with self.subTest(proposed=proposed, accepted=accepted), self.assertRaises(RuntimeError):
                DraftStats(3).observe(proposed, accepted)


class TrackDraftsTest(TestCase):
    def test_reports_go_to_their_own_requests(self):
        stats = {"a": DraftStats(3), "b": DraftStats(3)}
        scheduler = scheduler_like({"a", "b", "x"}, count_reports)
        track_drafts(scheduler, stats.__getitem__)
        self.assertEqual(2, scheduler.update_from_output(STEP, {"a": 2, "b": 0}))
        self.assertEqual([(1, 3, 2), (1, 2, 0)], [(s.drafts, s.proposed, s.accepted)
                                                   for s in (stats["a"], stats["b"])])

    def test_unmatched_reports_fail(self):
        stats = {"a": DraftStats(3), "b": DraftStats(3)}
        silent = scheduler_like({"a", "b"}, count_reports)
        silent.update_from_output = lambda scheduler_output, accepted: None
        shifted = scheduler_like({"a", "b"}, count_reports)
        scheduled = shifted.update_from_output
        # Reports b's drafts first, as if the scheduler's order were different.
        shifted.update_from_output = lambda out, accepted: scheduled(SimpleNamespace(
            num_scheduled_tokens={"b": 3, "a": 4},
            scheduled_spec_decode_tokens=out.scheduled_spec_decode_tokens), accepted)
        for scheduler in (silent, shifted):
            track_drafts(scheduler, stats.__getitem__)
            with self.assertRaises(RuntimeError):
                scheduler.update_from_output(STEP, {"a": 0, "b": 0})

    def test_forwarder_hands_over_the_executed_flag(self):
        flags, steps = [], iter([({"tokens": [3]}, True), ({}, False)])
        core = SimpleNamespace(step_fn=lambda: next(steps), post_step=flags.append)
        forward_drafts(core)
        self.assertEqual([({"tokens": [3]}, True), ({}, False)], [core.step_fn(), core.step_fn()])
        self.assertEqual([True, False], flags)


class QueueTest(TestCase):
    def test_concurrent_requests_close_independently(self):
        rt = fake_runtime([[], [output("0", [5])],
                           [output("0", [5, 6], finished=True), output("1", [7])]])
        a = rt.submit((1, 2, 3), 4)
        b = rt.submit((1, 2), 4, deadline=0.0)  # already late: aborted at its first output
        self.assertEqual([[], []], [rt.step(), rt.step()])
        self.assertEqual([a, b], rt.step())
        self.assertEqual(((5, 6), "5 6", 16, 1.5, False), (
            a.output_ids, a.text, a.cached_tok, a.ttft_s, a.aborted))
        self.assertEqual((1, 3), (a.draft_stats["decode_steps"], a.draft_stats["peak_used_blocks"]))
        self.assertEqual(((7,), True, ["1"]), (b.output_ids, b.aborted, rt.aborted))
        self.assertEqual({}, rt.in_flight)

    def test_queued_request_can_be_withdrawn(self):
        rt = fake_runtime([])
        request = rt.submit((1,), 4)
        rt.abort(request)
        self.assertEqual((["0"], True, (), None, 0), (
            rt.aborted, request.finished, request.output_ids, request.cached_tok,
            request.draft_stats["decode_steps"]))

    def test_unknown_response_fails(self):
        rt = fake_runtime([[output("9", [1])]])
        rt.submit((1,), 4)
        with self.assertRaises(RuntimeError):
            rt.step()

    def test_generate_keeps_its_serial_contract(self):
        rt = fake_runtime([[], [output("0", [5])], [output("0", [5, 6], finished=True)]])
        self.assertEqual(("5 6", 16, 2), rt.generate((1, 2), 4))
        self.assertEqual(((5, 6), 1.5, {}), (rt.output_ids, rt.ttft_s, rt.in_flight))
        self.assertEqual("off", rt.draft_stats["mode"])
        rt.submit((1,), 4)
        with self.assertRaises(RuntimeError):
            rt.generate((1,), 4)
        with self.assertRaises(ValueError):
            rt.submit((1,)*61, 4)

    def test_generate_counts_drafts_on_the_runtime(self):
        # archive.py attributes drafts from runtime.drafts deltas around each engine step.
        rt = fake_runtime([[output("0", [5])], [output("0", [5, 6, 7], finished=True)]], k=3)
        replay = rt.llm.llm_engine.step

        def step():
            if rt.in_flight["0"].delivered:  # where Runtime's tracker reports request "0"
                rt.in_flight["0"].drafts.observe(3, 1)
            return replay()

        rt.llm.llm_engine.step = step
        rt.generate((1, 2), 4)
        self.assertEqual((3, 1, 3), (rt.drafts.proposed, rt.drafts.accepted,
                                     rt.draft_stats["proposed"]))

    def test_timeline_and_preemptions_are_recorded(self):
        rt = fake_runtime([[], [output("0", [5], finished=True)]])
        request = rt.submit((1,), 4)
        rt.core.scheduler.requests["0"] = SimpleNamespace(num_preemptions=1)
        rt.step()
        del rt.core.scheduler.requests["0"]  # V1 frees a request in its finishing step
        rt.step()
        self.assertEqual(1, request.preemptions)
        self.assertTrue(request.submitted_at <= request.received_at <= request.closed_at)

    def test_speculation_opt_out_asks_for_logprobs(self):
        ngram, plain = fake_runtime([], k=3), fake_runtime([])
        on, off = ngram.submit((1,), 4), ngram.submit((1,), 4, speculate=False)
        plain.submit((1,), 4, speculate=False)
        self.assertEqual([None, 0, None], [p["logprobs"] for p in ngram.added + plain.added])
        self.assertEqual((3, 0), (on.drafts.k, off.drafts.k))


@skipUnless(find_spec("vllm") is not None, "use the COPE runtime environment")
class NgramTest(TestCase):
    def test_config_is_native_ngram_without_lookahead(self):
        from vllm.config import SpeculativeConfig

        config = SpeculativeConfig(**NGRAM)
        self.assertEqual(("ngram", 3, 2, 5), (config.method, config.num_speculative_tokens,
                                             config.prompt_lookup_min, config.prompt_lookup_max))
        self.assertFalse(config.use_eagle())  # V1 reserves no lookahead KV slots for n-gram

    def test_tracker_sees_what_the_scheduler_reports(self):
        from vllm.v1.core.sched.scheduler import Scheduler

        scheduler = scheduler_like({"a", "b"}, None)
        scheduler.log_stats, scheduler.num_spec_tokens = True, NGRAM["num_speculative_tokens"]
        scheduler.make_spec_decoding_stats = MethodType(Scheduler.make_spec_decoding_stats, scheduler)
        stats = {"a": DraftStats(3), "b": DraftStats(3)}
        track_drafts(scheduler, stats.__getitem__)
        agg = scheduler.update_from_output(STEP, {"a": 2, "b": 1})
        a, b = stats["a"], stats["b"]
        self.assertEqual((agg.num_drafts, agg.num_draft_tokens, agg.num_accepted_tokens),
                         (a.drafts+b.drafts, a.proposed+b.proposed, a.accepted+b.accepted))
        self.assertEqual(agg.num_accepted_tokens_per_pos, [x+y for x, y in zip(a.by_pos, b.by_pos)])

    def test_logprobs_opt_out_disables_drafting_for_greedy_requests(self):
        from vllm import SamplingParams
        from vllm.v1.spec_decode.utils import is_spec_decode_unsupported

        self.assertFalse(is_spec_decode_unsupported(SamplingParams(temperature=0)))
        self.assertTrue(is_spec_decode_unsupported(SamplingParams(temperature=0, logprobs=0)))
        # min_p cannot serve as the opt-out: greedy sampling resets it to 0.
        self.assertFalse(is_spec_decode_unsupported(SamplingParams(temperature=0, min_p=0.5)))

    def test_ngram_drafts_follow_an_earlier_match(self):
        import numpy as np
        from vllm.v1.spec_decode.ngram_proposer import NgramProposer

        max_len = 32
        spec = SimpleNamespace(**{k: v for k, v in NGRAM.items() if k != "method"})
        proposer = NgramProposer(SimpleNamespace(
            speculative_config=spec, model_config=SimpleNamespace(max_model_len=max_len),
            scheduler_config=SimpleNamespace(max_num_seqs=1),
            parallel_config=SimpleNamespace(tensor_parallel_size=1)))

        def propose(tokens):
            row = np.zeros((1, max_len), dtype=np.int32)
            row[0, :len(tokens)] = tokens
            return proposer.propose([np.array(tokens[-1:])], ["r"],
                                    np.array([len(tokens)], dtype=np.int32), row, set())[0]

        # The suffix 7, 8 appeared before; the k = 3 tokens after it become the draft.
        self.assertEqual([9, 10, 11], propose([7, 8, 9, 10, 11, 12, 7, 8]))
        # Only a one-token match exists, below prompt_lookup_min = 2: no draft.
        self.assertEqual([], propose([7, 9, 10, 11, 12, 13, 5, 7]))


@skipUnless(find_spec("vllm") is not None, "use the COPE runtime environment")
class BlockPoolTest(TestCase):
    def test_protection_changes_which_cached_block_is_reused(self):
        from vllm.distributed.kv_events import KVEventBatch
        from vllm.v1.core.block_pool import BlockPool

        for protect in (False, True):
            with self.subTest(protect=protect):
                pool = BlockPool(3, enable_caching=True, enable_kv_cache_events=True)
                counter = CacheEvents()

                def publish():
                    counter.publish(KVEventBatch(ts=0.0, events=pool.take_events()))

                blocks = pool.get_new_blocks(2)
                # Two independent single-block prefixes and one reserved null block.
                for i, block in enumerate(blocks):
                    item = SimpleNamespace(block_hashes=[bytes([i])*32],
                                           all_token_ids=[i]*16, lora_request=None)
                    pool.cache_full_blocks(item, [block], 0, 1, 16, 0)
                pool.free_blocks(blocks)
                publish()
                self.assertEqual((2, 2), (counter.stored, counter.resident))
                if protect:
                    self.assertEqual(1, promote(pool.free_block_queue, {blocks[0].block_id: 1}))
                counter.begin()
                allocated = pool.get_new_blocks(1)
                publish()
                self.assertIs(blocks[int(protect)], allocated[0])
                self.assertEqual((0, 1, 1), (counter.stored, counter.evicted, counter.resident))
                self.assertEqual(protect, pool.get_cached_block(bytes(32), [0]) is not None)
                pool.free_blocks(allocated)
                self.assertTrue(pool.reset_prefix_cache())
                publish()
                self.assertEqual(0, counter.resident)
