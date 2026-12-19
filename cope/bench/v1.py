"""Single-owner vLLM 0.11.2 V1 adapter.

generate() runs one request to completion on an idle engine. submit() queues requests inside
V1, which runs up to max_num_seqs of them together; each step() advances V1 by one step.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from cope.policy.engine import BranchForecast, p_return_by
from cope.protocol import Intent

from .workloads import Tokens

# vLLM 0.11.2 native n-gram speculation (proposal v0.4 §6.1); the same model verifies.
NGRAM = {"method": "ngram", "num_speculative_tokens": 3,
         "prompt_lookup_min": 2, "prompt_lookup_max": 5}


def promote(queue, priorities: dict[int, float]) -> int:
    """Retain valuable reusable blocks longer without pinning or changing allocation."""
    if not priorities:
        return 0
    before = queue.num_free_blocks
    selected = [b for b in queue.get_all_free_blocks()
                if b.block_id in priorities and b.ref_cnt == 0]
    for b in sorted(selected, key=lambda b: priorities[b.block_id]):
        queue.remove(b)
        queue.append(b)
    if queue.num_free_blocks != before:
        raise RuntimeError("free count changed during cache promotion")
    return len(selected)


def check_device(gpu: int) -> tuple[int, str]:
    if gpu < 0:
        raise ValueError("invalid device")
    def query(field):
        return subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-" + field,
             "--format=csv,noheader,nounits"], text=True).strip()

    if query("compute-apps=pid") or int(query("gpu=memory.used")) > 256:
        raise RuntimeError(f"GPU {gpu} is already occupied")
    # MIG can leave gaps between physical and CUDA indices. V1 0.11.2 parses
    # CUDA_VISIBLE_DEVICES as integers. Enumerate in a child before CUDA init.
    uuid = query("gpu=uuid")
    probe = """
import ctypes as c
import uuid
driver = c.CDLL('libcuda.so.1')
count = c.c_int()
if driver.cuInit(0) or driver.cuDeviceGetCount(c.byref(count)):
    raise RuntimeError('cannot enumerate CUDA devices')
for i in range(count.value):
    buf = c.create_string_buffer(16)
    if driver.cuDeviceGetUuid_v2(buf, i):
        raise RuntimeError('cannot identify CUDA device')
    print('GPU-'+str(uuid.UUID(bytes=buf.raw)))
"""
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    devices = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    return devices.splitlines().index(uuid), uuid


class CacheEvents:
    """Count full cached blocks in V1's synchronous scheduler, without storing prompt data."""

    def __init__(self):
        self.resident = 0
        self.begin()

    def begin(self):
        self.stored = self.evicted = 0

    def publish(self, batch):
        for event in batch.events:
            kind = type(event).__name__
            if kind == "AllBlocksCleared":
                self.resident = 0
            elif kind == "BlockStored":
                self.stored += len(event.block_hashes)
                self.resident += len(event.block_hashes)
            elif kind == "BlockRemoved":
                self.evicted += len(event.block_hashes)
                self.resident -= len(event.block_hashes)
            else:
                raise ValueError(f"unexpected KV event {kind}")

    def shutdown(self):
        # Required by the scheduler. All updates are synchronous.
        pass


class DraftStats:
    """One request's draft counts as V1's scheduler reports them.

    Units in summary(): drafts counts verification steps that carried at least one draft
    token; proposed and accepted count draft tokens; decode_steps counts engine steps that
    delivered tokens to this request after its first one; peak_used_blocks counts KV blocks
    held by all running requests, the maximum sampled after each step while this request was
    in flight. coverage = drafts / decode_steps and acceptance =
    accepted / proposed are None (JSON null) when speculation is off or the denominator is
    zero, never 0. tok_per_step = (output tokens - 1) / decode_steps, None without decode.
    """

    def __init__(self, k: int):
        self.k = k
        self.begin()

    def begin(self):
        self.drafts = self.proposed = self.accepted = 0
        self.by_pos = [0]*self.k
        self.proposed_by_pos = [0]*self.k

    def observe(self, proposed: int, accepted: int):
        if not 0 <= accepted <= proposed <= self.k or not proposed:
            raise RuntimeError(f"inconsistent draft count {accepted}/{proposed}, k={self.k}")
        self.drafts += 1
        self.proposed += proposed
        self.accepted += accepted
        for i in range(proposed):
            self.proposed_by_pos[i] += 1
        for i in range(accepted):
            self.by_pos[i] += 1

    def summary(self, output_tok: int, decode_steps: int, peak_used_blocks: int) -> dict:
        def ratio(num, den):
            return num/den if self.k and den else None

        return {"mode": "ngram" if self.k else "off", "k": self.k,
                "drafts": self.drafts, "proposed": self.proposed, "accepted": self.accepted,
                "proposed_by_pos": list(self.proposed_by_pos),
                "accepted_by_pos": list(self.by_pos), "decode_steps": decode_steps,
                "coverage": ratio(self.drafts, decode_steps),
                "acceptance": ratio(self.accepted, self.proposed),
                "tok_per_step": (output_tok-1)/decode_steps if decode_steps else None,
                "peak_used_blocks": peak_used_blocks}


def track_drafts(scheduler, stats_for) -> None:
    """Attribute each draft report of V1's scheduler to its request, logged or not.

    update_from_output reports the requests that carried drafts in num_scheduled_tokens order,
    skipping requests it no longer holds. Each report goes to the next such request and must
    match its draft length. stats_for maps a request ID to that request's DraftStats.
    """
    update, report = scheduler.update_from_output, scheduler.make_spec_decoding_stats
    expected: list[tuple[str, int]] = []  # next report last

    def update_and_attribute(scheduler_output, model_runner_output):
        drafts = scheduler_output.scheduled_spec_decode_tokens
        expected[:] = [(r, len(drafts[r])) for r in reversed(scheduler_output.num_scheduled_tokens)
                       if drafts.get(r) and r in scheduler.requests]
        outputs = update(scheduler_output, model_runner_output)
        if expected:
            raise RuntimeError("scheduler skipped a draft report")
        return outputs

    def observe(spec_decoding_stats, num_draft_tokens, num_accepted_tokens):
        if not expected or expected[-1][1] != num_draft_tokens:
            raise RuntimeError("draft report does not match the scheduled drafts")
        stats_for(expected.pop()[0]).observe(num_draft_tokens, num_accepted_tokens)
        return report(spec_decoding_stats, num_draft_tokens=num_draft_tokens,
                      num_accepted_tokens=num_accepted_tokens)

    scheduler.update_from_output = update_and_attribute
    scheduler.make_spec_decoding_stats = observe


def forward_drafts(core) -> None:
    """Hand each executed step's proposals to the scheduler, as V1's worker loop does.

    vLLM 0.11.2's InprocClient.get_output calls step_fn without post_step, so in-process
    n-gram never schedules a draft. A second forwarder is harmless: take_draft_token_ids
    clears the drafts it returns.
    """
    step = core.step_fn

    def step_and_forward():
        outputs, executed = step()
        core.post_step(executed)
        return outputs, executed

    core.step_fn = step_and_forward


@dataclass
class Generation:
    """One request as the harness sees it. Output fields are final once finished is set.

    In-process V1 stamps engine events with time.monotonic(), the clock used here:
      submitted_at                 driver, just before the engine accepts the request
      result.metrics.queued_ts     engine, QUEUED when the scheduler adds it
      result.metrics.scheduled_ts  engine, first SCHEDULED; later reschedules are ignored
      result.metrics.first_token_ts / last_token_ts  engine, end of the step producing them
      received_at / closed_at      driver, first token seen / finished or aborted
    metrics.arrival_time is wall-clock time; do not mix it in. cached_tok is fixed at the
    first scheduling and is not updated after a preemption, nor is scheduled_ts; check
    preemptions. A request aborted before any output has no result and no engine stamps.
    """

    request_id: str
    deadline: float | None  # time.monotonic(); checked when the request receives output
    drafts: DraftStats
    submitted_at: float | None = None
    result: object = None  # latest RequestOutput
    delivered: int = 0
    token_steps: int = 0
    peak_used_blocks: int = 0
    preemptions: int = 0
    ttft_s: float | None = None
    received_at: float | None = None
    closed_at: float | None = None
    finished: bool = False
    aborted: bool = False
    text: str = ""
    output_ids: tuple[int, ...] = ()
    cached_tok: int | None = None
    draft_stats: dict | None = None

    def receive(self, result, now: float) -> None:
        token_ids = result.outputs[0].token_ids
        if len(token_ids) > self.delivered:
            self.delivered = len(token_ids)
            self.token_steps += 1
        if self.received_at is None and token_ids:
            # In-process V1 uses monotonic time for QUEUED and first_token_ts.
            # The first nonempty step result is when the harness sees the token.
            stats = result.metrics
            if not (stats and 0 < stats.queued_ts <= stats.first_token_ts <= now):
                raise RuntimeError("missing or inconsistent V1 first-token timestamps")
            self.received_at, self.ttft_s = now, stats.first_token_ts - stats.queued_ts
        self.result = result

    def close(self, aborted: bool) -> None:
        if self.result is not None:
            output, = self.result.outputs
            if self.result.num_cached_tokens is None:
                raise RuntimeError("vLLM returned no cache hit count")
            self.text, self.output_ids = output.text, tuple(output.token_ids)
            self.cached_tok = self.result.num_cached_tokens
        self.finished, self.aborted = True, aborted
        self.draft_stats = self.drafts.summary(
            len(self.output_ids), max(0, self.token_steps-1), self.peak_used_blocks)


class Runtime:
    """Only dense full-attention text models with one KV cache group are supported.

    ngram=True turns on n-gram speculation (NGRAM). max_num_seqs bounds the requests V1 runs
    together; other submitted requests wait in V1's queue. After each generate(), output_ids
    holds the generated token IDs and draft_stats the request's DraftStats.summary(); a
    Generation from submit() carries the same fields per request.
    """

    def __init__(self, model: Path, gpu: int, blocks: int, max_len: int, *,
                 ngram: bool = False, max_num_seqs: int = 1,
                 draft_len: int = NGRAM["num_speculative_tokens"]):
        if version("vllm") != "0.11.2":
            raise RuntimeError("private V1 API requires vllm==0.11.2")
        if max_num_seqs < 1:
            raise ValueError("max_num_seqs must be positive")
        if max_len > (blocks - 1)*16:
            raise ValueError("KV pool too small for max_model_len and null block")
        ordinal, self.gpu_uuid = check_device(gpu)
        self.gpu = gpu
        os.environ.update(CUDA_VISIBLE_DEVICES=str(ordinal),
                          VLLM_ENABLE_V1_MULTIPROCESSING="0")
        import torch
        if str(torch.cuda.get_device_properties(0).uuid) != self.gpu_uuid.removeprefix("GPU-"):
            raise RuntimeError(f"CUDA mapping changed for GPU {gpu}")
        from vllm import LLM, SamplingParams
        from vllm.config.kv_events import KVEventsConfig
        from vllm.v1.request import Request

        self.params = SamplingParams
        self.request = Request
        self.limit = max_len
        self.llm = LLM(model=str(model.resolve()), enable_prefix_caching=True,
                       block_size=16, max_model_len=max_len, max_num_seqs=max_num_seqs,
                       num_gpu_blocks_override=blocks, enforce_eager=True,
                       async_scheduling=False, gpu_memory_utilization=0.70,
                       kv_events_config=KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
                       disable_log_stats=False, seed=42,
                       speculative_config=(dict(NGRAM, num_speculative_tokens=draft_len)
                                           if ngram else None))
        self.core = self.llm.llm_engine.engine_core.engine_core
        self.events = CacheEvents()
        self.core.scheduler.kv_event_publisher = self.events
        self.manager = self.core.scheduler.kv_cache_manager
        self.pool = self.manager.block_pool
        if (self.manager.block_size != 16 or self.core.request_block_hasher is None
                or not self.pool.enable_kv_cache_events or self.pool.num_gpu_blocks != blocks):
            raise RuntimeError("unsupported cache configuration")
        self.drafts = DraftStats(draft_len if ngram else 0)
        if self.core.scheduler.num_spec_tokens != self.drafts.k:
            raise RuntimeError("unexpected speculative decoding configuration")
        self.in_flight: dict[str, Generation] = {}
        track_drafts(self.core.scheduler, lambda request_id: self.in_flight[request_id].drafts)
        if ngram:
            forward_drafts(self.core)
        self.output_ids: tuple[int, ...] = ()
        self.draft_stats: dict | None = None
        self.waiting: dict[str, tuple[Intent, Tokens]] = {}

    def lookup(self, ids: Tokens):
        request = self.request("lookup", list(ids), self.params(max_tokens=1),
                               None, None, block_hasher=self.core.request_block_hasher)
        groups, hit = self.manager.coordinator.find_longest_cache_hit(
            request.block_hashes, len(ids)-1)
        if len(groups) != 1:
            raise RuntimeError("expected a single KV group")
        return groups[0], hit

    def prioritize(self, now_s: float, horizon_s: float) -> int:
        # Between engine steps. promote() moves only free blocks, never an active request's.
        priorities: dict[int, float] = {}
        for intent, ids in self.waiting.values():
            weight = p_return_by(BranchForecast.from_intent(intent), now_s+horizon_s)
            if not weight:
                continue
            blocks, _ = self.lookup(ids)
            for i, block in enumerate(blocks):
                factor = 1.0
                for span in intent.spans:
                    if span.start_tok <= i*16 and (i+1)*16 <= span.end_tok:
                        factor = span.short_len_tok / span.len_tok
                        break
                score = weight * factor / (i+1)
                priorities[block.block_id] = priorities.get(block.block_id, 0.0)+score
        return promote(self.pool.free_block_queue, priorities)

    def generate(self, ids: Tokens, limit: int, *, stop_at=None) -> tuple[str, int, int]:
        if self.in_flight:
            raise RuntimeError("generate() needs an idle engine; use submit() and step()")
        request = self._submit(ids, limit, stop_at, self.drafts)
        self.events.begin()
        self.drafts.begin()
        self.output_ids, self.draft_stats = (), None
        self.ttft_s = self.received_at = None
        while not request.finished:
            self.step()
        if not 0 <= self.events.resident < self.pool.num_gpu_blocks:
            raise RuntimeError("cache event counts exceed physical capacity")
        self.ttft_s, self.received_at = request.ttft_s, request.received_at
        self.output_ids, self.draft_stats = request.output_ids, request.draft_stats
        return request.text, request.cached_tok, len(request.output_ids)

    def submit(self, ids: Tokens, limit: int, *, deadline: float | None = None,
               speculate: bool = True) -> Generation:
        """Queue a greedy request. speculate=False opts it out of n-gram drafting.

        vLLM 0.11.2 never drafts for a request that asks for logprobs, so the opt-out asks for
        the sampled token's own logprob, which leaves the greedy argmax unchanged. A request
        past its deadline is aborted when it next receives output; abort() withdraws one that
        is still queued.
        """
        opt_out = self.drafts.k and not speculate
        return self._submit(ids, limit, deadline, DraftStats(0 if opt_out else self.drafts.k),
                            logprobs=0 if opt_out else None)

    def _submit(self, ids: Tokens, limit: int, deadline: float | None, drafts: DraftStats,
                logprobs: int | None = None) -> Generation:
        if len(ids)+limit > self.limit:
            raise ValueError(f"request exceeds max_model_len: {len(ids)} + {limit}")
        samples = self.params(temperature=0, max_tokens=limit, seed=42, logprobs=logprobs)
        submitted_at = time.monotonic()
        request_id = self.llm._add_request({"prompt_token_ids": list(ids)}, samples)
        request = self.in_flight[request_id] = Generation(request_id, deadline, drafts,
                                                          submitted_at)
        return request

    def step(self) -> list[Generation]:
        """Advance V1 by one step. Return the requests that finished or passed their deadline."""
        engine = self.llm.llm_engine
        outputs = engine.step()
        used = self.pool.num_gpu_blocks - 1 - self.pool.get_num_free_blocks()
        scheduled = self.core.scheduler.requests
        for request in self.in_flight.values():
            request.peak_used_blocks = max(request.peak_used_blocks, used)
            # A preempted request runs again before it can finish, so sampling here sees it.
            if (state := scheduled.get(request.request_id)) is not None:
                request.preemptions = state.num_preemptions
        closed = []
        for result in outputs:
            request = self.in_flight.get(result.request_id)
            if request is None:
                raise RuntimeError(f"response for an unknown request {result.request_id}")
            request.receive(result, time.monotonic())
            late = request.deadline is not None and time.monotonic() >= request.deadline
            if result.finished or late:
                if not result.finished:
                    engine.abort_request([request.request_id])
                closed.append(self._close(request, aborted=not result.finished))
        return closed

    def abort(self, request: Generation) -> None:
        """Withdraw a request, for example one still queued past the harness's deadline."""
        self.llm.llm_engine.abort_request([request.request_id])
        self._close(request, aborted=True)

    def _close(self, request: Generation, aborted: bool) -> Generation:
        del self.in_flight[request.request_id]
        request.closed_at = time.monotonic()
        request.close(aborted)
        return request
