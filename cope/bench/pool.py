"""Serial token replay with a finite prefix tree and explicit physical eviction."""
from __future__ import annotations

from heapq import heappop, heappush

from cope.kv import blocks_for_tok
from cope.policy.engine import (BranchForecast, TailCandidate, budget_blocks,
                                eviction_loss_s_per_tok, reserve_blocks)
from cope.protocol import Intent

from .workloads import Tokens


class Pool:
    """Keys are (parent node, exact token block). Only resident nodes count toward capacity."""

    def __init__(self, capacity: int, block: int, informed: bool, horizon_s: float):
        if block <= 0 or capacity <= 0 or horizon_s <= 0:
            raise ValueError("invalid pool geometry or horizon")
        self.capacity = capacity
        self.block = block
        self.informed = informed
        self.horizon_s = horizon_s
        self.edges: dict[tuple[int, Tokens], int] = {}
        self.parent = [0]
        self.used: dict[int, int] = {}
        self.children: dict[int, int] = {}
        self.seen: set[int] = set()
        self.refs: dict[int, dict[str, int]] = {}
        self.paths: dict[str, list[int]] = {}
        self.forecasts: dict[str, BranchForecast] = {}
        self.tick = 0

    def path(self, ids: Tokens, create: bool = False) -> list[int]:
        parent, path = 0, []
        for i in range(0, len(ids) - self.block + 1, self.block):
            edge = (parent, ids[i:i+self.block])
            node = self.edges.get(edge)
            if node is None:
                if not create:
                    break
                node = len(self.parent)
                self.parent.append(parent)
                self.edges[edge] = node
            if not create and node not in self.used:
                break
            path.append(node)
            parent = node
        return path

    def hit(self, ids: Tokens) -> int:
        # A decoder needs a token to produce logits even on an exact match.
        return len(self.path(ids[:-1])) * self.block

    def forget(self, branch: str) -> None:
        self.forecasts.pop(branch, None)
        for node in self.paths.pop(branch, []):
            users = self.refs[node]
            del users[branch]
            if not users:
                del self.refs[node]

    def waiting(self, intent: Intent, ids: Tokens) -> None:
        if not self.informed:
            return
        branch = intent.branch_id
        self.forget(branch)
        self.forecasts[branch] = BranchForecast.from_intent(intent)
        nodes = self.path(ids)
        self.paths[branch] = nodes
        for i, node in enumerate(nodes):
            begin = i * self.block
            short = self.block
            for span in intent.spans:
                if span.start_tok <= begin and begin + self.block <= span.end_tok:
                    short = max(1, round(self.block * span.short_len_tok / span.len_tok))
                    break
            self.refs.setdefault(node, {})[branch] = short

    def budget(self, now: float, branch: str, next_blocks: int) -> int:
        needs = {k: next_blocks for k in self.forecasts if k != branch}
        reserved = reserve_blocks(self.forecasts, needs, now, self.horizon_s)
        return budget_blocks(self.capacity - len(self.used), len(self.used), reserved, 0)

    def _evict(self, count: int, protected: set[int], now: float) -> list[int]:
        if count <= 0:
            return []
        heap = []

        def offer(node: int) -> None:
            if not node or self.children[node] or node in protected:
                return
            users = self.refs.get(node, {})
            loss = 0.0
            if users:
                candidate = TailCandidate(str(node), self.block, self.used[node],
                                          tuple(users), tuple(users.items()))
                loss = eviction_loss_s_per_tok(candidate, self.forecasts, now,
                                               self.horizon_s, 1.0)
            heappush(heap, (loss, self.used[node], node))

        for node in self.used:
            offer(node)
        evicted = []
        for _ in range(count):
            _, _, node = heappop(heap)
            evicted.append(node)
            del self.used[node], self.children[node]
            parent = self.parent[node]
            if parent:
                self.children[parent] -= 1
                offer(parent)
        return evicted

    def serve(self, prompt: Tokens, output: Tokens, now: float) -> dict:
        """Serial service, so the only pinned path is the one being allocated."""
        required = blocks_for_tok(len(prompt) + len(output), self.block)
        if required > self.capacity:
            raise ValueError(f"request needs {required} blocks, pool has {self.capacity}")
        hit = self.hit(prompt)
        nodes = self.path(prompt + output, create=True)
        reused = hit // self.block
        # An exact-match final block can be re-evaluated while physically resident.
        present = {n for n in nodes if n in self.used}
        count = len(self.used) + required - len(present) - self.capacity
        evicted = self._evict(count, present, now)
        rebuilt = sum(n in self.seen and n not in present
                      for n in nodes[reused:len(prompt)//self.block])
        for node in nodes:
            if node not in self.used:
                self.children[node] = 0
                parent = self.parent[node]
                if parent:
                    self.children[parent] += 1
            self.tick += 1
            self.used[node] = self.tick
        self.seen.update(nodes)
        return dict(hit_tok=hit, prefill_tok=len(prompt)-hit,
                    rebuilt_tok=rebuilt*self.block, evicted_n=len(evicted),
                    resident_n=len(self.used), peak_n=len(self.used)+required-len(nodes))
