# SPDX-License-Identifier: Apache-2.0
"""Opt-in native prefix-cache diagnostics; never changes allocation policy.

Full-attention, single-group TP=1 experiment only. Counts scheduled native
prefill, NOT SAGE's out-of-band blend recomputation or external-cache traffic.
History is bounded and reset with the prefix cache. Incomplete diagnostics
invalidate the experiment instead of silently claiming an absence of eviction.
"""

from collections import Counter
import json
import time


class KVPressureDiagnostics:
    def __init__(self, path, max_hashes=500_000):
        self.log = open(path, "x", buffering=1)
        self.max_hashes = max_hashes
        self.error = None
        self.generation = 0
        self.reset()

    def emit(self, kind, **data):
        if self.error:
            return
        try:
            self.log.write(json.dumps(dict(kind=kind, at_s=time.perf_counter(),
                                          generation=self.generation, **data)) + "\n")
        except OSError as exc:
            self.error = repr(exc)

    def reset(self):
        self.generation += 1
        self.seen = set()
        self.lost = {}
        self.lookups = {}
        self.counters = Counter()
        self.history_complete = True
        self.emit("reset")

    def stored(self, keys):
        self.counters["published_blocks"] += len(keys)
        for key in keys:
            if len(self.seen) >= self.max_hashes and key not in self.seen:
                self.history_complete = False
                continue
            self.seen.add(key)
            self.lost.pop(key, None)

    def removed(self, key, last_copy, cause):
        self.counters[cause + "_physical_blocks"] += 1
        if last_copy:
            self.counters[cause + "_unique_hashes"] += 1
            if key in self.seen:
                self.lost[key] = cause

    def lookup(self, request, keys, hit_tokens, block_size, resident):
        ranges = []
        counts = Counter()
        first_cause = None
        for index, key in enumerate(keys):
            start, end = index * block_size, (index + 1) * block_size
            if end <= hit_tokens:
                continue
            available = resident(key)
            cause = self.lost.get(key)
            if start == hit_tokens:
                first_cause = cause
            if available:
                category = "stranded_after_reclaim" if first_cause == "reclaim" else "stranded_other"
            elif cause == "reclaim":
                category = "evicted_reclaim"
            elif cause == "invalidate":
                category = "invalidated"
            elif key in self.seen:
                category = "seen_missing_other"
            else:
                category = "new"
            counts[category] += block_size
            if ranges and ranges[-1][2] == category and ranges[-1][1] == start:
                ranges[-1] = (ranges[-1][0], end, category)
            else:
                ranges.append((start, end, category))
        self.lookups[request.request_id] = ranges
        self.counters["lookup_calls"] += 1
        self.emit("lookup", request_id=request.request_id,
                  parent_id=getattr(request, "parent_request_id", None),
                  is_chunk=bool(getattr(request, "is_chunk_request", False)),
                  prompt_tokens=request.num_prompt_tokens, hit_tokens=hit_tokens,
                  classified_tokens=dict(counts), preemptions=request.num_preemptions)

    def scheduled(self, requests, scheduled):
        rows = []
        for request_id, count in scheduled.items():
            request = requests[request_id]
            start = request.num_computed_tokens
            end = min(start + count, request.num_prompt_tokens)
            prefill = max(end - start, 0)
            categories = Counter()
            for lo, hi, category in self.lookups.get(request_id, ()):
                overlap = max(0, min(end, hi) - max(start, lo))
                if overlap:
                    categories[category] += overlap
                    self.counters[category + "_scheduled_tokens"] += overlap
            self.counters["native_prefill_scheduled_tokens"] += prefill
            self.counters["decode_scheduled_tokens"] += count - prefill
            rows.append(dict(request_id=request_id, start=start, tokens=count,
                             prefill_tokens=prefill, classified_tokens=dict(categories),
                             preemptions=request.num_preemptions))
        if rows:
            self.emit("scheduled", requests=rows)

    def finished(self, request):
        self.lookups.pop(request.request_id, None)
        self.counters["finished_requests"] += 1
        self.counters["finished_request_preemptions"] += request.num_preemptions
        self.emit("finished", request_id=request.request_id,
                  prompt_tokens=request.num_prompt_tokens,
                  cached_tokens=request.num_cached_tokens,
                  preemptions=request.num_preemptions, status=str(request.status))

    def snapshot(self, pool, managers):
        categories = Counter()
        for block in pool.blocks:
            if block.is_null:
                continue
            category = ("referenced_cached" if block.block_hash is not None else "referenced_unhashed") if block.ref_cnt else (
                "evictable_cached" if block.block_hash is not None else "free_unhashed")
            categories[category] += 1
        owners = {rid: len({id(block) for block in blocks if not block.is_null})
                  for manager in managers for rid, blocks in manager.req_to_blocks.items() if blocks}
        return dict(schema_version=1, generation=self.generation,
                    at_s=time.perf_counter(), error=self.error,
                    history_complete=self.history_complete, counters=dict(self.counters),
                    physical_blocks=dict(categories), owner_blocks=owners,
                    capacity_blocks=pool.num_gpu_blocks - 1,
                    block_size=pool.hash_block_size, history_hashes=len(self.seen))
