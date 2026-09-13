# SPDX-License-Identifier: Apache-2.0
"""Local SAGE group lifecycle and read-only idle diagnostics.

No model operations or distributed-transfer cancellation live here. The abort
hook is used for local concurrent prefill, not cross-instance NCCL transfers.
"""

from collections import deque


class SageLifecycleMixin:
    def sage_native_session(self, action, session=None, tokens=None, offset=None, source=None):
        manager = getattr(self.scheduler, 'sage_native_sessions', None)
        if manager is None:
            raise ValueError('Native input sessions are not enabled')
        return manager.command(action, session, tokens, offset, source)




    def _sage_abort_groups(self, request_ids, aborted_status):
        scheduler = self.scheduler
        parents = set()
        for request_id in request_ids:
            parent = self.chunk_to_parent.get(request_id)
            parent = parent or scheduler.sage_chunk_to_parent.get(request_id)
            if parent:
                parents.add(parent)
            elif request_id in self._concurrent_consumed_parent_ids:
                parents.add(request_id)
        expanded = set(request_ids)
        for parent in parents:
            expanded.add(parent)
            children = {cid for cid, pid in self.chunk_to_parent.items() if pid == parent}
            children.update(cid for cid, pid in scheduler.sage_chunk_to_parent.items() if pid == parent)
            expanded.update(children)
            # Remove preservation mappings BEFORE finish_requests; an aborted
            # chunk must free its active KV instead of preserving it for repair.
            for child in children:
                scheduler.sage_chunk_to_parent.pop(child, None)
            pending_parent = next((req for pid, req in self._sage_pending_parents if pid == parent), None)
            self._sage_pending_chunks = deque(req for req in self._sage_pending_chunks
                                             if req.parent_request_id != parent)
            self._sage_pending_parents = deque((pid, req) for pid, req in self._sage_pending_parents
                                              if pid != parent)
            for key in list(self._sage_ingest_batches):
                if key[0] == parent:
                    self._sage_ingest_batches.pop(key)
            scheduler.finish_requests(children | {parent}, aborted_status)
            # Completed children no longer occur in scheduler.requests but
            # still own preserved KV. Release those separately.
            scheduler.free_sage_chunk_blocks(parent)
            if pending_parent is not None:
                # A zero-copy parent may own KV before entering the scheduler.
                coordinator = scheduler.kv_cache_manager.coordinator
                if getattr(pending_parent, "sage_blocks_transferred", False):
                    for manager in coordinator.single_type_managers:
                        blocks = manager.req_to_blocks.get(parent)
                        if blocks:
                            manager.req_to_blocks[parent] = list({id(block): block for block in blocks}.values())
                coordinator.free(parent)
            self._cleanup_chunk_state(parent)
            # _partial_cleanup_chunk_state may already have removed chunk_groups.
            for child in children:
                self.chunk_to_parent.pop(child, None)
                self.chunk_lengths.pop(child, None)
                self._chunk_token_ids_by_req_id.pop(child, None)
                self._chunk_req_to_position.pop(child, None)
            scheduler.sage_parent_prefix_cached_tokens.pop(parent, None)
            for mapping in (self._sage_partition_segments, self._sage_partition_template,
                            self._sage_partition_expected_segments):
                mapping.pop(parent, None)
            self._concurrent_consumed_parent_ids.add(parent)  # Reject late siblings.
        return expanded

    def _sage_cleanup_finished_parents(self, finished_ids):
        # After zero-copy assembly the child->parent map intentionally survives
        # partial cleanup. Drop it when the parent finishes, not when a child does.
        parents = set(finished_ids) & self._concurrent_consumed_parent_ids
        for parent in parents:
            children = [cid for cid, pid in self.chunk_to_parent.items() if pid == parent]
            for child in children:
                self.chunk_to_parent.pop(child, None)
                self.scheduler.sage_chunk_to_parent.pop(child, None)
            self._cleanup_chunk_state(parent)

    def sage_debug_state(self):
        """A synchronous engine-loop snapshot; cached, unowned KV is NOT busy."""
        scheduler = self.scheduler
        pool = scheduler.kv_cache_manager.block_pool
        managers = scheduler.kv_cache_manager.coordinator.single_type_managers
        counts = {
            "scheduler_requests": len(scheduler.requests),
            "running": len(scheduler.running), "waiting": len(scheduler.waiting),
            "pending_chunks": len(self._sage_pending_chunks),
            "pending_parents": len(self._sage_pending_parents),
            "ingest_batches": len(self._sage_ingest_batches),
            "chunk_groups": len(self.chunk_groups),
            "chunk_mappings": len(self.chunk_to_parent),
            "scheduler_chunk_mappings": len(scheduler.sage_chunk_to_parent),
            "preserved_parents": len(scheduler.sage_parent_chunk_blocks),
            "promised_parents": len(self._sage_parent_promised_blocks),
            "parent_templates": len(self.concurrent_parent_template),
            "partition_segments": len(self._sage_partition_segments),
            "kv_owners": sum(bool(blocks) for manager in managers for blocks in manager.req_to_blocks.values()),
            "active_kv_blocks": sum(block.ref_cnt > 0 for block in pool.blocks if not block.is_null),
            "inflight_batches": len(self.batch_queue) if self.batch_queue is not None else 0,
            "pinned_sessions": len(getattr(scheduler, "_sage_pinned_sessions", {})),
        }
        state = {"schema_version": 1, "counts": counts, "idle": not any(counts.values()),
                 "local_only": not self.sage_parallel_prefill}
        if getattr(pool, "sage_pressure", None):
            state["kv_pressure"] = pool.sage_pressure.snapshot(pool, managers)
        return state
