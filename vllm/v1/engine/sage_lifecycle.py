# SPDX-License-Identifier: Apache-2.0
"""Native input session RPCs and read-only engine idle diagnostics."""


class SageLifecycleMixin:
    def sage_native_session(self, action, session=None, tokens=None, offset=None, source=None):
        manager = getattr(self.scheduler, 'sage_native_sessions', None)
        if manager is None:
            raise ValueError('Native input sessions are not enabled')
        return manager.command(action, session, tokens, offset, source)

    def sage_debug_state(self):
        """A synchronous engine-loop snapshot; cached, unowned KV is NOT busy."""
        scheduler = self.scheduler
        pool = scheduler.kv_cache_manager.block_pool
        managers = scheduler.kv_cache_manager.coordinator.single_type_managers
        counts = {
            "scheduler_requests": len(scheduler.requests),
            "running": len(scheduler.running), "waiting": len(scheduler.waiting),
            "kv_owners": sum(bool(blocks) for manager in managers for blocks in manager.req_to_blocks.values()),
            "active_kv_blocks": sum(block.ref_cnt > 0 for block in pool.blocks if not block.is_null),
            "inflight_batches": len(self.batch_queue) if self.batch_queue is not None else 0,
        }
        state = {"schema_version": 2, "counts": counts, "idle": not any(counts.values()),
                 "local_only": True}
        if getattr(pool, "sage_pressure", None):
            state["kv_pressure"] = pool.sage_pressure.snapshot(pool, managers)
        return state
