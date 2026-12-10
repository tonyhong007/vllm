# SPDX-License-Identifier: Apache-2.0
"""Engine-owned independent input partitions and atomic final KV handoff.

Uses native Request ownership, not APC/pin leases. The legacy SAGE adapter
performs RoPE/remapping and repair after ownership moves to the parent.
"""
import os
from copy import deepcopy

from vllm.v1.core.sage_multimodal import shift_features

from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.request import Request, RequestStatus


class NativePartitions:
    def __init__(self, native):
        self.native = native
        self.groups = {}
        self.pending_recovery = {}
        self.recovery_helpers = {}  # Internal repair request -> original request.
        self.recovering = {}  # Original request -> internal repair request ID.
        self.recovery_generation = 0
        # 12-06 KV-aware admission of EARLY partitioning (SAGE_PARTITION_KV_ADMISSION=1). Without it, a
        # partitioned parent starts prefilling its sources as soon as they arrive, whatever the KV state, and
        # idle partitions waiting on slow producers can fill the pool: under pressure the engine then churns
        # (evict / rebuild, millions of lost tokens). With it, a group starts early only if the free KV, minus
        # the remaining growth already promised to admitted groups and a headroom, covers its expected
        # working set; otherwise its sources stay CPU-buffered (no KV) and it is retried each scheduler step in
        # queue order (FIFO by partition_group_key). A group whose inputs all close is always built (final
        # path), i.e. it degrades to late partitioning: same compute savings, no producer overlap.
        self.kv_admission = os.environ.get('SAGE_PARTITION_KV_ADMISSION', '0') == '1'
        self.kv_headroom = float(os.environ.get('SAGE_PARTITION_KV_HEADROOM', '0.05'))
        if not 0 <= self.kv_headroom < 1:
            raise ValueError('SAGE_PARTITION_KV_HEADROOM must be in [0, 1)')

    def register(self, parent, thresholds):
        self.groups[parent.request_id] = dict(parent=parent, thresholds=thresholds,
                                              children={}, final=False,
                                              admitted=not self.kv_admission, deferred=False,
                                              need=0)

    # ---- 12-06 KV-aware admission of early partitioning
    @staticmethod
    def group_key(parent):
        return (parent.priority, parent.arrival_time, parent.request_id)

    def expected_tokens(self, parent):
        """Expected final working set (tokens) of a parent's partitions. Oracle policy: per source the
        non-generated offset plus the generated (oracle) length; otherwise what has arrived so far."""
        state = parent._sage_native_sources
        policy = parent._sage_native_oracle_policy
        base = len(parent._sage_native_header) + len(state['suffix'])
        if policy is not None:
            offsets = policy.get('offsets') or [0] * len(policy['lengths'])
            per = [max(off + n, len(t)) for off, n, t in zip(offsets, policy['lengths'], state['tokens'])]
            return base + sum(per)
        return base + sum(len(t) for t in state['tokens'])

    def resident_tokens(self, group):
        return sum(c.num_computed_tokens for c in group['children'].values())

    def admission_room(self, exclude=None):
        """Free KV tokens minus remaining growth promised to admitted groups and the headroom."""
        n = self.native
        pool = n.scheduler.kv_cache_manager.block_pool
        b = n.kv_block_tokens
        reserved = sum(max(0, g['need'] - self.resident_tokens(g)) for g in self.groups.values()
                       if g['admitted'] and g is not exclude)
        return pool.get_num_free_blocks() * b - reserved - self.kv_headroom * pool.num_gpu_blocks * b

    def try_admit(self, group, fifo=True):
        if group['admitted']:
            return True
        parent = group['parent']
        if fifo:   # no group may jump an older deferred group
            key = self.group_key(parent)
            if any(g['deferred'] and not g['admitted'] and self.group_key(g['parent']) < key
                   for g in self.groups.values()):
                return self.defer(group)
        need = self.expected_tokens(parent)
        if self.admission_room(exclude=group) >= need:
            group['admitted'], group['deferred'], group['need'] = True, False, need
            self.native.totals['partition_admissions'] = self.native.totals.get('partition_admissions', 0) + 1
            self.native.record('partition_admit', parent, need_tokens=need)
            return True
        return self.defer(group)

    def defer(self, group):
        if not group['deferred']:
            group['deferred'] = True
            self.native.totals['partition_admission_deferrals'] = (
                self.native.totals.get('partition_admission_deferrals', 0) + 1)
            self.native.record('partition_admission_defer', group['parent'],
                               need_tokens=self.expected_tokens(group['parent']))
        return False

    def retry_admissions(self):
        """Each scheduler step: admit deferred groups in queue order; stop at the first that does not fit."""
        if not self.kv_admission:
            return
        deferred = sorted((g for g in self.groups.values() if g['deferred'] and not g['admitted']),
                          key=lambda g: self.group_key(g['parent']))
        for group in deferred:
            if not self.try_admit(group, fifo=False):
                break
            parent = group['parent']
            # Start what the normal path would have started had it been admitted on arrival.
            if parent._sage_native_oracle_policy is not None:
                self.update(parent, 0)
            else:
                for index in range(len(parent._sage_native_sources['tokens'])):
                    self.update(parent, index)

    def tokens(self, parent, index):
        state = parent._sage_native_sources
        if index == len(state['tokens']):
            return list(state['suffix'])
        return (list(parent._sage_native_header) if index == 0 else []) + state['tokens'][index]

    shift_features = staticmethod(shift_features)

    def features(self, parent, index):
        state = parent._sage_native_sources
        if index == len(state['tokens']):
            return []
        header = getattr(parent, '_sage_native_header_mm', []) if index == 0 else []
        return list(header) + self.shift_features(state['mm_features'][index],
                                    len(parent._sage_native_header) if index == 0 else 0)

    def positions(self, parent, index):
        context = getattr(parent, '_sage_native_mm_context', None)
        if context is None:
            return None
        state = parent._sage_native_sources
        start = 0 if index == 0 else len(parent._sage_native_header) + sum(
            len(t) for t in state['tokens'][:index])
        end = start + len(self.tokens(parent, index))
        return [row[start:end] for row in context['positions']]

    def check_peak(self, parent, source, extra_tokens):
        """Feasibility only: no blocks allocated or reserved by this check."""
        n = self.native
        state = parent._sage_native_sources
        lengths = [len(t) for t in state['tokens']] + [len(state['suffix'])]
        lengths[0] += len(parent._sage_native_header)
        lengths[source] += extra_tokens
        b = n.kv_block_tokens
        # Independently padded child blocks coexist until the worker remaps
        # them. The parent can need additional blocks for output generation.
        required = max(sum((length+b-1)//b for length in lengths),
                       (sum(lengths)+parent.max_tokens+b-1)//b)
        if required > n.scheduler.kv_cache_manager.block_pool.num_gpu_blocks-1:
            raise ValueError('Native partition assembly working set exceeds KV capacity')

    def update(self, parent, index):
        group = self.groups[parent.request_id]
        state = parent._sage_native_sources
        if all(state['closed']):
            if not group['admitted']:   # final path is never held back; count it as admitted from now on
                group['admitted'], group['deferred'] = True, False
                group['need'] = self.expected_tokens(parent)
                self.native.record('partition_admit_final', parent, need_tokens=group['need'])
            group['final'] = True
            for i in range(len(state['tokens'])+1):
                self.ensure_child(group, i, final=True)
            self.try_finish(parent.request_id)
        elif not self.try_admit(group):
            return   # 12-06: KV-aware admission deferred early partitioning; sources stay CPU-buffered
        elif parent._sage_native_oracle_policy is not None:
            # Existing Sage oracle timing: completed non-stragglers in their
            # completion order, then the current straggler prefix. Gate against
            # DELIVERED straggler progress, not wall time or future content.
            import math
            policy = parent._sage_native_oracle_policy
            lengths = policy['lengths']
            # Non-generated leading tokens (oracle offsets, e.g. retrieved documents) are not upstream decode:
            # start that source's partition as soon as its offset part has fully arrived. The generated tail
            # follows the usual rule (one early snapshot per producer; tail applied at completion).
            for i, off in enumerate(policy.get('offsets') or []):
                if off > 0 and group['children'].get(i) is None and len(state['tokens'][i]) >= off:
                    self.ensure_child(group, i, final=False)
            longest = max(range(len(lengths)), key=lambda i: (lengths[i], i))
            completed = [i for i in policy['completed'] if i != longest]
            for slot, candidate in enumerate(completed+[longest]):
                if candidate == longest:
                    slot = len(lengths)-1
                fraction = max(0., policy['alpha']-policy['go_back']*(len(lengths)-1-slot))
                deadline = math.ceil(lengths[longest]*fraction)
                # generated progress of the straggler past its non-generated offset (default 0)
                progress = len(state['tokens'][longest]) - policy.get('offsets', [0] * len(lengths))[longest]
                if progress >= deadline and state['tokens'][candidate]:
                    self.ensure_child(group, candidate, final=False)
        elif (not state['closed'][index]
              and len(state['tokens'][index]) >= group['thresholds'][index]):
            # One early snapshot per producer; subsequent tail arrives at final.
            self.ensure_child(group, index, final=False)

    def ensure_child(self, group, index, final):
        parent = group['parent']
        tokens = self.tokens(parent, index)
        if not tokens:
            return  # Empty producer; no zero-length model request.
        child = group['children'].get(index)
        if child is None:
            sampling = deepcopy(parent.sampling_params)
            sampling.max_tokens = 1
            sampling.min_tokens = 0
            sampling.extra_args = {'sage_native_session': f'{parent.request_id}:part:{index}'}
            child = Request(request_id=f'{parent.request_id}:part:{index}',
                prompt_token_ids=list(tokens), sampling_params=sampling,
                pooling_params=None, eos_token_id=parent.eos_token_id,
                client_index=parent.client_index, arrival_time=parent.arrival_time,
                priority=parent.priority, mm_features=self.features(parent, index))
            child.sage_mrope_positions = self.positions(parent, index)
            child._sage_native_partition_parent = parent.request_id
            group['children'][index] = child
            self.native.scheduler.add_request(child)
            self.native.record('partition_start', parent, index=index, tokens=len(tokens), final=final)
        elif final:
            child.sage_mrope_positions = self.positions(parent, index)
            tail = tokens[child.num_prompt_tokens:]
            if tail:
                self.native.append(child, 'append', tail, child.num_prompt_tokens,
                                   mm_features=self.features(parent, index))
            self.recover(child)

    def recover(self, child):
        group = self.groups.get(child._sage_native_partition_parent)
        if (group and group['final'] and child.request_id in self.native.paused
                and child.num_computed_tokens < child.num_prompt_tokens):
            self.native.paused.pop(child.request_id)
            child.status = RequestStatus.WAITING
            self.native.scheduler.finished_req_ids.add(child.request_id)
            self.native.scheduler.waiting.add_request(child)
            self.native.record('partition_recover', child, tokens=child.num_prompt_tokens)

    def try_finish(self, parent_id):
        group = self.groups.get(parent_id)
        if not group or not group['final']:
            return
        n = self.native
        children = [r for _, r in sorted(group['children'].items())]
        if any(r.request_id not in n.paused or r.num_computed_tokens != r.num_prompt_tokens
               for r in children):
            return
        parent = group['parent']
        manager = n.scheduler.kv_cache_manager.coordinator.single_type_managers[0]
        blocks = []
        boundaries = []
        tokens = []
        features = []
        # Validate every owner before mutating any mapping. No APC/shared blocks
        # are allowed in this prototype, and no active child can be handed off.
        if manager.req_to_blocks.get(parent_id):
            raise RuntimeError('Native parent unexpectedly owns KV before assembly')
        for child in children:
            owned = manager.req_to_blocks.get(child.request_id, [])
            required = (child.num_prompt_tokens+n.kv_block_tokens-1)//n.kv_block_tokens
            if len(owned) != required or any(b.is_null or b.ref_cnt != 1 for b in owned):
                raise RuntimeError('Incomplete/shared native partition ownership')
            blocks.extend(owned)
            boundaries.append(len(tokens))
            features.extend(self.shift_features(child.mm_features, len(tokens)))
            tokens.extend(child.prompt_token_ids)
        if len({id(b) for b in blocks}) != len(blocks):
            raise RuntimeError('Native partitions alias physical blocks')
        repair = getattr(parent, '_sage_native_repair_config', None)
        query_count = (getattr(parent, '_sage_native_query_token_count', None)
                       or len(parent._sage_native_sources['suffix']))
        if repair is not None:
            query_count, ranges = repair
            if query_count > len(tokens) or any(end > len(tokens)-query_count for _, end in ranges):
                raise ValueError('Repair configuration exceeds final prompt')
        if not 1 <= query_count <= len(tokens):
            raise ValueError('Repair query exceeds final prompt')

        context = getattr(parent, '_sage_native_mm_context', None)
        if context is not None:
            if context['tokens'] != tokens:
                raise ValueError('Final assembled tokens do not match positioned context')
            features = list(context['features'])
            parent.sage_mrope_positions = [list(row) for row in context['positions']]

        for child in children:
            manager.req_to_blocks.pop(child.request_id)
            manager.num_cached_block.pop(child.request_id, None)
        manager.req_to_blocks[parent_id] = blocks
        manager.num_cached_block[parent_id] = len(blocks)
        parent.mm_features = features
        parent.num_encoder_inputs = len(features)
        parent.has_encoder_inputs = bool(features)
        parent.prompt_token_ids = tokens
        # Keep Request.all_token_ids' ConstantList view attached to the same
        # backing list, including subsequent decode and preemption recovery.
        parent._all_token_ids[:] = tokens
        parent.num_prompt_tokens = len(tokens)
        parent.num_computed_tokens = len(tokens)-1
        parent.num_cached_tokens = 0
        parent.sage_blocks_transferred = True
        parent.sage_chunk_boundaries = boundaries
        parent.query_token_count = query_count
        if repair is not None:
            parent.query_token_count, parent.sage_repair_ranges = repair
        parent.request_type = 'concurrent'
        parent.parent_request_id = parent_id
        parent.total_chunks = len(children)
        parent._sage_native_input_open = False
        parent._sage_native_sources['cursor'] = len(parent._sage_native_sources['tokens'])
        parent.status = RequestStatus.WAITING
        # Opt-in (SAGE_REPAIR_CHUNK_TOKENS): budgeted repair slices; may
        # hold the parent at P-2 computed tokens until its final slice.
        n.plan_repair(parent, boundaries)
        n.paused.pop(parent_id)
        n.scheduler.finished_req_ids.add(parent_id)
        # Remove the group first so child retirement cannot abort its parent.
        del self.groups[parent_id]
        n.record('partition_handoff', parent, tokens=len(tokens), blocks=len(blocks),
                 partitions=len(children), boundaries=boundaries)
        n.scheduler.finish_requests([r.request_id for r in children], RequestStatus.FINISHED_ABORTED)
        self.enqueue_parent(parent)

    def enqueue_parent(self, parent):
        """Continue the original request without granting an exclusive turn."""
        waiting = self.native.scheduler.waiting
        if isinstance(waiting, FCFSRequestQueue):
            # FCFS.add_request appends regardless of arrival_time. Preserve the
            # parent's original age, keeping ties behind existing waiters.
            # Preemption can make this deque nonchronological: insert after
            # the LAST older waiter so no older request is bypassed, without
            # reordering existing waiters or touching running decoders.
            position = 0
            for index, request in enumerate(waiting):
                if request.arrival_time <= parent.arrival_time:
                    position = index + 1
            waiting.insert(position, parent)
        else:
            # Priority queues already compare original priority and arrival.
            waiting.add_request(parent)

    def request_recovery(self, request):
        """Defer mutations until the next scheduler step, outside allocation."""
        original = self.recovery_helpers.get(request.request_id, request)
        original._sage_native_recovery_version += 1
        self.pending_recovery[original.request_id] = original
        self.native.record('parent_partition_recovery_queued', original,
                           generated_tokens=len(original.output_token_ids),
                           recovery_version=original._sage_native_recovery_version)

    def recovery_pending(self, request):
        original = self.recovery_helpers.get(request.request_id, request)
        return original.request_id in self.pending_recovery

    def start_recoveries(self):
        self.retry_admissions()   # 12-06: once per scheduler step, before recovery transitions
        n = self.native
        s = n.scheduler
        for parent_id, parent in list(self.pending_recovery.items()):
            del self.pending_recovery[parent_id]
            if s.requests.get(parent_id) is not parent:
                continue
            old_helper_id = self.recovering.pop(parent_id, None)
            if old_helper_id is not None:
                self.recovery_helpers.pop(old_helper_id, None)
                s.finish_requests(old_helper_id, RequestStatus.FINISHED_ABORTED)
            else:
                parent._sage_native_recovery_resume_status = parent.status
            s.waiting.remove_requests({parent})
            # Allocation hooks only reclaim idle KV; normal preemption has
            # already removed a running parent before this deferred transition.
            if parent in s.running:
                raise RuntimeError('Recovery parent still running')
            n.paused[parent_id] = parent
            parent.status = RequestStatus.WAITING
            self.recovery_generation += 1
            helper_id = f'{parent_id}:recover:{self.recovery_generation}'
            state = parent._sage_native_sources
            sampling = deepcopy(parent.sampling_params)
            sampling.max_tokens = 1
            sampling.min_tokens = 0
            sampling.extra_args = dict(sage_native_session=helper_id,
                sage_native_partitioned=True, sage_native_source_count=len(state['tokens']),
                sage_native_partition_thresholds=[0] * len(state['tokens']),
                sage_native_final_token_ids=list(state['suffix']))
            if getattr(parent, '_sage_native_query_token_count', None) is not None:
                sampling.extra_args['sage_native_query_token_count'] = parent._sage_native_query_token_count
            helper = Request(request_id=helper_id,
                prompt_token_ids=list(parent._sage_native_header), sampling_params=sampling,
                pooling_params=None, eos_token_id=parent.eos_token_id,
                client_index=parent.client_index, arrival_time=parent.arrival_time,
                priority=parent.priority, mm_features=list(getattr(parent, '_sage_native_header_mm', [])))
            self.recovery_helpers[helper_id] = parent
            self.recovering[parent_id] = helper_id
            s.add_request(helper)
            helper._sage_native_recovery_owner_version = parent._sage_native_recovery_version
            if hasattr(parent, '_sage_native_mm_context'):
                helper._sage_native_mm_context = parent._sage_native_mm_context
            if hasattr(parent, '_sage_native_repair_config'):
                helper._sage_native_repair_config = deepcopy(parent._sage_native_repair_config)
            # Copy known input only; generated output remains on the original
            # request and is replayed AFTER the independently rebuilt prompt.
            for index, tokens in enumerate(state['tokens']):
                n.source_multimodal(helper_id, index, list(tokens),
                                    state['mm_features'][index], finish=True)
            n.record('parent_partition_recovery_start', parent, helper_id=helper_id,
                     generated_tokens=len(parent.output_token_ids))

    def finish_recovery(self, helper):
        """Transfer repaired prompt KV; discard the helper's sampled output."""
        n = self.native
        s = n.scheduler
        parent = self.recovery_helpers.pop(helper.request_id)
        self.recovering.pop(parent.request_id)
        manager = s.kv_cache_manager.coordinator.single_type_managers[0]
        if manager.req_to_blocks.get(parent.request_id):
            raise RuntimeError('Recovery parent unexpectedly owns KV')
        if helper.prompt_token_ids != parent.prompt_token_ids:
            raise RuntimeError('Recovered prompt differs from original')
        manager.req_to_blocks[parent.request_id] = manager.req_to_blocks.pop(helper.request_id)
        manager.num_cached_block[parent.request_id] = manager.num_cached_block.pop(helper.request_id, 0)
        # The worker repair pass has compacted and repaired this prompt KV.
        # Replay its last token and the saved generated suffix, using ordinary
        # resumed-request metadata. Never change prompt/output history or limits.
        parent.num_computed_tokens = parent.num_prompt_tokens - 1
        parent.num_cached_tokens = 0
        parent._sage_repair_plan = None  # The helper owned this repair.
        parent._sage_repair_step = None
        parent._sage_native_repaired_version = helper._sage_native_recovery_owner_version
        parent._sage_native_output_at_repair = len(parent.output_token_ids)
        parent.status = parent._sage_native_recovery_resume_status
        n.paused.pop(parent.request_id)
        n.record('parent_partition_recovery_complete', parent,
                 generated_tokens=len(parent.output_token_ids), helper_id=helper.request_id,
                 replay_from=parent.num_computed_tokens)
        s.finish_requests(helper.request_id, RequestStatus.FINISHED_ABORTED)
        self.enqueue_parent(parent)

    def recovery_state(self, parent):
        """Current identity/phase only; no KV scan, token contents or scheduling."""
        version = parent._sage_native_recovery_version
        helper_id = self.recovering.get(parent.request_id)
        helper = self.native.scheduler.requests.get(helper_id) if helper_id is not None else None
        pending = parent.request_id in self.pending_recovery
        repaired = parent._sage_native_repaired_version
        saved = parent._sage_native_output_at_repair
        if pending:
            phase = 'pending'
        elif helper_id is not None:
            phase = 'partitions' if helper_id in self.groups else 'repair'
        elif version and repaired == version and saved is not None:
            phase = 'decode' if len(parent.output_token_ids) > saved else 'suffix_replay'
        elif not version and not parent.num_preemptions:
            phase = 'initial'
        else:
            phase = 'unmapped'
        return dict(schema_version=1, generation=version, phase=phase,
                    mode=self.native.parent_recovery, pending=pending,
                    repaired_generation=repaired, output_tokens_at_repair=saved,
                    helper_request_id=helper_id,
                    helper_session=getattr(helper, '_sage_native_session', None),
                    helper_generation=getattr(helper, '_sage_native_recovery_owner_version', None))

    def freed(self, request):
        self.pending_recovery.pop(request.request_id, None)
        helper_id = self.recovering.pop(request.request_id, None)
        if helper_id is not None:
            self.recovery_helpers.pop(helper_id, None)
            self.native.scheduler.finish_requests(helper_id, RequestStatus.FINISHED_ABORTED)
        original = self.recovery_helpers.pop(request.request_id, None)
        if original is not None:
            self.recovering.pop(original.request_id, None)
            self.native.scheduler.finish_requests(original.request_id, RequestStatus.FINISHED_ABORTED)
        # Basic successful/explicit-abort ownership cleanup; no timeout policy.
        group = self.groups.pop(request.request_id, None)
        if group:
            self.native.scheduler.finish_requests(
                [r.request_id for r in group['children'].values()], RequestStatus.FINISHED_ABORTED)
        parent_id = getattr(request, '_sage_native_partition_parent', None)
        if parent_id in self.groups:
            self.native.scheduler.finish_requests(parent_id, RequestStatus.FINISHED_ABORTED)
