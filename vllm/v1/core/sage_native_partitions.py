# SPDX-License-Identifier: Apache-2.0
"""Engine-owned independent input partitions and atomic final KV handoff.

Uses native Request ownership, not APC/pin leases. The legacy SAGE adapter
performs RoPE/remapping and repair after ownership moves to the parent.
"""
from copy import deepcopy

from vllm.v1.request import Request, RequestStatus


class NativePartitions:
    def __init__(self, native):
        self.native = native
        self.groups = {}

    def register(self, parent, thresholds):
        self.groups[parent.request_id] = dict(parent=parent, thresholds=thresholds,
                                              children={}, final=False)

    def tokens(self, parent, index):
        state = parent._sage_native_sources
        if index == len(state['tokens']):
            return list(state['suffix'])
        return (list(parent._sage_native_header) if index == 0 else []) + state['tokens'][index]

    def check_peak(self, parent, source, extra_tokens):
        """Feasibility only: no blocks allocated or reserved by this check."""
        n = self.native
        state = parent._sage_native_sources
        lengths = [len(t) for t in state['tokens']] + [len(state['suffix'])]
        lengths[0] += len(parent._sage_native_header)
        lengths[source] += extra_tokens
        b = n.scheduler.block_size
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
            group['final'] = True
            for i in range(len(state['tokens'])+1):
                self.ensure_child(group, i, final=True)
            self.try_finish(parent.request_id)
        elif parent._sage_native_oracle_policy is not None:
            # Existing Sage oracle timing: completed non-stragglers in their
            # completion order, then the current straggler prefix. Gate against
            # DELIVERED straggler progress, not wall time or future content.
            import math
            policy = parent._sage_native_oracle_policy
            lengths = policy['lengths']
            longest = max(range(len(lengths)), key=lambda i: (lengths[i], i))
            completed = [i for i in policy['completed'] if i != longest]
            for slot, candidate in enumerate(completed+[longest]):
                if candidate == longest:
                    slot = len(lengths)-1
                fraction = max(0., policy['alpha']-policy['go_back']*(len(lengths)-1-slot))
                deadline = math.ceil(lengths[longest]*fraction)
                if len(state['tokens'][longest]) >= deadline and state['tokens'][candidate]:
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
                priority=parent.priority)
            child._sage_native_partition_parent = parent.request_id
            group['children'][index] = child
            self.native.scheduler.add_request(child)
            self.native.record('partition_start', parent, index=index, tokens=len(tokens), final=final)
        elif final:
            tail = tokens[child.num_prompt_tokens:]
            if tail:
                self.native.append(child, 'append', tail, child.num_prompt_tokens)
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
        # Validate every owner before mutating any mapping. No APC/shared blocks
        # are allowed in this prototype, and no active child can be handed off.
        if manager.req_to_blocks.get(parent_id):
            raise RuntimeError('Native parent unexpectedly owns KV before assembly')
        for child in children:
            owned = manager.req_to_blocks.get(child.request_id, [])
            required = (child.num_prompt_tokens+n.scheduler.block_size-1)//n.scheduler.block_size
            if len(owned) != required or any(b.is_null or b.ref_cnt != 1 for b in owned):
                raise RuntimeError('Incomplete/shared native partition ownership')
            blocks.extend(owned)
            boundaries.append(len(tokens))
            tokens.extend(child.prompt_token_ids)
        if len({id(b) for b in blocks}) != len(blocks):
            raise RuntimeError('Native partitions alias physical blocks')

        for child in children:
            manager.req_to_blocks.pop(child.request_id)
            manager.num_cached_block.pop(child.request_id, None)
        manager.req_to_blocks[parent_id] = blocks
        manager.num_cached_block[parent_id] = len(blocks)
        parent.prompt_token_ids = tokens
        # Keep Request.all_token_ids' ConstantList view attached to the same
        # backing list, including subsequent decode and preemption recovery.
        parent._all_token_ids[:] = tokens
        parent.num_prompt_tokens = len(tokens)
        parent.num_computed_tokens = len(tokens)-1
        parent.num_cached_tokens = 0
        parent.sage_blocks_transferred = True
        parent.sage_chunk_boundaries = boundaries
        parent.query_token_count = len(parent._sage_native_sources['suffix'])
        parent.request_type = 'concurrent'
        parent.parent_request_id = parent_id
        parent.total_chunks = len(children)
        parent._sage_native_input_open = False
        parent._sage_native_sources['cursor'] = len(parent._sage_native_sources['tokens'])
        parent.status = RequestStatus.WAITING
        n.paused.pop(parent_id)
        n.scheduler.finished_req_ids.add(parent_id)
        # Remove the group first so child retirement cannot abort its parent.
        del self.groups[parent_id]
        n.record('partition_handoff', parent, tokens=len(tokens), blocks=len(blocks),
                 partitions=len(children), boundaries=boundaries)
        n.scheduler.finish_requests([r.request_id for r in children], RequestStatus.FINISHED_ABORTED)
        n.scheduler.waiting.prepend_request(parent)
        if n.completion_owner is None:
            # The handoff is a continuation of completed work, not a fresh
            # arrival. Carry it through repair/output before equal-priority
            # competitors can reclaim the just-transferred blocks.
            n.completion_owner = parent

    def freed(self, request):
        # Basic successful/explicit-abort ownership cleanup; no timeout policy.
        group = self.groups.pop(request.request_id, None)
        if group:
            self.native.scheduler.finish_requests(
                [r.request_id for r in group['children'].values()], RequestStatus.FINISHED_ABORTED)
        parent_id = getattr(request, '_sage_native_partition_parent', None)
        if parent_id in self.groups:
            self.native.scheduler.finish_requests(parent_id, RequestStatus.FINISHED_ABORTED)
