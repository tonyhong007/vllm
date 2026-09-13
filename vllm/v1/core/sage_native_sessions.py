# SPDX-License-Identifier: Apache-2.0
"""Opt-in native input-session prototype. No pin leases or prefix caching.

One live Request owns its KV between append events. Paused requests occupy no
running slot, but can lose their KV when native allocation fails. This first
integration is deliberately synchronous, text-only, TP/PP/PCP=1, no connector.
Partitioned sessions can reuse the legacy SAGE repair-only connector.
"""
from collections import deque
import time

from vllm.v1.request import RequestStatus


class NativeInputSessions:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        cfg = scheduler.vllm_config
        pc = cfg.parallel_config
        adapter = getattr(scheduler.connector, '_lmcache_engine', None)
        self.repair_connector = bool(adapter and getattr(adapter, 'enable_sage', False)
                                     and getattr(adapter, 'enable_blending', False))
        if (cfg.scheduler_config.async_scheduling or cfg.speculative_config
                or cfg.cache_config.enable_prefix_caching
                or (scheduler.connector and not self.repair_connector)
                or scheduler._sage_prefix_pin
                or any(getattr(pc, field, 1) != 1 for field in (
                    'tensor_parallel_size', 'pipeline_parallel_size',
                    'prefill_context_parallel_size', 'data_parallel_size'))
                or len(scheduler.kv_cache_manager.coordinator.single_type_managers) != 1):
            raise ValueError('Native input prototype requires sync TP/PP/PCP/DP1, '
                             'one KV group, no APC/pin leases/speculation; only SAGE repair connector allowed')
        self.sessions = {}
        self.paused = {}
        # A scheduling turn, NOT a KV reservation. Activated by allocation
        # pressure and retained across child -> parent ownership transfer.
        self.completion_owner = None
        self.events = deque(maxlen=10000)
        self.totals = dict(opened=0, appends=0, pauses=0, pressure_preemptions=0,
                           released=0, scheduled_tokens=0, allocation_failures=0)
        from vllm.v1.core.sage_native_partitions import NativePartitions
        self.partitions = NativePartitions(self)

    def record(self, action, request, **fields):
        self.events.append(dict(action=action, session=getattr(request, '_sage_native_session', request.request_id),
            request_id=request.request_id, at_s=time.perf_counter(), **fields))

    def register(self, request):
        args = getattr(request.sampling_params, 'extra_args', None) or {}
        session = args.get('sage_native_session')
        if session is None:
            return True
        if (not isinstance(session, str) or not session or len(session) > 160
                or session in self.sessions or request.mm_features
                or request.prompt_embeds is not None or request.lora_request
                or request.request_type != 'sequential' or request.use_structured_output
                or request.sampling_params.prompt_logprobs is not None
                or request.sampling_params.logprobs is not None):
            raise ValueError('Invalid/duplicate or unsupported native input session')
        self.check_length(request.num_prompt_tokens, request.max_tokens)
        threshold = args.get('sage_native_prefill_threshold', 0)
        if type(threshold) is not int or not 0 <= threshold <= self.scheduler.max_model_len:
            raise ValueError('Invalid native prefill threshold')
        source_count = args.get('sage_native_source_count')
        partitioned = args.get('sage_native_partitioned', False)
        if type(partitioned) is not bool or (partitioned and not self.repair_connector):
            raise ValueError('Native partitions require the SAGE repair connector')
        if partitioned and source_count is None:
            raise ValueError('Native partitions require ordered sources')
        prefill_once = args.get('sage_native_prefill_once', False)
        if type(prefill_once) is not bool or (prefill_once and source_count is None):
            raise ValueError('One-shot prefill requires a multi-source session')
        source_input = None
        if source_count is not None:
            if type(source_count) is not int or not 1 <= source_count <= 1024:
                raise ValueError('Invalid native source count')
            suffix = args.get('sage_native_final_token_ids', [])
            self.check_tokens(suffix)
            self.check_length(request.num_prompt_tokens + len(suffix), request.max_tokens)
            source_input = dict(tokens=[[] for _ in range(source_count)],
                                closed=[False] * source_count, cursor=0, emitted=0,
                                received=0, header_tokens=request.num_prompt_tokens,
                                suffix=list(suffix))
        thresholds = args.get('sage_native_partition_thresholds', [])
        if partitioned and (not source_input['suffix']
                or not isinstance(thresholds, list) or len(thresholds) != source_count
                or any(type(t) is not int or t < 0 for t in thresholds)):
            raise ValueError('Native partitions require final query tokens and per-source thresholds')
        oracle_lengths = args.get('sage_native_oracle_lengths')
        oracle_policy = None
        if oracle_lengths is not None:
            import math
            alpha = args.get('sage_native_lookahead_alpha', .8)
            go_back = args.get('sage_native_lookahead_go_back', .05)
            if (source_count is None or not isinstance(oracle_lengths, list)
                    or len(oracle_lengths) != source_count
                    or any(type(n) is not int or n <= 0 for n in oracle_lengths)
                    or type(alpha) not in (int, float) or not 0 < alpha < 1
                    or type(go_back) not in (int, float) or not math.isfinite(go_back) or go_back < 0
                    or not (partitioned or prefill_once)):
                raise ValueError('Invalid native oracle lookahead policy')
            oracle_policy = dict(lengths=list(oracle_lengths), alpha=float(alpha),
                                 go_back=float(go_back), completed=[])
        request._sage_native_session = session
        request._sage_native_input_open = True
        request._sage_native_revision = 0
        request._sage_native_prefill_threshold = threshold
        request._sage_native_sources = source_input
        request._sage_native_prefill_once = prefill_once
        request._sage_native_background_started = False
        request._sage_native_partitioned = partitioned
        request._sage_native_oracle_policy = oracle_policy
        if partitioned:
            request._sage_native_header = list(request.prompt_token_ids)
            self.partitions.register(request, list(thresholds))
        self.sessions[session] = request
        self.totals['opened'] += 1
        self.record('open', request, tokens=request.num_prompt_tokens)
        if partitioned or oracle_policy is not None or request.num_prompt_tokens < threshold:
            request.status = RequestStatus.WAITING
            self.paused[request.request_id] = request
            self.record('gate_wait', request, threshold=threshold)
            return False
        request._sage_native_background_started = True
        return True

    def check_length(self, prompt_tokens, output_tokens):
        s = self.scheduler
        capacity = (s.kv_cache_manager.block_pool.num_gpu_blocks-1)*s.block_size
        if prompt_tokens < 1 or prompt_tokens+output_tokens > min(s.max_model_len, capacity):
            raise ValueError('Native session working set exceeds model/KV capacity')

    def check_tokens(self, tokens):
        vocab_size = self.scheduler.vllm_config.model_config.get_vocab_size()
        if (not isinstance(tokens, list)
                or any(type(t) is not int or not 0 <= t < vocab_size for t in tokens)):
            raise ValueError('Expected valid token IDs')

    def command(self, action, session=None, tokens=None, offset=None, source=None):
        if action in ('snapshot', 'occupancy'):
            return self.snapshot(include_events=action == 'snapshot')
        request = self.sessions.get(session)
        if request is None:
            raise ValueError('Unknown or finished native input session')
        if action == 'status':
            return self.describe(request)
        if action in ('source_append', 'source_finish'):
            return self.source_command(request, action, source, tokens, offset)
        if getattr(request, '_sage_native_sources', None) is not None:
            raise ValueError('Multi-source sessions require source_append/source_finish')
        return self.append(request, action, tokens, offset)

    def source_command(self, request, action, source, tokens, offset):
        state = getattr(request, '_sage_native_sources', None)
        if (state is None or not request._sage_native_input_open
                or type(source) is not int or not 0 <= source < len(state['tokens'])
                or state['closed'][source]):
            raise ValueError('Unknown or closed native source')
        self.check_tokens(tokens)
        if (type(offset) is not int or offset != len(state['tokens'][source])
                or (action == 'source_append' and not tokens)):
            raise ValueError('Expected exact source offset and new token IDs')
        # Count even out-of-order CPU-buffered input for feasibility, never as a
        # reservation. Validate BEFORE changing source or request state.
        received = state['received'] + len(tokens)
        self.check_length(state['header_tokens'] + received + len(state['suffix']),
                          request.max_tokens)
        if request._sage_native_partitioned:
            self.partitions.check_peak(request, source, len(tokens))
        state['tokens'][source].extend(tokens)
        state['received'] = received
        state['closed'][source] = action == 'source_finish'
        oracle = request._sage_native_oracle_policy
        if oracle is not None and action == 'source_finish':
            oracle['completed'].append(source)
        self.record(action, request, source=source, tokens=len(tokens), offset=offset)
        if request._sage_native_partitioned:
            self.partitions.update(request, source)
            return self.describe(request)

        if (oracle is not None and not request._sage_native_background_started
                and not all(state['closed'])):
            import math
            longest = max(range(len(oracle['lengths'])), key=lambda i: (oracle['lengths'][i], i))
            if len(state['tokens'][longest]) < math.ceil(oracle['alpha']*oracle['lengths'][longest]):
                return self.describe(request)

        # A lookahead session submits one early prefix snapshot. Later arrivals
        # remain CPU input until all sources close; they do not extend or restart
        # that prefill, even if its KV is subsequently preempted.
        if (request._sage_native_prefill_once and request._sage_native_background_started
                and not all(state['closed'])):
            return self.describe(request)

        # Only advance the causal prefix through completed predecessors. A later
        # source cannot change the position of tokens already sent to the model.
        ready = []
        while state['cursor'] < len(state['tokens']):
            cursor = state['cursor']
            ready.extend(state['tokens'][cursor][state['emitted']:])
            state['emitted'] = len(state['tokens'][cursor])
            if not state['closed'][cursor]:
                break
            state['cursor'] += 1
            state['emitted'] = 0
        complete = state['cursor'] == len(state['tokens'])
        if complete:
            ready.extend(state['suffix'])
        if ready or complete:
            self.append(request, 'finish' if complete else 'append', ready,
                        request.num_prompt_tokens)
        return self.describe(request)

    def append(self, request, action, tokens, offset):
        if action not in ('append', 'finish') or not request._sage_native_input_open:
            raise ValueError('Invalid action or input already finished')
        self.check_tokens(tokens)
        if (type(offset) is not int or offset != request.num_prompt_tokens
                or (action == 'append' and not tokens)):
            raise ValueError('Expected new token IDs and exact append offset')
        self.check_length(request.num_prompt_tokens+len(tokens), request.max_tokens)
        s = self.scheduler
        # All mutations occur on the engine thread BETWEEN synchronous steps.
        # Recreate runner metadata with the full prompt and existing block table:
        # cached-request updates alone do not update its prompt-length metadata.
        if request in s.running:
            s.running.remove(request)
        else:
            s.waiting.remove_requests({request})
        self.paused.pop(request.request_id, None)
        request.prompt_token_ids.extend(tokens)
        request._all_token_ids.extend(tokens)
        request.num_prompt_tokens += len(tokens)
        request._sage_native_revision += 1
        request._sage_native_input_open = action != 'finish'
        if action == 'finish' and not tokens:
            # The boundary sample was discarded while waiting for input.
            # Re-evaluate the final prompt token to produce the final logits.
            request.num_computed_tokens = min(request.num_computed_tokens,
                                              request.num_prompt_tokens-1)
        request.status = RequestStatus.WAITING
        s.finished_req_ids.add(request.request_id)  # Worker metadata only.
        s.prev_step_scheduled_req_ids.discard(request.request_id)
        if (action == 'append' and request._sage_native_oracle_policy is None
                and request.num_prompt_tokens < request._sage_native_prefill_threshold):
            self.paused[request.request_id] = request
            self.record('gate_wait', request, threshold=request._sage_native_prefill_threshold)
        else:
            s.waiting.add_request(request)
            if action == 'append':
                request._sage_native_background_started = True
        self.totals['appends'] += 1
        self.record(action, request, tokens=len(tokens), offset=offset)
        return self.describe(request)

    def observe_output(self, request, scheduled_tokens):
        if not hasattr(request, '_sage_native_session'):
            return False
        self.totals['scheduled_tokens'] += scheduled_tokens
        self.record('scheduled', request, tokens=scheduled_tokens,
                    computed=request.num_computed_tokens)
        if (request._sage_native_input_open
                and request.num_computed_tokens >= request.num_prompt_tokens):
            # Ignore the speculative next-token sample at the input boundary.
            # Keep KV under the SAME Request; do not finish or create an APC pin.
            self.scheduler.running.remove(request)
            request.status = RequestStatus.WAITING
            self.paused[request.request_id] = request
            self.scheduler.finished_req_ids.add(request.request_id)
            self.totals['pauses'] += 1
            self.record('pause', request, tokens=request.num_prompt_tokens)
            parent_id = getattr(request, '_sage_native_partition_parent', None)
            if parent_id is not None:
                self.partitions.try_finish(parent_id)
            return True
        return False

    def logical_owner(self, request):
        group = self.partitions.groups.get(
            getattr(request, '_sage_native_partition_parent', request.request_id))
        return group['parent'] if group else request

    def ready_to_finish(self, request):
        group = self.partitions.groups.get(request.request_id)
        return group['final'] if group else not getattr(request, '_sage_native_input_open', False)

    def select_completion(self):
        runnable = list(self.scheduler.running) + list(self.scheduler.waiting)
        owners = {self.logical_owner(r).request_id: self.logical_owner(r) for r in runnable}
        current = self.completion_owner
        if current is not None and current.request_id not in owners:
            current = None  # Finished, cancelled, or paused waiting for input.
        if not owners:
            self.completion_owner = None
            return
        priority = min(r.priority for r in owners.values())
        if current is None or priority < current.priority:
            candidates = [r for r in owners.values()
                          if r.priority == priority and self.ready_to_finish(r)]
            # An explicit higher-priority early prefill may interrupt a turn;
            # it keeps the turn only through its current available snapshot.
            if not candidates and current is not None:
                candidates = [r for r in owners.values() if r.priority == priority]
            current = min(candidates, key=lambda r: r.arrival_time) if candidates else None
        if current is not self.completion_owner and current is not None:
            self.record('completion_turn', current)
        self.completion_owner = current

    def defers(self, request):
        owner = self.completion_owner
        return (owner is not None and self.logical_owner(request) is not owner
                and request.priority >= owner.priority)

    def begin_step(self):
        if self.completion_owner is None:
            return
        self.select_completion()
        if self.completion_owner is None:
            return
        s = self.scheduler
        # Suspend competing compute slots without throwing away KV. This is
        # between synchronous steps, so no active kernel loses its ownership.
        # Those waiting owners can be reclaimed only if allocation needs it.
        for r in list(s.running):
            if self.defers(r):
                s.running.remove(r)
                # Keep runner metadata, including already generated tokens.
                # WAITING/new-request metadata would erase that output history.
                r.status = RequestStatus.PREEMPTED
                s.prev_step_scheduled_req_ids.discard(r.request_id)
                s.waiting.add_request(r)
        # FIFO child recovery must not go behind another group's new work.
        # Priority queues retain their native priority order; the waiting-loop
        # filter handles equal-priority interleaving without changing priority.
        selected = [r for r in s.waiting if not self.defers(r)]
        s.waiting.remove_requests(set(selected))
        for r in reversed(selected):
            s.waiting.prepend_request(r)

    def allocation_failed(self, request, allocate):
        """Extend native allocation-failure handling to idle input owners.

        Never touch running work here. Release through the native manager;
        queueing/preemption of ordinary running requests remains native.
        """
        self.totals['allocation_failures'] += 1
        s = self.scheduler
        if self.completion_owner is None:
            self.select_completion()
        if self.defers(request):
            return None
        # Appending input moves an owner from paused to waiting without freeing
        # its existing KV. Such unscheduled owners must remain reclaimable;
        # otherwise all consumers can wait for growth with no running victim.
        idle = {r.request_id: r for r in self.paused.values()}
        idle.update({r.request_id: r for r in s.waiting
                     if hasattr(r, '_sage_native_session') or self.completion_owner is not None})
        candidates = sorted(idle.values(),
                            key=lambda r: (r.priority, r.arrival_time), reverse=True)
        for victim in candidates:
            if victim is request:
                continue
            if victim.priority < request.priority:
                continue
            if (self.completion_owner is not None
                    and self.logical_owner(victim) is self.completion_owner):
                continue
            managers = s.kv_cache_manager.coordinator.single_type_managers
            if not any(m.req_to_blocks.get(victim.request_id) for m in managers):
                continue
            resident = victim.num_computed_tokens
            s.kv_cache_manager.free(victim)
            s.encoder_cache_manager.free(victim)
            victim.num_computed_tokens = 0
            victim.num_preemptions += 1
            self.preempted(victim)  # An assembled waiting parent needs causal recovery.
            if victim.status != RequestStatus.PREEMPTED:
                s.finished_req_ids.add(victim.request_id)
            self.totals['pressure_preemptions'] += 1
            self.record('pressure_preempt', victim, computed_tokens_lost=resident,
                        beneficiary=request.request_id,
                        owner_state='paused' if victim.request_id in self.paused else 'waiting')
            if hasattr(victim, '_sage_native_partition_parent'):
                self.partitions.recover(victim)
            result = allocate()
            if result is not None:
                return result
        return None

    def remove_allocated_waiter(self, request):
        # Recovering an idle partition during allocate_slots can insert an
        # older/higher-priority request ahead of the waiter being allocated.
        # Never pop that new head and attribute another request's allocation
        # and scheduled-token count to it.
        self.scheduler.waiting.remove_request(request)

    def freed(self, request):
        if request is self.completion_owner:
            self.completion_owner = None
        if not hasattr(request, '_sage_native_session'):
            return
        self.paused.pop(request.request_id, None)
        self.sessions.pop(request._sage_native_session, None)
        self.totals['released'] += 1
        self.record('release', request, preemptions=request.num_preemptions)
        self.partitions.freed(request)

    def preempted(self, request):
        if hasattr(request, '_sage_native_session') and getattr(request, 'sage_blocks_transferred', False):
            # Transferred/repaired KV no longer exists. Recover with ordinary
            # causal prefill, never run repair against newly allocated garbage.
            request.sage_blocks_transferred = False
            request.sage_chunk_boundaries = None
            request.query_token_count = 0
            request.request_type = 'sequential'
            self.record('parent_preempt_causal_fallback', request,
                        generated_tokens=len(getattr(request, 'output_token_ids', ())))

    def describe(self, request):
        managers = self.scheduler.kv_cache_manager.coordinator.single_type_managers
        blocks = {id(b) for m in managers for b in m.req_to_blocks.get(request.request_id, ())
                  if not b.is_null}
        result = dict(session=request._sage_native_session, request_id=request.request_id,
                    input_open=request._sage_native_input_open,
                    paused=request.request_id in self.paused,
                    prompt_tokens=request.num_prompt_tokens,
                    computed_tokens=request.num_computed_tokens,
                    resident_blocks=len(blocks), preemptions=request.num_preemptions,
                    prefill_once=request._sage_native_prefill_once,
                    background_started=request._sage_native_background_started,
                    partitioned=request._sage_native_partitioned)
        state = getattr(request, '_sage_native_sources', None)
        if state is not None:
            result['sources'] = dict(received_tokens=[len(t) for t in state['tokens']],
                                     closed=list(state['closed']), cursor=state['cursor'],
                                     buffered_tokens=state['received'] - (
                                         request.num_prompt_tokens - state['header_tokens']
                                         - (len(state['suffix']) if not request._sage_native_input_open else 0)))
        return result

    def snapshot(self, include_events=True):
        pool = self.scheduler.kv_cache_manager.block_pool
        return dict(policy='native_input_session_prototype_v1', admission_leases=False,
                    prefix_caching=False, repair_connector=self.repair_connector,
                    pending_partition_groups=len(self.partitions.groups), totals=dict(self.totals),
                    sessions={k: self.describe(r) for k, r in self.sessions.items()},
                    referenced_blocks=sum(b.ref_cnt > 0 for b in pool.blocks if not b.is_null),
                    free_blocks=pool.get_num_free_blocks(),
                    events=list(self.events) if include_events else [])
