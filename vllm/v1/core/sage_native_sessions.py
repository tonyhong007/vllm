# SPDX-License-Identifier: Apache-2.0
"""Opt-in native input-session prototype. No pin leases or prefix caching.

One live Request owns its KV between append events. Paused requests occupy no
running slot, but can lose their KV when native allocation fails. This first
integration is deliberately synchronous, PP/DP/DCP=1. PCP1/2/4 is accepted;
PCP2 has a bounded integration smoke, while PCP4 remains unverified. Causal sessions also
support append-only, complete multimodal items through the local engine API. Causal
sessions use native tensor-parallel KV allocation. Partitioned sessions can
reuse the legacy SAGE repair-only connector, currently restricted to TP=1/2/4 (TP4 validation pending).
"""
from collections import deque
import os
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
                or (self.repair_connector and getattr(pc, 'tensor_parallel_size', 1) not in (1, 2, 4))
                or getattr(pc, 'prefill_context_parallel_size', 1) not in (1, 2, 4)
                or (getattr(pc, 'prefill_context_parallel_size', 1) > 1
                    and getattr(pc, 'cp_kv_cache_interleave_size', 1) != 1)
                or any(getattr(pc, field, 1) != 1 for field in (
                    'pipeline_parallel_size', 'decode_context_parallel_size',
                    'data_parallel_size'))
                or len(scheduler.kv_cache_manager.coordinator.single_type_managers) != 1):
            raise ValueError('Native input requires sync PP/DP/DCP1, PCP1/2/4 with interleave1, '
                             'one KV group, no APC/speculation; SAGE repair requires TP1/2/4')
        # Explicit recovery ablation; partition recovery remains the default.
        self.parent_recovery = os.environ.get('SAGE_NATIVE_PARENT_RECOVERY', 'partition')
        if self.parent_recovery not in ('partition', 'causal'):
            raise ValueError('SAGE_NATIVE_PARENT_RECOVERY must be partition or causal')
        if os.environ.get('SAGE_NATIVE_DEFER_PARTITION_GROWTH', '0') != '0':
            raise ValueError('SAGE_NATIVE_DEFER_PARTITION_GROWTH was removed; '
                             'ready-parent protection is always enabled')
        if 'SAGE_NATIVE_PROTECT_READY_PARENTS' in os.environ:
            raise ValueError('SAGE_NATIVE_PROTECT_READY_PARENTS was removed; ready protection is always enabled')
        # Budgeted repair slicing, ON by default (12-03) at the scheduler token budget; SAGE_REPAIR_CHUNK_TOKENS=0
        # keeps the one-step repair. If unset and the blend method cannot be sliced, fall back silently.
        from vllm.v1.core import sage_repair_chunks
        _auto = not (os.environ.get(sage_repair_chunks.REPAIR_CHUNK_ENV) or '').strip()
        self.repair_chunk = sage_repair_chunks.repair_chunk_tokens(
            default_tokens=scheduler.scheduler_config.max_num_batched_tokens)
        self.repair_topk_ratio = None
        if self.repair_chunk:
            if self.repair_chunk < 2:
                raise ValueError('SAGE_REPAIR_CHUNK_TOKENS must be 0 or >= 2')
            if self.repair_connector:
                try:
                    self.repair_topk_ratio = sage_repair_chunks.check_repair_backend()
                except ValueError:
                    if not _auto:
                        raise
                    self.repair_chunk = 0   # default-on only where slicing is supported (magnet top-k)
        self.deferred_partitions = {}
        self.sessions = {}
        self.paused = {}
        self.events = deque(maxlen=10000)
        self.event_sequence = 0
        self.passive_costs = None
        self.totals = dict(opened=0, appends=0, pauses=0, pressure_preemptions=0,
                           released=0, scheduled_tokens=0, allocation_failures=0,
                           all_scheduled_tokens=0, all_preemptions=0, lost_computed_tokens=0,
                           partition_growth_deferrals=0, ready_parent_deferrals=0, partition_growth_parks=0,
                           partition_admissions=0, partition_admission_deferrals=0)
        if self.repair_chunk:
            self.totals['repair_slices'] = 0  # Absent by default: unchanged snapshots.
        from vllm.v1.core.sage_native_partitions import NativePartitions
        self.partitions = NativePartitions(self)

    def record(self, action, request, **fields):
        at_s = time.perf_counter()
        self.event_sequence += 1
        self.events.append(dict(action=action, session=getattr(request, '_sage_native_session', request.request_id),
            request_id=request.request_id, at_s=at_s, sequence=self.event_sequence, **fields))
        if self.passive_costs is not None:
            if action in ('open', 'append') and getattr(request, '_sage_native_partition_parent', None) is not None:
                self.passive_costs.mark_ready(request.request_id, at_s)
            elif action == 'partition_handoff':
                self.passive_costs.mark_ready(request.request_id, at_s)

    def register(self, request):
        args = getattr(request.sampling_params, 'extra_args', None) or {}
        session = args.get('sage_native_session')
        if session is None:
            if self.passive_costs is not None:
                self.passive_costs.mark_ready(request.request_id, time.perf_counter())
            return True
        if (not isinstance(session, str) or not session or len(session) > 160
                or session in self.sessions
                or request.prompt_embeds is not None or request.lora_request
                or request.request_type != 'sequential'
                or request.sampling_params.prompt_logprobs is not None):
            raise ValueError('Invalid/duplicate or unsupported native input session')
        self.check_length(request.num_prompt_tokens, request.max_tokens)
        threshold = args.get('sage_native_prefill_threshold', 0)
        if type(threshold) is not int or not 0 <= threshold <= self.scheduler.max_model_len:
            raise ValueError('Invalid native prefill threshold')
        source_count = args.get('sage_native_source_count')
        partitioned = args.get('sage_native_partitioned', False)
        if type(partitioned) is not bool or (partitioned and not self.repair_connector):
            raise ValueError('Native partitions require the SAGE repair connector')
        if partitioned and (request.use_structured_output or request.sampling_params.logprobs is not None):
            raise ValueError('Structured output and generation logprobs require causal native sessions')
        if partitioned and source_count is None:
            raise ValueError('Native partitions require ordered sources')
        if request.mm_features and ((source_count is not None and not partitioned)
                or getattr(self.scheduler, 'is_encoder_decoder', False)):
            raise ValueError('Multimodal input requires a direct causal or partitioned decoder-only session')
        self.validate_mm_features(request.mm_features, request.num_prompt_tokens)
        if partitioned:
            self.validate_partition_features(request.mm_features)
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
                                suffix=list(suffix), mm_features=[[] for _ in range(source_count)])
        thresholds = args.get('sage_native_partition_thresholds', [])
        query_count = args.get('sage_native_query_token_count')
        if query_count is not None and (not partitioned or type(query_count) is not int
                                       or not 1 <= query_count <= self.scheduler.max_model_len):
            raise ValueError('Invalid native repair query token count')
        if partitioned and ((not source_input['suffix'] and query_count is None)
                or not isinstance(thresholds, list) or len(thresholds) != source_count
                or any(type(t) is not int or t < 0 for t in thresholds)):
            raise ValueError('Native partitions require final query tokens and per-source thresholds')
        oracle_lengths = args.get('sage_native_oracle_lengths')
        oracle_policy = None
        if oracle_lengths is not None:
            import math
            alpha = args.get('sage_native_lookahead_alpha', .8)
            go_back = args.get('sage_native_lookahead_go_back', .05)
            # Optional per-source count of leading NON-generated tokens (e.g. retrieved documents delivered in bulk
            # before a producer's generated output). The gate measures generated progress past this offset
            # against the oracle (generated) length. Default 0 = previous behaviour.
            offsets = args.get('sage_native_oracle_offsets')
            if offsets is None:
                offsets = [0] * (source_count or 0)
            if (source_count is None or not isinstance(oracle_lengths, list)
                    or len(oracle_lengths) != source_count
                    or any(type(n) is not int or n <= 0 for n in oracle_lengths)
                    or type(alpha) not in (int, float) or not 0 < alpha < 1
                    or type(go_back) not in (int, float) or not math.isfinite(go_back) or go_back < 0
                    or not (partitioned or prefill_once)
                    or not isinstance(offsets, list) or len(offsets) != source_count
                    or any(type(n) is not int or n < 0 for n in offsets)):
                raise ValueError('Invalid native oracle lookahead policy')
            oracle_policy = dict(lengths=list(oracle_lengths), alpha=float(alpha),
                                 go_back=float(go_back), completed=[], offsets=list(offsets))
        request._sage_native_session = session
        request._sage_native_input_open = True
        request._sage_native_revision = 0
        request._sage_native_recovery_version = 0
        request._sage_native_repaired_version = None
        request._sage_native_output_at_repair = None
        request._sage_native_prefill_threshold = threshold
        request._sage_native_sources = source_input
        request._sage_native_prefill_once = prefill_once
        request._sage_native_background_started = False
        request._sage_native_partitioned = partitioned
        request._sage_native_query_token_count = query_count
        request._sage_native_oracle_policy = oracle_policy
        if partitioned:
            request._sage_native_header = list(request.prompt_token_ids)
            request._sage_native_header_mm = list(request.mm_features)
            self.partitions.register(request, list(thresholds))
        self.sessions[session] = request
        self.totals['opened'] += 1
        self.record('open', request, tokens=request.num_prompt_tokens)
        if partitioned or oracle_policy is not None or request.num_prompt_tokens < threshold:
            self.set_waiting(request)
            self.paused[request.request_id] = request
            self.record('gate_wait', request, threshold=threshold)
            return False
        request._sage_native_background_started = True
        return True

    @property
    def kv_block_tokens(self):
        """Global token coverage of one KV block-table entry.

        The scheduler's block size is physical; the KV manager's block size
        includes context-parallel ranks. Keep the fallback for test doubles.
        """
        manager = self.scheduler.kv_cache_manager
        owner = manager.coordinator.single_type_managers[0]
        # Top-level block_size is None when APC is disabled, as native
        # sessions require. The owning manager always has allocation coverage.
        return (getattr(owner, 'block_size', None)
                or getattr(manager, 'block_size', None)
                or self.scheduler.block_size)

    def check_length(self, prompt_tokens, output_tokens):
        s = self.scheduler
        capacity = (s.kv_cache_manager.block_pool.num_gpu_blocks-1)*self.kv_block_tokens
        if prompt_tokens < 1 or prompt_tokens+output_tokens > min(s.max_model_len, capacity):
            raise ValueError('Native session working set exceeds model/KV capacity')

    def check_tokens(self, tokens):
        vocab_size = self.scheduler.vllm_config.model_config.get_vocab_size()
        if (not isinstance(tokens, list)
                or any(type(t) is not int or not 0 <= t < vocab_size for t in tokens)):
            raise ValueError('Expected valid token IDs')

    def command(self, action, session=None, tokens=None, offset=None, source=None):
        if action == 'session_exists':
            # Registration polling must not scan KV, serialize other sessions,
            # or aggregate the growing passive cost bank on the engine thread.
            if not isinstance(session, str) or not session:
                raise ValueError('Expected a nonempty native session ID')
            return dict(registered=session in self.sessions)
        if action == 'trace_delta':
            # Drain trace history independently of KV/state inspection.
            if type(offset) is not int or not 0 <= offset <= self.event_sequence:
                raise ValueError('Expected a past nonnegative native event cursor')
            oldest = self.events[0]['sequence'] if self.events else None
            return dict(event_sequence=self.event_sequence,
                        event_capacity=self.events.maxlen,
                        event_delta=dict(after_sequence=offset,
                                         gap=oldest is not None and oldest > offset+1),
                        events=[event for event in self.events if event['sequence'] > offset])
        if action == 'cost_observe':
            # This action uses offset to declare bounded batch retention for a
            # new telemetry activation; delta actions use it as their cursor.
            capacity = 128 if offset is None else offset
            if type(capacity) is not int or not 1 <= capacity <= 4096:
                raise ValueError('Cost batch retention must be an integer in [1,4096]')
            config = self.scheduler.vllm_config
            if (any(getattr(config.parallel_config, field, 1) != 1 for field in (
                    'tensor_parallel_size', 'pipeline_parallel_size', 'prefill_context_parallel_size',
                    'decode_context_parallel_size', 'data_parallel_size'))
                    or config.scheduler_config.async_scheduling
                    or getattr(config, 'speculative_config', None)):
                raise ValueError('Passive cost telemetry currently requires sync TP/PP/PCP/DCP/DP1 without speculation')
            if self.passive_costs is None:
                from vllm.v1.core.sage_passive_costs import PassiveEngineCosts
                self.passive_costs = PassiveEngineCosts(max_batches=capacity)
            elif offset is not None and self.passive_costs.batches.maxlen != capacity:
                raise ValueError('Cannot change retention during an active cost measurement')
            return dict(enabled=True, **self.passive_costs.snapshot())
        if action in ('cost_snapshot', 'cost_batches'):
            return (dict(enabled=True, **self.passive_costs.snapshot(include_batches=action == 'cost_batches'))
                    if self.passive_costs is not None else dict(enabled=False))
        if action == 'cost_batch_delta':
            return (dict(enabled=True, **self.passive_costs.batch_delta(offset))
                    if self.passive_costs is not None else dict(enabled=False))
        if action == 'cost_stop':
            self.passive_costs = None
            return dict(enabled=False)
        if action == 'planner_delta':
            if type(offset) is not int or not 0 <= offset <= self.event_sequence:
                raise ValueError('Expected a past nonnegative native event cursor')
            # The detailed cost poll is separate and precedes this state bracket.
            # Do not reaggregate costs or resend already received trace entries.
            result = self.snapshot(include_events=False, include_costs=False)
            result['request_states'] = self.planner_request_states()
            oldest = self.events[0]['sequence'] if self.events else None
            result['event_delta'] = dict(after_sequence=offset,
                gap=oldest is not None and oldest > offset+1)
            result['events'] = [event for event in self.events if event['sequence'] > offset]
            return result
        if action in ('snapshot', 'occupancy', 'planner_snapshot', 'planner_state'):
            result = self.snapshot(include_events=action in ('snapshot', 'planner_snapshot'))
            if action in ('planner_snapshot', 'planner_state'):
                result['request_states'] = self.planner_request_states()
            if action == 'planner_state':
                # Refresh execution evidence without serializing the scheduled
                # token-work trace. This subset is not a full event-ring sample.
                result['events'] = [event for event in self.events if event['action'] in (
                    'open', 'partition_start', 'partition_handoff',
                    'parent_partition_recovery_queued')]
            return result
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

    def source_command(self, request, action, source, tokens, offset, mm_features=None):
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
        context = getattr(request, '_sage_native_mm_context', None)
        if context is not None:
            if not all(state['closed'][:source]):
                raise ValueError('Positioned sources require closed preceding sources')
            start = len(request._sage_native_header) + sum(len(t) for t in state['tokens'][:source]) + offset
            if context['tokens'][start:start + len(tokens)] != tokens:
                raise ValueError('Source tokens do not match positioned context')
            if action == 'source_finish' and all(closed or i == source for i, closed in enumerate(state['closed'])):
                assembled = list(request._sage_native_header)
                for i, prior in enumerate(state['tokens']):
                    assembled.extend(prior)
                    if i == source:
                        assembled.extend(tokens)
                assembled.extend(state['suffix'])
                if assembled != context['tokens']:
                    raise ValueError('Final input does not match positioned context')
        received = state['received'] + len(tokens)
        self.check_length(state['header_tokens'] + received + len(state['suffix']),
                          request.max_tokens)
        if request._sage_native_partitioned:
            self.partitions.check_peak(request, source, len(tokens))
        if mm_features is not None:
            state['mm_features'][source] = mm_features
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
            if (len(state['tokens'][longest]) - oracle.get('offsets', [0] * len(oracle['lengths']))[longest]
                    < math.ceil(oracle['alpha']*oracle['lengths'][longest])):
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

    @staticmethod
    def validate_mm_features(features, prompt_len):
        end = 0
        for feature in features:
            pos = feature.mm_position
            if (not isinstance(feature.identifier, str) or not feature.identifier
                    or pos.offset < end or pos.length <= 0
                    or pos.offset + pos.length > prompt_len or feature.data is None):
                raise ValueError('Expected complete ordered multimodal items with retained data')
            end = pos.offset + pos.length

    @classmethod
    def merge_mm_features(cls, old, features, old_len, new_len):
        """Validate immutable feature identity before extending processed input."""
        if len(features) < len(old):
            raise ValueError('Cannot remove existing multimodal items')
        for prior, current in zip(old, features):
            a, b = prior.mm_position, current.mm_position
            if ((prior.identifier, prior.modality, a.offset, a.length)
                    != (current.identifier, current.modality, b.offset, b.length)):
                raise ValueError('Cannot change existing multimodal item identity or position')
            if (a.is_embed is None) != (b.is_embed is None):
                raise ValueError('Cannot change multimodal embedding mask')
            if a.is_embed is not None and not a.is_embed.equal(b.is_embed):
                raise ValueError('Cannot change multimodal embedding mask')
        if any(f.mm_position.offset < old_len for f in features[len(old):]):
            raise ValueError('New multimodal items must follow the existing prefix')
        merged = list(old) + list(features[len(old):])
        cls.validate_mm_features(merged, new_len)
        return merged

    def set_multimodal_context(self, session, prompt_token_ids, features, positions):
        """Supply the observed full-parent context for temporal partition slices.

        This is a local engine API. Every preceding source must close before a
        later positioned source is submitted, so its global offset is immutable.
        Context may grow, but cannot change tokens/positions already delivered.
        """
        request = self.sessions.get(session)
        if (request is None or not request._sage_native_partitioned
                or not request._sage_native_input_open):
            raise ValueError('Expected an open partitioned native session')
        self.check_tokens(prompt_token_ids)
        self.check_length(len(prompt_token_ids), request.max_tokens)
        self.validate_mm_features(features, len(prompt_token_ids))
        self.validate_partition_features(features)
        if (not isinstance(positions, list) or len(positions) != 3
                or any(not isinstance(row, list) or len(row) != len(prompt_token_ids)
                       or any(type(v) is not int or v < 0 for v in row) for row in positions)):
            raise ValueError('Expected three integer M-RoPE rows covering the full prompt')
        state = request._sage_native_sources
        delivered = list(request._sage_native_header)
        for tokens in state['tokens']:
            delivered.extend(tokens)
        if prompt_token_ids[:len(delivered)] != delivered:
            raise ValueError('Context must preserve all delivered input tokens')
        old = getattr(request, '_sage_native_mm_context', None)
        if old is not None:
            used = [f for f in old['features'] if f.mm_position.offset < len(delivered)]
            features = self.merge_mm_features(used, features, len(delivered), len(prompt_token_ids))
        if old is not None and any(a[:len(delivered)] != b[:len(delivered)]
                                   for a, b in zip(old['positions'], positions)):
            raise ValueError('Context must preserve delivered M-RoPE positions')
        if old is None and self.partitions.groups[request.request_id]['children']:
            raise ValueError('Set positioned context before starting any partitions')
        request._sage_native_mm_context = dict(tokens=list(prompt_token_ids),
            features=list(features), positions=[list(row) for row in positions])
        request.sage_mrope_positions = [row[:len(request._sage_native_header)] for row in positions]

    def configure_partition_repair(self, session, *, query_token_count, repair_ranges):
        """Set final repair semantics before closing the final input source.

        Some streaming callers prefill the question as a partition and use only
        its last token for scoring. Keep that independent of the suffix source.
        """
        request = self.sessions.get(session)
        if (request is None or not request._sage_native_partitioned
                or not request._sage_native_input_open):
            raise ValueError('Expected an open partitioned native session')
        context = getattr(request, '_sage_native_mm_context', None)
        limit = len(context['tokens']) if context else self.scheduler.max_model_len
        if type(query_token_count) is not int or not 1 <= query_token_count <= limit:
            raise ValueError('Invalid repair query token count')
        ranges = []
        previous_end = 0
        for pair in repair_ranges:
            if (len(pair) != 2 or any(type(v) is not int for v in pair)
                    or not previous_end <= pair[0] < pair[1] <= limit-query_token_count):
                raise ValueError('Expected ordered disjoint repair ranges before the query')
            ranges.append(tuple(pair))
            previous_end = pair[1]
        request._sage_native_repair_config = (query_token_count, ranges)

    @staticmethod
    def validate_partition_features(features):
        # Global encoder capture order is not a valid item identity: other
        # requests, profiling and recovery can all change that order. Until
        # worker-side identity-based capture is integrated, require explicit
        # processed embeddings that remain available after encoder eviction.
        for feature in features:
            key = {'video': 'video_embeds', 'image': 'image_embeds'}.get(feature.modality)
            if key is None or key not in feature.data:
                raise ValueError('Native multimodal partitions require per-item precomputed embeddings')
            embeds = feature.data[key].data
            count = feature.mm_position.get_num_embeds
            if embeds.ndim != 2 or embeds.shape[0] != count:
                raise ValueError('Multimodal embedding count does not match placeholder positions')

    def source_multimodal(self, session, source, prompt_token_ids, features, finish=False):
        """Local processed-input API; positions are relative to this source.

        Only complete append-only items are accepted. Keep original processed
        data for child eviction and parent recovery, independent of GPU cache.
        """
        request = self.sessions.get(session)
        if (request is None or not request._sage_native_partitioned
                or not request._sage_native_input_open or type(finish) is not bool):
            raise ValueError('Expected an open partitioned native session')
        state = request._sage_native_sources
        if (type(source) is not int or not 0 <= source < len(state['tokens'])
                or state['closed'][source]):
            raise ValueError('Unknown or closed native source')
        self.check_tokens(prompt_token_ids)
        old = state['tokens'][source]
        if prompt_token_ids[:len(old)] != old:
            raise ValueError('Multimodal append must preserve the exact token prefix')
        merged = self.merge_mm_features(state['mm_features'][source], features,
                                        len(old), len(prompt_token_ids))
        self.validate_partition_features(merged)
        return self.source_command(request, 'source_finish' if finish else 'source_append',
                                   source, prompt_token_ids[len(old):], len(old), merged)

    def append_multimodal(self, session, prompt_token_ids, features, finish=False):
        """Append complete processed MM items to one causal request, between steps.

        Full prompt/feature metadata is used to verify immutable prefix positions.
        Existing CPU feature data is retained for encoder/KV eviction recovery.
        Worker metadata is rebuilt by append(), including full-prompt mRoPE.
        This local engine API does not support changing an already submitted item.
        """
        request = self.sessions.get(session)
        if (request is None or request._sage_native_partitioned
                or request._sage_native_sources is not None or type(finish) is not bool
                or not request._sage_native_input_open):
            raise ValueError('Expected an open causal native session')
        self.check_tokens(prompt_token_ids)
        old_len = request.num_prompt_tokens
        if prompt_token_ids[:old_len] != request.prompt_token_ids:
            raise ValueError('Multimodal append must preserve the exact token prefix')
        merged = self.merge_mm_features(request.mm_features, features, old_len,
                                        len(prompt_token_ids))
        return self.append(request, 'finish' if finish else 'append',
                           prompt_token_ids[old_len:], old_len, mm_features=merged)

    def append(self, request, action, tokens, offset, mm_features=None):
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
        if mm_features is not None:
            request.mm_features = mm_features
            request.num_encoder_inputs = len(mm_features)
            request.has_encoder_inputs = bool(mm_features)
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
        self.set_waiting(request)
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
        self.totals['all_scheduled_tokens'] += scheduled_tokens
        if not hasattr(request, '_sage_native_session'):
            return False
        self.totals['scheduled_tokens'] += scheduled_tokens
        self.record('scheduled', request, tokens=scheduled_tokens,
                    computed=request.num_computed_tokens)
        step = getattr(request, '_sage_repair_step', None)
        if step is not None:
            request._sage_repair_step = None
            self.totals['repair_slices'] += 1
            self.record('repair_slice', request, start=step[0], end=step[1],
                        final=step[2], anchors=step[3], charged=step[4])
            if not step[2]:
                # The worker discarded this partial-prefill sample. Hold the
                # parent one token behind its last prompt token until the
                # final slice, like an unfinished chunked prefill.
                request.num_computed_tokens = request.num_prompt_tokens - 2
                return True
            request._sage_repair_plan = None
        if (request.request_id in self.partitions.recovery_helpers
                and request.num_computed_tokens >= request.num_prompt_tokens):
            self.partitions.finish_recovery(request)
            return True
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

    def plan_repair(self, parent, boundaries):
        """Arm budgeted repair slicing for a freshly assembled parent.

        Returns True if armed; the parent then waits at P-2 computed tokens.
        Otherwise the parent keeps today's single-step repair at P-1.
        """
        from vllm.v1.core import sage_repair_chunks as chunks
        if not self.repair_chunk or self.repair_topk_ratio is None:
            return False
        prompt = parent.num_prompt_tokens
        query = parent.query_token_count
        anchors = chunks.magnet_topk_anchor_count(prompt, query, boundaries,
            getattr(parent, 'sage_repair_ranges', None), self.repair_topk_ratio)
        if anchors is None:
            return False
        parent._sage_repair_plan = chunks.new_plan(prompt, query, anchors, self.repair_chunk)
        parent._sage_repair_step = None
        parent.num_computed_tokens = prompt - 2
        self.record('repair_plan', parent, anchors=anchors, query=query,
                    chunk=self.repair_chunk)
        return True

    def repair_slice(self, request, token_budget):
        """Pure query: this step's repair slice for an armed parent, or None."""
        from vllm.v1.core.sage_repair_chunks import next_slice
        plan = request._sage_repair_plan
        if request.num_computed_tokens != request.num_prompt_tokens - 2 or request.output_token_ids:
            raise RuntimeError('Repair-sliced parent left its held position')
        return next_slice(plan, token_budget)

    def commit_repair_slice(self, request, chosen):
        """Record a scheduled slice; returns the computed-token count to send."""
        start, end, final, charge = chosen
        plan = request._sage_repair_plan
        plan['cursor'] = end
        plan['steps'] += 1
        request._sage_repair_step = (start, end, final, plan['anchors'], charge)
        # The final slice feeds P-1 so the worker samples the first output.
        return request.num_prompt_tokens - (1 if final else 2)

    @staticmethod
    def set_waiting(request):
        # An append may arrive before asynchronous grammar compilation finishes.
        # Preserve the native FSM gate rather than scheduling an unready grammar.
        request.status = (RequestStatus.WAITING_FOR_FSM
                          if request.use_structured_output
                          and not request.structured_output_request.grammar
                          else RequestStatus.WAITING)

    def ready_parents(self, request):
        s = self.scheduler
        managers = s.kv_cache_manager.coordinator.single_type_managers
        return [r for r in list(s.running) + list(s.waiting)
                if getattr(r, '_sage_native_partitioned', False)
                and not getattr(r, '_sage_native_input_open', True)
                and r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED, RequestStatus.RUNNING)
                and r.priority <= request.priority
                and not r.output_token_ids
                and (r.num_computed_tokens >= max(1, r.num_prompt_tokens - 1)
                     or getattr(r, '_sage_repair_plan', None) is not None)
                and any(m.req_to_blocks.get(r.request_id) for m in managers)]

    def park_deferred_partition(self, request):
        # Native input sessions are synchronous. Just like append(), refresh
        # worker metadata on readmission while retaining computed tokens/KV.
        # This is not a KV preemption and grants no exclusive execution turn.
        s = self.scheduler
        assert hasattr(request, '_sage_native_partition_parent')
        assert request.request_id in self.deferred_partitions
        s.running.remove(request)
        request.status = RequestStatus.WAITING
        s.finished_req_ids.add(request.request_id)
        self.partitions.enqueue_parent(request)  # Same original-age queue insertion.
        self.totals['partition_growth_parks'] += 1
        self.record('partition_growth_park', request,
                    computed_tokens=request.num_computed_tokens)
        return True

    def growth_deferred(self, request):
        free_at_failure = self.deferred_partitions.get(request.request_id)
        if free_at_failure is None:
            return False
        free = self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        if free > free_at_failure or not self.ready_parents(request):
            self.deferred_partitions.pop(request.request_id, None)
            self.record('partition_growth_retry', request)
            return False
        return True

    def allocation_failed(self, request, allocate):
        """Extend native allocation-failure handling to idle input owners.

        Never touch running work here. Release through the native manager;
        queueing/preemption of ordinary running requests remains native.
        """
        self.totals['allocation_failures'] += 1
        if (hasattr(request, '_sage_native_partition_parent')
                and self.ready_parents(request)):
            self.deferred_partitions[request.request_id] = (
                self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks())
            self.totals['partition_growth_deferrals'] += 1
            ready = self.ready_parents(request)
            self.totals['ready_parent_deferrals'] += bool(ready)
            self.record('partition_growth_defer', request,
                        ready_parent_ids=[r.request_id for r in ready])
            return None
        s = self.scheduler
        # Appending input moves an owner from paused to waiting without freeing
        # its existing KV. Such unscheduled owners must remain reclaimable;
        # otherwise all consumers can wait for growth with no running victim.
        idle = {r.request_id: r for r in self.paused.values()}
        idle.update({r.request_id: r for r in s.waiting
                     if hasattr(r, '_sage_native_session')})
        candidates = sorted(idle.values(),
                            key=lambda r: (r.priority, r.arrival_time), reverse=True)
        for victim in candidates:
            if victim is request:
                continue
            if victim.priority < request.priority:
                continue
            if not self.partition_victim_allowed(request, victim):
                continue
            managers = s.kv_cache_manager.coordinator.single_type_managers
            if not any(m.req_to_blocks.get(victim.request_id) for m in managers):
                continue
            resident = victim.num_computed_tokens
            s.kv_cache_manager.free(victim)
            s.encoder_cache_manager.free(victim)
            victim.num_computed_tokens = 0
            victim.num_preemptions += 1
            self.preempted(victim, resident)  # Record loss before rebuilding the parent.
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

    @staticmethod
    def partition_group_key(request):
        """Total order over partition groups, consistent with the priority
        waiting queue: (priority, parent arrival, parent id). With Autellix a
        younger program can outrank a demoted older one; it sits ahead in the
        queue, so it must be able to reclaim the older group (else the waiting
        loop blocks on it). Autellix only demotes (beta = inf), so the order
        changes finitely often and cannot sustain a cycle."""
        return (request.priority, request.arrival_time, request._sage_native_partition_parent)

    @classmethod
    def partition_victim_allowed(cls, request, victim):
        """Whether a partition beneficiary may reclaim this idle owner's KV.

        12-06 livelock fix. Children inherit the parent's arrival time, so the
        newest-first victim order made the newest group's partitions evict
        EACH OTHER (part i evicts part i+1, which is recovered, evicts part
        i+2, ...) whenever its working set could not fit beside older idle
        groups: 7.9K pressure preemptions and a 40-minute hang under load.
        A partition never reclaims a sibling, and reclaims another group's
        partition only if that group orders strictly after its own
        (partition_group_key). The first group can therefore always reclaim
        every later group (check_peak bounds its working set by KV capacity),
        so it completes and no cycle is possible.
        Victims that are not partitions keep the native rule.
        """
        if not hasattr(request, '_sage_native_partition_parent'):
            return True
        if not hasattr(victim, '_sage_native_partition_parent'):
            return True
        if victim._sage_native_partition_parent == request._sage_native_partition_parent:
            return False
        return cls.partition_group_key(victim) > cls.partition_group_key(request)

    def remove_allocated_waiter(self, request):
        # Recovering an idle partition during allocate_slots can insert an
        # older/higher-priority request ahead of the waiter being allocated.
        # Never pop that new head and attribute another request's allocation
        # and scheduled-token count to it.
        self.scheduler.waiting.remove_request(request)

    def freed(self, request):
        self.deferred_partitions.pop(request.request_id, None)
        if self.passive_costs is not None:
            self.passive_costs.forget(request.request_id)
        if not hasattr(request, '_sage_native_session'):
            return
        self.paused.pop(request.request_id, None)
        self.sessions.pop(request._sage_native_session, None)
        self.totals['released'] += 1
        self.record('release', request, preemptions=request.num_preemptions)
        self.partitions.freed(request)

    def preempted(self, request, computed_tokens_lost=0):
        if getattr(request, '_sage_repair_plan', None) is not None or getattr(
                request, '_sage_repair_step', None) is not None:
            # Repair progress lives in the lost KV; recovery repairs afresh.
            request._sage_repair_plan = None
            request._sage_repair_step = None
        self.totals['all_preemptions'] += 1
        self.totals['lost_computed_tokens'] += computed_tokens_lost
        partitioned_parent = (getattr(request, '_sage_native_partitioned', False)
                              and not getattr(request, '_sage_native_input_open', True))
        if hasattr(request, '_sage_native_session') and (
                getattr(request, 'sage_blocks_transferred', False) or partitioned_parent):
            # Never repair against evicted KV. Partitioned parents rebuild via
            # a fresh internal group, then replay their preserved output suffix.
            request.sage_blocks_transferred = False
            request.sage_chunk_boundaries = None
            request.query_token_count = 0
            request.request_type = 'sequential'
            if partitioned_parent and self.parent_recovery == 'partition':
                self.partitions.request_recovery(request)
            else:
                self.record('parent_preempt_causal_fallback', request,
                            generated_tokens=len(getattr(request, 'output_token_ids', ())))

    def describe(self, request):
        managers = self.scheduler.kv_cache_manager.coordinator.single_type_managers
        blocks = {id(b) for m in managers for b in m.req_to_blocks.get(request.request_id, ())
                  if not b.is_null}
        result = dict(session=request._sage_native_session, request_id=request.request_id,
                    input_open=request._sage_native_input_open,
                    status=request.status.name, output_tokens=len(request.output_token_ids),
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
        if request._sage_native_partitioned:
            result['kv_recovery'] = self.partitions.recovery_state(request)
        if hasattr(request, '_sage_native_partition_parent'):
            from .sage_passive_costs import partition_child_state
            result['partition_recovery'] = partition_child_state(
                request, enabled=True)
        return result

    def planner_request_states(self):
        """Read tagged ordinary requests on the engine thread without token data."""
        states = {}
        for request in self.scheduler.requests.values():
            args = getattr(request.sampling_params, 'extra_args', None) or {}
            tag = args.get('sage_observation_tag')
            if not isinstance(tag, str) or not tag:
                continue
            if tag in states:
                raise ValueError('Duplicate planner observation tag')
            states[tag] = dict(request_id=request.request_id,
                               status=request.status.name,
                               output_tokens=len(request.output_token_ids),
                               computed_tokens=request.num_computed_tokens,
                               resident_blocks=None,
                               preemptions=request.num_preemptions)
            if request.num_preemptions:
                from .sage_passive_costs import causal_root_state
                states[tag]['root_recovery'] = causal_root_state(request, enabled=True)
                states[tag]['prompt_tokens'] = request.num_prompt_tokens
        return states

    def kv_memory_snapshot(self):
        """Read physical KV accounting, not an admission or reservation policy."""
        s = self.scheduler
        manager = s.kv_cache_manager
        pool = manager.block_pool
        owners = manager.coordinator.single_type_managers
        blocks = [b for b in pool.blocks if not b.is_null]
        referenced = sum(b.ref_cnt > 0 for b in blocks)
        free = pool.get_num_free_blocks()
        result = dict(schema_version=1, supported=False,
            total_blocks=pool.num_gpu_blocks, usable_blocks=len(blocks),
            free_blocks=free, referenced_blocks=referenced,
            shared_blocks=sum(b.ref_cnt > 1 for b in blocks))
        pc = s.vllm_config.parallel_config
        if (len(owners) != 1 or type(owners[0]).__name__ != 'FullAttentionManager'
                or s.vllm_config.cache_config.enable_prefix_caching
                or s.vllm_config.speculative_config
                or any(getattr(pc, field, 1) != 1 for field in (
                    'tensor_parallel_size', 'pipeline_parallel_size',
                    'prefill_context_parallel_size', 'decode_context_parallel_size'))):
            return dict(result, reason='KV envelope requires private full-attention TP1/PP1/CP1 without APC/speculation')
        requests = s.requests
        resident = {rid:len({id(b) for b in owned if not b.is_null})
                    for rid, owned in owners[0].req_to_blocks.items()}
        if (result['shared_blocks'] or sum(resident.values()) != referenced
                or free+referenced != len(blocks)
                or any(count and rid not in requests for rid,count in resident.items())):
            return dict(result, reason='KV ownership/physical accounting is not private and complete')
        return dict(result, supported=True, block_tokens=self.kv_block_tokens,
            layout='private_full_attention_tp1', requests={rid:dict(
                resident_blocks=resident.get(rid,0), prompt_tokens=request.num_prompt_tokens,
                max_output_tokens=request.max_tokens) for rid,request in requests.items()})

    def snapshot(self, include_events=True, include_costs=True):
        pool = self.scheduler.kv_cache_manager.block_pool
        memory = self.kv_memory_snapshot()
        result = dict(kv_memory=memory, protect_ready_parents=True,
                    deferred_partitions=list(self.deferred_partitions),
                    policy='native_input_session_prototype_v1', parent_recovery=self.parent_recovery, admission_leases=False,
                    prefix_caching=False, repair_connector=self.repair_connector,
                    pending_partition_groups=len(self.partitions.groups), totals=dict(self.totals),
                    sessions={k: self.describe(r) for k, r in self.sessions.items()},
                    referenced_blocks=memory['referenced_blocks'],
                    free_blocks=memory['free_blocks'],
                    events=list(self.events) if include_events else [],
                    event_sequence=self.event_sequence, event_capacity=self.events.maxlen)
        if include_costs and self.passive_costs is not None:
            result['passive_costs'] = self.passive_costs.snapshot()
        return result
