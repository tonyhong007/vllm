"""Bounded engine-side batch measurements without profiling synchronization.

Single-owner sync TP1 execution only. The clock brackets normal dispatch through
the existing sampling/result completion, including worker/IPC/host work. It does
not measure isolated GPU busy time. Shared batches are recorded once, never
charged once per member. No CUDA calls, content capture, or per-step file writes.
"""
from collections import OrderedDict, deque, Counter
import time


def _causal_root_eligible(request):
    if request is None or hasattr(request, '_sage_native_session'):
        return False
    args = getattr(getattr(request, 'sampling_params', None), 'extra_args', None) or {}
    return (isinstance(args.get('sage_observation_tag'), str)
        and bool(args['sage_observation_tag']) and not getattr(request, 'mm_features', None))


def _partition_child_eligible(request):
    return (request is not None
        and isinstance(getattr(request, '_sage_native_partition_parent', None), str)
        and bool(request._sage_native_partition_parent)
        and not getattr(request, 'mm_features', None))


def frontier_batch(output, requests):
    """Capture only completion-proof coordinates; no timings or batch history.

    Sync scheduling advances computed tokens before dispatch. Keep that earlier
    boundary and generation so a failed execution or intervening eviction can
    never publish dispatched work as completed KV.
    """
    members = []
    for rid, tokens in output.num_scheduled_tokens.items():
        request = requests.get(rid)
        root = _causal_root_eligible(request)
        partition = _partition_child_eligible(request)
        if not (root or partition):
            continue
        member = dict(request_id=rid, scheduled_tokens=tokens,
                      computed_before=request.num_computed_tokens-tokens)
        member['causal_root_generation' if root else 'partition_child_generation'] = request.num_preemptions
        members.append(member)
    return dict(members=members)


def finish_frontiers(batch, requests, *, failed=False):
    if batch is not None and not failed:
        _causal_root_completed(batch, requests)
        _partition_child_completed(batch, requests)


def _partition_child_completed(batch, requests):
    for member in batch['members']:
        generation = member.get('partition_child_generation')
        if generation is None:
            continue
        request = requests.get(member['request_id'])
        if (not _partition_child_eligible(request) or request.num_preemptions != generation
                or member['computed_before'] < 0):
            continue
        frontier = member['computed_before'] + member['scheduled_tokens']
        if not 0 <= frontier <= min(request.num_computed_tokens, request.num_prompt_tokens):
            continue
        request._sage_partition_child_completed = (generation, frontier)


def partition_child_state(request, *, enabled):
    """Completed private text-partition KV, not the dispatched-token counter."""
    generation = request.num_preemptions
    base = dict(schema_version=1, kind='native_partition_child', generation=generation,
        request_id=request.request_id, parent_request_id=request._sage_native_partition_parent,
        prompt_tokens=request.num_prompt_tokens, computed_tokens=request.num_computed_tokens)
    proof = getattr(request, '_sage_partition_child_completed', None)
    if not enabled or not _partition_child_eligible(request) or proof is None:
        return dict(base, supported=False, reason='missing_completed_partition_frontier')
    committed = proof[1] if proof[0] == generation else 0
    if proof[0] > generation or not 0 <= committed <= request.num_computed_tokens <= request.num_prompt_tokens:
        return dict(base, supported=False, reason='inconsistent_completed_partition_frontier')
    return dict(base, supported=True, committed_tokens=committed,
        inflight_tokens=request.num_computed_tokens-committed,
        scope='Completed passive sync TP1 text partition; current generation only')


def _causal_root_completed(batch, requests):
    for member in batch['members']:
        generation = member.get('causal_root_generation')
        if generation is None:
            continue
        request = requests.get(member['request_id'])
        if (not _causal_root_eligible(request) or request.num_preemptions != generation
                or member['computed_before'] < 0):
            continue
        frontier = member['computed_before'] + member['scheduled_tokens']
        if frontier > request.num_computed_tokens:
            continue
        request._sage_causal_root_completed = (generation, frontier)


def causal_root_state(request, *, enabled):
    generation = request.num_preemptions
    base = dict(schema_version=1, kind='ordinary_causal_root', generation=generation,
        prompt_tokens=request.num_prompt_tokens, output_tokens=len(request.output_token_ids),
        computed_tokens=request.num_computed_tokens)
    proof = getattr(request, '_sage_causal_root_completed', None)
    if not enabled or not _causal_root_eligible(request) or proof is None:
        return dict(base, supported=False, reason='missing_completed_root_frontier')
    # Every preemption frees this request's private KV and increments the
    # generation. An older frontier therefore proves no current residency.
    committed = proof[1] if proof[0] == generation else 0
    if proof[0] > generation or not 0 <= committed <= request.num_computed_tokens:
        return dict(base, supported=False, reason='inconsistent_completed_root_frontier')
    return dict(base, supported=True, committed_tokens=committed,
        inflight_tokens=request.num_computed_tokens-committed,
        scope='Completed passive sync TP1 batch frontier; current generation only')


def classify(request, computed_before):
    if request is None or computed_before<0:return 'unknown'
    generation = getattr(request, '_sage_native_recovery_version', 0)
    saved = getattr(request, '_sage_native_output_at_repair', None)
    if (generation and getattr(request, '_sage_native_repaired_version', None) == generation
            and saved is not None and len(request.output_token_ids) <= saved):
        return 'recovery_resume_prefill'
    if getattr(request,'num_preemptions',0):
        if _partition_child_eligible(request):
            return 'partition_child_replay'
        if _causal_root_eligible(request):
            frontier=request.num_prompt_tokens+max(0,len(request.output_token_ids)-1)
            return 'causal_root_replay' if computed_before<frontier else 'decode'
        return 'recovery'
    if getattr(request,'_sage_native_partition_parent',None) is not None:return 'partition_prefill'
    if getattr(request,'_sage_native_input_open',False):return 'causal_prefill'
    if (getattr(request,'_sage_native_partitioned',False)
            and len(request.output_token_ids)==0):return 'parent_first_step'
    if computed_before<request.num_prompt_tokens:return 'root_prefill'
    return 'decode'


class PassiveEngineCosts:
    def __init__(self, *, clock=time.perf_counter, max_batches=128, max_ready=1024, max_members=64):
        self.clock=clock;self.max_ready=max_ready;self.max_members=max_members
        self.ready=OrderedDict();self.batches=deque(maxlen=max_batches);self.sequence=0
        self.totals=dict(batches=0,failed=0,overwritten_batches=0,dropped_ready=0,
                         oversized_batches=0,unknown_members=0,scheduled_tokens=0,
                         execution_response_s=0.,metadata_cpu_s=0.)

    def mark_ready(self, request_id, at_s):
        self.ready[request_id]=at_s;self.ready.move_to_end(request_id)
        if len(self.ready)>self.max_ready:
            self.ready.popitem(last=False);self.totals['dropped_ready']+=1

    def forget(self, request_id):
        self.ready.pop(request_id,None)

    def begin(self, output, requests):
        if output.total_num_scheduled_tokens<=0:return None
        if len(output.num_scheduled_tokens)>self.max_members:
            self.totals['oversized_batches']+=1;return None
        started=self.clock();members=[]
        for rid,tokens in output.num_scheduled_tokens.items():
            request=requests.get(rid)
            # Sync scheduling has already advanced computed tokens in
            # Scheduler._update_after_schedule, before model dispatch.
            before=request.num_computed_tokens-tokens if request is not None else -1
            kind=classify(request,before)
            ready=self.ready.pop(rid,None)
            members.append(dict(request_id=rid,phase=kind,scheduled_tokens=tokens,
                computed_before=before,prompt_tokens=request.num_prompt_tokens if request is not None else None,
                ready_at_s=ready,output_tokens_before=len(request.output_token_ids) if request is not None else None))
            # Stable scalar identities connect existing passive measurements to
            # a workflow stage without retaining prompts or enabling full traces.
            # This branch runs only during explicit cost_observe activation.
            args = getattr(getattr(request, 'sampling_params', None), 'extra_args', None) or {}
            parent_id = getattr(request, '_sage_native_partition_parent', None)
            parent = requests.get(parent_id) if parent_id is not None else request
            members[-1].update(
                observation_tag=args.get('sage_observation_tag'),
                native_session=getattr(parent, '_sage_native_session', None),
                parent_request_id=parent_id,
                preemptions=getattr(request, 'num_preemptions', None))
            if _causal_root_eligible(request):
                members[-1]['causal_root_generation']=request.num_preemptions
            if _partition_child_eligible(request):
                members[-1]['partition_child_generation']=request.num_preemptions
        dispatched=self.clock();self.totals['metadata_cpu_s']+=dispatched-started
        for member in members:
            ready=member.pop('ready_at_s')
            member['ready_to_dispatch_s']=None if ready is None else max(0.,dispatched-ready)
        self.sequence+=1
        return dict(sequence=self.sequence,dispatch_at_s=dispatched,members=members,
                    scheduled_tokens=output.total_num_scheduled_tokens)

    def finish(self, batch, *, completed_at_s, failed=False, requests=None):
        if batch is None:return
        elapsed=completed_at_s-batch['dispatch_at_s']
        if failed or elapsed<0:
            self.totals['failed']+=1;return
        if requests is not None:
            _causal_root_completed(batch, requests)
            _partition_child_completed(batch, requests)
        row=dict(batch,completed_at_s=completed_at_s,execution_response_s=elapsed,
            composition=dict(Counter(m['phase'] for m in batch['members'])),
            shared_batch=len(batch['members'])>1,per_request_service_s=None)
        if len(self.batches)==self.batches.maxlen:self.totals['overwritten_batches']+=1
        self.batches.append(row);self.totals['batches']+=1
        self.totals['scheduled_tokens']+=row['scheduled_tokens'];self.totals['execution_response_s']+=elapsed
        self.totals['unknown_members']+=sum(m['phase']=='unknown' for m in batch['members'])

    def batch_delta(self, after_sequence):
        """Return new bounded evidence without recalculating aggregate summaries.

        The cursor is scoped to this telemetry activation. Ring loss is explicit;
        an empty delta never means that overwritten measurements were received.
        """
        if type(after_sequence) is not int or not 0 <= after_sequence <= self.sequence:
            raise ValueError('Expected a past nonnegative batch cursor')
        oldest = self.batches[0]['sequence'] if self.batches else None
        newest = self.batches[-1]['sequence'] if self.batches else None
        return dict(schema_version=1, at_engine_s=self.clock(), totals=dict(self.totals),
            ready_entries=len(self.ready), max_batches=self.batches.maxlen,
            oldest_sequence=oldest, newest_sequence=newest,
            batch_delta=dict(after_sequence=after_sequence,
                gap=oldest is not None and oldest > after_sequence+1),
            batches=[dict(r, members=[dict(m) for m in r['members']],
                composition=dict(r['composition'])) for r in self.batches
                if r['sequence'] > after_sequence])

    def snapshot(self, include_batches=False):
        groups={};singletons=[];ready_wait={};ranges={}
        for row in self.batches:
            key=(tuple(sorted(row['composition'].items())),row['scheduled_tokens'])
            group=groups.setdefault(key,dict(composition=dict(row['composition']),scheduled_tokens=row['scheduled_tokens'],
                batches=0,response_s_sum=0.,response_s_min=row['execution_response_s'],response_s_max=row['execution_response_s']))
            group['batches']+=1;group['response_s_sum']+=row['execution_response_s']
            group['response_s_min']=min(group['response_s_min'],row['execution_response_s'])
            group['response_s_max']=max(group['response_s_max'],row['execution_response_s'])
            if not row['shared_batch']:
                singletons.append(dict(sequence=row['sequence'],completed_at_s=row['completed_at_s'],
                    execution_response_s=row['execution_response_s'],**row['members'][0]))
            for member in row['members']:
                wait=member['ready_to_dispatch_s']
                if wait is not None:
                    phase=member['phase'];summary=ready_wait.setdefault(phase,dict(samples=0,wait_s_sum=0.,wait_s_max=0.))
                    summary['samples']+=1;summary['wait_s_sum']+=wait;summary['wait_s_max']=max(summary['wait_s_max'],wait)
                if member['phase']=='partition_prefill':
                    key=(member['computed_before'],member['computed_before']+member['scheduled_tokens'],member['prompt_tokens'])
                    ranges[key]=ranges.get(key,0)+1
        result=dict(schema_version=1,at_engine_s=self.clock(),totals=dict(self.totals),
            ready_entries=len(self.ready),max_ready=self.max_ready,max_batches=self.batches.maxlen,
            oldest_sequence=self.batches[0]['sequence'] if self.batches else None,
            newest_sequence=self.batches[-1]['sequence'] if self.batches else None,
            batch_groups=[dict(g,response_s_mean=g['response_s_sum']/g['batches']) for g in groups.values()],
            singleton_samples=singletons,
            ready_wait_by_phase={phase:dict(s,wait_s_mean=s['wait_s_sum']/s['samples']) for phase,s in ready_wait.items()},
            partition_position_ranges=[dict(start_position=a,end_position=b,prompt_tokens=prompt,samples=n)
                for (a,b,prompt),n in sorted(ranges.items())],
            profiling_synchronization=False,gpu_busy_s=None,
            scope='Normal dispatch through result/sample completion; includes worker/IPC/host, excludes prior ready wait and scheduler update',
            limitations=['Shared batch cost is unattributed; parent-first step combines repair and forward.',
                         'Bounded ring can overwrite samples; sequence gaps must be detected by the collector.',
                         'Readiness missing for work that predates telemetry activation.'])
        if include_batches:
            result['batches']=[dict(r,members=[dict(m) for m in r['members']],composition=dict(r['composition'])) for r in self.batches]
        return result
