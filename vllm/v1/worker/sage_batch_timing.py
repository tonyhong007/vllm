"""Opt-in diagnostic batch spans, deliberately not per-request GPU busy time.

SAGE_BATCH_TIMING_DIR enables synchronization and therefore changes performance.
Records contain no prompt or output content. Sampling runs outside this scope.
"""
import json
import os
from pathlib import Path
import time
from contextlib import contextmanager, nullcontext


def membership(output, requests):
    new = {r.req_id: r for r in output.scheduled_new_reqs}
    cached = dict(zip(output.scheduled_cached_reqs.req_ids,
                      output.scheduled_cached_reqs.num_computed_tokens))
    rows = []
    for req_id, tokens in sorted(output.num_scheduled_tokens.items()):
        data = new.get(req_id)
        state = data if data is not None else requests.get(req_id)
        prompt = getattr(state, 'prompt_token_ids', None)
        rows.append(dict(request_id=req_id, scheduled_tokens=int(tokens),
                         computed_tokens_before=(data.num_computed_tokens if data is not None
                                                 else cached.get(req_id)),
                         prompt_tokens_observed=None if prompt is None else len(prompt),
                         metadata_source='scheduler_new' if data is not None else 'runner_before_update',
                         is_native_partition=':part:' in req_id,
                         repair_ranges_on_new_request=getattr(data, 'sage_repair_ranges', None),
                         phase='unclassified'))
    return rows


class BatchTiming:
    def __init__(self, directory, rank, *, cuda, clock=time.perf_counter, annotate=lambda name: nullcontext()):
        self.cuda, self.clock, self.sequence = cuda, clock, 0
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.path = Path(directory) / f'batches-rank{rank}-pid{os.getpid()}-{time.time_ns()}.jsonl'
        self.rank = rank
        self.annotate = annotate

    @contextmanager
    def measure(self, output, requests):
        if output.total_num_scheduled_tokens <= 0:
            yield
            return
        members = membership(output, requests)
        if sum(r['scheduled_tokens'] for r in members) != output.total_num_scheduled_tokens:
            raise ValueError('Batch timing membership does not cover scheduled tokens')
        self.cuda.synchronize()
        start, end = self.cuda.Event(enable_timing=True), self.cuda.Event(enable_timing=True)
        self.sequence += 1
        with self.annotate(f'sage_batch:{self.sequence}'):
            began = self.clock()
            start.record()
            status = 'completed'
            try:
                yield
            except BaseException:
                status = 'failed'
                raise
            finally:
                # CUDA event span covers the current stream, not the union of kernel
                # busy intervals across streams. Host launch gaps may lie inside it.
                end.record()
                self.cuda.synchronize()
                elapsed = self.clock() - began
                row = dict(schema_version=1, rank=self.rank, batch=self.sequence,
                           scope='model_runner.execute_model_excludes_sample_tokens',
                           status=status, start_monotonic_s=began,
                           synchronized_worker_elapsed_s=elapsed,
                           cuda_stream_span_s=start.elapsed_time(end) / 1000,
                           scheduled_tokens=output.total_num_scheduled_tokens,
                           members=members, attribution='unattributed',
                           gpu_busy_seconds=None, profiling_synchronization=True)
                with self.path.open('a') as stream:
                    stream.write(json.dumps(row, allow_nan=False) + '\n')


class HostBatchTiming(BatchTiming):
    """Host-call durations without CUDA events or added synchronization.

    Sample calls may naturally wait for device results. Neither host scope alone
    is GPU completion time or complete replica occupancy.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending = None

    def emit(self, row):
        with self.path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')

    @contextmanager
    def measure(self, output, requests):
        self.pending = None
        if output.total_num_scheduled_tokens <= 0:
            yield
            return
        members = membership(output, requests)
        if sum(m['scheduled_tokens'] for m in members) != output.total_num_scheduled_tokens:
            raise ValueError('Batch timing membership does not cover scheduled tokens')
        self.sequence += 1
        self.pending = self.sequence
        began = self.clock()
        status = 'completed'
        try:
            yield
        except BaseException:
            self.pending = None
            status = 'failed'
            raise
        finally:
            self.emit(dict(schema_version=2, rank=self.rank, batch=self.sequence,
                           scope='execute_model_host', status=status,
                           start_monotonic_s=began, host_elapsed_s=self.clock()-began,
                           members=members, scheduled_tokens=output.total_num_scheduled_tokens,
                           profiling_synchronization=False, gpu_busy_seconds=None))

    @contextmanager
    def sample_context(self):
        batch, self.pending = self.pending, None
        if batch is None:
            yield
            return
        began = self.clock()
        status = 'completed'
        try:
            yield
        except BaseException:
            status = 'failed'
            raise
        finally:
            self.emit(dict(schema_version=2, rank=self.rank, batch=batch,
                           scope='sample_tokens_host', status=status,
                           start_monotonic_s=began, host_elapsed_s=self.clock()-began,
                           profiling_synchronization=False, gpu_busy_seconds=None))


def from_environment(config, rank, *, cuda, use_v2=False):
    directory = os.environ.get('SAGE_BATCH_TIMING_DIR')
    if not directory:
        return None
    parallel = config.parallel_config
    if (parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or getattr(parallel, 'prefill_context_parallel_size', 1) != 1
            or getattr(parallel, 'decode_context_parallel_size', 1) != 1
            or config.scheduler_config.async_scheduling or config.speculative_config
            or use_v2):
        raise ValueError('Batch timing requires TP1/PP1, no context parallelism, synchronous V1, no speculation')
    mode = os.environ.get('SAGE_BATCH_TIMING_MODE', 'synchronized')
    if mode not in {'synchronized', 'host'}:
        raise ValueError('Unknown SAGE_BATCH_TIMING_MODE')
    if mode == 'host':
        if os.environ.get('SAGE_REPAIR_TIMING') == '1' or getattr(config, 'profiler_config', None) and config.profiler_config.profiler:
            raise ValueError('Host timing must run without repair timing or a profiler')
        return HostBatchTiming(directory, rank, cuda=None)
    import torch
    return BatchTiming(directory, rank, cuda=cuda, annotate=torch.profiler.record_function)


@contextmanager
def synchronized_repair_scope(request_id, *, cuda, annotate):
    """Diagnostic boundary: drain prior work before the marker, repair before exit."""
    cuda.synchronize()
    with annotate('sage_repair:' + request_id):
        try:
            yield
        finally:
            cuda.synchronize()


def repair_scope(request_id):
    if os.environ.get('SAGE_REPAIR_TIMING') != '1':
        return nullcontext()
    if not os.environ.get('SAGE_BATCH_TIMING_DIR'):
        raise ValueError('Repair timing requires batch timing for enclosing work accounting')
    import torch
    return synchronized_repair_scope(request_id, cuda=torch.cuda,
                                     annotate=torch.profiler.record_function)
