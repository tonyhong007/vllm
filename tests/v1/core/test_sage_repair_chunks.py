# SPDX-License-Identifier: Apache-2.0
"""CPU tests for opt-in budgeted SAGE repair slicing (SAGE_REPAIR_CHUNK_TOKENS).

Run without GPUs, e.g.:
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 python -m pytest --noconftest \
      tests/v1/core/test_sage_repair_chunks.py
"""
import random

import pytest

from vllm.v1.core import sage_repair_chunks as chunks


def drain(plan, budgets):
    """Simulate the scheduler: returns the accepted slices."""
    slices = []
    for budget in budgets:
        chosen = chunks.next_slice(plan, budget)
        if chosen is None:
            continue
        start, end, final, charge = chosen
        assert start == plan['cursor'] and start <= end <= plan['anchors']
        # Only an indivisible tail-only final slice may exceed the chunk.
        assert 1 <= charge <= min(budget, plan['chunk']) or (
            final and start == plan['anchors'] and charge == min(plan['query'], budget))
        plan['cursor'] = end
        slices.append(chosen)
        if final:
            break
    return slices


@pytest.mark.parametrize('anchors,query,chunk', [
    (7600, 300, 2048), (7600, 300, 512), (100, 30, 2048), (0, 50, 64),
    (5000, 2000, 1024), (5000, 3000, 2048)])
def test_slices_cover_anchors_once_and_tail_only_in_final(anchors, query, chunk):
    plan = chunks.new_plan(anchors + query + 1000, query, anchors, chunk)
    slices = drain(plan, [chunk] * 10000)
    assert slices and slices[-1][2]
    assert all(not s[2] for s in slices[:-1])
    covered = [i for s in slices for i in range(s[0], s[1])]
    assert covered == list(range(anchors))
    # Recompute work equals the unsliced repair: anchors + query tail.
    work = sum(s[1] - s[0] for s in slices) + query
    assert work == anchors + query
    for start, end, final, charge in slices[:-1]:
        assert charge == end - start + 1 <= chunk
    if query <= chunk:
        assert slices[-1][3] == slices[-1][1] - slices[-1][0] + query <= chunk


def test_single_slice_when_everything_fits():
    plan = chunks.new_plan(10000, 100, 400, 2048)
    assert chunks.next_slice(plan, 2048) == (0, 400, True, 500)


def test_waits_for_budget_instead_of_tiny_slices():
    plan = chunks.new_plan(40000, 300, 7600, 2048)
    assert chunks.next_slice(plan, 100) is None  # < chunk // 8
    assert chunks.next_slice(plan, 0) is None
    assert chunks.next_slice(plan, 2000) == (0, 1999, False, 2000)


def test_random_budgets_never_overcharge():
    rng = random.Random(0)
    for _ in range(300):
        anchors, query = rng.randint(0, 9000), rng.randint(2, 3000)
        chunk = rng.choice([64, 256, 1024, 2048])
        plan = chunks.new_plan(anchors + query + 10, query, anchors, chunk)
        budgets = [rng.randint(0, 2048) for _ in range(50000)]
        slices = drain(plan, budgets)
        assert slices[-1][2]
        assert sum(s[1] - s[0] for s in slices) == anchors


def test_anchor_count_mirrors_worker_topk():
    # ctx = 1000 - 100 = 900; first partition [0, 200) is excluded.
    assert chunks.magnet_topk_anchor_count(1000, 100, [0, 200, 600], None, 0.2) == 180
    assert chunks.magnet_topk_anchor_count(1000, 100, [0, 850], None, 0.2) == 50
    assert chunks.magnet_topk_anchor_count(1000, 100, [0], None, 0.2) == 180
    # Explicit ranges replace the first-partition exclusion.
    assert chunks.magnet_topk_anchor_count(1000, 100, [0, 200], [(0, 50), (100, 130)], 0.2) == 80
    assert chunks.magnet_topk_anchor_count(1000, 1, [0, 200], None, 0.2) is None
    assert chunks.magnet_topk_anchor_count(100, 100, [0, 20], None, 0.2) is None
    # Python round() is banker's rounding, exactly as in the worker.
    assert chunks.magnet_topk_anchor_count(12, 2, [0], None, 0.25) == 2


def test_env_validation(monkeypatch):
    monkeypatch.setenv('SAGE_REPAIR_CHUNK_TOKENS', '-1')
    with pytest.raises(ValueError):
        chunks.repair_chunk_tokens()
    monkeypatch.delenv('SAGE_REPAIR_CHUNK_TOKENS')
    assert chunks.repair_chunk_tokens() == 0
    monkeypatch.setenv('LMCACHE_BLEND_INCREMENTAL_STRATEGY', 'magnet')
    monkeypatch.setenv('SAGE_MAGNET_SELECTION_MODE', 'threshold')
    with pytest.raises(ValueError):
        chunks.check_repair_backend()
    monkeypatch.setenv('SAGE_MAGNET_SELECTION_MODE', 'topk')
    monkeypatch.setenv('SAGE_MAGNET_TOPK_RATIO', '0.2')
    assert chunks.check_repair_backend() == 0.2


# ---------------------------------------------------------------- scheduler

def _scheduler(monkeypatch, chunk, budget=64):
    try:
        from tests.v1.core.utils import create_scheduler
        scheduler = create_scheduler(model='Qwen/Qwen3-8B', max_num_batched_tokens=budget,
                                     max_model_len=4096, num_blocks=2000, block_size=16)
    except Exception as e:  # Needs the cached HF config only, never a GPU.
        pytest.skip(f'cannot build a CPU scheduler here: {e}')
    from vllm.v1.core.sage_native_sessions import NativeInputSessions
    monkeypatch.setenv('SAGE_REPAIR_CHUNK_TOKENS', str(chunk))
    native = NativeInputSessions(scheduler)
    # Stand-in for the LMCache SAGE repair connector (worker side untested).
    native.repair_connector = True
    native.repair_topk_ratio = 0.2 if chunk else None
    scheduler.sage_native_sessions = native
    return scheduler, native


def _assembled_parent(scheduler, native, prompt=400, query=40, boundaries=(0, 100, 250)):
    """Mimic NativePartitions.try_finish: parent owns all prompt KV."""
    from tests.v1.core.utils import create_requests
    from vllm.v1.request import RequestStatus
    parent = create_requests(1, num_tokens=prompt, max_tokens=4, req_ids=['parent'])[0]
    assert scheduler.kv_cache_manager.allocate_slots(parent, prompt) is not None
    parent._sage_native_session = 'session'
    parent._sage_native_input_open = False
    parent._sage_native_partitioned = True
    parent.num_computed_tokens = prompt - 1
    parent.sage_blocks_transferred = True
    parent.sage_chunk_boundaries = list(boundaries)
    parent.query_token_count = query
    parent.status = RequestStatus.WAITING
    native.plan_repair(parent, list(boundaries))
    scheduler.requests[parent.request_id] = parent
    scheduler.waiting.add_request(parent)
    return parent


def _step(scheduler, discard=()):
    from vllm.v1.outputs import ModelRunnerOutput
    output = scheduler.schedule()
    charged = {}
    for rid in output.num_scheduled_tokens:
        step = getattr(scheduler.requests[rid], '_sage_repair_step', None)
        charged[rid] = step[4] if step is not None else output.num_scheduled_tokens[rid]
    sent = {r.req_id: r.num_computed_tokens for r in output.scheduled_new_reqs}
    cached = output.scheduled_cached_reqs
    sent.update(zip(cached.req_ids, cached.num_computed_tokens))
    ids = list(output.num_scheduled_tokens)
    sampled = []
    for rid in ids:
        request = scheduler.requests[rid]
        done = sent[rid] + output.num_scheduled_tokens[rid]
        # Worker partial-prefill mask: no sample while seq_len < num_tokens.
        sampled.append([] if done < request.num_tokens else [7])
    scheduler.update_from_output(output, ModelRunnerOutput(
        req_ids=ids, req_id_to_index={r: i for i, r in enumerate(ids)},
        sampled_token_ids=sampled, logprobs=None, prompt_logprobs_dict={},
        pooler_output=[]))
    return output, charged, sent


def test_scheduler_slices_repair_and_keeps_decoding(monkeypatch):
    from tests.v1.core.utils import create_requests
    scheduler, native = _scheduler(monkeypatch, chunk=32, budget=64)
    decoders = create_requests(3, num_tokens=8, max_tokens=200, req_ids=['d0', 'd1', 'd2'])
    for request in decoders:
        scheduler.add_request(request)
    _step(scheduler)  # Prefill the decoders.
    parent = _assembled_parent(scheduler, native, query=24)
    # ctx = 376, first partition [0,100) excluded: k = round(0.2*376) = 75.
    assert parent._sage_repair_plan['anchors'] == 75
    assert parent.num_computed_tokens == 398
    slices = []
    for _ in range(20):
        output, charged, sent = _step(scheduler)
        assert sum(charged.values()) <= 64
        assert all(d.request_id in output.num_scheduled_tokens for d in decoders)
        if parent.request_id in output.num_scheduled_tokens:
            assert output.num_scheduled_tokens[parent.request_id] == 1
            step = native.events[-1]
            assert step['action'] == 'repair_slice'
            slices.append((step['start'], step['end'], step['final'], step['charged']))
            assert sent[parent.request_id] == (399 if step['final'] else 398)
            if not step['final']:
                assert parent.num_computed_tokens == 398 and not parent.output_token_ids
        if parent.output_token_ids:
            break
    assert len(slices) > 1 and slices[-1][2]
    assert [i for s in slices for i in range(s[0], s[1])] == list(range(75))
    assert all(c <= 32 for *_, c in slices)
    assert list(parent.output_token_ids) == [7] and parent._sage_repair_plan is None
    assert parent.num_computed_tokens == 400
    # Afterwards the parent decodes like any other request.
    output, _, _ = _step(scheduler)
    assert output.num_scheduled_tokens[parent.request_id] == 1
    assert list(parent.output_token_ids) == [7, 7]


def test_flag_zero_keeps_single_step_repair(monkeypatch):
    scheduler, native = _scheduler(monkeypatch, chunk=0)
    parent = _assembled_parent(scheduler, native)
    assert getattr(parent, '_sage_repair_plan', None) is None
    assert parent.num_computed_tokens == 399
    output, charged, sent = _step(scheduler)
    assert output.num_scheduled_tokens[parent.request_id] == 1 == charged[parent.request_id]
    assert sent[parent.request_id] == 399 and list(parent.output_token_ids) == [7]


def test_preemption_clears_repair_plan(monkeypatch):
    scheduler, native = _scheduler(monkeypatch, chunk=32, budget=64)
    parent = _assembled_parent(scheduler, native)
    _step(scheduler)
    assert parent._sage_repair_plan['cursor'] > 0
    native.parent_recovery = 'causal'  # Avoid building a real recovery group.
    scheduler.running.remove(parent)
    scheduler._preempt_request(parent, 0.0)
    assert parent._sage_repair_plan is None and parent._sage_repair_step is None


def test_default_on_uses_token_budget(monkeypatch):
    """12-03: unset -> slices of the scheduler token budget; explicit 0 -> old one-step repair; explicit N honoured."""
    from vllm.v1.core import sage_repair_chunks as rc
    monkeypatch.delenv(rc.REPAIR_CHUNK_ENV, raising=False)
    assert rc.repair_chunk_tokens(default_tokens=2048) == 2048
    monkeypatch.setenv(rc.REPAIR_CHUNK_ENV, '0')
    assert rc.repair_chunk_tokens(default_tokens=2048) == 0
    monkeypatch.setenv(rc.REPAIR_CHUNK_ENV, '512')
    assert rc.repair_chunk_tokens(default_tokens=2048) == 512
