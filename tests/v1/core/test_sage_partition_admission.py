# SPDX-License-Identifier: Apache-2.0
"""12-06: KV-aware admission of early partitioning (SAGE_PARTITION_KV_ADMISSION=1).

A partitioned parent may start prefilling sources early only if free KV, minus the remaining growth
promised to admitted groups and a headroom, covers its expected working set; otherwise its sources
stay CPU-buffered and it is retried each step in queue order. A group whose inputs all close is
always built (late partitioning)."""
from types import SimpleNamespace

import pytest

from vllm.v1.core.sage_native_partitions import NativePartitions

BLOCK = 16


class Pool:
    def __init__(self, total_blocks, free_blocks):
        self.num_gpu_blocks, self.free = total_blocks, free_blocks

    def get_num_free_blocks(self):
        return self.free


def make(monkeypatch, total_blocks=1000, free_blocks=1000, headroom='0.0'):
    monkeypatch.setenv('SAGE_PARTITION_KV_ADMISSION', '1')
    monkeypatch.setenv('SAGE_PARTITION_KV_HEADROOM', headroom)
    events = []
    native = SimpleNamespace(
        scheduler=SimpleNamespace(kv_cache_manager=SimpleNamespace(block_pool=Pool(total_blocks, free_blocks))),
        kv_block_tokens=BLOCK, totals={}, record=lambda action, req, **kw: events.append((action, req.request_id)))
    parts = NativePartitions(native)
    started = []
    monkeypatch.setattr(parts, 'ensure_child', lambda group, index, final: started.append(
        (group['parent'].request_id, index, final)))
    monkeypatch.setattr(parts, 'try_finish', lambda parent_id: None)
    return parts, native, started, events


def parent(rid, arrival, offsets, lengths, priority=0, header=10, suffix=6):
    """Oracle-policy parent: per source a non-generated offset (section) then generated tokens (pitch)."""
    p = SimpleNamespace(request_id=rid, arrival_time=arrival, priority=priority,
                        _sage_native_header=[0] * header,
                        _sage_native_sources=dict(tokens=[[] for _ in offsets], closed=[False] * len(offsets),
                                                  suffix=[0] * suffix),
                        _sage_native_oracle_policy=dict(lengths=list(lengths), offsets=list(offsets), alpha=.8,
                                                        go_back=.05, completed=[]))
    return p


def arrive(parts, p, source, n):
    p._sage_native_sources['tokens'][source].extend([1] * n)
    parts.update(p, source)


def test_expected_tokens_uses_oracle(monkeypatch):
    parts, *_ = make(monkeypatch)
    p = parent('a', 1.0, offsets=[100, 200], lengths=[50, 60])
    assert parts.expected_tokens(p) == 10 + 6 + 150 + 260


def test_admits_when_room(monkeypatch):
    parts, native, started, events = make(monkeypatch, total_blocks=1000, free_blocks=1000)   # 16K tokens free
    p = parent('a', 1.0, offsets=[1000, 1000], lengths=[100, 100])
    parts.register(p, [0, 0])
    arrive(parts, p, 0, 1000)
    g = parts.groups['a']
    assert g['admitted'] and not g['deferred']
    assert started == [('a', 0, False)]          # offset part arrived -> its partition starts early
    assert native.totals['partition_admissions'] == 1


def test_defers_when_no_room_then_retries(monkeypatch):
    parts, native, started, events = make(monkeypatch, total_blocks=1000, free_blocks=100)    # 1.6K tokens free
    p = parent('a', 1.0, offsets=[1000, 1000], lengths=[100, 100])                           # needs ~2.2K
    parts.register(p, [0, 0])
    arrive(parts, p, 0, 1000)
    assert parts.groups['a']['deferred'] and not parts.groups['a']['admitted']
    assert started == []                          # sources stay CPU-buffered
    assert native.totals['partition_admission_deferrals'] == 1
    native.scheduler.kv_cache_manager.block_pool.free = 1000
    parts.retry_admissions()
    assert parts.groups['a']['admitted'] and started == [('a', 0, False)]


def test_reserves_remaining_growth_of_admitted_groups(monkeypatch):
    parts, native, started, _ = make(monkeypatch, total_blocks=1000, free_blocks=200)        # 3.2K tokens free
    a = parent('a', 1.0, offsets=[1000, 1000], lengths=[300, 300])                           # ~2.6K
    b = parent('b', 2.0, offsets=[1000, 1000], lengths=[300, 300])
    parts.register(a, [0, 0]); parts.register(b, [0, 0])
    arrive(parts, a, 0, 1000)
    assert parts.groups['a']['admitted']
    arrive(parts, b, 0, 1000)                     # free KV unchanged (nothing resident yet), but a's ~2.6K is promised
    assert parts.groups['b']['deferred'] and not parts.groups['b']['admitted']


def test_fifo_no_jumping_older_deferred(monkeypatch):
    parts, native, started, _ = make(monkeypatch, total_blocks=1000, free_blocks=100)
    big = parent('old', 1.0, offsets=[5000], lengths=[100])
    small = parent('new', 2.0, offsets=[10], lengths=[10])
    parts.register(big, [0]); parts.register(small, [0])
    arrive(parts, big, 0, 5000)
    assert parts.groups['old']['deferred']
    arrive(parts, small, 0, 10)                   # would fit, but must not jump the older deferred group
    assert parts.groups['new']['deferred'] and not parts.groups['new']['admitted']
    native.scheduler.kv_cache_manager.block_pool.free = 1000
    parts.retry_admissions()
    assert parts.groups['old']['admitted'] and parts.groups['new']['admitted']


def test_final_path_always_builds(monkeypatch):
    parts, native, started, events = make(monkeypatch, total_blocks=1000, free_blocks=0)
    p = parent('a', 1.0, offsets=[100], lengths=[10])
    parts.register(p, [0])
    p._sage_native_sources['tokens'][0].extend([1] * 110)
    p._sage_native_sources['closed'][0] = True
    parts.update(p, 0)
    g = parts.groups['a']
    assert g['final'] and g['admitted']
    assert ('a', 0, True) in started and ('a', 1, True) in started   # source + suffix children built
    assert ('partition_admit_final', 'a') in events


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv('SAGE_PARTITION_KV_ADMISSION', raising=False)
    native = SimpleNamespace(scheduler=None, kv_block_tokens=BLOCK, totals={}, record=lambda *a, **k: None)
    parts = NativePartitions(native)
    p = parent('a', 1.0, offsets=[10], lengths=[10])
    parts.register(p, [0])
    assert parts.groups['a']['admitted'] and not parts.kv_admission


def test_headroom_validated(monkeypatch):
    monkeypatch.setenv('SAGE_PARTITION_KV_HEADROOM', '1.5')
    with pytest.raises(ValueError):
        NativePartitions(SimpleNamespace(totals={}))
