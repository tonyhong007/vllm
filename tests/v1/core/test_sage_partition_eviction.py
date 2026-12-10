# SPDX-License-Identifier: Apache-2.0
"""12-06: pressure-reclaim victim order for native partitions (livelock fix).

Children inherit their parent's arrival time, and allocation_failed reclaims idle
owners newest-first. Without a rule against it, the newest group's partitions
reclaimed EACH OTHER when its working set could not fit beside older idle
groups: an endless evict/recover cycle (7.9K pressure preemptions, 40-min hang
under load). NativeInputSessions.partition_victim_allowed forbids sibling
reclaim and only lets a partition reclaim a strictly later group.
"""
from types import SimpleNamespace

from vllm.v1.core.sage_native_sessions import NativeInputSessions

allowed = NativeInputSessions.partition_victim_allowed


def child(parent, arrival, priority=0, idx=0):
    return SimpleNamespace(request_id=f'{parent}:part:{idx}', _sage_native_partition_parent=parent,
                           arrival_time=arrival, priority=priority)


def session(rid, arrival, priority=0):
    return SimpleNamespace(request_id=rid, arrival_time=arrival, priority=priority)


def test_never_reclaims_sibling():
    assert not allowed(child('p1', 5.0, idx=1), child('p1', 5.0, idx=2))


def test_only_later_groups():
    old, new = child('p_old', 1.0), child('p_new', 9.0)
    assert allowed(old, new)          # older group may reclaim a younger one
    assert not allowed(new, old)      # a younger group may not reclaim an older one


def test_priority_orders_before_arrival():
    # Autellix: a younger program at a better level (smaller priority) sits ahead in the queue,
    # so it must be able to reclaim an older but demoted group, and not vice versa.
    young_hi = child('p_young', 9.0, priority=1)
    old_lo = child('p_old', 1.0, priority=5)
    assert allowed(young_hi, old_lo)
    assert not allowed(old_lo, young_hi)


def test_tie_broken_by_parent_id():
    a, b = child('p_a', 3.0), child('p_b', 3.0)
    assert allowed(a, b) != allowed(b, a)


def test_non_partitions_keep_native_rule():
    plain = session('s1', 2.0)
    assert allowed(plain, child('p1', 1.0))        # non-partition beneficiary: unchanged
    assert allowed(child('p1', 9.0), plain)        # non-partition victim: unchanged


def _simulate(groups, capacity, victim_ok, steps=20000):
    """Toy allocator: each group needs every one of its children resident at once, then frees
    them all. A child that cannot fit reclaims idle residents (newest group first, as in
    allocation_failed) that victim_ok permits; a reclaimed child must be rebuilt. Returns the
    number of steps until every group completed, or None on livelock."""
    need = {(g, i): size for g, sizes in groups.items() for i, size in enumerate(sizes)}
    arrival = {g: k for k, g in enumerate(groups)}
    resident, done = {}, set()
    for step in range(steps):
        pending = [(g, i) for (g, i) in need if g not in done and (g, i) not in resident]
        if not pending:
            return step
        # waiting queue: oldest group first (same priority), as the priority queue orders them
        g, i = min(pending, key=lambda k: (arrival[k[0]], k[1]))
        free = capacity - sum(resident.values())
        if need[(g, i)] > free:
            req = child(g, arrival[g], idx=i)
            for (vg, vi) in sorted(resident, key=lambda k: arrival[k[0]], reverse=True):
                if need[(g, i)] <= capacity - sum(resident.values()):
                    break
                if victim_ok(req, child(vg, arrival[vg], idx=vi)):
                    del resident[(vg, vi)]
        if need[(g, i)] <= capacity - sum(resident.values()):
            resident[(g, i)] = need[(g, i)]
            if all((g, j) in resident for j in range(len(groups[g]))):
                for j in range(len(groups[g])):
                    del resident[(g, j)]
                done.add(g)
        else:
            # cannot fit and nothing reclaimable: the toy queue moves on (younger work waits)
            pending.remove((g, i))
            if not pending:
                return None
    return None


def test_new_rule_completes_every_group():
    # Three groups of 5 x 4-unit partitions (20 units each) on a 28-unit cache: at most one group fits at
    # a time, so groups must reclaim each other's idle partitions. With the ordered rule every group
    # completes (the oldest is never reclaimed by a younger one, and reclaims all younger ones).
    groups = {'p0': [4] * 5, 'p1': [4] * 5, 'p2': [4] * 5}
    assert _simulate(groups, capacity=28, victim_ok=allowed) is not None


def test_sibling_cycle_reproduced_by_old_rule():
    # Minimal livelock: one group of 3 x 6 units, cache 14 with 4 units held by an OLDER idle group that
    # the newest-first order never reaches before the siblings. Each child that fits evicts a sibling.
    capacity = 14
    resident = {('old', 0): 4}
    sizes = [6, 6, 6]
    req_parent = 'new'

    def step(rule):
        built = {}
        for _ in range(200):
            missing = [i for i in range(3) if i not in built]
            if not missing:
                return True
            i = missing[0]
            used = sum(resident.values()) + sum(sizes[j] for j in built)
            if sizes[i] > capacity - used:
                req = child(req_parent, 9.0, idx=i)
                victims = [('new', j) for j in sorted(built, reverse=True)] + list(resident)  # newest first
                for v in victims:
                    used = sum(resident.values()) + sum(sizes[j] for j in built)
                    if sizes[i] <= capacity - used:
                        break
                    vobj = child(v[0], 9.0 if v[0] == 'new' else 1.0, idx=v[1])
                    if rule(req, vobj):
                        if v[0] == 'new':
                            del built[v[1]]
                        else:
                            del resident[v]
            used = sum(resident.values()) + sum(sizes[j] for j in built)
            if sizes[i] <= capacity - used:
                built[i] = True
            else:
                return False   # blocked, waits (no cycle)
        return None            # still cycling after 200 attempts: livelock

    def old_rule(request, victim):
        return victim.request_id != request.request_id

    assert step(old_rule) is None                     # siblings evict each other forever
    resident.clear(); resident[('old', 0)] = 4
    assert step(lambda r, v: allowed(r, v)) is False  # new rule: waits for the older group instead
