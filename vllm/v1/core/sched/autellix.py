"""Autellix program-level scheduling for the SAGE fork (arXiv 2502.13965; 12-03, user: "use autellix as the default
scheduler", SAGE fork first).

Active only when SAGE_AUTELLIX=1 AND the scheduler policy is PRIORITY. Default behaviour is unchanged.

Policy, as the simulator implements it (results/control-plane/flowmax-simulator-20261110/sim.py, Params.aut*):
  * Process table per program, keyed by SamplingParams.extra_args['autellix_program'], or by the request id when
    untagged. 12-07: optional extra_args autellix_service / autellix_wait seed the entry from a client-side GLOBAL table. ATLAS attained service: on a call's completion,
        service = max(service, call's service at arrival + call's model time).
    Model time = wall time of the engine steps the call was scheduled in, measured between consecutive
    schedule() calls.
  * K queues by the program's service at arrival: Q1 = [0, base); Qi = [base*2^(i-2), base*2^(i-1)); QK open.
    FCFS within a queue. Each queue has a quantum of model time (qmult * base * 2^(i-1) s); a call that spends it
    is demoted one level.
  * Anti-starvation: a waiting call goes to Q1 when (program wait + call wait) / (program service + call model time
    since its last promotion) >= beta.
  * Preemption: when the running set is full, a waiting call of a strictly higher queue preempts the
    lowest-priority running call. vLLM v1 in this fork has no CPU swap, so this is recompute preemption via the
    scheduler's own _preempt_request.
  * KV safety (beyond the paper, needed with SAGE native partitions): partition children and grafted parents keep
    their call's queue level, are never demoted or preempted for queue order, and sort ahead of their peers. A
    started call can then always finish and release its KV. Pure Autellix starves long programs whose paused
    partitions pin KV, which deadlocked the simulator.
  * The queue level and in-queue time are written into request.priority, which the PRIORITY queue and the
    scheduler's running sort already order by.

Knobs (env): SAGE_AUTELLIX_EVERY (8, paper-style multi-step: pass every N steps), SAGE_AUTELLIX_K (8), SAGE_AUTELLIX_BASE_S (1.0), SAGE_AUTELLIX_QMULT (1.0), SAGE_AUTELLIX_BETA (10.0),
SAGE_AUTELLIX_PREEMPT (1), SAGE_AUTELLIX_KVPIN (1), SAGE_AUTELLIX_TTL_S (3600).
"""
from __future__ import annotations

import heapq
import math
import os
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.v1.request import Request

_LEVEL = 10**13      # request.priority = level*_LEVEL + (0 if KV-pinned else 1)*_PIN + ms in queue
_PIN = 10**12


def enabled() -> bool:
    """12-03 (user: Autellix for all arms): ON by default; SAGE_AUTELLIX=0 disables. Still needs the PRIORITY policy."""
    return os.environ.get("SAGE_AUTELLIX", "1") != "0"


class AutellixState:
    """Process table and per-step bookkeeping. One instance per Scheduler."""

    def __init__(self, scheduler: Any) -> None:
        self.s = scheduler
        e = os.environ
        self.K = int(e.get("SAGE_AUTELLIX_K", 8))
        self.base = float(e.get("SAGE_AUTELLIX_BASE_S", 1.0))
        self.qmult = float(e.get("SAGE_AUTELLIX_QMULT", 1.0))
        self.beta = float(e.get("SAGE_AUTELLIX_BETA", 1e9))   # 12-03 (user): beta = infinity (no anti-starvation)
        self.preempt = e.get("SAGE_AUTELLIX_PREEMPT", "1") == "1"
        self.kvpin = e.get("SAGE_AUTELLIX_KVPIN", "1") == "1"
        self.ttl = float(e.get("SAGE_AUTELLIX_TTL_S", 3600.))
        self.every = max(1, int(e.get("SAGE_AUTELLIX_EVERY", 8)))   # 12-03 paper-style multi-step scheduling (vLLM v0.6 default 8)
        self.k = -1
        self.t0 = time.monotonic()
        self.last: float | None = None
        self.prev: set[str] = set()
        self.table: dict[str, list[float]] = {}   # program -> [service_s, wait_s, last_seen]
        from vllm.logger import init_logger
        init_logger(__name__).info("Autellix scheduling ON: K=%d base=%.2fs qmult=%.2f beta=%.1f preempt=%s kvpin=%s",
                                   self.K, self.base, self.qmult, self.beta, self.preempt, self.kvpin)
        self.n_demote = self.n_promote = self.n_preempt = 0
        self._log = init_logger(__name__); self._lastlog = time.monotonic()

    # ---- levels
    def level_of(self, service: float) -> int:
        """Queue index (0 = highest) for a program's attained service."""
        if service < self.base:
            return 0
        return min(self.K - 1, int(math.floor(math.log2(service / self.base))) + 1)

    def quantum(self, level: int) -> float:
        """Model-time quantum (s) of a queue level."""
        return self.qmult * self.base * (2.0 ** level)

    def pinned(self, r: "Request") -> bool:
        """Partition child, or a partitioned parent that already holds grafted KV."""
        if not self.kvpin:
            return False
        if getattr(r, "_sage_native_partition_parent", None) is not None:
            return True
        return bool(getattr(r, "_sage_native_partitioned", False)) and r.num_computed_tokens > 0

    def encode(self, r: "Request") -> int:
        """request.priority value: level, then KV-pinned first, then call arrival (FCFS within the queue)."""
        ms = int(max(0.0, r._aut_arr - self.t0) * 1000.0) % _PIN   # 12-03: FCFS by call arrival within a queue (paper Alg.1)
        return r._aut_q * _LEVEL + (0 if self.pinned(r) else 1) * _PIN + ms

    # ---- hooks
    def admit(self, r: "Request") -> None:
        """Scheduler.add_request: attach the program and its current level."""
        now = time.monotonic()
        parent_id = getattr(r, "_sage_native_partition_parent", None)
        parent = self.s.requests.get(parent_id) if parent_id is not None else None
        if parent is not None and getattr(parent, "_aut_prog", None) is not None:
            r._aut_prog = parent._aut_prog
            r._aut_svc0 = parent._aut_svc0
            r._aut_arr = getattr(parent, "_aut_arr", now)   # a call's partition children keep its arrival
            level = parent._aut_q if self.kvpin else None
        else:
            args = getattr(r.sampling_params, "extra_args", None) or {}
            r._aut_prog = str(args.get("autellix_program", r.request_id))
            entry = self.table.setdefault(r._aut_prog, [0.0, 0.0, now])
            entry[2] = now
            # 12-07 (user: "implement the global service fix"): the paper's process table is GLOBAL across engines; this
            # engine only sees its own calls, so a program's first call here (e.g. a fan-in judge after candidates ran on
            # other replicas) looked like a fresh program (service 0 -> FCFS). Opt-in: a client that tracks the program
            # globally sends extra_args autellix_service / autellix_wait (seconds); the entry takes the max. Absent = unchanged.
            if "autellix_service" in args:
                entry[0] = max(entry[0], float(args["autellix_service"]))
            if "autellix_wait" in args:
                entry[1] = max(entry[1], float(args["autellix_wait"]))
            r._aut_svc0 = entry[0]
            r._aut_arr = now
            level = None
        r._aut_q = self.level_of(r._aut_svc0) if level is None else level
        r._aut_quanta = self.quantum(r._aut_q)
        r._aut_qt = now
        r._aut_mt = 0.0      # model time (total)
        r._aut_mts = 0.0     # model time since last promotion
        r._aut_wt = 0.0      # wait time
        r.priority = self.encode(r)

    def tick(self) -> None:
        """Top of Scheduler.schedule(): charge the last step, demote, promote, re-order, preempt."""
        now = time.monotonic()
        dt = 0.0 if self.last is None else now - self.last
        self.last = now
        s = self.s
        for rid in self.prev:
            r = s.requests.get(rid)
            if r is None or not hasattr(r, "_aut_q") or r.is_finished():
                continue
            r._aut_mt += dt
            r._aut_mts += dt
            r._aut_quanta -= dt
            if r._aut_quanta <= 0 and not self.pinned(r):
                r._aut_q = min(self.K - 1, r._aut_q + 1)
                r._aut_quanta = self.quantum(r._aut_q)
                r._aut_qt = now
                self.n_demote += 1
        self.k += 1
        if self.k % self.every:   # 12-03: anti-starvation / re-rank / preemption only every SAGE_AUTELLIX_EVERY steps
            return
        waiting = list(s.waiting)
        for r in waiting:
            if not hasattr(r, "_aut_q"):
                continue
            r._aut_wt += dt
            entry = self.table.get(r._aut_prog, [0.0, 0.0, now])
            served = entry[0] + r._aut_mts
            if r._aut_q > 0 and served > 0 and (entry[1] + r._aut_wt) / served >= self.beta:
                r._aut_q, r._aut_quanta, r._aut_qt = 0, self.quantum(0), now
                r._aut_wt, r._aut_mts = 0.0, 0.0
                self.n_promote += 1
        for r in waiting + list(s.running):
            if hasattr(r, "_aut_q"):
                r.priority = self.encode(r)
        heap = getattr(s.waiting, "_heap", None)
        if heap is not None:
            heapq.heapify(heap)
        if self.preempt:
            self._preempt_for_higher_queues(now)
        if now - self._lastlog >= 60.0:
            self._lastlog = now
            lv = [getattr(r, "_aut_q", -1) for r in list(s.waiting) + list(s.running)]
            self._log.info("Autellix: programs=%d demote=%d promote=%d preempt=%d levels(wait+run)=%s",
                           len(self.table), self.n_demote, self.n_promote, self.n_preempt,
                           {k: lv.count(k) for k in sorted(set(lv))})
        if len(self.table) > 4096:
            for prog in [p for p, v in self.table.items() if now - v[2] > self.ttl]:
                del self.table[prog]

    def _preempt_for_higher_queues(self, now: float) -> None:
        s = self.s
        while (s.waiting and s.running and len(s.running) >= s.max_num_running_reqs):
            best = s.waiting.peek_request()
            victim = max(s.running, key=lambda r: (r.priority, r.arrival_time))
            if (not hasattr(best, "_aut_q") or not hasattr(victim, "_aut_q") or self.pinned(victim)
                    or best._aut_q >= victim._aut_q):
                return
            s.running.remove(victim)
            s._preempt_request(victim, now)   # re-queues the victim itself (prepend); 12-03: a second add duplicated it -> 'Invalid request status: RUNNING'
            self.n_preempt += 1

    def scheduled(self, req_ids: Any) -> None:
        """End of Scheduler.schedule(): remember which requests run in this step."""
        self.prev = set(req_ids)

    def finished(self, r: "Request") -> None:
        """Scheduler._free_request: update the process table (children credit their parent call)."""
        if not hasattr(r, "_aut_q"):
            return
        parent_id = getattr(r, "_sage_native_partition_parent", None)
        if parent_id is not None:
            parent = self.s.requests.get(parent_id)
            if parent is not None and hasattr(parent, "_aut_mt"):
                parent._aut_mt += r._aut_mt
                parent._aut_wt += r._aut_wt
            return
        entry = self.table.setdefault(r._aut_prog, [0.0, 0.0, time.monotonic()])
        entry[0] = max(entry[0], r._aut_svc0 + r._aut_mt)
        entry[1] += r._aut_wt
        entry[2] = time.monotonic()
