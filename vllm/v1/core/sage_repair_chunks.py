# SPDX-License-Identifier: Apache-2.0
"""Opt-in budgeted slicing of the native-partition SAGE repair pass.

SAGE_REPAIR_CHUNK_TOKENS unset (12-03 default) = slices of the scheduler token budget. =0 leaves the repair exactly as before: the
parent's first scheduled token triggers the full Magnet repair inside one
forward, uncounted by the scheduler token budget.

With N > 0 the repaired anchors (Magnet top-k context tokens, ascending
position) are recomputed in slices of at most N tokens per scheduler step,
each charged against that step's token budget. The query tail is always the
FINAL slice's suffix. Non-final steps schedule one discarded prompt token
(position P-2, sampled output dropped by the worker's partial-prefill mask);
the final step schedules position P-1 and samples the first output token.

Only pure CPU logic lives here so it can be unit tested without a GPU.
"""
import os

REPAIR_CHUNK_ENV = 'SAGE_REPAIR_CHUNK_TOKENS'


def repair_chunk_tokens(default_tokens=0):
    """Slice size. Unset -> default_tokens (12-03: ON by default, = the scheduler token budget, as vLLM chunked
    prefill; validated on H100: worst decode gap 1.04 -> 0.55 s at 38k, identical outputs). Explicit 0 = the old
    one-step repair."""
    raw = os.environ.get(REPAIR_CHUNK_ENV)
    if raw is None or not raw.strip():
        return int(default_tokens)
    value = int(raw.strip())
    if value < 0:
        raise ValueError(f'{REPAIR_CHUNK_ENV} must be a nonnegative integer')
    return value


def check_repair_backend():
    """The scheduler predicts the anchor count, so require deterministic top-k.

    The worker re-validates against its real blend method and raises if it
    is not plain Magnet. Other selection modes are data-dependent.
    """
    strategy = os.environ.get('LMCACHE_BLEND_INCREMENTAL_STRATEGY', '').strip().lower()
    mode = os.environ.get('SAGE_MAGNET_SELECTION_MODE', 'threshold').strip().lower()
    if strategy != 'magnet' or mode != 'topk':
        raise ValueError(f'{REPAIR_CHUNK_ENV}>0 requires LMCACHE_BLEND_INCREMENTAL_STRATEGY=magnet '
                         'and SAGE_MAGNET_SELECTION_MODE=topk')
    if os.environ.get('SAGE_MAGNET_DYNAMIC_DISCOVERY', '0') == '1':
        raise ValueError(f'{REPAIR_CHUNK_ENV}>0 is not validated with SAGE_MAGNET_DYNAMIC_DISCOVERY')
    return float(os.environ.get('SAGE_MAGNET_TOPK_RATIO', '0.15'))


def magnet_topk_anchor_count(prompt_tokens, query_tokens, boundaries, repair_ranges, ratio):
    """Mirror _run_magnet_pre_ttft's top-k count for the zero-copy parent.

    Returns None when the worker would skip scoring, or when the query tail is
    shorter than two tokens (a non-final step's discarded forward token at
    P-2 must lie inside the tail that the final slice recomputes).
    """
    ctx = prompt_tokens - query_tokens
    if query_tokens < 2 or ctx <= 0:
        return None
    if repair_ranges is not None:
        candidates, covered = 0, 0
        for start, end in sorted((max(0, int(s)), min(ctx, int(e))) for s, e in repair_ranges):
            start = max(start, covered)
            if start < end:
                candidates += end - start
                covered = end
    else:
        candidates = ctx
        if (boundaries is not None and len(boundaries) > 1 and boundaries[0] == 0
                and 0 < boundaries[1] <= prompt_tokens):
            candidates = ctx - min(boundaries[1], ctx)
    k = max(1, int(round(ctx * ratio)))
    return max(0, min(k, candidates))


def new_plan(prompt_tokens, query_tokens, anchors, chunk_tokens):
    return dict(prompt=prompt_tokens, query=query_tokens, anchors=anchors,
                chunk=chunk_tokens, cursor=0, steps=0)


def next_slice(plan, token_budget):
    """Choose this step's slice, or None to wait for budget.

    Returns (start, end, final, charge). [start, end) indexes the ascending
    anchor list; the final slice also recomputes the whole query tail. The
    charge never exceeds token_budget, so scheduler budget assertions hold.
    The one scheduled prompt token is counted inside the charge.
    """
    if token_budget <= 0:
        return None
    chunk, anchors, query, cursor = plan['chunk'], plan['anchors'], plan['query'], plan['cursor']
    cap = min(chunk, token_budget)
    remaining = anchors - cursor + query
    if remaining <= cap:
        return cursor, anchors, True, remaining
    if cursor >= anchors:
        # Only the indivisible query tail remains and it exceeds the free
        # budget. Wait until at least half of the needed budget is free, then
        # claim the rest of the step. Overflow is bounded by the tail length.
        if 2 * token_budget >= min(query, chunk):
            return cursor, anchors, True, min(query, token_budget)
        return None
    take = min(cap - 1, anchors - cursor)
    # Every slice gathers and writes back full-context KV per layer, so do
    # not spend that fixed cost on a sliver of leftover budget.
    if take <= 0 or take < min(anchors - cursor, max(1, chunk // 8)):
        return None
    return cursor, cursor + take, False, take + 1
