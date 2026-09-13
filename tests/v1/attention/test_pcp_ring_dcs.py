# SPDX-License-Identifier: Apache-2.0
"""Algorithm-level tests for SAGE_PCP_LAYOUT=dcs zigzag ring attention.

Simulates the per-rank state across P ranks in a single process using a
reference Python attention (no FlashAttention kernel, no NCCL). Verifies:

  1. ``FlashAttentionImpl._pcp_dcs_local_slots`` produces the expected
     paged slot indices.
  2. The per-step Q/K branching from ``_pcp_ring_step`` (step==0 / step<=R
     / step>R) combined with an LSE-merge accumulator reproduces full
     causal attention -- i.e. each query attends to exactly its causal
     prefix and nothing more.

The end-to-end FA + Triton-kernel integration (real merge_attn_states +
flash_attn_varlen_func, multi-GPU) is the next step and runs out of band.

References:
  * zhuzilin/ring-flash-attention -- zigzag_ring_flash_attn_varlen.py
  * Liu et al. 2023, arXiv:2310.01889 (ring attention foundation)
"""

import math

import torch


# ---------------------------------------------------------------------------
# Reference pieces
# ---------------------------------------------------------------------------


def _reference_attention(q, k, v, scale, causal=True):
    """Bottom-right causal attention. Returns (out [N,H,D], lse [N,H])."""
    Nq, H, D = q.shape
    Nk = k.shape[0]
    scores = torch.einsum("nhd,khd->hnk", q.float(), k.float()) * scale
    if causal:
        # Bottom-right: query i attends to keys [0, i + (Nk - Nq)].
        i_idx = torch.arange(Nq).unsqueeze(1)
        j_idx = torch.arange(Nk).unsqueeze(0)
        mask = (j_idx > i_idx + (Nk - Nq)).float() * float("-inf")
        mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
        scores = scores + mask
    lse = torch.logsumexp(scores, dim=-1)  # [H, Nq]
    weights = torch.softmax(scores, dim=-1)
    out = torch.einsum("hnk,khd->nhd", weights, v.float())
    return out.to(q.dtype), lse.transpose(0, 1).contiguous()  # [Nq, H]


def _sigmoid_merge(out_a, lse_a, out_b, lse_b):
    """Numerically-stable online-softmax merge.

    Matches ``update_out_and_lse`` from zhuzilin/ring-flash-attention:
        out = out - sigmoid(block_lse - lse) * (out - block_out)
        lse = lse - logsigmoid(lse - block_lse)
    """
    if out_a is None:
        return out_b.clone(), lse_b.clone()
    if torch.isinf(lse_a).all():
        out_a.copy_(out_b)
        lse_a.copy_(lse_b)
        return out_a, lse_a
    diff = (lse_b - lse_a).unsqueeze(-1).float()
    factor = torch.sigmoid(diff).to(out_a.dtype)
    new_out = out_a - factor * (out_a - out_b)
    new_lse = lse_a - torch.nn.functional.logsigmoid(lse_a - lse_b)
    return new_out, new_lse


def _dcs_chunk_sizes(N, P):
    num_chunks = 2 * P
    base = N // num_chunks
    rem = N % num_chunks
    return [base + (1 if i < rem else 0) for i in range(num_chunks)]


def _chunk_offsets(chunk_sizes):
    out = [0]
    for s in chunk_sizes:
        out.append(out[-1] + s)
    return out


def _slice_rank(rank, T, cs, P):
    offs = _chunk_offsets(cs)
    h_start, h_end = offs[rank], offs[rank + 1]
    t_start, t_end = offs[2 * P - 1 - rank], offs[2 * P - rank]
    return torch.cat([T[h_start:h_end], T[t_start:t_end]], dim=0)


# ---------------------------------------------------------------------------
# Slot math
# ---------------------------------------------------------------------------


def test_slot_math_concrete():
    """Hand-checked example for _pcp_dcs_local_slots."""
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    block_size = 4
    n_local = 10
    block_table = torch.tensor([7, 3, 9], dtype=torch.int32)
    got = FlashAttentionImpl._pcp_dcs_local_slots(
        block_table, block_size, n_local
    )
    # j=0..3 -> block 7 -> slots 28..31
    # j=4..7 -> block 3 -> slots 12..15
    # j=8..9 -> block 9 -> slots 36, 37
    expected = torch.tensor(
        [28, 29, 30, 31, 12, 13, 14, 15, 36, 37], dtype=torch.int64
    )
    assert torch.equal(got.cpu(), expected), f"got {got.tolist()}, expected {expected.tolist()}"


def test_slot_math_alignment():
    """When n_local is a multiple of block_size, ranges are full blocks."""
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    block_size = 16
    n_local = 32  # exactly 2 blocks
    block_table = torch.tensor([5, 1], dtype=torch.int32)
    got = FlashAttentionImpl._pcp_dcs_local_slots(
        block_table, block_size, n_local
    ).cpu()
    expected = torch.cat([
        torch.arange(80, 96, dtype=torch.int64),  # block 5
        torch.arange(16, 32, dtype=torch.int64),  # block 1
    ])
    assert torch.equal(got, expected), got.tolist()


# ---------------------------------------------------------------------------
# Algorithm simulation (no flash kernel)
# ---------------------------------------------------------------------------


def _simulate_ring(P, N, H, D, dtype=torch.float32, seed=0):
    """Run the DCS-zigzag-ring algorithm across P ranks in-process.

    Returns the reassembled global output and the brute-force reference
    full-causal-attention output for comparison.
    """
    torch.manual_seed(seed)
    Q = torch.randn(N, H, D, dtype=dtype)
    K = torch.randn(N, H, D, dtype=dtype)
    V = torch.randn(N, H, D, dtype=dtype)
    scale = 1.0 / math.sqrt(D)

    ref_out, _ = _reference_attention(Q, K, V, scale, causal=True)

    cs = _dcs_chunk_sizes(N, P)
    offsets = _chunk_offsets(cs)

    # Each rank's local Q, K, V (DCS-aligned: [head chunk; tail chunk]).
    rank_Q = [_slice_rank(r, Q, cs, P) for r in range(P)]
    rank_K = [_slice_rank(r, K, cs, P) for r in range(P)]
    rank_V = [_slice_rank(r, V, cs, P) for r in range(P)]

    # Run ring per rank.
    rank_global_outputs = [None] * P
    for R in range(P):
        Q_local = rank_Q[R]
        my_head = cs[R]
        my_tail = cs[2 * P - 1 - R]

        out = None
        lse = None
        for r in range(P):
            src = (R - r) % P
            K_cur = rank_K[src]
            V_cur = rank_V[src]
            src_head = cs[src]

            if r == 0:
                bo, bl = _reference_attention(
                    Q_local, K_cur, V_cur, scale, causal=True
                )
                if out is None:
                    out, lse = bo.clone(), bl.clone()
                else:
                    out, lse = _sigmoid_merge(out, lse, bo, bl)
            elif r <= R:
                bo, bl = _reference_attention(
                    Q_local, K_cur[:src_head], V_cur[:src_head],
                    scale, causal=False,
                )
                out, lse = _sigmoid_merge(out, lse, bo, bl)
            else:
                Q_use = Q_local[my_head:]
                bo, bl = _reference_attention(
                    Q_use, K_cur, V_cur, scale, causal=False
                )
                tail_out, tail_lse = _sigmoid_merge(
                    out[my_head:], lse[my_head:], bo, bl
                )
                out = torch.cat([out[:my_head], tail_out], dim=0)
                lse = torch.cat([lse[:my_head], tail_lse], dim=0)

        rank_global_outputs[R] = out

    # Reassemble to global order.
    global_out = torch.zeros_like(Q)
    for R in range(P):
        my_head = cs[R]
        my_tail = cs[2 * P - 1 - R]
        h_start, h_end = offsets[R], offsets[R + 1]
        t_start, t_end = offsets[2 * P - 1 - R], offsets[2 * P - R]
        global_out[h_start:h_end] = rank_global_outputs[R][:my_head]
        global_out[t_start:t_end] = rank_global_outputs[R][my_head:]
    return global_out, ref_out


def test_ring_matches_reference_P4_small():
    out, ref = _simulate_ring(P=4, N=16, H=2, D=8)
    diff = (out - ref).abs().max().item()
    assert diff < 1e-4, f"max diff {diff} above tolerance"


def test_ring_matches_reference_P2_uneven():
    # N not divisible by 2P (= 4): chunk sizes are uneven (3, 3, 2, 2).
    out, ref = _simulate_ring(P=2, N=10, H=2, D=8)
    diff = (out - ref).abs().max().item()
    assert diff < 1e-4, f"max diff {diff}"


def test_ring_matches_reference_P4_medium():
    out, ref = _simulate_ring(P=4, N=64, H=4, D=16)
    diff = (out - ref).abs().max().item()
    assert diff < 1e-4, f"max diff {diff}"


# ---------------------------------------------------------------------------
# Chunked prefill (step_start > 0): multi-step simulation
# ---------------------------------------------------------------------------


def _simulate_ring_chunked(
    P, num_steps, step_size, H, D, dtype=torch.float32, seed=0,
    final_step_size=None,
):
    """Multi-step DCS ring attention. Runs ring for the FINAL step against
    the rank's accumulated local cache, then compares to brute-force full
    causal attention restricted to the final step's positions.

    All prior steps are uniform ``step_size``. ``final_step_size`` (if set,
    used for the last step only) lets us also exercise the
    last-step-smaller-than-uniform case.
    """
    if final_step_size is None:
        final_step_size = step_size
    torch.manual_seed(seed)
    N_prior = (num_steps - 1) * step_size
    N = N_prior + final_step_size
    Q = torch.randn(N, H, D, dtype=dtype)
    K = torch.randn(N, H, D, dtype=dtype)
    V = torch.randn(N, H, D, dtype=dtype)
    scale = 1.0 / math.sqrt(D)

    ref_out, _ = _reference_attention(Q, K, V, scale, causal=True)

    # Per-step chunk sizes (uniform for prior, may differ for final).
    cs_uniform = _dcs_chunk_sizes(step_size, P)
    cs_final = _dcs_chunk_sizes(final_step_size, P)
    off_uniform = _chunk_offsets(cs_uniform)
    off_final = _chunk_offsets(cs_final)

    def slice_step(T, step_idx, rank, offs):
        # Returns rank's DCS pair of step `step_idx` from tensor T.
        if step_idx < num_steps - 1:
            s_k = step_idx * step_size
        else:
            s_k = N_prior
        h_start = s_k + offs[rank]
        h_end = s_k + offs[rank + 1]
        t_start = s_k + offs[2 * P - 1 - rank]
        t_end = s_k + offs[2 * P - rank]
        return torch.cat([T[h_start:h_end], T[t_start:t_end]], dim=0)

    def rank_full_cache(T, rank):
        parts = []
        for k in range(num_steps):
            offs = off_uniform if k < num_steps - 1 else off_final
            parts.append(slice_step(T, k, rank, offs))
        return torch.cat(parts, dim=0)

    rank_K = [rank_full_cache(K, r) for r in range(P)]
    rank_V = [rank_full_cache(V, r) for r in range(P)]
    rank_Q_thisstep = [
        slice_step(Q, num_steps - 1, r, off_final) for r in range(P)
    ]

    # Implementation's bookkeeping under uniform-prior assumption.
    num_prior_steps = num_steps - 1
    prior_size_per_rank = [
        num_prior_steps * (cs_uniform[r] + cs_uniform[2 * P - 1 - r])
        for r in range(P)
    ]

    rank_outputs = []
    for R in range(P):
        Q_local = rank_Q_thisstep[R]
        my_head = cs_final[R]
        my_tail = cs_final[2 * P - 1 - R]

        out = None
        lse = None
        for r in range(P):
            src = (R - r) % P
            K_cur = rank_K[src]
            V_cur = rank_V[src]
            prior_K_src = prior_size_per_rank[src]
            thisstep_head_src = cs_final[src]
            # thisstep_tail_src not needed in algorithm-only sim

            if r == 0:
                bo, bl = _reference_attention(
                    Q_local, K_cur, V_cur, scale, causal=True
                )
                if out is None:
                    out, lse = bo.clone(), bl.clone()
                else:
                    out, lse = _sigmoid_merge(out, lse, bo, bl)
            elif r <= R:
                n_k = prior_K_src + thisstep_head_src
                bo, bl = _reference_attention(
                    Q_local, K_cur[:n_k], V_cur[:n_k], scale, causal=False
                )
                out, lse = _sigmoid_merge(out, lse, bo, bl)
            else:
                # Sub-call 1: q_head vs src's prior K only.
                if prior_K_src > 0 and my_head > 0:
                    bo, bl = _reference_attention(
                        Q_local[:my_head],
                        K_cur[:prior_K_src], V_cur[:prior_K_src],
                        scale, causal=False,
                    )
                    head_out, head_lse = _sigmoid_merge(
                        out[:my_head], lse[:my_head], bo, bl
                    )
                    out = torch.cat([head_out, out[my_head:]], dim=0)
                    lse = torch.cat([head_lse, lse[my_head:]], dim=0)
                # Sub-call 2: q_tail vs src's full K_cur.
                if my_tail > 0:
                    bo, bl = _reference_attention(
                        Q_local[my_head:], K_cur, V_cur, scale, causal=False
                    )
                    tail_out, tail_lse = _sigmoid_merge(
                        out[my_head:], lse[my_head:], bo, bl
                    )
                    out = torch.cat([out[:my_head], tail_out], dim=0)
                    lse = torch.cat([lse[:my_head], tail_lse], dim=0)
        rank_outputs.append(out)

    # Reassemble final-step output in global order.
    final_out = torch.zeros(final_step_size, H, D, dtype=dtype)
    for R in range(P):
        my_head = cs_final[R]
        my_tail = cs_final[2 * P - 1 - R]
        h_start, h_end = off_final[R], off_final[R + 1]
        t_start, t_end = off_final[2 * P - 1 - R], off_final[2 * P - R]
        final_out[h_start:h_end] = rank_outputs[R][:my_head]
        final_out[t_start:t_end] = rank_outputs[R][my_head:]

    ref_final = ref_out[N_prior:N_prior + final_step_size]
    return final_out, ref_final


def test_ring_chunked_P4_2steps_uniform():
    out, ref = _simulate_ring_chunked(P=4, num_steps=2, step_size=16, H=2, D=8)
    diff = (out - ref).abs().max().item()
    assert diff < 1e-4, f"max diff {diff}"


def test_ring_chunked_P4_3steps_uniform():
    out, ref = _simulate_ring_chunked(P=4, num_steps=3, step_size=16, H=2, D=8)
    diff = (out - ref).abs().max().item()
    assert diff < 1e-4, f"max diff {diff}"


def test_ring_chunked_P2_4steps_uniform():
    out, ref = _simulate_ring_chunked(P=2, num_steps=4, step_size=8, H=2, D=8)
    diff = (out - ref).abs().max().item()
    assert diff < 1e-4, f"max diff {diff}"


def test_ring_chunked_P4_last_step_partial():
    # 3 uniform prior steps of 16 + final step of size 8 (smaller).
    out, ref = _simulate_ring_chunked(
        P=4, num_steps=4, step_size=16, H=2, D=8, final_step_size=8,
    )
    diff = (out - ref).abs().max().item()
    assert diff < 1e-4, f"max diff {diff}"


if __name__ == "__main__":
    test_slot_math_concrete()
    test_slot_math_alignment()
    test_ring_matches_reference_P4_small()
    test_ring_matches_reference_P2_uneven()
    test_ring_matches_reference_P4_medium()
    test_ring_chunked_P4_2steps_uniform()
    test_ring_chunked_P4_3steps_uniform()
    test_ring_chunked_P2_4steps_uniform()
    test_ring_chunked_P4_last_step_partial()
    print("OK -- all tests passed")
