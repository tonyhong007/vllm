# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCP (Prefill Context Parallelism) Virtual Request Manager.


This module implements PCP using a "virtual request" approach with DualChunkSwap
for load balancing. Each physical request is split into 2 virtual requests
(head and tail), allowing _prepare_inputs to be PCP-agnostic.

For PCP=2, a physical request with N tokens becomes:
  Rank 0:
    - Virtual req 0 (head): tokens [0, N/4), num_computed=0
    - Virtual req 1 (tail): tokens [3N/4, N), num_computed=3N/4
  Rank 1:
    - Virtual req 0 (head): tokens [N/4, N/2), num_computed=N/4
    - Virtual req 1 (tail): tokens [N/2, 3N/4), num_computed=N/2

Example with 8 tokens and PCP=2:
  Rank 0: vreq0 (head, 2 tokens, computed=0), vreq1 (tail, 2 tokens, computed=6)
  Rank 1: vreq0 (head, 2 tokens, computed=2), vreq1 (tail, 2 tokens, computed=4)

The standard position formula (num_computed + arange) produces correct positions.
After KV all-gather, all ranks have full KV [0, N).
"""

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.distributed.parallel_state import get_pcp_group
from vllm.logger import init_logger

if TYPE_CHECKING:
    pass

logger = init_logger(__name__)


class PCPVirtualRequestManager:
    """Manages PCP virtual request partitioning and output restoration."""

    def __init__(
        self,
        pcp_world_size: int,
        pcp_rank: int,
        max_num_reqs: int,
        max_num_batched_tokens: int,
        device: torch.device,
    ):
        self.pcp_world_size = pcp_world_size
        self.pcp_rank = pcp_rank
        self.max_num_reqs = max_num_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.device = device

        # State for restore_hidden_states
        self._local_num_tokens: int = 0

        # State for KV restore (reordering after all-gather)
        self._kv_restore_idx: torch.Tensor | None = None

        # State from partition()
        self._num_physical_reqs: int = 0
        self._per_rank_tokens: np.ndarray | None = None
        self._physical_num_scheduled: np.ndarray | None = None

        # Pre-allocated buffers for virtual requests (2 per physical request)
        max_virtual_reqs = 2 * max_num_reqs
        self._virtual_num_scheduled = np.zeros(max_virtual_reqs, dtype=np.int32)
        self._virtual_num_computed = np.zeros(max_virtual_reqs, dtype=np.int64)
        self._virtual_to_physical = np.zeros(max_virtual_reqs, dtype=np.int64)

    def partition(
        self,
        num_scheduled_tokens: np.ndarray,
        num_computed_tokens: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Partition physical requests into virtual requests using DualChunkSwap.

        Each physical request becomes 2 virtual requests (head + tail).
        This allows _prepare_inputs to be PCP-agnostic - it just sees
        virtual requests with their own num_scheduled and num_computed.

        Example N=8, PCP=2, physical request with num_computed=100:
          Rank 0:
            - vreq 0 (head): num_scheduled=2, num_computed=100
            - vreq 1 (tail): num_scheduled=2, num_computed=106
          Rank 1:
            - vreq 0 (head): num_scheduled=2, num_computed=102
            - vreq 1 (tail): num_scheduled=2, num_computed=104

        Args:
            num_scheduled_tokens: Token counts per physical request [num_reqs]
            num_computed_tokens: Already computed tokens per request [num_reqs]

        Returns:
            virtual_num_scheduled: Token counts per virtual request [2*num_reqs]
            virtual_num_computed: Starting positions per virtual request [2*num_reqs]
            virtual_to_physical: Maps virtual req idx to physical req idx [2*num_reqs]
        """
        num_reqs = len(num_scheduled_tokens)
        num_virtual_reqs = 2 * num_reqs
        pcp_size = self.pcp_world_size
        pcp_rank = self.pcp_rank

        import os as _os
        if _os.environ.get("SAGE_PCP_DBG", "0") == "1":
            print(
                f"[PCP_PARTITION_DBG] rank={pcp_rank} "
                f"num_scheduled={num_scheduled_tokens.tolist()} "
                f"num_computed={num_computed_tokens.tolist()}",
                flush=True,
            )

        # Detect "tiny step" — total tokens too few for DualChunkSwap to
        # produce work on every rank (e.g. single-token decode). For
        # these steps, REPLICATE Q across all PCP ranks: each rank does
        # the same work redundantly. K/V is still sharded; the sharded
        # FA path gathers it. Each rank's hidden states are identical so
        # restore_hidden_states becomes a no-op. We replicate per-req
        # rather than skip whole-batch so a mixed prefill+decode batch
        # also works.
        self._replicated_per_req = np.zeros(num_reqs, dtype=bool)
        min_chunks_for_swap = 2 * pcp_size

        # Output arrays for virtual requests
        virtual_num_scheduled = self._virtual_num_scheduled[:num_virtual_reqs]
        virtual_num_computed = self._virtual_num_computed[:num_virtual_reqs]
        virtual_to_physical = self._virtual_to_physical[:num_virtual_reqs]

        # Pre-compute per-rank token assignments for all ranks (needed for restore)
        per_rank_tokens = np.zeros((pcp_size, num_reqs), dtype=np.int32)

        for req_idx in range(num_reqs):
            n_tokens = num_scheduled_tokens[req_idx]
            base_computed = num_computed_tokens[req_idx]

            # Replicated path for tiny steps (decode / sub-2P-token batches).
            if 0 < n_tokens < min_chunks_for_swap:
                self._replicated_per_req[req_idx] = True
                head_vreq = 2 * req_idx
                tail_vreq = 2 * req_idx + 1
                virtual_num_scheduled[head_vreq] = n_tokens
                virtual_num_scheduled[tail_vreq] = 0
                virtual_num_computed[head_vreq] = base_computed
                virtual_num_computed[tail_vreq] = base_computed + n_tokens
                virtual_to_physical[head_vreq] = req_idx
                virtual_to_physical[tail_vreq] = req_idx
                for r in range(pcp_size):
                    per_rank_tokens[r, req_idx] = n_tokens
                continue

            if n_tokens == 0:
                # Empty request -> empty virtual requests
                head_vreq = 2 * req_idx
                tail_vreq = 2 * req_idx + 1
                virtual_num_scheduled[head_vreq] = 0
                virtual_num_scheduled[tail_vreq] = 0
                virtual_num_computed[head_vreq] = base_computed
                virtual_num_computed[tail_vreq] = base_computed
                virtual_to_physical[head_vreq] = req_idx
                virtual_to_physical[tail_vreq] = req_idx
                continue

            # Divide into 2*pcp_size chunks, distribute remainder to first chunks
            num_chunks = 2 * pcp_size
            chunk_size = n_tokens // num_chunks
            remainder = n_tokens % num_chunks

            # Compute size of each chunk (first 'remainder' chunks get +1)
            chunk_sizes = np.array(
                [chunk_size + (1 if i < remainder else 0) for i in range(num_chunks)],
                dtype=np.int32,
            )

            # Compute cumulative start positions for each chunk
            chunk_starts = np.zeros(num_chunks + 1, dtype=np.int32)
            for i in range(num_chunks):
                chunk_starts[i + 1] = chunk_starts[i] + chunk_sizes[i]

            # Store per-rank tokens for all ranks (needed for restore indices)
            for r in range(pcp_size):
                head_idx = r
                tail_idx = num_chunks - 1 - r
                per_rank_tokens[r, req_idx] = (
                    chunk_sizes[head_idx] + chunk_sizes[tail_idx]
                )

            # This rank's head and tail chunks
            head_chunk_idx = pcp_rank
            tail_chunk_idx = num_chunks - 1 - pcp_rank

            # Virtual request indices
            head_vreq = 2 * req_idx
            tail_vreq = 2 * req_idx + 1

            # Head virtual request
            virtual_num_scheduled[head_vreq] = chunk_sizes[head_chunk_idx]
            virtual_num_computed[head_vreq] = (
                base_computed + chunk_starts[head_chunk_idx]
            )
            virtual_to_physical[head_vreq] = req_idx

            # Tail virtual request
            virtual_num_scheduled[tail_vreq] = chunk_sizes[tail_chunk_idx]
            virtual_num_computed[tail_vreq] = (
                base_computed + chunk_starts[tail_chunk_idx]
            )
            virtual_to_physical[tail_vreq] = req_idx

        total_virtual_tokens = int(virtual_num_scheduled.sum())

        # Store state for restore_hidden_states and KV restore
        self._local_num_tokens = total_virtual_tokens
        self._num_physical_reqs = num_reqs
        self._per_rank_tokens = per_rank_tokens
        self._physical_num_scheduled = num_scheduled_tokens.copy()
        self._setup_kv_restore_indices(num_reqs, num_scheduled_tokens, per_rank_tokens)

        return (
            virtual_num_scheduled[:num_virtual_reqs].copy(),
            virtual_num_computed[:num_virtual_reqs].copy(),
            virtual_to_physical[:num_virtual_reqs].copy(),
        )

    def restore_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """All-gather and restore hidden states to original token order.

        Under the replicated step path (tiny steps like single-token
        decode), each rank already has the full step's hidden states
        (same Q, same K/V via gather). Skip the collective and return
        the local tensor directly.

        Args:
            hidden_states: Local hidden states [local_num_tokens, hidden_dim]

        Returns:
            Restored hidden states [global_num_tokens, hidden_dim]
        """
        if self.is_replicated_step:
            return hidden_states
        pcp_group = get_pcp_group()
        hidden_dim = hidden_states.shape[1]

        # All-gather with variable sizes using all_gather_into_tensor
        # First, gather the sizes from all ranks
        local_size = torch.tensor(
            [hidden_states.shape[0]], dtype=torch.int64, device=self.device
        )
        all_sizes = torch.empty(
            self.pcp_world_size, dtype=torch.int64, device=self.device
        )
        torch.distributed.all_gather_into_tensor(
            all_sizes, local_size, group=pcp_group.device_group
        )

        # Compute total and max size
        total_size = int(all_sizes.sum().item())
        max_size = int(all_sizes.max().item())

        # Pad local hidden states to max_size
        if hidden_states.shape[0] < max_size:
            pad_size = max_size - hidden_states.shape[0]
            hidden_states = torch.cat(
                [
                    hidden_states,
                    torch.zeros(
                        pad_size,
                        hidden_dim,
                        dtype=hidden_states.dtype,
                        device=hidden_states.device,
                    ),
                ],
                dim=0,
            )

        # All-gather padded tensors
        gathered = torch.empty(
            self.pcp_world_size * max_size,
            hidden_dim,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.distributed.all_gather_into_tensor(
            gathered, hidden_states, group=pcp_group.device_group
        )

        # Strip padding: each rank occupies a `max_size`-strided segment of
        # the gathered buffer; keep its first `rank_size` rows.
        all_sizes_list = all_sizes.tolist()
        unpadded_indices = torch.cat([
            torch.arange(
                rank * max_size,
                rank * max_size + int(all_sizes_list[rank]),
                dtype=torch.int64, device=self.device,
            )
            for rank in range(self.pcp_world_size)
        ])
        unpadded = gathered[unpadded_indices]

        # Restore to global-position order. DualChunkSwap gathers in
        # rank-concatenated order; _kv_restore_idx (from partition()) maps
        # that to global-position order, which is what attention needs.
        assert self._kv_restore_idx is not None, (
            "_kv_restore_idx must be set by partition()"
        )
        restored = unpadded[self._kv_restore_idx]
        return restored

    def _setup_kv_restore_indices(
        self,
        num_reqs: int,
        num_scheduled_tokens: np.ndarray,
        per_rank_tokens: np.ndarray,
    ) -> None:
        """Set up indices for restoring KV order after all-gather.

        After all-gather, KV tokens are arranged as:
        [rank0_all_tokens, rank1_all_tokens, ...]

        We need to reorder to global position order:
        [req0_pos0, req0_pos1, ..., req1_pos0, req1_pos1, ...]

        The key insight is that each rank's tokens have specific positions
        (head + tail positions). We need to map from gathered order to
        sorted position order.
        """
        pcp_size = self.pcp_world_size

        # Build (global_position, gathered_idx) pairs per (req, rank, chunk)
        # using vectorized aranges (no per-token Python loop), then argsort
        # by global position. Equivalent to the previous list+sort, but the
        # inner per-token loop is replaced by numpy slicing.
        rank_base_offsets = np.zeros(pcp_size, dtype=np.int64)
        for r in range(1, pcp_size):
            rank_base_offsets[r] = rank_base_offsets[r - 1] + int(
                per_rank_tokens[r - 1].sum()
            )

        rank_local_offsets = np.zeros(pcp_size, dtype=np.int64)
        pos_parts: list[np.ndarray] = []
        idx_parts: list[np.ndarray] = []

        req_base_pos = 0
        for req_idx in range(num_reqs):
            n_tokens = int(num_scheduled_tokens[req_idx])
            if n_tokens == 0:
                continue

            num_chunks = 2 * pcp_size
            chunk_size = n_tokens // num_chunks
            remainder = n_tokens % num_chunks
            chunk_sizes = np.full(num_chunks, chunk_size, dtype=np.int64)
            chunk_sizes[:remainder] += 1
            chunk_starts = np.concatenate(([0], np.cumsum(chunk_sizes)))

            for rank in range(pcp_size):
                if per_rank_tokens[rank, req_idx] == 0:
                    continue
                # Head chunk = rank, tail chunk = mirror (DualChunkSwap).
                for chunk_idx in (rank, num_chunks - 1 - rank):
                    ccount = int(chunk_sizes[chunk_idx])
                    if ccount == 0:
                        continue
                    cstart = int(chunk_starts[chunk_idx])
                    base = int(rank_base_offsets[rank] + rank_local_offsets[rank])
                    rng = np.arange(ccount, dtype=np.int64)
                    pos_parts.append(req_base_pos + cstart + rng)
                    idx_parts.append(base + rng)
                    rank_local_offsets[rank] += ccount

            req_base_pos += n_tokens

        if pos_parts:
            positions = np.concatenate(pos_parts)
            gathered_idx = np.concatenate(idx_parts)
            order = np.argsort(positions, kind="stable")
            kv_restore_idx = gathered_idx[order]
        else:
            kv_restore_idx = np.zeros(0, dtype=np.int64)

        self._kv_restore_idx = torch.from_numpy(kv_restore_idx).to(self.device)

    def get_kv_restore_idx(self) -> torch.Tensor | None:
        """Get indices for restoring KV order after all-gather.

        Returns:
            Tensor of indices to reorder all-gathered KV to global position order,
            or None if not in PCP mode.
        """
        return self._kv_restore_idx

    def get_local_chunks(self) -> list[tuple[int, int, int, int]]:
        """Return this rank's chunks in head-then-tail-per-req order.

        Each tuple: (phys_req_idx, chunk_start_in_global_seq, chunk_size,
        local_offset). chunk_start_in_global_seq = virtual_num_computed
        (includes base_computed). local_offset is the cumulative local token
        position at which this chunk's tokens are written into the per-rank
        buffers.
        """
        chunks: list[tuple[int, int, int, int]] = []
        local_offset = 0
        num_virtual = 2 * self._num_physical_reqs
        for vreq in range(num_virtual):
            vsched = int(self._virtual_num_scheduled[vreq])
            if vsched == 0:
                continue
            phys_idx = int(self._virtual_to_physical[vreq])
            vcomp = int(self._virtual_num_computed[vreq])
            chunks.append((phys_idx, vcomp, vsched, local_offset))
            local_offset += vsched
        return chunks

    @property
    def local_num_tokens(self) -> int:
        return self._local_num_tokens

    @property
    def is_replicated_step(self) -> bool:
        """True iff every req in the most recent partition() was replicated
        (i.e. total tokens < 2*pcp_world_size). Used to bypass DualChunkSwap
        gather/reorder for tiny decode steps."""
        return bool(
            getattr(self, "_replicated_per_req", None) is not None
            and self._replicated_per_req.all()
        )

    def get_per_rank_sizes(self) -> list[int]:
        """Return per-rank local token counts as a Python list.

        Used to drive variable-size collectives (all_gatherv) when
        DualChunkSwap chunks aren't equally divisible across ranks.
        """
        assert self._per_rank_tokens is not None, (
            "partition() must be called before get_per_rank_sizes()"
        )
        return [int(self._per_rank_tokens[r].sum()) for r in range(self.pcp_world_size)]
