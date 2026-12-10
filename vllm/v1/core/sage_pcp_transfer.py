# SPDX-License-Identifier: Apache-2.0
"""Staged per-layer PCP KV redistribution for native partition handoff.

Correctness-first implementation: one all-gather per layer, with scratch scaling
with one prompt layer rather than the number of model layers. A bounded native PCP2 lifecycle smoke passes; PCP4 model execution and broad
numerical/performance verification remain unverified.
"""
from vllm.v1.core.sage_pcp_layout import plan_pcp_handoff


def remap_pcp_kv(kvcaches, block_ids, lengths, block_size, group,
                 interleave_size=1, two_major=True):
    """Redistribute existing KV in-place; return local parent slots/positions.

    group supplies world_size, rank_in_group and all_gather(tensor, dim=0).
    Supported physical layouts are [2, blocks, B, heads, dim] and
    [blocks, 2, B, heads, dim]. All ranks must call with identical metadata.
    Inputs must already contain their intended RoPE positions; this operation
    only moves bytes. No padding slot is read.
    """
    import torch
    if not kvcaches:
        raise ValueError('Expected at least one KV layer')
    rank, world = group.rank_in_group, group.world_size
    plan = plan_pcp_handoff(lengths, block_size, world, interleave_size)
    if not 0 <= rank < world:
        raise ValueError('Invalid PCP rank')
    required = sum((n + block_size*world-1)//(block_size*world) for n in lengths)
    ids = block_ids.tolist() if hasattr(block_ids, 'tolist') else list(block_ids)
    if len(ids) < required or len(set(ids)) != len(ids) or any(i < 0 for i in ids):
        raise ValueError('Incomplete or aliased PCP block table')
    # Pack each source rank in deterministic parent-token order. Compute the
    # destination gather indices from that same order on every rank.
    sources = [[] for _ in range(world)]
    take_rank, take_index, destinations, positions = [], [], [], []
    position = 0
    for transfer in plan:
        sr = transfer.source_rank
        for offset in range(transfer.count):
            source_index = len(sources[sr])
            sources[sr].append(ids[transfer.source_block]*block_size
                               + transfer.source_offset+offset)
            if transfer.destination_rank == rank:
                take_rank.append(sr)
                take_index.append(source_index)
                destinations.append(ids[transfer.destination_block]*block_size
                                    + transfer.destination_offset+offset)
                positions.append(position)
            position += 1
    max_count = max(map(len, sources))
    device = kvcaches[0].device
    local_sources = torch.tensor(sources[rank], device=device, dtype=torch.long)
    destination = torch.tensor(destinations, device=device, dtype=torch.long)
    source_rank = torch.tensor(take_rank, device=device, dtype=torch.long)
    source_index = torch.tensor(take_index, device=device, dtype=torch.long)
    # Validate every layer before writing any layer.
    for cache in kvcaches:
        if cache.ndim != 5 or cache.device != device:
            raise ValueError('Expected homogeneous five-dimensional paged KV')
        kv = cache if two_major else cache.transpose(0, 1)
        if kv.shape[0] != 2 or kv.shape[2] != block_size or max(ids) >= kv.shape[1]:
            raise ValueError('KV cache shape does not match block table')
    for cache in kvcaches:
        kv = cache if two_major else cache.transpose(0, 1)
        # Index block and offset separately: blocks-major layout need not allow
        # a KV-major flattening view.
        packed = cache.new_zeros((1, 2, max_count, *kv.shape[3:]))
        if local_sources.numel():
            packed[0, :, :local_sources.numel()] = kv[:, local_sources//block_size,
                                                       local_sources%block_size]
        gathered = group.all_gather(packed, dim=0)
        # Collective completion ensures every source rank has staged its KV
        # before destinations overwrite possibly overlapping source slots.
        if destination.numel():
            values = gathered[source_rank, :, source_index].transpose(0, 1)
            kv[:, destination//block_size, destination%block_size] = values
            del values
        del packed, gathered
    return destination, torch.tensor(positions, device=device, dtype=torch.long)
