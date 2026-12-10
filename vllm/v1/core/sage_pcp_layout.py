# SPDX-License-Identifier: Apache-2.0
"""Pure layout planning for partition-local to parent PCP KV ownership.

Block indices index the concatenated child block table, not physical block IDs.
Execute plans using a source snapshot: destination slots can overlap unread
source slots. This module does not perform collectives or mutate KV caches.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class KVTransfer:
    source_rank: int
    source_block: int
    source_offset: int
    destination_rank: int
    destination_block: int
    destination_offset: int
    count: int


def plan_pcp_handoff(lengths, block_size, world_size, interleave_size=1):
    """Return contiguous local-slot transfers in global parent token order.

    Implements block_table.compute_slot_mapping's interleaved layout. Each
    child starts at local token zero and occupies ceil(length/(B*P)) blocks.
    Parent positions do not restart at partition boundaries. All ranks share
    the block-ID table but own different token lanes within each block.
    """
    if any(type(v) is not int or v <= 0
           for v in (block_size, world_size, interleave_size)):
        raise ValueError('Layout dimensions must be positive integers')
    if block_size % interleave_size:
        raise ValueError('Interleave size must divide physical block size')
    lengths = tuple(lengths)
    if not lengths or any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError('Expected nonempty positive partition lengths')
    virtual_block_size = block_size * world_size

    def slot(position):
        block, offset = divmod(position, virtual_block_size)
        rank = (offset // interleave_size) % world_size
        local = (offset // (world_size * interleave_size) * interleave_size
                 + offset % interleave_size)
        return rank, block, local

    transfers = []
    block_base = global_base = 0
    for length in lengths:
        for local_position in range(length):
            sr, sb, so = slot(local_position)
            dr, db, do = slot(global_base + local_position)
            current = KVTransfer(sr, block_base + sb, so, dr, db, do, 1)
            if transfers:
                previous = transfers[-1]
                if (previous.source_rank == sr
                        and previous.source_block == current.source_block
                        and previous.destination_rank == dr
                        and previous.destination_block == db
                        and previous.source_offset + previous.count == so
                        and previous.destination_offset + previous.count == do):
                    transfers[-1] = KVTransfer(sr, current.source_block,
                        previous.source_offset, dr, db,
                        previous.destination_offset, previous.count + 1)
                    continue
            transfers.append(current)
        block_base += (length + virtual_block_size - 1) // virtual_block_size
        global_base += length
    return transfers
