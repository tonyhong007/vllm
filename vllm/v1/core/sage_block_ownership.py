# SPDX-License-Identifier: Apache-2.0
"""Convert child-held reference multiplicity to one parent-owned reference."""


def consolidate_parent_references(blocks, pool):
    # Preserve the logical block-table entries (RoPE/remap still needs them).
    # Each independent child acquired its own reference, whereas the assembled
    # parent's cleanup releases each physical block once. Drop only the extra
    # references belonging to this transfer, never another request's reference.
    seen, duplicates, counts = set(), [], {}
    for block in blocks:
        if block.is_null:
            continue
        key = id(block)
        counts[key] = (block, counts.get(key, (block, 0))[1] + 1)
        if key in seen:
            duplicates.append(block)
        seen.add(key)
    if any(block.ref_cnt < count for block, count in counts.values()):
        raise RuntimeError("Transferred child ownership exceeds physical reference count")
    if duplicates:
        pool.free_blocks(duplicates)
    return len(duplicates)
