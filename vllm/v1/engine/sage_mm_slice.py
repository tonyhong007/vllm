# SPDX-License-Identifier: Apache-2.0
"""Temporal-slot (frame) aligned slicing of a video MultiModalFeatureSpec for
engine-side SAGE smart partitioning.

Video chunks must be slot-aligned: each sub-chunk gets a contiguous slice of the
pre-encoded video embeddings, a `video_grid_thw` with the chunk's slot count,
and a chunk-local `mm_position` (offset/length/is_embed). This is the engine-side
port of the benchmark's `mm_chunker` (which the working `sage_chunked` path uses),
so the partitioning feature lives in vLLM rather than the benchmark.

Cuts land on whole-frame (temporal-slot) boundaries; grouping may be uneven.
"""
from dataclasses import replace

import torch

from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange


def find_slot_boundaries(is_embed: torch.Tensor, t: int) -> list[int]:
    """Vision-local end positions (exclusive) for slots 0..t-1."""
    total_true = int(is_embed.sum())
    assert total_true % t == 0, (
        f"total True ({total_true}) not divisible by t ({t})"
    )
    per_slot = total_true // t
    cum = is_embed.int().cumsum(0)
    L = is_embed.shape[0]
    boundaries = []
    for k in range(1, t + 1):
        target = k * per_slot
        match = (cum == target).nonzero(as_tuple=False)
        if match.numel() == 0:
            boundaries.append(L)
        else:
            boundaries.append(int(match[-1].item()) + 1)
    return boundaries


def slot_to_chunk_plan(
    parent_offset: int,
    slot_boundaries_local: list[int],
    K: int,
    t: int,
    parent_total_tokens: int,
) -> tuple[list[int], list[int], list[tuple[int, int]]]:
    """EVEN slot grouping (uniform). Returns (starts, ends, slot_ranges)."""
    slots_per_chunk = t // K
    rem = t % K
    slot_ranges = []
    cur = 0
    for c in range(K):
        take = slots_per_chunk + (1 if c < rem else 0)
        slot_ranges.append((cur, cur + take))
        cur += take
    assert cur == t
    chunk_ends = [
        parent_offset + slot_boundaries_local[s1 - 1] for (_s0, s1) in slot_ranges
    ]
    chunk_ends[-1] = parent_total_tokens
    chunk_starts = [0] + chunk_ends[:-1]
    return chunk_starts, chunk_ends, slot_ranges


def smart_slot_plan(
    parent_offset: int,
    slot_boundaries_local: list[int],
    K: int,
    t: int,
    parent_total_tokens: int,
    slot_costs: list[float],
    min_slots: int = 1,
    max_slots: int | None = None,
) -> tuple[list[int], list[int], list[tuple[int, int]]]:
    """UNEVEN slot grouping: K-1 slot boundaries minimizing cross-boundary
    attention cost. `slot_costs[i]` = cost of cutting after slot i+1 (len t-1).
    Falls back to even grouping if infeasible."""
    from lmcache.v1.compute.blend.partition import smart_cuts

    if max_slots is None:
        max_slots = t
    if K <= 1 or t <= 1 or K >= t:
        return slot_to_chunk_plan(
            parent_offset, slot_boundaries_local, min(K, t), t,
            parent_total_tokens,
        )
    cost = [0.0] * (t + 1)
    for b in range(1, t):
        cost[b] = float(slot_costs[b - 1]) if (b - 1) < len(slot_costs) else 0.0
    cuts = smart_cuts(cost, K, min_slots, max_slots)
    bounds = [0] + sorted(set(int(c) for c in cuts if 0 < c < t)) + [t]
    if len(bounds) - 1 != K:
        return slot_to_chunk_plan(
            parent_offset, slot_boundaries_local, K, t, parent_total_tokens,
        )
    slot_ranges = [(bounds[i], bounds[i + 1]) for i in range(K)]
    chunk_ends = [
        parent_offset + slot_boundaries_local[s1 - 1] for (_s0, s1) in slot_ranges
    ]
    chunk_ends[-1] = parent_total_tokens
    chunk_starts = [0] + chunk_ends[:-1]
    return chunk_starts, chunk_ends, slot_ranges


def slice_mm_feature_at_slots(
    mm_feature: MultiModalFeatureSpec,
    slot_start: int,
    slot_end: int,
    chunk_offset_in_parent: int,
    chunk_len: int,
    parent_offset: int,
    slot_boundaries_local: list[int],
    encoded_embeds: "torch.Tensor | None" = None,
    embeds_per_slot: int | None = None,
    patches_per_slot: int | None = None,
) -> "MultiModalFeatureSpec | None":
    """Build a MultiModalFeatureSpec covering slots [slot_start, slot_end) in
    this chunk's local coordinates. With `encoded_embeds`, uses video_embeds
    mode (encoder skipped per chunk). Returns None if the range is empty."""
    if slot_start >= slot_end:
        return None
    vis_local_start = (
        0 if slot_start == 0 else slot_boundaries_local[slot_start - 1]
    )
    vis_local_end = slot_boundaries_local[slot_end - 1]
    chunk_local_offset = parent_offset + vis_local_start - chunk_offset_in_parent
    new_length = vis_local_end - vis_local_start
    assert chunk_local_offset >= 0, f"chunk_local_offset={chunk_local_offset}<0"
    assert chunk_local_offset + new_length <= chunk_len, (
        f"offset+len={chunk_local_offset + new_length} > chunk_len={chunk_len}"
    )
    new_is_embed = mm_feature.mm_position.is_embed[
        vis_local_start:vis_local_end
    ].clone()
    parent_data = mm_feature.data
    new_grid = parent_data["video_grid_thw"].data.clone()
    new_grid[0] = slot_end - slot_start

    new_items = {}
    if encoded_embeds is not None:
        assert embeds_per_slot is not None
        emb_slice = encoded_embeds[
            slot_start * embeds_per_slot : slot_end * embeds_per_slot
        ].clone()
        for k in parent_data:
            elem = parent_data[k]
            if k == "pixel_values_videos":
                new_items["video_embeds"] = replace(
                    elem, key="video_embeds", data=emb_slice,
                )
            elif k == "video_embeds":
                new_items["video_embeds"] = replace(elem, data=emb_slice)
            elif k == "video_grid_thw":
                new_items[k] = replace(elem, data=new_grid)
            else:
                new_items[k] = elem
    else:
        assert patches_per_slot is not None
        px = parent_data["pixel_values_videos"].data
        sliced_px = px[
            slot_start * patches_per_slot : slot_end * patches_per_slot
        ].clone()
        for k in parent_data:
            elem = parent_data[k]
            if k == "pixel_values_videos":
                new_items[k] = replace(elem, data=sliced_px)
            elif k == "video_grid_thw":
                new_items[k] = replace(elem, data=new_grid)
            else:
                new_items[k] = elem
    new_data = type(parent_data)(new_items)
    new_pos = PlaceholderRange(
        offset=chunk_local_offset, length=new_length, is_embed=new_is_embed,
    )
    return MultiModalFeatureSpec(
        data=new_data,
        modality=mm_feature.modality,
        identifier=f"{mm_feature.identifier}_slots{slot_start}_{slot_end}",
        mm_position=new_pos,
    )
