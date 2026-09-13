# SPDX-License-Identifier: Apache-2.0
"""Optional exact-length SAGE completion metadata; no allocation side effects."""


def completion_budget(request, block_size, pcp_size=1):
    extra = getattr(request.sampling_params, "extra_args", None) or {}
    keys = ("sage_parent_chunk_tokens", "sage_parent_output_tokens", "sage_parent_block_size")
    if not any(key in extra for key in keys):
        return None  # Legacy callers retain their existing gate.
    if not all(key in extra for key in keys):
        raise ValueError("Incomplete SAGE completion footprint")
    lengths, output, supplied_block_size = (extra[key] for key in keys)
    if pcp_size != 1:
        raise ValueError("Exact SAGE completion footprint currently requires PCP=1")
    if (not isinstance(lengths, list) or len(lengths) != request.total_chunks
            or not lengths or any(type(n) is not int or n <= 0 for n in lengths)
            or type(output) is not int or output <= 0
            or type(supplied_block_size) is not int or supplied_block_size != block_size):
        raise ValueError("Invalid SAGE completion footprint")
    if (request.position is None or not 0 <= request.position < len(lengths)
            or lengths[request.position] != request.num_prompt_tokens
            or sum(lengths) != request.parent_total_tokens
            or output != request.sampling_params.max_tokens):
        raise ValueError("SAGE footprint does not match actual child or output budget")
    child_blocks = sum((n + block_size - 1) // block_size for n in lengths)
    generation_blocks = (sum(lengths) + output + block_size - 1) // block_size
    return (tuple(lengths), output, block_size, max(child_blocks, generation_blocks) + 1)
