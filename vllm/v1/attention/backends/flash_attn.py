# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer with FlashAttention."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from vllm.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionType,
    MultipleOf,
    is_quantized_kv_cache,
)
from vllm.attention.layer import Attention
from vllm.attention.ops.common import cp_lse_ag_out_rs
from vllm.attention.ops.merge_attn_states import merge_attn_states
from vllm.attention.utils.fa_utils import (
    flash_attn_supports_fp8,
    get_flash_attn_version,
    is_flash_attn_varlen_func_available,
)

if is_flash_attn_varlen_func_available():
    from vllm.attention.utils.fa_utils import (
        flash_attn_supports_sinks,
        flash_attn_varlen_func,
        get_scheduler_metadata,
        reshape_and_cache_flash,
    )
from vllm.config import VllmConfig, get_current_vllm_config, get_layers_from_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.batch_invariant import (
    vllm_is_batch_invariant,
)
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import (
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    get_dcp_local_seq_lens,
    get_kv_cache_layout,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import AttentionSpec

logger = init_logger(__name__)


class FlashAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        vllm_config = get_current_vllm_config()
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        if (
            model_config
            and model_config.is_hybrid
            and (
                cache_config.mamba_ssm_cache_dtype == "float32"
                or cache_config.mamba_cache_dtype == "float32"
            )
        ):
            # NOTE(tdoublep): while in principle, FA supports
            # MultipleOf(16), these are the block sizes that do not
            # suffer from the NaN propagation problem described here:
            # https://github.com/Dao-AILab/flash-attention/issues/1974
            return [16, 32, 64]
        return [MultipleOf(16)]

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN"

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """FlashAttention supports all attention types."""
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @staticmethod
    def get_impl_cls() -> type["FlashAttentionImpl"]:
        return FlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["FlashAttentionMetadataBuilder"]:
        return FlashAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        if block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        # `stride_order` indicates the permutation that gets
        # us from `get_kv_cache_shape` to the actual memory layout we want.
        cache_layout = get_kv_cache_layout()
        if cache_layout == "NHD" and include_num_layers_dimension:
            # (num_blocks, num_layers, 2, block_size, num_kv_heads, head_size)
            return (2, 0, 1, 3, 4, 5)
        elif cache_layout == "NHD":
            stride_order = (0, 1, 2, 3, 4)
        elif cache_layout == "HND" and include_num_layers_dimension:
            # (num_blocks, num_kv_heads, num_layers, 2, block_size, head_size)
            return (2, 4, 0, 1, 3, 5)
        elif cache_layout == "HND":
            stride_order = (0, 1, 3, 2, 4)
        else:
            raise ValueError(f"Unknown cache layout format {cache_layout}.")
        return stride_order

    @staticmethod
    def get_fp8_dtype_for_flashattn(kv_cache_dtype: str) -> torch.dtype:
        if kv_cache_dtype in ("fp8", "fp8_e4m3"):
            return torch.float8_e4m3fn
        else:
            raise ValueError(f"Unrecognized FP8 dtype: {kv_cache_dtype}")

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size % 8 == 0 and head_size <= 256

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        if kv_cache_dtype is None:
            return True
        if kv_cache_dtype.startswith("fp8"):
            return flash_attn_supports_fp8()
        return kv_cache_dtype in ["auto"]

    @classmethod
    def supports_sink(cls) -> bool:
        if not is_flash_attn_varlen_func_available():
            return False
        return flash_attn_supports_sinks()

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability >= DeviceCapability(8, 0)

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if has_sink and device_capability < DeviceCapability(9, 0):
            return "sink not supported on compute capability < 9.0"
        return None


@dataclass
class FlashAttentionMetadata:
    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

    # For cascade attention.
    use_cascade: bool
    common_prefix_len: int
    cu_prefix_query_lens: torch.Tensor | None
    prefix_kv_lens: torch.Tensor | None
    suffix_kv_lens: torch.Tensor | None

    # For GQA DCP
    max_dcp_context_kv_len: int | None = None
    dcp_context_kv_lens: torch.Tensor | None = None

    # For GQA PCP (prefill context parallel) — set by builder from
    # CommonAttentionMetadata.pcp_kv_restore_idx when PCP is active.
    pcp_kv_restore_idx: torch.Tensor | None = None

    # Global token offset of the first token in this chunked-prefill
    # step (used by _forward_with_pcp to read prior K/V from cache).
    pcp_step_start: int = 0

    # Per-rank local token counts for variable-size all_gatherv of K/V.
    pcp_per_rank_sizes: list[int] | None = None

    # True for tiny steps where Q is replicated across PCP ranks instead
    # of DualChunkSwap-distributed (e.g. single-token decode).
    pcp_replicated: bool = False

    # Optional aot scheduling
    scheduler_metadata: torch.Tensor | None = None
    prefix_scheduler_metadata: torch.Tensor | None = None
    max_num_splits: int = 0

    causal: bool = True

    # SAGE FA2 mixed-batch split (SAGE_FA2_SPLIT_MIXED=1): with the batch
    # reordered decodes-first, [0, num_decode_tokens) are decode rows that get
    # their own max_seqlen_q==1 varlen call (so FA2 applies split-KV /
    # packed-GQA to long-context decodes) and the rest go in a second call.
    # Both fields stay 0 unless the batch is genuinely mixed AND the feature
    # is enabled, so every other path is unchanged.
    num_decodes: int = 0
    num_decode_tokens: int = 0
    prefill_query_start_loc: torch.Tensor | None = None


def _get_sliding_window_configs(
    vllm_config: VllmConfig,
) -> set[tuple[int, int] | None]:
    """Get the set of all sliding window configs used in the model."""
    sliding_window_configs: set[tuple[int, int] | None] = set()
    layers = get_layers_from_vllm_config(vllm_config, Attention)
    for layer in layers.values():
        assert isinstance(layer.impl, FlashAttentionImpl)
        sliding_window_configs.add(layer.impl.sliding_window)
    return sliding_window_configs


class FlashAttentionMetadataBuilder(AttentionMetadataBuilder[FlashAttentionMetadata]):
    # FA3:
    # Supports full cudagraphs for all cases.
    #
    # FA2:
    # For FA2, a graph is captured with max_query_len=1, (which is what we
    # capture by default for num_tokens <= max_num_seqs when there is no
    # spec-decode) then these graphs will not work for mixed prefill-decode
    # (unlike FA3). This is due to special max_query_len=1 packed-GQA handling
    # in FA2.
    # In summary if we are running with spec decodes the graphs would
    # work for mixed prefill-decode and uniform-decode. But for non-spec decodes
    # the graphs would not work for mixed prefill-decode; sorta the inverse
    # of UNIFORM_SINGLE_TOKEN_DECODE.
    # There's probably a better way to describe this using `AttentionCGSupport`
    # but for now just set it to `UNIFORM_BATCH` to get use to drop down
    # to FULL_AND_PIECEWISE.
    # TODO(luka, lucas): audit FA2 as part of:
    #  https://github.com/vllm-project/vllm/issues/22945
    _cudagraph_support = (
        AttentionCGSupport.ALWAYS
        if get_flash_attn_version() == 3
        else AttentionCGSupport.UNIFORM_BATCH
    )

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.attention_config = vllm_config.attention_config

        self.num_heads_q = self.model_config.get_num_attention_heads(
            self.parallel_config
        )
        self.num_heads_kv = self.model_config.get_num_kv_heads(self.parallel_config)
        self.kv_cache_dtype = kv_cache_spec.dtype
        self.headdim = self.model_config.get_head_size()
        self.block_size = kv_cache_spec.block_size

        self.max_num_splits = 0  # No upper bound on the number of splits.
        self.aot_schedule = get_flash_attn_version() == 3

        try:
            from vllm.distributed.parallel_state import get_dcp_group

            self.dcp_world_size = get_dcp_group().world_size
            self.dcp_rank = get_dcp_group().rank_in_group
        except AssertionError:
            # DCP might not be initialized in testing
            self.dcp_world_size = 1
            self.dcp_rank = 0

        self.cp_kv_cache_interleave_size = (
            self.parallel_config.cp_kv_cache_interleave_size
        )

        self.use_full_cuda_graph = (
            self.compilation_config.cudagraph_mode.has_full_cudagraphs()
        )
        self.max_cudagraph_size = self.compilation_config.max_cudagraph_capture_size

        if self.use_full_cuda_graph and self.aot_schedule:
            self.scheduler_metadata = torch.zeros(
                vllm_config.scheduler_config.max_num_seqs + 1,
                dtype=torch.int32,
                device=self.device,
            )
            # When using cuda graph, we need to set the upper bound of the
            # number of splits so that large enough intermediate buffers are
            # pre-allocated during capture.
            self.max_num_splits = (
                self.attention_config.flash_attn_max_num_splits_for_cuda_graph
            )

        # Sliding window size to be used with the AOT scheduler will be
        # populated on first build() call.
        self.aot_sliding_window: tuple[int, int] | None = None

        # SAGE FA2 mixed-batch decode/prefill split (SAGE_FA2_SPLIT_MIXED=1).
        # FA2 only enables split-KV + packed-GQA when max_seqlen_q == 1
        # (flash_api.cpp: seqlenq_ngroups_swapped, "Only apply split-k for
        # decoding"), so in a mixed prefill+decode batch a long-context decode
        # row scans its KV ~serially (~+65ms/step at 32K, 64 layers). Reorder
        # decodes first (same reorder_batch_threshold machinery the
        # FlashInfer/MLA backends use) and dispatch them as a separate
        # max_seqlen_q==1 call in forward(). FA3 has an AOT scheduler and does
        # not need this.
        import os
        self.fa2_split_mixed = (
            os.environ.get("SAGE_FA2_SPLIT_MIXED", "0") == "1"
            and get_flash_attn_version() == 2
        )
        if self.fa2_split_mixed:
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=False)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashAttentionMetadata:
        """
        fast_build disables AOT scheduling, used when there will be few
        iterations i.e. spec-decode
        """
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len
        max_seq_len = common_attn_metadata.max_seq_len
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table_tensor = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping
        causal = common_attn_metadata.causal

        # the overhead of the aot schedule is not worth it for spec-decode
        aot_schedule = self.aot_schedule and not fast_build

        if self.aot_sliding_window is None:
            self.aot_sliding_window = (-1, -1)
            # For the AOT scheduler we need the sliding window value to be
            # constant for all layers to. We have to populate this on the first
            # build() call so the layers are constructed (cannot populate)
            # in __init__.
            if aot_schedule:
                sliding_window_configs = _get_sliding_window_configs(self.vllm_config)
                if len(sliding_window_configs) == 1:
                    sliding_window_config = sliding_window_configs.pop()
                    if sliding_window_config is not None:
                        self.aot_sliding_window = sliding_window_config
                elif len(sliding_window_configs) > 1:
                    self.aot_schedule = False
                    aot_schedule = False

        max_num_splits = 0  # 0 means use FA3's heuristics, not CG compatible
        if self.use_full_cuda_graph and num_actual_tokens <= self.max_cudagraph_size:
            # NOTE(woosuk): Setting num_splits > 1 may increase the memory
            # usage, because the intermediate buffers of size [num_splits,
            # num_heads, num_tokens, head_size] are allocated. Therefore,
            # we only set num_splits when using cuda graphs.
            max_num_splits = self.max_num_splits

        if vllm_is_batch_invariant():
            max_num_splits = 1

        def schedule(
            batch_size, cu_query_lens, max_query_len, seqlens, max_seq_len, causal
        ):
            cache_dtype = self.cache_config.cache_dtype
            if cache_dtype.startswith("fp8"):
                qkv_dtype = FlashAttentionBackend.get_fp8_dtype_for_flashattn(
                    cache_dtype
                )
            else:
                qkv_dtype = self.kv_cache_dtype
            if aot_schedule:
                return get_scheduler_metadata(
                    batch_size=batch_size,
                    max_seqlen_q=max_query_len,
                    max_seqlen_k=max_seq_len,
                    num_heads_q=self.num_heads_q * self.dcp_world_size,
                    num_heads_kv=self.num_heads_kv,
                    headdim=self.headdim,
                    cache_seqlens=seqlens,
                    qkv_dtype=qkv_dtype,
                    cu_seqlens_q=cu_query_lens,
                    page_size=self.block_size,
                    causal=causal,
                    window_size=self.aot_sliding_window,
                    num_splits=max_num_splits,
                )
            return None

        use_cascade = common_prefix_len > 0
        max_dcp_context_kv_len = 0
        dcp_context_kv_lens = None

        cu_prefix_query_lens = None
        prefix_kv_lens = None
        suffix_kv_lens = None
        prefix_scheduler_metadata = None

        if self.dcp_world_size > 1:
            query_kv_lens = query_start_loc[1:] - query_start_loc[:-1]
            dcp_context_kv_lens = seq_lens - query_kv_lens

            dcp_context_kv_lens = get_dcp_local_seq_lens(
                dcp_context_kv_lens,
                self.dcp_world_size,
                self.dcp_rank,
                self.cp_kv_cache_interleave_size,
            )
            # After DCP distribution, the maximum number of tokens for any rank is
            # ceil(L / (N * I)) * I, where L is max_seq_len, N is dcp_world_size,
            # and I is cp_kv_cache_interleave_size.
            # This eliminates GPU->CPU sync while minimizing workspace over-allocation.
            num_partitions = self.dcp_world_size * self.cp_kv_cache_interleave_size
            max_dcp_context_kv_len = (
                (max_seq_len + num_partitions - 1) // num_partitions
            ) * self.cp_kv_cache_interleave_size

            scheduler_metadata = schedule(
                batch_size=num_reqs,
                cu_query_lens=query_start_loc,
                max_query_len=max_query_len,
                seqlens=dcp_context_kv_lens,
                max_seq_len=max_dcp_context_kv_len,
                causal=False,
            )
        elif use_cascade:
            cu_prefix_query_lens = torch.tensor(
                [0, num_actual_tokens], dtype=torch.int32, device=self.device
            )
            prefix_kv_lens = torch.tensor(
                [common_prefix_len], dtype=torch.int32, device=self.device
            )
            # Use GPU tensor directly - no CPU sync needed
            suffix_kv_lens = seq_lens[:num_reqs] - common_prefix_len
            prefix_scheduler_metadata = schedule(
                batch_size=1,
                cu_query_lens=cu_prefix_query_lens,
                max_query_len=num_actual_tokens,
                seqlens=prefix_kv_lens,
                max_seq_len=common_prefix_len,
                causal=False,
            )
            scheduler_metadata = schedule(
                batch_size=num_reqs,
                cu_query_lens=query_start_loc,
                max_query_len=max_query_len,
                seqlens=suffix_kv_lens,
                max_seq_len=max_seq_len - common_prefix_len,
                causal=True,
            )
        else:
            scheduler_metadata = schedule(
                batch_size=num_reqs,
                cu_query_lens=query_start_loc,
                max_query_len=max_query_len,
                seqlens=seq_lens,
                max_seq_len=max_seq_len,
                causal=causal,
            )
        # For FA3 + full cudagraph
        if self.use_full_cuda_graph and scheduler_metadata is not None:
            n = scheduler_metadata.shape[0]
            self.scheduler_metadata[:n] = scheduler_metadata
            # NOTE(woosuk): We should zero out the rest of the scheduler
            # metadata to guarantee the correctness. Otherwise, some thread
            # blocks may use the invalid scheduler metadata and overwrite the
            # output buffer.
            self.scheduler_metadata[n:] = 0
            scheduler_metadata = self.scheduler_metadata[:n]

        attn_metadata = FlashAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            query_start_loc=query_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            block_table=block_table_tensor,
            slot_mapping=slot_mapping,
            max_dcp_context_kv_len=max_dcp_context_kv_len,
            dcp_context_kv_lens=dcp_context_kv_lens,
            pcp_kv_restore_idx=getattr(
                common_attn_metadata, "pcp_kv_restore_idx", None
            ),
            pcp_step_start=getattr(common_attn_metadata, "pcp_step_start", 0),
            pcp_per_rank_sizes=getattr(
                common_attn_metadata, "pcp_per_rank_sizes", None
            ),
            pcp_replicated=getattr(
                common_attn_metadata, "pcp_replicated", False
            ),
            use_cascade=use_cascade,
            common_prefix_len=common_prefix_len,
            scheduler_metadata=scheduler_metadata,
            cu_prefix_query_lens=cu_prefix_query_lens,
            prefix_kv_lens=prefix_kv_lens,
            suffix_kv_lens=suffix_kv_lens,
            prefix_scheduler_metadata=prefix_scheduler_metadata,
            max_num_splits=max_num_splits,
            causal=causal,
        )

        # SAGE FA2 mixed-batch split: find the decode/prefill boundary
        # (batch is reordered decodes-first via reorder_batch_threshold).
        # Only annotate genuinely mixed, non-cascade, plain-causal batches;
        # otherwise the fields stay 0 and forward() takes the unified call.
        if (
            self.fa2_split_mixed
            and not use_cascade
            and causal
        ):
            (num_decodes, _num_prefills, num_decode_tokens, num_prefill_tokens) = (
                split_decodes_and_prefills(
                    common_attn_metadata,
                    decode_threshold=self.reorder_batch_threshold or 1,
                )
            )
            if num_decode_tokens > 0 and num_prefill_tokens > 0:
                attn_metadata.num_decodes = num_decodes
                attn_metadata.num_decode_tokens = num_decode_tokens
                # Precompute the prefill sub-batch's cu_seqlens once per step
                # (avoids a small GPU op per layer in forward()).
                attn_metadata.prefill_query_start_loc = (
                    query_start_loc[num_decodes:] - num_decode_tokens
                )
        return attn_metadata

    def use_cascade_attention(self, *args, **kwargs) -> bool:
        return use_cascade_attention(*args, **kwargs)


class FlashAttentionImpl(AttentionImpl):
    can_return_lse_for_decode: bool = True
    supports_pcp: bool = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type == AttentionType.ENCODER_ONLY:
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.attn_type = attn_type
        self.vllm_flash_attn_version = get_flash_attn_version()
        # Cache the batch invariant result for use in forward passes
        self.batch_invariant_enabled = vllm_is_batch_invariant()

        if is_quantized_kv_cache(self.kv_cache_dtype) and not flash_attn_supports_fp8():
            raise NotImplementedError(
                "FlashAttention does not support fp8 kv-cache on this device."
            )

        self.sinks = sinks
        if self.sinks is not None:
            assert flash_attn_supports_sinks(), (
                "Sinks are only supported in FlashAttention 3"
            )
            assert self.sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                "heads in the layer"
            )

        self.supports_quant_query_input = True

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with FlashAttention.

        Args:
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [2, num_blocks, block_size, num_kv_heads, head_size]
            attn_metadata: Metadata for attention.
        Returns:
            shape = [num_tokens, num_heads * head_size]
        NOTE: FP8 quantization, flash-attn expect the size of
              {q,k,v}_descale to be (num_sequences, num_kv_heads).
              We use torch's .expand() to avoid duplicating values
        """
        assert output is not None, "Output tensor must be provided."

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for FlashAttentionImpl"
            )

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        attn_type = self.attn_type

        # IMPORTANT!
        # NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in
        # eager-mode PyTorch. Thus, we need to be careful about any CPU overhead
        # in this method. For example, `view` and `slice` (or `[:n]`) operations
        # are surprisingly slow even in the case they do not invoke any GPU ops.
        # Minimize the PyTorch ops in this method as much as possible.
        # Whenever making a change in this method, please benchmark the
        # performance to make sure it does not introduce any overhead.

        num_actual_tokens = attn_metadata.num_actual_tokens

        # Handle encoder attention differently - no KV cache needed
        if attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
                layer,
            )

        # For decoder and cross-attention, use KV cache as before
        key_cache, value_cache = kv_cache.unbind(0)

        # key and value may be None in the case of cross attention. They are
        # calculated once based on the output from the encoder and then cached
        # in KV cache.
        if (
            self.kv_sharing_target_layer_name is None
            and key is not None
            and value is not None
        ):
            # Reshape the input keys and values and store them in the cache.
            # Skip this if sharing KV cache with an earlier attention layer.
            # NOTE(woosuk): Here, key and value are padded while slot_mapping is
            # not padded. However, we don't need to do key[:num_actual_tokens]
            # and value[:num_actual_tokens] because the reshape_and_cache_flash
            # op uses the slot_mapping's shape to determine the number of
            # actual tokens.
            #
            # PCP (option B: replicated storage): each rank computed K/V
            # only for its DualChunkSwap shard of the current step. We
            # all-gather K/V across the PCP group and reorder via
            # attn_metadata.pcp_kv_restore_idx so that this rank's cache
            # ends up holding the FULL step's K/V (not just its 1/N).
            # attn_metadata.slot_mapping was likewise all-gathered in
            # _build_attention_metadata, so cache writes land at the
            # correct global slots. After the cache write, this rank's
            # paged cache contains the full sequence up to step_end and
            # subsequent attention can use the standard FA paged path.
            pcp_kv_restore_idx = getattr(
                attn_metadata, "pcp_kv_restore_idx", None
            )
            if pcp_kv_restore_idx is not None and self.pcp_world_size > 1:
                pcp_replicated = getattr(
                    attn_metadata, "pcp_replicated", False
                )
                import os as _os_layout
                _pcp_layout = _os_layout.environ.get(
                    "SAGE_PCP_LAYOUT", "interleaved"
                )
                if _pcp_layout == "dcs" and not pcp_replicated:
                    # DCS-aligned layout: rank's local K, V already match
                    # what it stores. No gather; write directly via local
                    # slots (block_table is per-rank with n_local entries).
                    # See _forward_pcp_ring for the matching read path.
                    #
                    # base_offset = cumulative count of tokens this rank
                    # wrote in prior steps, so this step's tokens APPEND
                    # to the rank-local cache (vs overwriting at slot 0).
                    # Computed under the uniform-prior-step assumption
                    # (matches _forward_pcp_ring).
                    from vllm.distributed.parallel_state import get_pcp_group
                    pcp_group = get_pcp_group()
                    _R = pcp_group.rank_in_group
                    _step_start = int(
                        getattr(attn_metadata, "pcp_step_start", 0)
                    )
                    _prior_per_rank = self._dcs_track_step(
                        _step_start,
                        attn_metadata.pcp_per_rank_sizes,
                    )
                    base_offset = _prior_per_rank[_R]
                    k_local = key[:num_actual_tokens].contiguous()
                    v_local = value[:num_actual_tokens].contiguous()
                    n_local = k_local.shape[0]
                    block_size = key_cache.shape[1]
                    local_slots = self._pcp_dcs_local_slots(
                        attn_metadata.block_table[0],
                        block_size,
                        n_local,
                        base_offset=base_offset,
                    )
                    reshape_and_cache_flash(
                        k_local,
                        v_local,
                        key_cache,
                        value_cache,
                        local_slots,
                        self.kv_cache_dtype,
                        layer._k_scale,
                        layer._v_scale,
                    )
                elif pcp_replicated:
                    # Replicated step: each rank already has the full
                    # step's K/V (same Q on all ranks). Skip all-gather
                    # and write directly using the local slot_mapping
                    # (which is per-rank global with -1 holes for
                    # non-owned positions).
                    reshape_and_cache_flash(
                        key[:num_actual_tokens].contiguous(),
                        value[:num_actual_tokens].contiguous(),
                        key_cache,
                        value_cache,
                        attn_metadata.slot_mapping,
                        self.kv_cache_dtype,
                        layer._k_scale,
                        layer._v_scale,
                    )
                else:
                    from vllm.distributed.parallel_state import get_pcp_group

                    pcp_group = get_pcp_group()
                    k_flat = key[:num_actual_tokens].contiguous()
                    v_flat = value[:num_actual_tokens].contiguous()
                    # DualChunkSwap may produce unequal per-rank sizes
                    # when total isn't divisible by 2*pcp.
                    _per_rank_sizes = getattr(
                        attn_metadata, "pcp_per_rank_sizes", None
                    )
                    import os as _os_cw
                    _cw_t = _os_cw.environ.get("SAGE_PCP_TIMING", "0") == "1"
                    if _cw_t:
                        _cw0 = torch.cuda.Event(enable_timing=True)
                        _cw1 = torch.cuda.Event(enable_timing=True)
                        _cw0.record()
                    if _per_rank_sizes is not None:
                        gathered_k = pcp_group.all_gatherv(
                            k_flat, dim=0, sizes=_per_rank_sizes
                        )
                        gathered_v = pcp_group.all_gatherv(
                            v_flat, dim=0, sizes=_per_rank_sizes
                        )
                    else:
                        gathered_k = pcp_group.all_gather(k_flat, dim=0)
                        gathered_v = pcp_group.all_gather(v_flat, dim=0)
                    if _cw_t:
                        _cw1.record()
                        _cw1.synchronize()
                        logger.warning(
                            "[PCP_GATHER_MS] tag=cachewrite n=%d ms=%.3f",
                            int(k_flat.shape[0]), _cw0.elapsed_time(_cw1),
                        )
                    gathered_k = gathered_k[pcp_kv_restore_idx]
                    gathered_v = gathered_v[pcp_kv_restore_idx]
                    # Stash this step's gathered full-N K/V (global order) so
                    # the attention (_forward_pcp_sharded) can reuse it instead
                    # of re-reading the just-stored sharded cache and gathering
                    # AGAIN — the two gathers produce the identical tensor. Only
                    # safe to reuse when step_start==0 (this step IS the full
                    # prefix), which the attention checks. Skip under fp8 KV
                    # (cache round-trip quantizes; reuse would differ).
                    import os as _os_rg
                    if (
                        _os_rg.environ.get("SAGE_PCP_REUSE_GATHER", "1") == "1"
                        and not self.kv_cache_dtype.startswith("fp8")
                    ):
                        attn_metadata._pcp_cachewrite_kv = (
                            gathered_k, gathered_v,
                        )
                    reshape_and_cache_flash(
                        gathered_k,
                        gathered_v,
                        key_cache,
                        value_cache,
                        attn_metadata.slot_mapping,
                        self.kv_cache_dtype,
                        layer._k_scale,
                        layer._v_scale,
                    )
            else:
                reshape_and_cache_flash(
                    key,
                    value,
                    key_cache,
                    value_cache,
                    attn_metadata.slot_mapping,
                    self.kv_cache_dtype,
                    layer._k_scale,
                    layer._v_scale,
                )

        if self.kv_cache_dtype.startswith("fp8"):
            # queries are quantized in the attention layer
            dtype = FlashAttentionBackend.get_fp8_dtype_for_flashattn(
                self.kv_cache_dtype
            )
            key_cache = key_cache.view(dtype)
            value_cache = value_cache.view(dtype)

        if not attn_metadata.use_cascade:
            cu_seqlens_q = attn_metadata.query_start_loc
            seqused_k = attn_metadata.seq_lens
            max_seqlen_q = attn_metadata.max_query_len
            max_seqlen_k = attn_metadata.max_seq_len
            block_table = attn_metadata.block_table
            scheduler_metadata = attn_metadata.scheduler_metadata

            descale_shape = (cu_seqlens_q.shape[0] - 1, self.num_kv_heads)

            if self.dcp_world_size > 1:
                self._forward_with_dcp(
                    query[:num_actual_tokens],
                    key[:num_actual_tokens],
                    value[:num_actual_tokens],
                    key_cache,
                    value_cache,
                    output[:num_actual_tokens],
                    attn_metadata,
                    q_descale=layer._q_scale.expand(descale_shape),
                    k_descale=layer._k_scale.expand(descale_shape),
                    v_descale=layer._v_scale.expand(descale_shape),
                )
                self._dbg_dump_output(output, attn_metadata)
                return output
            elif (
                getattr(attn_metadata, "pcp_kv_restore_idx", None) is not None
                and self.pcp_world_size > 1
            ):
                import os as _os_layout_d
                _pcp_layout_d = _os_layout_d.environ.get(
                    "SAGE_PCP_LAYOUT", "interleaved"
                )
                if _pcp_layout_d == "dcs" and not getattr(
                    attn_metadata, "pcp_replicated", False
                ):
                    # DCS-aligned layout: zigzag ring attention against the
                    # rank's local K/V (no gather). Matches the cache layout
                    # written by the DCS branch at line ~688.
                    self._forward_pcp_ring(
                        query[:num_actual_tokens],
                        output[:num_actual_tokens],
                        key_cache,
                        value_cache,
                        attn_metadata,
                    )
                    self._dbg_dump_output(output, attn_metadata)
                    return output
                # PCP sharded storage: each rank holds 1/P of K/V (interleaved
                # per-token). Run FA varlen with K/V gathered across ranks
                # and split per DualChunkSwap chunk for correct causal masking.
                self._forward_pcp_sharded(
                    query[:num_actual_tokens],
                    output[:num_actual_tokens],
                    key_cache,
                    value_cache,
                    attn_metadata,
                )
                self._dbg_dump_output(output, attn_metadata)
                return output
            else:
                # SAGE FA2 mixed-batch split: dispatch the decode rows
                # (reordered first) as their own max_seqlen_q==1 call so FA2
                # applies split-KV/packed-GQA to long-context decodes, then
                # the prefill rows as a second call. Fields are only non-zero
                # when SAGE_FA2_SPLIT_MIXED=1 and the batch is genuinely
                # mixed (see build()).
                nd = attn_metadata.num_decodes
                ndt = attn_metadata.num_decode_tokens
                if nd > 0 and 0 < ndt < num_actual_tokens:
                    dec_descale = (nd, self.num_kv_heads)
                    flash_attn_varlen_func(
                        q=query[:ndt],
                        k=key_cache,
                        v=value_cache,
                        out=output[:ndt],
                        cu_seqlens_q=cu_seqlens_q[: nd + 1],
                        max_seqlen_q=1,
                        seqused_k=seqused_k[:nd],
                        max_seqlen_k=max_seqlen_k,
                        softmax_scale=self.scale,
                        causal=attn_metadata.causal,
                        alibi_slopes=self.alibi_slopes,
                        window_size=self.sliding_window,
                        block_table=block_table[:nd],
                        softcap=self.logits_soft_cap,
                        scheduler_metadata=None,
                        fa_version=self.vllm_flash_attn_version,
                        q_descale=layer._q_scale.expand(dec_descale),
                        k_descale=layer._k_scale.expand(dec_descale),
                        v_descale=layer._v_scale.expand(dec_descale),
                        num_splits=attn_metadata.max_num_splits,
                        s_aux=self.sinks,
                    )
                    pf_cu = attn_metadata.prefill_query_start_loc
                    pf_descale = (pf_cu.shape[0] - 1, self.num_kv_heads)
                    flash_attn_varlen_func(
                        q=query[ndt:num_actual_tokens],
                        k=key_cache,
                        v=value_cache,
                        out=output[ndt:num_actual_tokens],
                        cu_seqlens_q=pf_cu,
                        max_seqlen_q=max_seqlen_q,
                        seqused_k=seqused_k[nd:],
                        max_seqlen_k=max_seqlen_k,
                        softmax_scale=self.scale,
                        causal=attn_metadata.causal,
                        alibi_slopes=self.alibi_slopes,
                        window_size=self.sliding_window,
                        block_table=block_table[nd:],
                        softcap=self.logits_soft_cap,
                        scheduler_metadata=None,
                        fa_version=self.vllm_flash_attn_version,
                        q_descale=layer._q_scale.expand(pf_descale),
                        k_descale=layer._k_scale.expand(pf_descale),
                        v_descale=layer._v_scale.expand(pf_descale),
                        num_splits=attn_metadata.max_num_splits,
                        s_aux=self.sinks,
                    )
                    self._dbg_dump_output(output, attn_metadata)
                    return output
                decode_query = query[:num_actual_tokens]
                decode_output = output[:num_actual_tokens]
                flash_attn_varlen_func(
                    q=decode_query,
                    k=key_cache,
                    v=value_cache,
                    out=decode_output,
                    cu_seqlens_q=cu_seqlens_q,
                    max_seqlen_q=max_seqlen_q,
                    seqused_k=seqused_k,
                    max_seqlen_k=max_seqlen_k,
                    softmax_scale=self.scale,
                    causal=attn_metadata.causal,
                    alibi_slopes=self.alibi_slopes,
                    window_size=self.sliding_window,
                    block_table=block_table,
                    softcap=self.logits_soft_cap,
                    scheduler_metadata=scheduler_metadata,
                    fa_version=self.vllm_flash_attn_version,
                    q_descale=layer._q_scale.expand(descale_shape),
                    k_descale=layer._k_scale.expand(descale_shape),
                    v_descale=layer._v_scale.expand(descale_shape),
                    num_splits=attn_metadata.max_num_splits,
                    s_aux=self.sinks,
                )
                self._dbg_dump_output(output, attn_metadata)
                return output

        # Cascade attention (rare case).
        cascade_attention(
            output[:num_actual_tokens],
            query[:num_actual_tokens],
            key_cache,
            value_cache,
            cu_query_lens=attn_metadata.query_start_loc,
            max_query_len=attn_metadata.max_query_len,
            cu_prefix_query_lens=attn_metadata.cu_prefix_query_lens,
            prefix_kv_lens=attn_metadata.prefix_kv_lens,
            suffix_kv_lens=attn_metadata.suffix_kv_lens,
            max_kv_len=attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            alibi_slopes=self.alibi_slopes,
            sliding_window=self.sliding_window,
            logits_soft_cap=self.logits_soft_cap,
            block_table=attn_metadata.block_table,
            common_prefix_len=attn_metadata.common_prefix_len,
            max_num_splits=attn_metadata.max_num_splits,
            fa_version=self.vllm_flash_attn_version,
            prefix_scheduler_metadata=attn_metadata.prefix_scheduler_metadata,
            suffix_scheduler_metadata=attn_metadata.scheduler_metadata,
            q_descale=layer._q_scale,
            k_descale=layer._k_scale,
            v_descale=layer._v_scale,
            s_aux=self.sinks,
        )
        return output

    # ----------------------------------------------------------------
    # SAGE_PCP_LAYOUT=dcs: per-rank cumulative-offset tracker.
    #
    # vLLM's multimodal scheduler does not produce uniform step sizes
    # (vision-embedding boundaries split chunked-prefill steps), so we
    # cannot derive each rank's prior cache size from step_start and a
    # uniform step assumption. Track per-rank prior sizes explicitly:
    # one class-level state shared across all FlashAttentionImpl
    # instances (every attention layer sees the same step sequence).
    # Reset to zeros when step_start drops back to 0 (new request).
    # ----------------------------------------------------------------
    _dcs_prior_size_per_rank: ClassVar[list[int] | None] = None
    _dcs_last_step_start: ClassVar[int] = -1
    _dcs_pending_per_rank_sizes: ClassVar[list[int] | None] = None

    # ----------------------------------------------------------------
    # Debug-only layer/step dump (SAGE_PCP_DEBUG_DUMP=1).
    # Counts forward() calls per step so two parallel runs (DCS vs
    # interleaved) can be diffed call-for-call.
    # ----------------------------------------------------------------
    _dbg_call_count: ClassVar[int] = 0
    _dbg_dump_last_step_start: ClassVar[int] = -2

    @classmethod
    def _dbg_dump_output(
        cls, output: torch.Tensor, attn_metadata
    ) -> None:
        import os as _dbg_os
        if _dbg_os.environ.get("SAGE_PCP_DEBUG_DUMP", "0") != "1":
            return
        try:
            from vllm.distributed.parallel_state import get_pcp_group
            R = get_pcp_group().rank_in_group
        except Exception:
            R = -1
        import sys
        step_start = int(getattr(attn_metadata, "pcp_step_start", -1))
        n_actual = int(attn_metadata.num_actual_tokens)
        if step_start != cls._dbg_dump_last_step_start:
            cls._dbg_call_count = 0
            cls._dbg_dump_last_step_start = step_start
        call = cls._dbg_call_count
        cls._dbg_call_count += 1
        out_view = output[:n_actual]
        # Norm + a small fixed-position sample to differentiate
        # bf16 drift from real divergence.
        flat = out_view.float().flatten()
        n_el = flat.shape[0]
        norm = flat.norm().item()
        s = flat.sum().item()
        sample = flat[: min(4, n_el)].tolist() + (
            flat[n_el // 2 : n_el // 2 + 4].tolist()
            if n_el > 8 else []
        )
        sample_s = ",".join(f"{v:+.4f}" for v in sample)
        print(
            f"[DCS_DBG] R={R} step={step_start} call={call} n={n_actual} "
            f"norm={norm:.4f} sum={s:+.4f} sample=[{sample_s}]",
            file=sys.stderr, flush=True,
        )

    @classmethod
    def _dcs_track_step(
        cls,
        step_start: int,
        this_per_rank_sizes: list[int] | tuple[int, ...],
    ) -> list[int]:
        """Update the per-rank cumulative-offset tracker for a new
        attention call and return the current ``prior_size_per_rank``.

        Idempotent within a single step (called once per layer's
        forward; only the first call per step advances the tracker).
        """
        P = len(this_per_rank_sizes)
        if step_start == 0:
            # Either the very first step or a new request after some
            # earlier step_start > 0 from a previous request. Reset.
            cls._dcs_prior_size_per_rank = [0] * P
            cls._dcs_last_step_start = 0
            cls._dcs_pending_per_rank_sizes = list(this_per_rank_sizes)
        elif step_start != cls._dcs_last_step_start:
            # New step (any layer in the new step triggers this once).
            # Roll the pending sizes (from the just-completed step) into
            # the running cumulative total.
            assert cls._dcs_prior_size_per_rank is not None, (
                f"SAGE_PCP_LAYOUT=dcs tracker missing prior_size_per_rank "
                f"at step_start={step_start}; was the engine restarted "
                "mid-request?"
            )
            if cls._dcs_pending_per_rank_sizes is not None:
                for r in range(P):
                    cls._dcs_prior_size_per_rank[r] += (
                        cls._dcs_pending_per_rank_sizes[r]
                    )
            cls._dcs_last_step_start = step_start
            cls._dcs_pending_per_rank_sizes = list(this_per_rank_sizes)
        # Same step as last call: leave tracker unchanged.
        return list(cls._dcs_prior_size_per_rank)

    @staticmethod
    def _pcp_dcs_local_slots(
        block_table_row: torch.Tensor,
        block_size: int,
        n_local: int,
        base_offset: int = 0,
    ) -> torch.Tensor:
        """Rank-local slot_mapping under SAGE_PCP_LAYOUT=dcs.

        The rank's local cache holds, in order across steps, this rank's
        DCS chunk pair (head chunk R, tail chunk 2P-1-R) of every step
        packed contiguously. ``base_offset`` is the cumulative count of
        tokens written by all prior steps; the j-th token of THIS write
        (j in [0, n_local)) lands at local index base_offset + j and
        physical slot
            block_table_row[(base_offset+j) // block_size] * block_size
                + ((base_offset+j) % block_size).
        """
        device = block_table_row.device
        j = torch.arange(n_local, device=device, dtype=torch.int64)
        idx = j + base_offset
        block_idx = idx // block_size
        in_block = idx % block_size
        return (
            block_table_row[block_idx].to(torch.int64) * block_size + in_block
        )

    def _forward_pcp_ring(
        self,
        query: torch.Tensor,
        output: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        attn_metadata: "FlashAttentionMetadata",
    ) -> torch.Tensor:
        """Zigzag ring attention for PCP under ``SAGE_PCP_LAYOUT=dcs``.

        Generalized port of ``zigzag_ring_flash_attn_varlen_forward`` from
        zhuzilin/ring-flash-attention, extended for chunked-prefill resume
        (``step_start > 0``). Uses ``merge_attn_states`` for the LSE merge
        (same primitive vLLM's decode CP path ``_forward_with_dcp`` uses).

        References:
          * Liu, Zaharia, Abbeel. "Ring Attention with Blockwise
            Transformers for Near-Infinite Context." 2023. arXiv:2310.01889.
          * zhuzilin/ring-flash-attention --
            ``ring_flash_attn/zigzag_ring_flash_attn_varlen.py``.
          * NVIDIA TransformerEngine --
            ``transformer_engine/pytorch/attention/dot_product_attention/
            context_parallel.py`` (``flash_attn_p2p_communicate`` -- the
            production ring + zigzag analogue used by Megatron-LM CP).
          * vLLM internal: ``_forward_with_dcp`` (decode CP) and
            ``merge_attn_states`` (this file).

        Cache layout assumed (matches the DCS cache-write branch above):
            Rank R's local cache, in order, holds for each completed step
            (including this one) the rank's DCS pair
            ``[head_chunk_R; tail_chunk_(2P-1-R)]`` for that step. So the
            rank-local sequence is
              ``[step 0 head_R; step 0 tail_R; step 1 head_R; step 1 tail_R; ...]``.
            Q for this step is the rank's DCS pair of this step's tokens
            (already in ``[head; tail]`` order from the FFN).

        Per ring step r in [0, P), src = (R - r) % P:
            K_cur is src's full local cache:
              [src's prior K (across all prior steps);
               src's this-step head_src; src's this-step tail_src].
            Branches:
              r == 0  : full Q vs K_cur, causal=True (bottom-right handles
                        prior-attend-all + zigzag causal in one call).
              r <= R  : full Q vs K_cur[:prior_src + thisstep_head_src],
                        causal=False (src < R -- src's tail is past my Q).
              r >  R  : two sub-calls (src > R):
                        - q_head vs K_cur[:prior_src] (src's prior K only;
                          src's this-step chunks are past my head),
                        - q_tail vs K_cur (full; src's this-step pair is at
                          lower positions than my tail).
            Ring-pass K, V to next rank (overlapped via batch_isend_irecv).

        Chunked-prefill assumption: all PRIOR steps had the same step size,
        read from ``SAGE_PCP_UNIFORM_STEP`` (or ``VIDEO_MM_MAX_BATCH``,
        default 16384). The CURRENT step's size can be smaller (the usual
        partial last step). Mixed prior step sizes are not supported here;
        for those, leave ``SAGE_PCP_LAYOUT`` unset to use the interleaved
        gather path.
        """
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_pcp_group

        pcp_group = get_pcp_group()
        P = self.pcp_world_size
        R = pcp_group.rank_in_group
        device = query.device
        step_start = int(getattr(attn_metadata, "pcp_step_start", 0))
        per_rank_sizes = attn_metadata.pcp_per_rank_sizes
        step_total = int(sum(per_rank_sizes))

        # --- 1. Per-rank DCS chunk sizes for THIS step. ---
        num_chunks = 2 * P
        base_cs = step_total // num_chunks
        rem = step_total % num_chunks
        thisstep_chunk_sizes = [
            base_cs + (1 if i < rem else 0) for i in range(num_chunks)
        ]
        thisstep_size_per_rank = [
            thisstep_chunk_sizes[r] + thisstep_chunk_sizes[2 * P - 1 - r]
            for r in range(P)
        ]
        my_head_size = thisstep_chunk_sizes[R]
        my_tail_size = thisstep_chunk_sizes[2 * P - 1 - R]
        assert (
            my_head_size + my_tail_size == int(per_rank_sizes[R])
        ), (
            f"per_rank_sizes[{R}]={per_rank_sizes[R]} but DCS head+tail="
            f"{my_head_size + my_tail_size}; per_rank_sizes must come "
            "from the same DCS split"
        )

        # --- 2. Per-rank prior-K, V sizes from the cross-step tracker. ---
        # See FlashAttentionImpl._dcs_track_step: shared across layers,
        # reset on step_start == 0. We avoid the uniform-step assumption
        # because vLLM's multimodal scheduler emits non-uniform step
        # sizes (vision-embed boundaries split chunked-prefill steps).
        prior_size_per_rank = self._dcs_track_step(
            step_start, per_rank_sizes
        )

        total_size_per_rank = [
            prior_size_per_rank[r] + thisstep_size_per_rank[r]
            for r in range(P)
        ]
        n_local_total = total_size_per_rank[R]

        # --- 3. Read rank's full local K, V from cache. ---
        block_size = key_cache.shape[1]
        local_slots = self._pcp_dcs_local_slots(
            attn_metadata.block_table[0], block_size, n_local_total,
        )
        kc_flat = key_cache.flatten(0, 1)
        vc_flat = value_cache.flatten(0, 1)
        local_k = kc_flat[local_slots].contiguous()
        local_v = vc_flat[local_slots].contiguous()

        # --- 4. Accumulators for this step's Q output (head + tail). ---
        # LSE is kept in FA's native [H, B] layout (same convention
        # merge_attn_states' Triton kernel indexes — see
        # vllm/attention/ops/triton_merge_attn_states.py).
        H = self.num_heads
        D = query.shape[-1]
        n_q = my_head_size + my_tail_size
        out = torch.zeros(
            (n_q, H, D), device=device, dtype=query.dtype
        )
        lse = torch.full(
            (H, n_q), float("-inf"), device=device, dtype=torch.float32
        )

        # --- 5. Ring loop.
        # Each round kicks off the NEXT round's K/V ring-pass via
        # `batch_isend_irecv` BEFORE calling the flash compute, then
        # blocks on `req.wait()` only AFTER the compute returns. On the
        # GPU, NCCL ops run on PyTorch's NCCL backend stream and the
        # flash kernel runs on the default compute stream — they
        # overlap naturally within a round on A100. PyTorch does not
        # expose NCCL's internal completion event, so cross-round
        # overlap (kicking off round r+1's comm while round r's
        # compute still runs) isn't reachable without bypassing the
        # PyTorch distributed wrapper.
        K_cur, V_cur = local_k, local_v
        send_dst = (R + 1) % P
        recv_src = (R - 1) % P
        p2p_dst = pcp_group.ranks[send_dst]
        p2p_src = pcp_group.ranks[recv_src]

        for r in range(P):
            src = (R - r) % P

            reqs = None
            if r + 1 != P:
                next_src = (R - r - 1) % P
                next_size = total_size_per_rank[next_src]
                K_next = torch.empty(
                    (next_size, K_cur.shape[1], K_cur.shape[2]),
                    device=device, dtype=K_cur.dtype,
                )
                V_next = torch.empty_like(K_next)
                ops = [
                    dist.P2POp(
                        dist.isend, K_cur.contiguous(), p2p_dst,
                        group=pcp_group.device_group,
                    ),
                    dist.P2POp(
                        dist.isend, V_cur.contiguous(), p2p_dst,
                        group=pcp_group.device_group,
                    ),
                    dist.P2POp(
                        dist.irecv, K_next, p2p_src,
                        group=pcp_group.device_group,
                    ),
                    dist.P2POp(
                        dist.irecv, V_next, p2p_src,
                        group=pcp_group.device_group,
                    ),
                ]
                reqs = dist.batch_isend_irecv(ops)

            self._pcp_ring_step(
                r, R, P,
                query, my_head_size, my_tail_size,
                K_cur, V_cur,
                prior_K_size_src=prior_size_per_rank[src],
                thisstep_head_src=thisstep_chunk_sizes[src],
                thisstep_tail_src=thisstep_chunk_sizes[2 * P - 1 - src],
                out=out, lse=lse, device=device,
            )

            if reqs is not None:
                for req in reqs:
                    req.wait()
                K_cur, V_cur = K_next, V_next

        output.copy_(out)
        return output

    def _pcp_ring_step(
        self,
        r: int,
        R: int,
        P: int,
        query: torch.Tensor,
        my_head_size: int,
        my_tail_size: int,
        K_cur: torch.Tensor,
        V_cur: torch.Tensor,
        prior_K_size_src: int,
        thisstep_head_src: int,
        thisstep_tail_src: int,
        out: torch.Tensor,
        lse: torch.Tensor,
        device: torch.device,
    ) -> None:
        """Per ring step under DCS layout (handles step_start==0 and >0).

        ``K_cur`` layout (src's full local cache):
          ``[src's prior K (all prior steps); this-step head_src;
            this-step tail_src]``.

        Branches:
          r == 0 : full Q vs full K_cur, causal=True.
                   Bottom-right causal with seqlen_k > seqlen_q correctly
                   gives every Q full attendance to prior K + the zigzag
                   causal mask within this step (see paper notes in the
                   docstring of ``_forward_pcp_ring``).
          r <= R : full Q vs K_cur[:prior_src + this-step head_src],
                   causal=False (src < R: src's tail-of-this-step is past
                   my Q positions; everything else is at lower positions).
          r >  R : two sub-calls (src > R):
                     - q_head vs K_cur[:prior_src] (src's prior K only;
                       src's this-step chunks are at higher positions
                       than my q_head),
                     - q_tail vs K_cur (full; src's this-step head_src
                       and tail_src are both at lower positions than my
                       q_tail).
        """
        q_head_slice = slice(0, my_head_size)
        q_tail_slice = slice(my_head_size, my_head_size + my_tail_size)

        if r == 0:
            self._pcp_flash_and_merge(
                query, K_cur, V_cur, causal=True,
                tgt_slice=slice(0, my_head_size + my_tail_size),
                out=out, lse=lse, device=device,
            )
        elif r <= R:
            n_k = prior_K_size_src + thisstep_head_src
            self._pcp_flash_and_merge(
                query, K_cur[:n_k], V_cur[:n_k], causal=False,
                tgt_slice=slice(0, my_head_size + my_tail_size),
                out=out, lse=lse, device=device,
            )
        else:
            # Sub-call 1: q_head vs src's prior K only.
            if prior_K_size_src > 0 and my_head_size > 0:
                self._pcp_flash_and_merge(
                    query[q_head_slice],
                    K_cur[:prior_K_size_src],
                    V_cur[:prior_K_size_src],
                    causal=False,
                    tgt_slice=q_head_slice,
                    out=out, lse=lse, device=device,
                )
            # Sub-call 2: q_tail vs full K_cur.
            if my_tail_size > 0:
                self._pcp_flash_and_merge(
                    query[q_tail_slice],
                    K_cur, V_cur, causal=False,
                    tgt_slice=q_tail_slice,
                    out=out, lse=lse, device=device,
                )

    def _pcp_flash_and_merge(
        self,
        q_use: torch.Tensor,
        K_use: torch.Tensor,
        V_use: torch.Tensor,
        causal: bool,
        tgt_slice: slice,
        out: torch.Tensor,
        lse: torch.Tensor,
        device: torch.device,
    ) -> None:
        """One FA varlen call + LSE merge into (out, lse) at tgt_slice.

        ``out`` is [B, H, D]; ``lse`` is [H, B] (FA's native + the layout
        the merge_attn_states kernel actually indexes). ``tgt_slice``
        selects along the B (token) dimension of both.
        """
        n_q = q_use.shape[0]
        n_k = K_use.shape[0]
        if n_q == 0 or n_k == 0:
            return

        cu_q = torch.tensor([0, n_q], dtype=torch.int32, device=device)
        cu_k = torch.tensor([0, n_k], dtype=torch.int32, device=device)

        block_out, block_lse = flash_attn_varlen_func(
            q=q_use,
            k=K_use,
            v=V_use,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=n_q,
            max_seqlen_k=n_k,
            softmax_scale=self.scale,
            causal=causal,
            window_size=self.sliding_window,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=self.vllm_flash_attn_version,
            s_aux=self.sinks,
        )
        # block_lse from FA is already [H, B] -- the layout
        # merge_attn_states' kernel expects. Do NOT transpose.

        if torch.isinf(lse[:, tgt_slice]).all():
            out[tgt_slice].copy_(block_out)
            lse[:, tgt_slice].copy_(block_lse)
            return

        merged_out = torch.empty_like(out[tgt_slice])
        merged_lse = torch.empty_like(lse[:, tgt_slice])
        merge_attn_states(
            merged_out,
            out[tgt_slice].contiguous(),
            lse[:, tgt_slice].contiguous(),
            block_out,
            block_lse,
            output_lse=merged_lse,
        )
        out[tgt_slice].copy_(merged_out)
        lse[:, tgt_slice].copy_(merged_lse)

    def _forward_pcp_sharded(
        self,
        query: torch.Tensor,
        output: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        attn_metadata: "FlashAttentionMetadata",
    ) -> torch.Tensor:
        """FA forward for sharded PCP storage.

        Each rank holds 1/P of K/V (interleaved per-token storage:
        position p is stored on rank (p // interleave) % P). To compute
        attention this rank's Q (DualChunkSwap chunks: head + tail) must
        see the full sequence K/V up to its causal end. We:

        1. Read this rank's local cache K/V for positions in [0, step_end)
           that it owns.
        2. All-gather across the PCP group to materialize full K/V on
           every rank (transient ~1 GB at 246K, freed after the layer).
        3. Run FA varlen with one "request" per DualChunkSwap chunk
           (head chunk K-len = chunk_R_end_global; tail chunk K-len =
           chunk_2P-1-R_end_global). FA's causal mask aligned to the
           bottom-right handles K_len > Q_len correctly so each chunk
           attends to exactly its prefix.

        Assumptions (TODO: relax these later):
        - dcp_world_size == 1 (PCP-only).
        - interleave == 1.
        - Single physical request in the batch (uses block_table row 0).
        """
        import numpy as np
        from vllm.distributed.parallel_state import get_pcp_group

        pcp_group = get_pcp_group()
        P = self.pcp_world_size
        R = pcp_group.rank_in_group
        step_start = int(attn_metadata.pcp_step_start)
        per_rank_sizes = attn_metadata.pcp_per_rank_sizes
        step_total = int(sum(per_rank_sizes))
        step_end_global = step_start + step_total
        device = query.device

        # 1-2-5. Gather indices (owned-slot read indices, per-rank gather
        # counts, and the rank-major->global reorder index) depend ONLY on
        # (step_end_global, block_table, P, R, block_size) — all invariant
        # across the model's layers within a prefill step. They were being
        # rebuilt from numpy EVERY layer, including a block_table[0].cpu()
        # device sync that serialized the per-layer pipeline (no overlap).
        # Cache them on the per-step attn_metadata object so the numpy work +
        # the .cpu() sync run ONCE per step instead of num_layers times. The
        # K/V all-gather + the gather-index reads still run every layer (the
        # K/V values differ per layer); only the *index construction* is hoisted.
        interleave = 1  # default; for non-default, plumb through attn_metadata
        block_size = key_cache.shape[1]
        _idx_cache = getattr(attn_metadata, "_pcp_sharded_idx_cache", None)
        if (
            _idx_cache is not None
            and _idx_cache[0] == step_end_global
            and _idx_cache[1] == block_size
        ):
            slots, counts_per_rank, restore_idx = (
                _idx_cache[2], _idx_cache[3], _idx_cache[4],
            )
        else:
            virtual_block_size = block_size * P
            all_pos_np = np.arange(step_end_global, dtype=np.int64)
            owned_mask_np = (all_pos_np // interleave) % P == R
            owned_pos_np = all_pos_np[owned_mask_np]
            # Slot index for each owned position via block_table.
            block_idx_np = owned_pos_np // virtual_block_size
            vbo_np = owned_pos_np % virtual_block_size
            local_offset_np = (
                vbo_np // (P * interleave) * interleave + vbo_np % interleave
            )
            # block_table row 0 (head/tail virtual reqs share the row).
            bt_np = attn_metadata.block_table[0].cpu().numpy()
            block_numbers_np = bt_np[block_idx_np]
            slots_np = (
                block_numbers_np * block_size + local_offset_np
            ).astype(np.int64)
            slots = torch.from_numpy(slots_np).to(device, non_blocking=True)
            counts_per_rank = [
                int(np.sum((all_pos_np // interleave) % P == r))
                for r in range(P)
            ]
            rank_base = np.cumsum(np.concatenate([[0], counts_per_rank[:-1]]))
            restore_np = np.empty(step_end_global, dtype=np.int64)
            for r in range(P):
                pos_r_np = np.arange(r, step_end_global, P)
                restore_np[pos_r_np] = rank_base[r] + np.arange(len(pos_r_np))
            restore_idx = torch.from_numpy(restore_np).to(
                device, non_blocking=True
            )
            try:
                attn_metadata._pcp_sharded_idx_cache = (
                    step_end_global, block_size,
                    slots, counts_per_rank, restore_idx,
                )
            except Exception:
                pass

        # Reuse the cache-write's gathered full-N K/V (global order) if present:
        # the cache-write already all-gathered this step's K/V, so re-reading the
        # sharded cache and gathering AGAIN is redundant. Valid only when
        # step_start==0 (this step IS the full prefix [0, step_end) — true for
        # SAGE's independent chunk prefills); incremental/baseline reads+gathers.
        import os as _os_rg
        _reuse_kv = None
        if step_start == 0 and _os_rg.environ.get(
            "SAGE_PCP_REUSE_GATHER", "1"
        ) == "1":
            _reuse_kv = getattr(attn_metadata, "_pcp_cachewrite_kv", None)
        if _reuse_kv is not None:
            full_k, full_v = _reuse_kv
            attn_metadata._pcp_cachewrite_kv = None  # consume (per layer)
        else:
            # 3. Read local K/V from cache (per layer — values differ).
            kc_flat = key_cache.flatten(0, 1)
            vc_flat = value_cache.flatten(0, 1)
            local_k = kc_flat[slots]
            local_v = vc_flat[slots]

            # 4. All-gather K/V across PCP ranks (per layer).
            import os as _os_t
            _t_on = _os_t.environ.get("SAGE_PCP_TIMING", "0") == "1"
            if _t_on:
                _ev0 = torch.cuda.Event(enable_timing=True)
                _ev1 = torch.cuda.Event(enable_timing=True)
                _ev0.record()
            if any(c != counts_per_rank[0] for c in counts_per_rank):
                gathered_k = pcp_group.all_gatherv(
                    local_k, dim=0, sizes=counts_per_rank
                )
                gathered_v = pcp_group.all_gatherv(
                    local_v, dim=0, sizes=counts_per_rank
                )
            else:
                gathered_k = pcp_group.all_gather(local_k, dim=0)
                gathered_v = pcp_group.all_gather(local_v, dim=0)
            if _t_on:
                _ev1.record()
                _ev1.synchronize()
                logger.warning(
                    "[PCP_GATHER_MS] tag=prefill k_end=%d ms=%.3f",
                    step_end_global, _ev0.elapsed_time(_ev1),
                )

            # 5. Reorder gathered K/V to global position order (per layer).
            full_k = gathered_k[restore_idx]
            full_v = gathered_v[restore_idx]

        # Replicated case: single FA varlen request, Q is the full step.
        if getattr(attn_metadata, "pcp_replicated", False):
            q_len = query.shape[0]
            k_end = step_end_global
            cu_seqlens_q = torch.tensor(
                [0, q_len], dtype=torch.int32, device=device
            )
            cu_seqlens_k = torch.tensor(
                [0, k_end], dtype=torch.int32, device=device
            )
            out = flash_attn_varlen_func(
                q=query,
                k=full_k[:k_end],
                v=full_v[:k_end],
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=q_len,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_k=k_end,
                softmax_scale=self.scale,
                causal=True,
                window_size=self.sliding_window,
                softcap=self.logits_soft_cap,
                fa_version=self.vllm_flash_attn_version,
                s_aux=self.sinks,
            )
            output.copy_(out)
            return output

        # 6. Build per-chunk FA varlen requests (DualChunkSwap case).
        num_chunks = 2 * P
        base_cs = step_total // num_chunks
        rem = step_total % num_chunks
        chunk_sizes = [
            base_cs + (1 if i < rem else 0) for i in range(num_chunks)
        ]
        chunk_starts_in_step = np.cumsum([0] + chunk_sizes)
        head_chunk_idx = R
        tail_chunk_idx = 2 * P - 1 - R
        head_size = int(chunk_sizes[head_chunk_idx])
        tail_size = int(chunk_sizes[tail_chunk_idx])

        # Some ranks may have 0 Q tokens (e.g. decode of 1 token only
        # lands on chunk 0 / rank 0). They still participate in the
        # K/V all-gather above (so other ranks see their cache), but
        # skip the FA call entirely.
        if head_size + tail_size == 0:
            return output

        head_k_end_g = int(
            step_start + chunk_starts_in_step[head_chunk_idx + 1]
        )
        tail_k_end_g = int(
            step_start + chunk_starts_in_step[tail_chunk_idx + 1]
        )

        # Build batch: include only chunks that have Q tokens (otherwise
        # FA varlen rejects 0-length requests).
        reqs_q = []
        reqs_k_end = []
        if head_size > 0:
            reqs_q.append(query[:head_size])
            reqs_k_end.append(head_k_end_g)
        if tail_size > 0:
            reqs_q.append(query[head_size : head_size + tail_size])
            reqs_k_end.append(tail_k_end_g)

        q_batch = torch.cat(reqs_q, dim=0)
        k_batch = torch.cat(
            [full_k[:end] for end in reqs_k_end], dim=0
        )
        v_batch = torch.cat(
            [full_v[:end] for end in reqs_k_end], dim=0
        )

        # cu_seqlens_q / cu_seqlens_k
        q_cum = [0]
        k_cum = [0]
        for q_t, k_end in zip(reqs_q, reqs_k_end):
            q_cum.append(q_cum[-1] + q_t.shape[0])
            k_cum.append(k_cum[-1] + k_end)
        cu_seqlens_q = torch.tensor(q_cum, dtype=torch.int32, device=device)
        cu_seqlens_k = torch.tensor(k_cum, dtype=torch.int32, device=device)
        max_q = max(q_t.shape[0] for q_t in reqs_q)
        max_k = max(reqs_k_end)

        out = flash_attn_varlen_func(
            q=q_batch,
            k=k_batch,
            v=v_batch,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_k=max_k,
            softmax_scale=self.scale,
            causal=True,
            window_size=self.sliding_window,
            softcap=self.logits_soft_cap,
            fa_version=self.vllm_flash_attn_version,
            s_aux=self.sinks,
        )
        output.copy_(out)
        return output

    def _forward_with_dcp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        q_descale: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cu_seqlens_q = attn_metadata.query_start_loc
        max_seqlen_q = attn_metadata.max_query_len
        block_table = attn_metadata.block_table

        query = query.contiguous()
        query_across_dcp = get_dcp_group().all_gather(query, dim=1)
        context_attn_out, context_lse = flash_attn_varlen_func(
            q=query_across_dcp,
            k=key_cache,
            v=value_cache,
            out=None,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=attn_metadata.dcp_context_kv_lens,
            max_seqlen_k=attn_metadata.max_dcp_context_kv_len,
            softmax_scale=self.scale,
            causal=False,
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            block_table=block_table,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            scheduler_metadata=attn_metadata.scheduler_metadata,
            fa_version=self.vllm_flash_attn_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        # FA returns LSE in shape [ H, B ] but cp_lse_ag_out_rs wants [ B, H ]
        context_attn_out_cor, context_lse_cor = cp_lse_ag_out_rs(
            context_attn_out,
            context_lse.transpose(0, 1),
            get_dcp_group(),
            return_lse=True,
        )
        context_lse_cor = context_lse_cor.transpose(0, 1).contiguous()

        query_attn_out, query_lse = flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=None,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_k=max_seqlen_q,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=self.vllm_flash_attn_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        assert context_attn_out_cor.shape == query_attn_out.shape
        assert context_lse_cor.shape == query_lse.shape
        merge_attn_states(
            output,
            context_attn_out_cor,
            context_lse_cor,
            query_attn_out,
            query_lse,
        )

    def _forward_with_pcp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
    ) -> None:
        """Prefill-context-parallel forward via all-gathered Q/K/V.

        Design: each rank holds a DualChunkSwap shard of Q (and computed
        the matching K, V from local input). We all-gather Q, K, V
        across the PCP group, reorder into global token order via
        attn_metadata.pcp_kv_restore_idx, and run FA in direct-tensor
        mode against the full sequence.

        For chunked prefill: when attn_metadata.pcp_step_start > 0,
        prior tokens have been written to the paged KV cache by previous
        steps (each rank wrote only its 1/N owned positions under
        interleaved layout). We read those owned positions from the
        local cache, all-gather across PCP, interleave back to global
        position order, and concatenate with this step's K/V so FA sees
        the full sequence [0..step_start + this_step) on the K side.

        Memory cost: each rank materializes the full sequence's Q, K, V
        for the duration of the attention compute (P x rank-local
        memory). Compute cost: each rank performs the full attention
        redundantly (no compute parallelism). This is a correctness-
        first implementation; ring-attention / LSE-merge would be the
        performance follow-up.
        """
        from vllm.distributed.parallel_state import get_pcp_group

        pcp_group = get_pcp_group()
        kv_restore_idx = attn_metadata.pcp_kv_restore_idx
        step_start = int(getattr(attn_metadata, "pcp_step_start", 0))

        # All-gather Q, K, V across PCP. Each rank contributes its
        # local DualChunkSwap shard. After gather we have a tensor of
        # shape [pcp_world_size * local_tokens, ...]; reorder via
        # restore_idx gives [global_tokens, ...] in position order.
        q_full = pcp_group.all_gather(query.contiguous(), dim=0)
        k_full = pcp_group.all_gather(key.contiguous(), dim=0)
        v_full = pcp_group.all_gather(value.contiguous(), dim=0)

        import os as _os
        _dbg = bool(_os.environ.get("PCP_DEBUG"))
        if _dbg and not hasattr(FlashAttentionImpl, "_pcp_pcp_seen"):
            FlashAttentionImpl._pcp_pcp_seen = 0
        if _dbg and FlashAttentionImpl._pcp_pcp_seen < 1:
            FlashAttentionImpl._pcp_pcp_seen += 1
            logger.warning(
                "PCP_DBG[gathered raw] q_full_shape=%s q_full_sum=%.4f "
                "q_full_first=%.4f k_full_sum=%.4f v_full_sum=%.4f",
                tuple(q_full.shape),
                q_full.float().sum().item(),
                q_full.float().flatten()[0].item(),
                k_full.float().sum().item(),
                v_full.float().sum().item(),
            )
            if kv_restore_idx is not None:
                logger.warning(
                    "PCP_DBG[restore_idx] shape=%s first16=%s last16=%s",
                    tuple(kv_restore_idx.shape),
                    kv_restore_idx[:16].cpu().tolist(),
                    kv_restore_idx[-16:].cpu().tolist(),
                )

        if kv_restore_idx is not None:
            q_full = q_full[kv_restore_idx]
            k_full = k_full[kv_restore_idx]
            v_full = v_full[kv_restore_idx]

        if _dbg and FlashAttentionImpl._pcp_pcp_seen == 1:
            FlashAttentionImpl._pcp_pcp_seen = 2
            logger.warning(
                "PCP_DBG[gathered restored] q_sum=%.4f q_first=%.4f "
                "k_sum=%.4f v_sum=%.4f",
                q_full.float().sum().item(),
                q_full.float().flatten()[0].item(),
                k_full.float().sum().item(),
                v_full.float().sum().item(),
            )

        # this_step_tokens = K/V we just gathered for this chunked-prefill
        # step. K_full / V_full are in global position order [step_start ..
        # step_start + this_step_tokens).
        this_step_tokens = q_full.shape[0]

        # Chunked prefill: if step_start > 0, read prior KV from the
        # local cache, all-gather across PCP, interleave back to global
        # position order, and prepend to k_full / v_full so FA sees the
        # full K/V [0..step_start + this_step).
        if step_start > 0:
            pcp_world_size = pcp_group.world_size
            pcp_rank_local = pcp_group.rank_in_group
            kernel_block_size = key_cache.shape[1]
            virtual_block_size = kernel_block_size * pcp_world_size

            # Prior positions owned by THIS rank under interleave_size=1
            # interleaved layout: positions p in [0..step_start) where
            # p % pcp_world_size == pcp_rank.
            owned_positions = torch.arange(
                pcp_rank_local,
                step_start,
                pcp_world_size,
                device=key_cache.device,
                dtype=torch.long,
            )

            # Slot for each owned position:
            #   slot = block_table[req][p // virtual_block_size] * kernel_block_size
            #          + ((p % virtual_block_size) // pcp_world_size)
            # batch=1 assumption: use block_table row 0.
            block_table_row = attn_metadata.block_table[0]
            block_idx = owned_positions // virtual_block_size
            block_ids = block_table_row[block_idx].to(torch.long)
            slot_within = (owned_positions % virtual_block_size) // pcp_world_size
            slots = block_ids * kernel_block_size + slot_within

            key_cache_flat = key_cache.flatten(0, 1)
            value_cache_flat = value_cache.flatten(0, 1)
            local_prior_k = key_cache_flat.index_select(0, slots)
            local_prior_v = value_cache_flat.index_select(0, slots)

            # All-gather: gathered[r * len + i] = rank r's i-th owned token.
            gathered_prior_k = pcp_group.all_gather(
                local_prior_k.contiguous(), dim=0
            )
            gathered_prior_v = pcp_group.all_gather(
                local_prior_v.contiguous(), dim=0
            )
            # Interleave: position 0 from r0, 1 from r1, ..., p_world from r0
            # again. Equivalent to view(world, len, ...).transpose(0,1).
            len_per_rank = local_prior_k.shape[0]
            tail_shape = gathered_prior_k.shape[1:]
            prior_k = (
                gathered_prior_k.view(
                    pcp_world_size, len_per_rank, *tail_shape
                )
                .transpose(0, 1)
                .contiguous()
                .view(-1, *tail_shape)
            )
            prior_v = (
                gathered_prior_v.view(
                    pcp_world_size, len_per_rank, *tail_shape
                )
                .transpose(0, 1)
                .contiguous()
                .view(-1, *tail_shape)
            )

            # If step_start is not a multiple of pcp_world_size, the
            # interleave produces step_start tokens correctly because each
            # rank has ceil(step_start / world) entries with the remainder
            # distributed; truncate to step_start to be safe.
            prior_k = prior_k[:step_start]
            prior_v = prior_v[:step_start]

            k_full = torch.cat([prior_k, k_full], dim=0)
            v_full = torch.cat([prior_v, v_full], dim=0)

        total_k_len = k_full.shape[0]
        # FA varlen call: Q is this step's gathered tokens (this_step_tokens),
        # K/V is prior + this step (total_k_len). Q is positioned as the
        # *suffix* of K, so FA's causal=True does the right masking
        # (Q[i] attends to K[0..step_start + i]).
        cu_seqlens_q = torch.tensor(
            [0, this_step_tokens],
            dtype=torch.int32,
            device=q_full.device,
        )
        cu_seqlens_k = torch.tensor(
            [0, total_k_len],
            dtype=torch.int32,
            device=q_full.device,
        )

        # Pre-allocate a buffer for the global output; FA writes in-place.
        global_output = torch.empty_like(q_full)

        flash_attn_varlen_func(
            q=q_full,
            k=k_full,
            v=v_full,
            out=global_output,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=this_step_tokens,
            max_seqlen_k=total_k_len,
            softmax_scale=self.scale,
            causal=True,
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            softcap=self.logits_soft_cap,
            fa_version=self.vllm_flash_attn_version,
            s_aux=self.sinks,
        )
        import os as _os
        if _os.environ.get("PCP_DEBUG") and not hasattr(
            FlashAttentionImpl, "_pcp_out_seen"
        ):
            FlashAttentionImpl._pcp_out_seen = True
            logger.warning(
                "PCP_DBG[FA out] global_output_sum=%.4f first=%.4f last=%.4f",
                global_output.float().sum().item(),
                global_output.float().flatten()[0].item(),
                global_output.float().flatten()[-1].item(),
            )
            _dump_dir = _os.environ.get("PCP_DUMP")
            if _dump_dir and pcp_group.rank_in_group == 0:
                _os.makedirs(_dump_dir, exist_ok=True)
                import torch as _torch
                _torch.save(
                    global_output.float().cpu(),
                    f"{_dump_dir}/fa_out_layer1.pt",
                )

        # Scatter global_output back to local Q positions. kv_restore_idx
        # maps gathered_buf_idx -> global_pos_idx. To go from
        # global_pos_idx -> gathered_buf_idx we need its inverse.
        # gathered_buf is [rank0_tokens, rank1_tokens, ...] of size
        # pcp_world_size * local_tokens. Our local slice is the
        # contiguous range [pcp_rank * local_tokens : (pcp_rank+1) *
        # local_tokens] in that buffer.
        from vllm.distributed.parallel_state import get_pcp_group as _gpg

        pcp_rank = _gpg().rank_in_group
        local_tokens = query.shape[0]
        # Compute inverse of restore_idx: for each gathered_buf index i,
        # invert[i] tells where i landed in global order. Then to get
        # local output, pick global_output positions where the inverse
        # falls in our rank's slice.
        # Simpler: just remap global_output back via the inverse perm.
        if kv_restore_idx is not None:
            inverse_idx = torch.empty_like(kv_restore_idx)
            inverse_idx[kv_restore_idx] = torch.arange(
                kv_restore_idx.numel(), device=kv_restore_idx.device
            )
            gathered_output = global_output[inverse_idx]
        else:
            gathered_output = global_output

        start = pcp_rank * local_tokens
        end = start + local_tokens
        output.copy_(gathered_output[start:end])

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        layer: torch.nn.Module,
    ) -> torch.Tensor:
        """Forward pass for encoder attention without KV cache.

        Args:
            query: shape = [num_encoder_tokens, num_heads, head_size]
            key: shape = [num_encoder_tokens, num_kv_heads, head_size]
            value: shape = [num_encoder_tokens, num_kv_heads, head_size]
            output: shape = [num_encoder_tokens, num_heads, head_size]
            attn_metadata: Encoder attention metadata
            layer: The attention layer
        """
        # For encoder attention, process FP8 quantization if needed
        if self.kv_cache_dtype.startswith("fp8"):
            raise NotImplementedError(
                "quantization is not supported for encoder attention"
            )

        # Use encoder-specific metadata for sequence information
        cu_seqlens_q = attn_metadata.query_start_loc
        cu_seqlens_k = attn_metadata.query_start_loc
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_query_len

        descale_shape = (
            cu_seqlens_q.shape[0] - 1,  # type: ignore[union-attr]
            self.num_kv_heads,
        )

        # Call flash attention directly on Q, K, V tensors
        flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=False,  # Encoder attention is bidirectional
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            softcap=self.logits_soft_cap,
            fa_version=self.vllm_flash_attn_version,
            q_descale=layer._q_scale.expand(descale_shape),
            k_descale=layer._k_scale.expand(descale_shape),
            v_descale=layer._v_scale.expand(descale_shape),
            num_splits=1 if self.batch_invariant_enabled else 0,
        )

        return output


def use_cascade_attention(
    common_prefix_len: int,
    query_lens: np.ndarray,
    num_query_heads: int,
    num_kv_heads: int,
    use_alibi: bool,
    use_sliding_window: bool,
    use_local_attention: bool,
    num_sms: int,
    dcp_world_size: int,
) -> bool:
    """Decide whether to use cascade attention.

    This function 1) checks whether cascade attention is supported with the
    given configuration, and 2) heuristically decides whether using cascade
    attention can improve performance.
    """
    # Too short common prefix. Probably not worth using cascade attention.
    # We use an arbitrary threshold of 256 tokens. TODO: Tune this threshold.
    # NOTE(woosuk): This is the common case. We should return False as soon as
    # possible to avoid any unnecessary computation.
    if common_prefix_len < 256:
        return False
    # Cascade attention is currently not supported with these variants.
    if use_alibi or use_sliding_window or use_local_attention:
        return False
    # Too few queries. Probably not worth using cascade attention.
    # We use an arbitrary threshold of 8 queries. TODO: Tune this threshold.
    num_reqs = len(query_lens)
    if num_reqs < 8:
        return False
    # disable cascade attention for DCP
    if dcp_world_size > 1:
        return False

    # Heuristics to decide whether using cascade attention is beneficial.
    # 1. When FlashDecoding is not used for normal attention, cascade attention
    #    is likely to be faster since it saves memory bandwidth.
    num_queries_per_kv = num_query_heads // num_kv_heads
    # The criteria for using FlashDecoding can be found in the following link:
    # https://github.com/vllm-project/flash-attention/blob/96266b1111111f3d11aabefaf3bacbab6a89d03c/csrc/flash_attn/flash_api.cpp#L535
    use_flash_decoding = (
        num_queries_per_kv > 1
        and not use_sliding_window
        and not use_alibi
        and np.all(query_lens == 1)
    )
    if not use_flash_decoding:
        # Use cascade attention.
        return True

    # 2. When FlashDecoding is used for normal attention, it is not clear
    #    whether cascade attention is beneficial, because FlashDecoding can
    #    launch more CTAs than cascade attention.
    #    We use a simple performance model to compare the two methods.
    #    NOTE(woosuk): The performance model is very rough and may not be
    #    accurate.
    num_tokens = num_reqs
    # NOTE(woosuk): These are default tile sizes. flash-attn might use
    # different tile sizes (e.g., 64 or 256) depending on the configuration.
    q_tile_size = 128
    kv_tile_size = 128
    num_prefix_tiles = cdiv(common_prefix_len, kv_tile_size)

    cascade_ctas = num_query_heads * cdiv(num_tokens, q_tile_size)
    cascade_waves = cdiv(cascade_ctas, num_sms)
    cascade_time = cascade_waves * num_prefix_tiles

    flash_decoding_ctas = (
        num_reqs * num_kv_heads * cdiv(num_queries_per_kv, q_tile_size)
    )
    flash_decoding_ctas *= num_prefix_tiles
    flash_decoding_time = cdiv(flash_decoding_ctas, num_sms)

    # Use cascade attention if it is faster than FlashDecoding.
    return cascade_time < flash_decoding_time


def cascade_attention(
    output: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cu_query_lens: torch.Tensor,
    max_query_len: int,
    cu_prefix_query_lens: torch.Tensor,
    prefix_kv_lens: torch.Tensor,
    suffix_kv_lens: torch.Tensor,
    max_kv_len: int,
    softmax_scale: float,
    alibi_slopes: torch.Tensor | None,
    sliding_window: tuple[int, int],
    logits_soft_cap: float,
    block_table: torch.Tensor,
    common_prefix_len: int,
    max_num_splits: int,
    fa_version: int,
    prefix_scheduler_metadata: torch.Tensor | None = None,
    suffix_scheduler_metadata: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    s_aux: torch.Tensor | None = None,
) -> torch.Tensor:
    assert alibi_slopes is None, "Cascade attention does not support ALiBi."
    # TODO: Support sliding window.
    assert sliding_window == (-1, -1), (
        "Cascade attention does not support sliding window."
    )

    num_tokens = query.shape[0]
    block_size = key_cache.shape[-3]
    assert common_prefix_len % block_size == 0
    num_common_kv_blocks = common_prefix_len // block_size
    assert num_common_kv_blocks > 0
    descale_shape = (cu_prefix_query_lens.shape[0] - 1, key_cache.shape[-2])

    # Process shared prefix.
    prefix_output, prefix_lse = flash_attn_varlen_func(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_prefix_query_lens,
        seqused_k=prefix_kv_lens,
        max_seqlen_q=num_tokens,
        max_seqlen_k=common_prefix_len,
        softmax_scale=softmax_scale,
        causal=False,
        window_size=sliding_window,
        block_table=block_table[:1],
        softcap=logits_soft_cap,
        return_softmax_lse=True,
        scheduler_metadata=prefix_scheduler_metadata,
        fa_version=fa_version,
        q_descale=q_descale.expand(descale_shape) if q_descale is not None else None,
        k_descale=k_descale.expand(descale_shape) if k_descale is not None else None,
        v_descale=v_descale.expand(descale_shape) if v_descale is not None else None,
        # s_aux is incorporated into prefix_lse inside the GPU kernel,
        # enabling its effect during the final attention merge.
        s_aux=s_aux,
        num_splits=1 if vllm_is_batch_invariant() else max_num_splits,
    )

    descale_shape = (cu_query_lens.shape[0] - 1, key_cache.shape[-2])

    # Process suffix per query.
    suffix_output, suffix_lse = flash_attn_varlen_func(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_query_lens,
        seqused_k=suffix_kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len - common_prefix_len,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=sliding_window,
        block_table=block_table[:, num_common_kv_blocks:],
        softcap=logits_soft_cap,
        return_softmax_lse=True,
        scheduler_metadata=suffix_scheduler_metadata,
        fa_version=fa_version,
        q_descale=q_descale.expand(descale_shape) if q_descale is not None else None,
        k_descale=k_descale.expand(descale_shape) if k_descale is not None else None,
        v_descale=v_descale.expand(descale_shape) if v_descale is not None else None,
        num_splits=1 if vllm_is_batch_invariant() else max_num_splits,
    )

    # Merge prefix and suffix outputs, and store the result in output.
    merge_attn_states(output, prefix_output, prefix_lse, suffix_output, suffix_lse)
