"""Curve-conditioned H3 image blocks and bounded inference operations."""

from typing import Union

import torch
from torch import Tensor

from infeream.module.denoisers.image_block import (
    AdaptiveModulation,
    BlockConfig,
    ImageTransformerBlock,
)


class _CurveModulation(AdaptiveModulation):
    def forward(self, time: Tensor) -> tuple[Tensor, ...]:
        # The pruned checkpoint fits the activated modulation as a function of time.
        table = self.linear(time.to(self.linear.weight.dtype))
        return table.reshape(-1, 6 * self.width).chunk(6, dim=-1)


def interpolate_adaln_curve(table: Tensor, timesteps: Tensor) -> Tensor:
    """Interpolate the released modulation curve at model times (1 - sigma)."""
    if table.ndim != 2 or table.size(0) < 2 or timesteps.ndim != 1:
        raise ValueError("Expected a two-dimensional curve and a vector of model times")
    position = timesteps.to(dtype=torch.float32, device=table.device).clamp(0, 1)
    position = position * (table.size(0) - 1)
    left = position.long().clamp(max=table.size(0) - 2)
    lower = table.index_select(0, left)
    upper = table.index_select(0, left + 1)
    return lower + (upper - lower) * (position - left).unsqueeze(1)


def validate_attention_query_rows(limit: int, dtype: torch.dtype) -> None:
    if type(limit) is not int or limit < 0:
        raise ValueError("Attention query row limit must be a nonnegative integer")
    if limit and dtype != torch.bfloat16:
        raise ValueError("Attention query row limiting requires BF16 DiT")


def empty_pruned_image_block(
    config: BlockConfig,
    *,
    device: Union[str, torch.device],
    dtype: torch.dtype,
    attention_query_rows: int = 0,
) -> ImageTransformerBlock:
    """Allocate the one dense destination for the pruned GGUF layer reader."""
    validate_attention_query_rows(attention_query_rows, dtype)
    with torch.device("meta"):
        block = ImageTransformerBlock(config)
        block.attn.reuse_bf16_rotary_scratch = True
        block.attn.attention_query_rows = attention_query_rows
        block.adaln_proj = _CurveModulation(config)
        block.to(dtype=dtype)
    block.to_empty(device=device)
    return block.eval()


@torch.inference_mode()
def run_pruned_block_chunked(
    block: ImageTransformerBlock,
    hidden: Tensor,
    time: Tensor,
    modulation_indices: Tensor,
    cos: Tensor,
    sin: Tensor,
    row_chunk: int,
) -> Tensor:
    """Bound row-local H3 modulation and FFN scratch while preserving global attention."""
    if row_chunk < 1:
        raise ValueError("Supply a positive block row chunk")
    shift, scale, gate, ff_shift, ff_scale, ff_gate = block.adaln_proj(time)
    output = chunked_modulated_attention(
        block, hidden, shift, scale, modulation_indices, cos, sin, row_chunk
    )
    return chunked_gated_ffn(
        block,
        hidden,
        output,
        gate,
        ff_shift,
        ff_scale,
        ff_gate,
        modulation_indices,
        row_chunk,
    )


def chunked_modulated_attention(
    block: ImageTransformerBlock,
    hidden: Tensor,
    shift: Tensor,
    scale: Tensor,
    modulation_indices: Tensor,
    cos: Tensor,
    sin: Tensor,
    row_chunk: int,
) -> Tensor:
    rows = hidden.size(1)
    normalized = torch.empty_like(hidden)
    for start in range(0, rows, row_chunk):
        span = slice(start, start + row_chunk)
        indices = modulation_indices[span]
        normalized[:, span].copy_(
            block.norm1(hidden[:, span]) * (1 + scale.index_select(0, indices))
            + shift.index_select(0, indices)
        )
    # Every query sees the complete text/image sequence.
    return block.attn(normalized, cos, sin)


def chunked_gated_ffn(
    block: ImageTransformerBlock,
    hidden: Tensor,
    output: Tensor,
    gate: Tensor,
    ff_shift: Tensor,
    ff_scale: Tensor,
    ff_gate: Tensor,
    modulation_indices: Tensor,
    row_chunk: int,
) -> Tensor:
    for start in range(0, hidden.size(1), row_chunk):
        span = slice(start, start + row_chunk)
        indices = modulation_indices[span]
        residual = torch.addcmul(
            hidden[:, span], gate.index_select(0, indices), output[:, span]
        )
        ffn_input = block.norm2(residual) * (
            1 + ff_scale.index_select(0, indices)
        ) + ff_shift.index_select(0, indices)
        ff_update = block.ff(ffn_input)
        del ffn_input
        # The attention output for these rows has had its final consumer.
        torch.addcmul(
            residual,
            ff_gate.index_select(0, indices),
            ff_update,
            out=output[:, span],
        )
        del residual, ff_update
    return output
