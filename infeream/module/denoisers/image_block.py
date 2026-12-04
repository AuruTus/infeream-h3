"""Local PyTorch implementation of the H3-Image DiT block with Diffusers weight names."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class BlockConfig:
    hidden_size: int = 64
    num_attention_heads: int = 4
    attention_head_dim: int = 16
    ffn_dim: int = 128
    time_embed_dim: int = 32
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    return _rotate(x, cos, sin, reuse_scratch=False)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor, *, reuse_scratch: bool) -> Tensor:
    width = cos.shape[-1]
    rotated, tail = x.split((width, x.shape[-1] - width), dim=-1)
    first, second = rotated.chunk(2, dim=-1)
    quarter_turn = torch.cat((-second, first), dim=-1)
    if reuse_scratch:
        # Both scratch tensors are fresh. Preserve the two BF16 products and
        # their addition in the original operand order before joining the tail.
        quarter_turn.mul_(sin.to(x.dtype))
        product = rotated * cos.to(x.dtype)
        product.add_(quarter_turn)
        del quarter_turn
        return torch.cat((product, tail), dim=-1)
    return torch.cat(
        (rotated * cos.to(x.dtype) + quarter_turn * sin.to(x.dtype), tail), dim=-1
    )


def balanced_query_ranges(rows: int, limit: int) -> Iterator[slice]:
    if type(limit) is not int or type(rows) is not int or min(limit, rows) <= 0:
        raise ValueError("Expected positive integer row counts")
    count = (rows + limit - 1) // limit
    width, extra = divmod(rows, count)
    start = 0
    for i in range(count):
        end = start + width + int(i < extra)
        yield slice(start, end)
        start = end


class ImageAttention(nn.Module):
    def __init__(self, config: BlockConfig):
        super().__init__()
        self.reuse_bf16_rotary_scratch = False
        self.attention_query_rows = 0
        self.head_dim = config.attention_head_dim
        width = config.num_attention_heads * self.head_dim
        self.to_q = nn.Linear(config.hidden_size, width, bias=False)
        self.to_k = nn.Linear(config.hidden_size, width, bias=False)
        self.to_v = nn.Linear(config.hidden_size, width, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=config.qk_norm_eps)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=config.qk_norm_eps)
        self.to_out = nn.Sequential(nn.Linear(width, config.hidden_size, bias=False))

    def _forward_query_rows(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        def heads(rows: Tensor) -> Tensor:
            return rows.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        key = self.norm_k(heads(self.to_k(hidden)))
        key = _rotate(key, cos, sin, reuse_scratch=True)
        value = heads(self.to_v(hidden))
        output = self.to_q(hidden)
        projected = heads(output)
        for span in balanced_query_ranges(hidden.size(1), self.attention_query_rows):
            query = self.norm_q(projected[:, :, span, :])
            query = _rotate(query, cos[span], sin[span], reuse_scratch=True)
            attended = F.scaled_dot_product_attention(query, key, value)
            # KV already cover every row; only this slice's projected Q has been consumed.
            projected[:, :, span, :].copy_(attended)
            del query, attended
        del key, value
        return self.to_out(output)

    def forward(
        self, hidden: Tensor, cos: Optional[Tensor] = None, sin: Optional[Tensor] = None
    ) -> Tensor:
        if (
            self.attention_query_rows
            and torch.is_inference_mode_enabled()
            and hidden.dtype == torch.bfloat16
            and cos is not None
            and sin is not None
            and cos.ndim == sin.ndim == 2
            and cos.size(0) == sin.size(0) == hidden.size(1)
        ):
            return self._forward_query_rows(hidden, cos, sin)

        def heads(projection: nn.Linear) -> Tensor:
            return projection(hidden).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        query = self.norm_q(heads(self.to_q))
        key = self.norm_k(heads(self.to_k))
        reuse = (
            self.reuse_bf16_rotary_scratch
            and torch.is_inference_mode_enabled()
            and query.dtype == torch.bfloat16
        )
        if cos is not None and sin is not None:
            query = _rotate(query, cos, sin, reuse_scratch=reuse)
            key = _rotate(key, cos, sin, reuse_scratch=reuse)
        attended = F.scaled_dot_product_attention(query, key, heads(self.to_v))
        if reuse:
            # Head-major Flash output may need a full-size flattening copy.
            del query, key
        return self.to_out(attended.transpose(1, 2).flatten(2))


class SwiGLU(nn.Module):
    def __init__(self, config: BlockConfig):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, 2 * config.ffn_dim, bias=False)
        self.fc1_dispatch: Optional[Callable[[nn.Linear, Tensor], Tensor]] = None

    def forward(self, hidden: Tensor) -> Tensor:
        projection = (
            self.proj(hidden)
            if self.fc1_dispatch is None
            else self.fc1_dispatch(self.proj, hidden)
        )
        value, gate = projection.chunk(2, dim=-1)
        return value * F.silu(gate)


class ImageFeedForward(nn.Module):
    def __init__(self, config: BlockConfig):
        super().__init__()
        self.net = nn.Sequential(
            SwiGLU(config),
            nn.Dropout(0.0),
            nn.Linear(config.ffn_dim, config.hidden_size, bias=False),
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.net(hidden)


class AdaptiveModulation(nn.Module):
    def __init__(self, config: BlockConfig):
        super().__init__()
        self.width = config.hidden_size
        self.linear = nn.Linear(config.time_embed_dim, 3 * 6 * self.width)

    def forward(self, time: Tensor) -> tuple[Tensor, ...]:
        table = self.linear(F.silu(time).to(self.linear.weight.dtype))
        return table.reshape(-1, 6 * self.width).chunk(6, dim=-1)


class ImageTransformerBlock(nn.Module):
    def __init__(self, config: BlockConfig):
        super().__init__()
        self.adaln_proj = AdaptiveModulation(config)
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = ImageAttention(config)
        self.ff = ImageFeedForward(config)

    def forward(
        self,
        hidden: Tensor,
        time: Tensor,
        modulation_indices: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> Tensor:
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            table.index_select(0, modulation_indices) for table in self.adaln_proj(time)
        )
        attended = self.modulated_attention(hidden, shift, scale, cos, sin)
        return self.gated_ffn(hidden, attended, gate, ff_shift, ff_scale, ff_gate)

    def modulated_attention(
        self, hidden: Tensor, shift: Tensor, scale: Tensor, cos: Tensor, sin: Tensor
    ) -> Tensor:
        return self.attn(self.norm1(hidden) * (1 + scale) + shift, cos, sin)

    def gated_ffn(
        self,
        hidden: Tensor,
        attended: Tensor,
        gate: Tensor,
        ff_shift: Tensor,
        ff_scale: Tensor,
        ff_gate: Tensor,
    ) -> Tensor:
        hidden = torch.addcmul(hidden, gate, attended)
        ff_output = self.ff(self.norm2(hidden) * (1 + ff_scale) + ff_shift)
        return torch.addcmul(hidden, ff_gate, ff_output)
