"""Qwen3-VL text decoder used to condition H3 on a tokenized prompt."""

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any, Optional, Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class QwenConfig:
    vocab_size: int = 151936
    hidden_size: int = 5120
    intermediate_size: int = 25600
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    attention_bias: bool = False
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    mrope_section: tuple[int, int, int] = (24, 20, 20)

    def __post_init__(self):
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("Qwen requires equal query groups and even rotary width")

    @classmethod
    def from_dict(cls, checkpoint: dict[str, Any]) -> "QwenConfig":
        config = checkpoint.get("text_config", checkpoint)
        rotary = config.get("rope_parameters") or config.get("rope_scaling") or {}
        if (
            rotary.get("rope_type", "default") != "default"
            or config.get("hidden_act", "silu") != "silu"
        ):
            raise ValueError("H3 text checkpoints require default RoPE and SiLU")
        values = {f.name: config[f.name] for f in fields(cls) if f.name in config}
        if "rope_theta" in rotary:
            values["rope_theta"] = rotary["rope_theta"]
        if "mrope_section" in rotary:
            values["mrope_section"] = tuple(rotary["mrope_section"])
        return cls(**values)


@dataclass(frozen=True)
class QwenContext:
    cos: Tensor
    sin: Tensor


class TextRotary(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.theta = config.rope_theta
        self.sections = config.mrope_section
        self.inv_freq = nn.Buffer(self._frequencies(), persistent=False)

    def _frequencies(self, device: Optional[torch.device] = None) -> Tensor:
        bins = torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32)
        return 1.0 / self.theta ** (bins / self.head_dim)

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        was_meta = self.inv_freq.is_meta
        super()._apply(fn, recurse)
        if was_meta and not self.inv_freq.is_meta:
            # to_empty allocates the rotary buffer, which has no checkpoint key.
            self.inv_freq.copy_(self._frequencies(self.inv_freq.device))
        return self

    def forward(
        self, hidden: Tensor, positions: Optional[Tensor] = None
    ) -> QwenContext:
        # Text uses identical temporal, height and width positions on all three axes.
        # Qwen casts the rotary buffer with the module, then evaluates angles in FP32.
        inv_freq = self.inv_freq.to(device=hidden.device, dtype=torch.float32)
        if positions is None:
            text = torch.arange(
                hidden.size(1), device=hidden.device, dtype=torch.float32
            )
            phase = torch.outer(text, inv_freq)
        else:
            axes = positions.float().unsqueeze(-1) * inv_freq
            phase = axes[0].clone()
            for axis in (1, 2):
                bins = slice(axis, 3 * self.sections[axis], 3)
                phase[..., bins] = axes[axis, ..., bins]
            phase = phase.unsqueeze(1)
        return QwenContext(phase.cos().to(hidden.dtype), phase.sin().to(hidden.dtype))


def rotate(value: Tensor, context: QwenContext) -> Tensor:
    left, right = value.chunk(2, dim=-1)
    return torch.cat(
        (
            left * context.cos - right * context.sin,
            right * context.cos + left * context.sin,
        ),
        dim=-1,
    )


class TextRMSNorm(nn.Module):
    """Qwen rounds the normalized activation before applying the learned scale."""

    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, hidden: Tensor) -> Tensor:
        values = hidden.float()
        normalized = values * torch.rsqrt(
            values.square().mean(-1, keepdim=True) + self.eps
        )
        return normalized.to(hidden.dtype) * self.weight


class TextAttention(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.head_dim = config.head_dim
        query_width = config.num_attention_heads * config.head_dim
        kv_width = config.num_key_value_heads * config.head_dim
        self.q_proj = nn.Linear(
            config.hidden_size, query_width, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, kv_width, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, kv_width, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            query_width, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = TextRMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = TextRMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def heads(self, projected: Tensor) -> Tensor:
        return projected.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

    def forward(self, hidden: Tensor, context: QwenContext) -> Tensor:
        query = rotate(self.q_norm(self.heads(self.q_proj(hidden))), context)
        key = rotate(self.k_norm(self.heads(self.k_proj(hidden))), context)
        value = self.heads(self.v_proj(hidden))
        attended = F.scaled_dot_product_attention(
            query, key, value, is_causal=True, enable_gqa=query.size(1) != key.size(1)
        )
        return self.o_proj(attended.transpose(1, 2).flatten(2))


class TextMLP(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class QwenLayer(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.input_layernorm = TextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = TextAttention(config)
        self.post_attention_layernorm = TextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = TextMLP(config)

    def forward(self, hidden: Tensor, context: QwenContext) -> Tensor:
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), context)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class QwenInput(nn.Module):
    def __init__(self, embedding: nn.Embedding, rotary: TextRotary):
        super().__init__()
        self.embedding = embedding
        self.rotary = rotary

    def forward(self, token_ids: Tensor) -> tuple[Tensor, QwenContext]:
        hidden = self.embedding(token_ids)
        return hidden, self.rotary(hidden)


class QwenTextEncoder(nn.Module):
    """Text weights correspond to the checkpoint's model.language_model namespace."""

    def __init__(self, config: QwenConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = TextRotary(config)
        self.layers = nn.ModuleList(
            QwenLayer(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = TextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, token_ids: Tensor, depth: Optional[int] = None) -> Tensor:
        """Return H3's pre-normalization prefix at depth, or final normalized output."""
        count = len(self.layers) if depth is None else depth
        if not 1 <= count <= len(self.layers):
            raise ValueError("depth must select an existing decoder block")
        hidden = self.embed_tokens(token_ids)
        context = self.rotary_emb(hidden)
        for i in range(count):
            hidden = self.layers[i](hidden, context)
        return self.norm(hidden) if depth is None else hidden


def qwen_stages(model: QwenTextEncoder, depth: int) -> tuple[QwenInput, nn.ModuleList]:
    """Split a text prefix into embedding/rotary setup and individual decoder layers."""
    if not 1 <= depth <= len(model.layers):
        raise ValueError("depth must select an existing decoder block")
    return QwenInput(model.embed_tokens, model.rotary_emb), model.layers[:depth]
