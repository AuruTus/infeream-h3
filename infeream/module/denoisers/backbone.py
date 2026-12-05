"""Shared H3 text refiner, conditioning, transformer stack and output normalization."""

from dataclasses import dataclass
from math import log, prod

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from infeream.module.denoisers.image_block import (
    BlockConfig,
    ImageAttention,
    ImageFeedForward,
    ImageTransformerBlock,
)


@dataclass(frozen=True)
class BackboneConfig(BlockConfig):
    num_layers: int = 4
    num_refiner_layers: int = 1
    in_channels: int = 4
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 64
    freq_dim: int = 32
    time_embed_hidden_dim: int = 64
    rope_freq_dim: int = 2
    rope_theta: float = 10000.0
    final_norm_eps: float = 1e-5


class TimeFrequencies(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.register_buffer("bins", torch.arange(width // 2), persistent=False)
        self.bins: Tensor

    def forward(self, timestep: Tensor) -> Tensor:
        frequencies = (-log(10000) * self.bins.float() / (self.width // 2)).exp()
        phase = timestep.float()[:, None] * frequencies
        return F.pad(torch.cat((phase.cos(), phase.sin()), dim=-1), (0, self.width % 2))


class TimeEmbedding(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.linear_1 = nn.Linear(config.freq_dim, config.time_embed_hidden_dim)
        self.linear_2 = nn.Linear(config.time_embed_hidden_dim, config.time_embed_dim)

    def forward(self, time: Tensor) -> Tensor:
        return self.linear_2(F.silu(self.linear_1(time)))


class RotaryEmbedding(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        exponent = (
            torch.arange(config.rope_freq_dim, dtype=torch.float32)
            / config.rope_freq_dim
        )
        self.register_buffer(
            "inv_freq", 1 / config.rope_theta**exponent, persistent=False
        )
        self.inv_freq: Tensor

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        phase = (position_ids.float().unsqueeze(-1) * self.inv_freq).flatten(1)
        return phase.cos().repeat(1, 2), phase.sin().repeat(1, 2)


class RefinerBlock(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = ImageAttention(config)
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ff = ImageFeedForward(config)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = hidden + self.attn(self.norm1(hidden))
        return hidden + self.ff(self.norm2(hidden))


class TokenRefiner(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.refiner_blocks = nn.Sequential(
            *(RefinerBlock(config) for _ in range(config.num_refiner_layers))
        )
        self.final_norm = nn.RMSNorm(config.hidden_size, eps=config.final_norm_eps)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.final_norm(self.refiner_blocks(hidden))


class OutputNorm(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.final_norm_eps)
        self.linear = nn.Linear(config.time_embed_dim, 2 * config.hidden_size)

    def forward(self, hidden: Tensor, time: Tensor, timestep_indices: Tensor) -> Tensor:
        table = self.linear(F.silu(time).to(self.linear.weight.dtype))
        shift, scale = table.index_select(0, timestep_indices).chunk(2, dim=-1)
        return self.norm(hidden) * (1 + scale) + shift


class H3Backbone(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        width = config.in_channels * prod(config.patch_size)
        self.proj_in = nn.Linear(width, config.hidden_size)
        self.context_embedder = nn.Linear(config.text_dim, config.hidden_size)
        self.token_refiner = TokenRefiner(config)
        self.time_proj = TimeFrequencies(config.freq_dim)
        self.time_embedder = TimeEmbedding(config)
        self.rope = RotaryEmbedding(config)
        self.transformer_blocks = nn.ModuleList(
            ImageTransformerBlock(config) for _ in range(config.num_layers)
        )
        self.norm_out = OutputNorm(config)

    def project_text(self, prompt: Tensor) -> Tensor:
        return self.token_refiner(
            self.context_embedder(prompt.to(self.context_embedder.weight.dtype))
        )

    def conditioning(
        self,
        timestep: Tensor,
        timestep_indices: Tensor,
        token_tags: Tensor,
        position_ids: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if position_ids.ndim != 2 or position_ids.size(1) != 3:
            raise ValueError(
                "position_ids must contain three coordinates per packed row"
            )
        row_shape = (position_ids.size(0),)
        if token_tags.shape != row_shape or timestep_indices.shape != row_shape:
            raise ValueError(
                "token_tags and timestep_indices must match the packed sequence length"
            )
        time = self.time_embedder(
            self.time_proj(timestep).to(self.time_embedder.linear_1.weight.dtype)
        )
        cos, sin = self.rope(position_ids)
        return time, timestep_indices * 3 + token_tags, cos, sin
