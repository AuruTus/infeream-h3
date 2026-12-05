"""Qwen3-VL vision tower for processor-packed image and video patches."""

from dataclasses import dataclass, fields
from math import isqrt
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from infeream.module.encoders.qwen import QwenContext, rotate


@dataclass(frozen=True)
class VisionConfig:
    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    out_hidden_size: int = 5120
    num_position_embeddings: int = 2304
    deepstack_visual_indexes: tuple[int, ...] = (8, 16, 24)

    @classmethod
    def from_dict(cls, checkpoint: dict[str, Any]) -> "VisionConfig":
        config = checkpoint.get("vision_config", checkpoint)
        if config.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
            raise ValueError("H3 vision checkpoints require tanh GELU")
        values = {f.name: config[f.name] for f in fields(cls) if f.name in config}
        if "deepstack_visual_indexes" in values:
            values["deepstack_visual_indexes"] = tuple(
                values["deepstack_visual_indexes"]
            )
        return cls(**values)


class PatchEmbedding(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.shape = (
            config.in_channels,
            config.temporal_patch_size,
            config.patch_size,
            config.patch_size,
        )
        self.proj = nn.Conv3d(
            config.in_channels,
            config.hidden_size,
            self.shape[1:],
            stride=self.shape[1:],
        )

    def forward(self, patches: Tensor) -> Tensor:
        return self.proj(
            patches.reshape(-1, *self.shape).to(self.proj.weight.dtype)
        ).flatten(1)


class VisionAttention(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.heads = config.num_heads
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden: Tensor, rotary: QwenContext) -> Tensor:
        q, k, v = (
            self.qkv(hidden)
            .unflatten(-1, (3, self.heads, -1))
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        output = self.attend(
            rotate(q.float(), rotary).to(q.dtype),
            rotate(k.float(), rotary).to(k.dtype),
            v,
        )
        return self.proj(output.transpose(1, 2).flatten(2))

    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return F.scaled_dot_product_attention(q, k, v)


class VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(hidden), approximate="tanh"))


class VisionBlock(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = VisionAttention(config)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.mlp = VisionMLP(config)

    def forward(self, hidden: Tensor, rotary: QwenContext) -> Tensor:
        hidden = hidden + self.attn(self.norm1(hidden), rotary)
        return hidden + self.mlp(self.norm2(hidden))


class PatchMerger(nn.Module):
    def __init__(self, config: VisionConfig, postshuffle: bool):
        super().__init__()
        self.width = config.hidden_size * config.spatial_merge_size**2
        self.postshuffle = postshuffle
        self.norm = nn.LayerNorm(
            self.width if postshuffle else config.hidden_size, eps=1e-6
        )
        self.linear_fc1 = nn.Linear(self.width, self.width)
        self.linear_fc2 = nn.Linear(self.width, config.out_hidden_size)

    def forward(self, hidden: Tensor) -> Tensor:
        if self.postshuffle:
            hidden = hidden.reshape(-1, self.width)
        groups = self.norm(hidden).reshape(-1, self.width)
        return self.linear_fc2(F.gelu(self.linear_fc1(groups)))


class QwenVisionEncoder(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbedding(config)
        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size
        )
        self.blocks = nn.ModuleList(VisionBlock(config) for _ in range(config.depth))
        self.merger = PatchMerger(config, False)
        self.deepstack_merger_list = nn.ModuleList(
            PatchMerger(config, True) for _ in config.deepstack_visual_indexes
        )

    def frame_positions(self, height: int, width: int) -> tuple[Tensor, QwenContext]:
        # The processor packs each merge_size x merge_size square contiguously.
        device = self.pos_embed.weight.device
        merge = self.config.spatial_merge_size
        order = (
            torch.arange(height * width, device=device)
            .reshape(height // merge, merge, width // merge, merge)
            .transpose(1, 2)
            .reshape(-1)
        )
        offsets = self.position_offsets(height, width, order)
        head_dim = self.config.hidden_size // self.config.num_heads
        bins = torch.arange(0, head_dim // 2, 2, device=device, dtype=torch.float32)
        inv_freq = 1.0 / 10000.0 ** (bins / (head_dim // 2))
        coords = torch.stack((order // width, order % width), dim=1)
        phase = (coords.float().unsqueeze(-1) * inv_freq).flatten(1)
        return offsets, QwenContext(phase.cos(), phase.sin())

    def position_offsets(self, height: int, width: int, order: Tensor) -> Tensor:
        side = isqrt(self.config.num_position_embeddings)
        table = self.pos_embed.weight.view(side, side, -1).permute(2, 0, 1).unsqueeze(0)
        offsets = F.interpolate(
            table.float(), size=(height, width), mode="bilinear", align_corners=True
        )
        return offsets.flatten(2)[0].T.index_select(0, order).to(table.dtype)

    def forward(self, patches: Tensor, grids: Tensor) -> tuple[Tensor, list[Tensor]]:
        dimensions = grids.tolist()
        embedded = self.patch_embed(patches)
        segments = embedded.split([t * h * w for t, h, w in dimensions])
        outputs: list[Tensor] = []
        deep: list[list[Tensor]] = [[] for _ in self.deepstack_merger_list]
        for rows, (frames, height, width) in zip(segments, dimensions, strict=True):
            offsets, rotary = self.frame_positions(height, width)
            hidden = rows.reshape(frames, height * width, -1) + offsets
            for i, block in enumerate(self.blocks):
                hidden = block(hidden, rotary)
                if i in self.config.deepstack_visual_indexes:
                    j = self.config.deepstack_visual_indexes.index(i)
                    deep[j].append(self.deepstack_merger_list[j](hidden))
            outputs.append(self.merger(hidden))
        return torch.cat(outputs), [torch.cat(level) for level in deep]
