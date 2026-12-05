"""Semantic stages shared by the MiniMax H3 image and audiovisual transformers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from infeream.module.denoisers.backbone import H3Backbone

from dataclasses import dataclass

import torch
from torch import Tensor, nn


class TextProjection(nn.Module):
    def __init__(self, model: H3Backbone):
        super().__init__()
        self.project = model.context_embedder
        self.refine = model.token_refiner

    def forward(self, prompt: Tensor) -> Tensor:
        return self.refine(self.project(prompt.to(self.project.weight.dtype)))


class PatchProjection(nn.Module):
    def __init__(self, projection: nn.Linear):
        super().__init__()
        self.project = projection

    def forward(self, patches: Tensor) -> Tensor:
        return self.project(patches.to(self.project.weight.dtype))


def pack_rows(
    length: int, text_rows: Tensor, text_indices: Tensor, *media: tuple[Tensor, Tensor]
) -> Tensor:
    """Scatter disjoint (indices, projected rows) into the text-precision sequence."""
    batch, _, width = text_rows.shape
    packed = text_rows.new_zeros(batch, length, width)
    packed.index_copy_(1, text_indices, text_rows)
    for indices, rows in media:
        packed.index_copy_(1, indices, rows.to(text_rows.dtype))
    return packed


@dataclass
class BlockContext:
    time: Tensor
    modulation_indices: Tensor
    rotary: tuple[Tensor, Tensor]


class Conditioning(nn.Module):
    def __init__(self, model: H3Backbone):
        super().__init__()
        self.rope = model.rope
        self.project = model.time_proj
        self.embed = model.time_embedder

    def forward(
        self,
        timestep: Tensor,
        timestep_indices: Tensor,
        token_tags: Tensor,
        position_ids: Tensor,
    ) -> BlockContext:
        time = self.embed(self.project(timestep).to(self.embed.linear_1.weight.dtype))
        # Both checkpoints store three modality slots per timestep.
        return BlockContext(
            time, timestep_indices * 3 + token_tags, self.rope(position_ids)
        )


class BlockGroup(nn.Module):
    def __init__(self, blocks: Iterable[nn.Module]):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, hidden: Tensor, context: BlockContext) -> Tensor:
        for block in self.blocks:
            hidden = block(
                hidden, context.time, context.modulation_indices, *context.rotary
            )
        return hidden


class OutputProjection(nn.Module):
    """Apply one selected output head to normalized rows and gather its modality."""

    def __init__(self, projection: nn.Linear):
        super().__init__()
        self.project = projection

    def forward(self, normalized: Tensor, indices: Tensor) -> Tensor:
        return self.project(
            normalized.index_select(1, indices).to(self.project.weight.dtype)
        )
