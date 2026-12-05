"""Tokenized MiniMax-H3 presentations with image and video reference patches."""

from itertools import groupby
from typing import Any, Optional

import torch
from torch import Tensor, nn

from infeream.module.encoders.qwen import QwenConfig, QwenTextEncoder
from infeream.module.encoders.vision import QwenVisionEncoder, VisionConfig


def media_positions(
    types: Tensor,
    image_grid: Optional[Tensor],
    video_grid: Optional[Tensor],
    merge: int,
) -> Tensor:
    images = iter(image_grid.tolist() if image_grid is not None else [])
    # Video presentations insert timestamp text between successive frame token runs.
    videos = iter(
        (1, h, w)
        for t, h, w in (video_grid.tolist() if video_grid is not None else [])
        for _ in range(t)
    )
    grids = {1: images, 2: videos}
    rows: list[Tensor] = []
    for tokens in types.tolist():
        offset = 0
        parts: list[Tensor] = []
        for kind, group in groupby(tokens):
            n = sum(1 for _ in group)
            if kind == 0:
                positions = torch.arange(n, device=types.device).expand(3, -1)
                advance = n
            else:
                grid = next(grids[kind], None)
                if grid is None:
                    raise ValueError("Missing reference grid for vision token run")
                t, h, w = grid
                h, w = h // merge, w // merge
                if t * h * w != n:
                    raise ValueError(
                        "Reference grid does not match the vision token run"
                    )
                positions = torch.stack(
                    torch.meshgrid(
                        torch.arange(t, device=types.device),
                        torch.arange(h, device=types.device),
                        torch.arange(w, device=types.device),
                        indexing="ij",
                    )
                ).flatten(1)
                advance = max(h, w)
            parts.append(positions + offset)
            offset += advance
        rows.append(torch.cat(parts, dim=1))
    if next(images, None) is not None or next(videos, None) is not None:
        raise ValueError("Extra reference grids without vision tokens")
    return torch.stack(rows, dim=1)


class QwenConditioner(nn.Module):
    """Qwen3-VL backbone up to H3's chosen decoder layer, including DeepStack fusion."""

    def __init__(
        self,
        text: QwenConfig,
        vision: VisionConfig,
        image_token_id: int,
        video_token_id: int,
    ):
        super().__init__()
        if text.hidden_size != vision.out_hidden_size:
            raise ValueError("Vision merger output width must match text embeddings")
        self.language_model = QwenTextEncoder(text)
        self.visual = QwenVisionEncoder(vision)
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id

    @classmethod
    def from_config(cls, checkpoint: dict[str, Any]) -> "QwenConditioner":
        return cls(
            QwenConfig.from_dict(checkpoint),
            VisionConfig.from_dict(checkpoint),
            checkpoint["image_token_id"],
            checkpoint["video_token_id"],
        )

    def forward(
        self,
        token_ids: Tensor,
        depth: int,
        *,
        pixel_values: Optional[Tensor] = None,
        image_grid_thw: Optional[Tensor] = None,
        pixel_values_videos: Optional[Tensor] = None,
        video_grid_thw: Optional[Tensor] = None,
    ) -> Tensor:
        if not 1 <= depth <= len(self.language_model.layers):
            raise ValueError("depth must select an existing decoder block")
        if (
            pixel_values is None
            and pixel_values_videos is None
            and image_grid_thw is None
            and video_grid_thw is None
        ):
            return self.language_model(token_ids, depth)
        types = (token_ids == self.image_token_id).long() + 2 * (
            token_ids == self.video_token_id
        )
        positions = media_positions(
            types, image_grid_thw, video_grid_thw, self.visual.config.spatial_merge_size
        )
        hidden = self.language_model.embed_tokens(token_ids)
        extras: list[tuple[Tensor, list[Tensor]]] = []
        for kind, patches, grid in (
            (1, pixel_values, image_grid_thw),
            (2, pixel_values_videos, video_grid_thw),
        ):
            if patches is None and grid is None:
                continue
            if patches is None or grid is None:
                raise ValueError("Each reference needs patches and a grid")
            pooled, deep = self.visual(patches, grid)
            indices = (types.flatten() == kind).nonzero().flatten()
            hidden.flatten(0, 1).index_copy_(0, indices, pooled.to(hidden.dtype))
            extras.append((indices, deep))
        rotary = self.language_model.rotary_emb(hidden, positions)
        for i in range(depth):
            hidden = self.language_model.layers[i](hidden, rotary)
            for indices, features in extras:
                if i < len(features):
                    hidden.flatten(0, 1).index_add_(
                        0, indices, features[i].to(hidden.dtype)
                    )
        return hidden
