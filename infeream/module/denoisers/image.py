"""H3-Image denoiser with separable input, block and output stages."""

from dataclasses import dataclass
from math import prod

from torch import Tensor, nn

from infeream.module.denoisers.backbone import BackboneConfig, H3Backbone
from infeream.module.denoisers.h3 import pack_rows


@dataclass(frozen=True)
class ImageConfig(BackboneConfig):
    num_pdd_heads: int = 2


class ImageDenoiser(H3Backbone):
    def __init__(self, config: ImageConfig):
        super().__init__(config)
        self.config = config
        width = config.in_channels * prod(config.patch_size)
        self.pdd_proj_out = nn.ModuleList(
            nn.Linear(config.hidden_size, width) for _ in range(config.num_pdd_heads)
        )

    def prepare_inputs(
        self,
        prompt: Tensor,
        patches: Tensor,
        timestep: Tensor,
        timestep_indices: Tensor,
        token_tags: Tensor,
        position_ids: Tensor,
        text_indices: Tensor,
        image_indices: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        text = self.project_text(prompt)
        image = self.proj_in(patches.to(self.proj_in.weight.dtype))
        hidden = pack_rows(
            position_ids.size(0), text, text_indices, (image_indices, image)
        )
        return hidden, *self.conditioning(
            timestep, timestep_indices, token_tags, position_ids
        )

    def finish(
        self,
        hidden: Tensor,
        time: Tensor,
        timestep_indices: Tensor,
        image_indices: Tensor,
        pdd_step_index: int,
    ) -> Tensor:
        # Normalization and projection are row-local. Only image rows contribute to velocity.
        selected = hidden.index_select(1, image_indices)
        normalized = self.norm_out(
            selected, time, timestep_indices.index_select(0, image_indices)
        )
        head = self.pdd_proj_out[pdd_step_index]
        return head(normalized.to(head.weight.dtype))

    def forward(
        self,
        prompt: Tensor,
        patches: Tensor,
        timestep: Tensor,
        timestep_indices: Tensor,
        token_tags: Tensor,
        position_ids: Tensor,
        text_indices: Tensor,
        image_indices: Tensor,
        pdd_step_index: int = 0,
    ) -> Tensor:
        hidden, time, indices, cos, sin = self.prepare_inputs(
            prompt,
            patches,
            timestep,
            timestep_indices,
            token_tags,
            position_ids,
            text_indices,
            image_indices,
        )
        for block in self.transformer_blocks:
            hidden = block(hidden, time, indices, cos, sin)
        return self.finish(
            hidden, time, timestep_indices, image_indices, pdd_step_index
        )
