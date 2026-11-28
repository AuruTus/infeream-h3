"""Image sampling geometry and decoder color conversion."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import sqrt
from typing import Optional

import torch
from torch import Tensor

from infeream.module.codecs.visual import ImageCodec
from infeream.module.denoisers.image import ImageConfig


def _image_channels(values: Sequence[float], like: Tensor) -> Tensor:
    return torch.tensor(values, device=like.device, dtype=torch.float32).view(
        1, -1, 1, 1
    )


@torch.inference_mode()
def decode_raw_image_latents(codec: ImageCodec, latents: Tensor) -> Tensor:
    """Restore latent units and decode to FP32 decoder-space pixels."""
    if codec.config.latents_std is not None:
        latents = latents * _image_channels(codec.config.latents_std, latents)
    if codec.config.latents_mean is not None:
        latents = latents + _image_channels(codec.config.latents_mean, latents)
    return codec.decode(latents.to(next(codec.parameters()).dtype)).float()


@torch.inference_mode()
def decoder_output_to_rgb(decoded: Tensor) -> Tensor:
    """Convert FP32 decoder-space pixels to RGB using a fresh product tensor."""
    pixels = decoded * _image_channels((0.229, 0.224, 0.225), decoded)
    return pixels.add_(_image_channels((0.485, 0.456, 0.406), decoded)).clamp_(0, 1)


@dataclass
class _ImageSampling:
    patches: Tensor
    positions: Tensor
    tags: Tensor
    indices: Tensor
    image: Tensor
    schedule: Tensor
    times: Tensor
    grid: tuple[int, int]
    patch_size: tuple[int, int]
    channels: int

    def sample(
        self,
        velocity: Callable[[int, Tensor], Tensor],
        on_step: Optional[Callable[[int, Tensor], None]] = None,
    ) -> Tensor:
        patches = self.patches
        for step, time in enumerate(self.times):
            clean = patches + (1 - time) * velocity(step, patches).float()
            ratio = self.schedule[step + 1] / self.schedule[step]
            patches = ratio * patches + (1 - ratio) * clean
            if on_step is not None:
                on_step(step, self._unpack(patches))
        return self._unpack(patches)

    def _unpack(self, patches: Tensor) -> Tensor:
        gh, gw = self.grid
        ph, pw = self.patch_size
        return (
            patches.reshape(-1, gh, gw, self.channels, ph, pw)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(-1, self.channels, gh * ph, gw * pw)
        )


def _prepare_image_sampling(
    noise: Tensor, config: ImageConfig, length: int, sigmas: Sequence[float]
) -> _ImageSampling:
    batch, channels, height, width = noise.shape
    temporal, ph, pw = config.patch_size
    if temporal != 1 or height % ph or width % pw or channels != config.in_channels:
        raise ValueError("Latent dimensions must match the image patch configuration")
    steps = len(sigmas) - 1
    if (
        not 1 <= steps <= config.num_pdd_heads
        or sigmas[-1] != 0
        or any(not 0 <= right < left <= 1 for left, right in pairwise(sigmas))
    ):
        raise ValueError(
            "Supply decreasing sigmas ending at zero and one head per step"
        )
    grid_h, grid_w = height // ph, width // pw
    patches = (
        noise.reshape(batch, channels, grid_h, ph, grid_w, pw)
        .permute(0, 2, 4, 1, 3, 5)
        .flatten(3)
        .flatten(1, 2)
        .float()
    )
    rows = torch.arange(length + grid_h * grid_w, device=noise.device)
    image = rows[length:]
    positions = torch.zeros(rows.size(0), 3, dtype=torch.float64, device=noise.device)
    positions[:length, 0] = rows[:length]
    positions[length:, 0] = length
    axes = []
    for pixels, count in ((height, grid_h), (width, grid_w)):
        ratio = pixels / sqrt(height * width)
        axis = torch.arange(count, dtype=positions.dtype, device=noise.device)
        axes.append(32 * ((1 - ratio) / 2 + axis * (ratio / count)))
    positions[length:, 1:] = torch.stack(
        torch.meshgrid(*axes, indexing="ij"), -1
    ).reshape(-1, 2)
    tags = (rows < length).long()
    indices = torch.zeros_like(rows)
    times = torch.tensor(
        [1 - sigma for sigma in sigmas], device=noise.device, dtype=torch.float32
    )
    schedule = 1 - times
    return _ImageSampling(
        patches,
        positions,
        tags,
        indices,
        image,
        schedule,
        1 - schedule[:-1],
        (grid_h, grid_w),
        (ph, pw),
        channels,
    )
