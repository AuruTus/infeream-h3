"""One edit-phase VAE encode with native tile blending and explicit Gaussian inputs."""

from collections.abc import Callable
from math import ceil, floor, prod
from pathlib import Path
from typing import Optional, Union

import torch
from torch import Tensor

from infeream.adapters.h3.reference_encoder import (
    ReferenceEncoder,
    load_reference_encoder,
)
from infeream.module.codecs.visual import posterior


def _tile_axis(
    length: int, side: int, *, device: torch.device
) -> list[tuple[int, Tensor]]:
    size = min(length, side)
    if size == length:
        return [(0, torch.ones(size, device=device, dtype=torch.float32))]
    extent = length - size
    target = extent / (0.75 * size)
    lower = ceil(extent / (size - 1))
    upper = max(1, 2 * extent // size)
    count = min(
        (max(lower, min(upper, i)) for i in (floor(target), ceil(target))),
        key=lambda i: abs(1 / i - 1 / target),
    )
    starts = [i * extent // count for i in range(count + 1)]
    spans = []
    for i, start in enumerate(starts):
        ramp = torch.ones(size, device=device, dtype=torch.float32)
        if i:
            n = starts[i - 1] + size - start
            ramp[:n] = torch.arange(n, device=device) / n
        if i + 1 < len(starts):
            n = start + size - starts[i + 1]
            ramp[-n:] = torch.arange(n, 0, -1, device=device) / n
        spans.append((start, ramp * ramp * ramp * (ramp * (6 * ramp - 15) + 10)))
    return spans


def reference_moments(encoder: ReferenceEncoder, pixels: Tensor) -> Tensor:
    """Evaluate FP32 ImageNet-normalized 256-pixel tiles and blend all 48 moment channels."""
    if pixels.ndim != 4 or pixels.shape[:2] != (1, 3) or pixels.dtype != torch.float32:
        raise ValueError("Expected reference pixels [1,3,H,W] in FP32")
    ratio = prod(encoder.config.spatial_downsample_factors)
    height, width = pixels.shape[-2:]
    if min(height, width) < 2 * ratio or height % (2 * ratio) or width % (2 * ratio):
        raise ValueError("Reference image must contain complete 2x2 latent patches")
    h, w = height // ratio, width // ratio
    device = encoder.quant_conv.weight.device
    moments = torch.zeros(
        (1, 2 * encoder.config.latent_channels, h, w),
        device=device,
        dtype=torch.float32,
    )
    mean = moments.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = moments.new_tensor([0.229, 0.224, 0.225]).view_as(mean)
    xs = _tile_axis(w, 256 // ratio, device=device)
    for y, wy in _tile_axis(h, 256 // ratio, device=device):
        for x, wx in xs:
            sy, sx = wy.numel(), wx.numel()
            tile = pixels[
                ..., y * ratio : (y + sy) * ratio, x * ratio : (x + sx) * ratio
            ].to(device=device)
            values = encoder((tile - mean) / std)
            moments[..., y : y + sy, x : x + sx].add_(
                values * (wy[:, None] * wx[None, :])
            )
    return moments


@torch.inference_mode()
def encode_clean_reference_latent(
    encoder: ReferenceEncoder, pixels: Tensor, *, posterior_noise: Tensor | None = None
) -> Tensor:
    """Sample one normalized FP32 latent, leaving packed augmentation to the sampler."""
    dist = posterior(reference_moments(encoder, pixels).float())
    if posterior_noise is None:
        posterior_noise = torch.randn(
            dist.mean.shape,
            device="cpu",
            dtype=torch.float32,
            generator=torch.Generator(device="cpu").manual_seed(42),
        )
    if (
        posterior_noise.shape != dist.mean.shape
        or posterior_noise.dtype != torch.float32
    ):
        raise ValueError("Expected FP32 posterior noise matching reference moments")
    sample = torch.addcmul(
        dist.mean, dist.log_std.exp(), posterior_noise.to(dist.mean.device)
    )
    cfg = encoder.config
    mean = sample.new_tensor(cfg.latents_mean).view(1, cfg.latent_channels, 1, 1)
    std = sample.new_tensor(cfg.latents_std).view_as(mean)
    return (sample - mean) / std


@torch.inference_mode()
def encode_reference_latent(
    image_directory: Path,
    pixels: Tensor,
    *,
    device: Union[str, torch.device],
    seed: int,
    posterior_noise: Optional[Tensor] = None,
    augmentation_noise: Optional[Tensor] = None,
    observe: Optional[Callable[[str, Tensor], None]] = None,
) -> Tensor:
    """Return normalized, augmented reference BCHW. Replay noise is in spatial BCHW layout."""
    encoder = load_reference_encoder(image_directory, device)
    cfg = encoder.config
    moments = reference_moments(encoder, pixels)
    del encoder
    if observe is not None:
        observe("moments", moments)
    dist = posterior(moments)
    shape = dist.mean.shape
    _, c, h, w = shape
    if posterior_noise is None:
        posterior_noise = torch.randn(
            shape,
            device="cpu",
            dtype=torch.float32,
            generator=torch.Generator(device="cpu").manual_seed(42),
        )
    if augmentation_noise is None:
        patch_noise = torch.randn(
            (h // 2, w // 2, c, 2, 2),
            device="cpu",
            dtype=torch.float32,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        )
        augmentation_noise = patch_noise.permute(2, 0, 3, 1, 4).reshape(shape)
    for noise in (posterior_noise, augmentation_noise):
        if noise.shape != shape or noise.dtype != torch.float32:
            raise ValueError(
                f"Expected reference noise with shape {tuple(shape)} and FP32 dtype"
            )
    sample = dist.mean + dist.log_std.exp() * posterior_noise.to(device)
    mean = sample.new_tensor(cfg.latents_mean).view(1, c, 1, 1)
    std = sample.new_tensor(cfg.latents_std).view(1, c, 1, 1)
    clean = (sample - mean) / std
    # Match the subtraction in FP32: 1.f - 0.999f differs from literal 0.001f.
    signal = clean.new_tensor(0.999)
    augmented = clean * signal + augmentation_noise.to(device) * (1 - signal)
    if observe is not None:
        for key, value in [
            ("posterior_noise", posterior_noise),
            ("posterior_sample", sample),
            ("ref_latent_clean", clean),
            ("ref_noise", augmentation_noise),
            ("ref_latent", augmented),
        ]:
            observe(key, value)
    return augmented
