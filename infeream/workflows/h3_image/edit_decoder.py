"""Quintic tile assembly for the single-reference H3 image edit decoder."""

import torch
from torch import Tensor

from infeream.adapters.h3.geometry import validate_target_dimensions
from infeream.module.codecs.visual import ImageCodec, tile_axis
from infeream.workflows.generate_image import _image_channels, decoder_output_to_rgb
from infeream.workflows.h3_image.reference_vae import _tile_axis


@torch.inference_mode()
def decode_edit_quintic_v1(codec: ImageCodec, latents: Tensor) -> Tensor:
    """Decode a single trained 512² edit into an FP32 RGB canvas on the latent device."""

    if (
        tuple(latents.shape) != (1, 24, 32, 32)
        or codec.spatial_compression_ratio != 16
        or codec.tile_size != 256
    ):
        raise ValueError(
            "Edit quintic assembly requires the trained 512-square geometry"
        )
    if latents.device != codec.post_quant_conv.weight.device:
        raise ValueError("Edit latents and decoder must share a device")
    # Match decode_raw_image_latents before entering the per-tile decode.
    if codec.config.latents_std is not None:
        latents = latents * _image_channels(codec.config.latents_std, latents)
    if codec.config.latents_mean is not None:
        latents = latents + _image_channels(codec.config.latents_mean, latents)
    latents = latents.to(codec.post_quant_conv.weight.dtype)
    spans = _tile_axis(512, 256, device=latents.device)
    if [start for start, _ in spans] != [0, 128, 256]:
        raise ValueError("Unexpected device decode tile geometry")
    canvas = torch.zeros((1, 3, 512, 512), device=latents.device, dtype=torch.float32)
    raw_finite = torch.ones((), dtype=torch.bool, device=latents.device)
    for y, wy in spans:
        for x, wx in spans:
            patch = latents[..., y // 16 : y // 16 + 16, x // 16 : x // 16 + 16]
            raw = codec.decoder(codec.post_quant_conv(patch))
            if raw.shape != (1, 3, 256, 256):
                raise RuntimeError("Edit decoder tile must have shape [1, 3, 256, 256]")
            # Color conversion saturates infinities. Reduce before conversion,
            # retaining only device scalars across tiles and checking once.
            low, high = torch.aminmax(raw)
            raw_finite.logical_and_(torch.isfinite(low) & torch.isfinite(high))
            color = decoder_output_to_rgb(raw.float())
            del raw
            canvas[..., y : y + 256, x : x + 256].add_(color * (wy[:, None] * wx))
            del color
    if not raw_finite.item():
        raise RuntimeError("nonfinite raw decoder tile")
    return canvas.clamp_(0, 1)


def _quintic_axis(length: int, device: torch.device) -> list[tuple[int, Tensor]]:
    """Normalized FP32 pixel windows on the native decoder's latent-aligned grid."""
    starts, overlaps = tile_axis(length, 256, 64, 16)
    side = min(length, 256)
    total = torch.zeros(length, device=device, dtype=torch.float32)
    spans = []
    for index, start in enumerate(starts):
        weight = torch.ones(side, device=device, dtype=torch.float32)
        if index:
            n = overlaps[index - 1]
            t = torch.arange(n, device=device, dtype=torch.float32) / n
            weight[:n] *= t**3 * (t * (6 * t - 15) + 10)
        if index < len(overlaps):
            n = overlaps[index]
            t = torch.arange(n, 0, -1, device=device, dtype=torch.float32) / n
            weight[-n:] *= t**3 * (t * (6 * t - 15) + 10)
        total[start : start + side].add_(weight)
        spans.append((start, weight))
    # The edge tile covers its outer boundary at unit weight. Inside the axis,
    # positive complementary ramps cover every pixel. Normalize per axis so
    # their outer products need no frame-sized weight canvas.
    for start, weight in spans:
        weight.div_(total[start : start + side])
    return spans


@torch.inference_mode()
def decode_edit_quintic_v2(codec: ImageCodec, latents: Tensor) -> Tensor:
    """Return BCHW FP32 RGB on the latent device, using the caller's current stream.

    Input is a single 24-channel latent, including strided views. It is never
    mutated. The 512-square path preserves v1 arithmetic. Other targets decode
    one clipped, aligned latent patch at a time with at most 256² RGB pixels
    per tile. Scratch includes rescaled latents and O(width + height) windows
    in addition to the output canvas, codec activations and tile-sized products.
    The single raw-finiteness readback synchronizes before return.
    """
    if (
        latents.ndim != 4
        or latents.shape[:2] != (1, 24)
        or codec.spatial_compression_ratio != 16
        or codec.tile_size != 256
    ):
        raise ValueError("Expected [1,24,H,W] edit latents and the H3 16x image codec")
    if latents.device != codec.post_quant_conv.weight.device:
        raise ValueError("Edit latents and decoder must share a device")
    height, width = (n * 16 for n in latents.shape[-2:])
    validate_target_dimensions(width, height)
    if (height, width) == (512, 512):
        return decode_edit_quintic_v1(codec, latents)

    if codec.config.latents_std is not None:
        latents = latents * _image_channels(codec.config.latents_std, latents)
    if codec.config.latents_mean is not None:
        latents = latents + _image_channels(codec.config.latents_mean, latents)
    latents = latents.to(codec.post_quant_conv.weight.dtype)

    ys = _quintic_axis(height, latents.device)
    xs = _quintic_axis(width, latents.device)
    canvas = torch.zeros(
        (1, 3, height, width), device=latents.device, dtype=torch.float32
    )
    raw_finite = torch.ones((), dtype=torch.bool, device=latents.device)
    for y, wy in ys:
        for x, wx in xs:
            h, w = wy.numel(), wx.numel()
            patch = latents[..., y // 16 : (y + h) // 16, x // 16 : (x + w) // 16]
            raw = codec.decoder(codec.post_quant_conv(patch))
            if raw.shape != (1, 3, h, w):
                raise RuntimeError(f"Expected a [1,3,{h},{w}] edit decoder tile")
            low, high = torch.aminmax(raw)
            raw_finite.logical_and_(torch.isfinite(low) & torch.isfinite(high))
            color = decoder_output_to_rgb(raw.float())
            del raw
            canvas[..., y : y + h, x : x + w].add_(color * (wy[:, None] * wx))
            del color
    if not raw_finite.item():
        raise RuntimeError("nonfinite raw decoder tile")
    return canvas.clamp_(0, 1)
