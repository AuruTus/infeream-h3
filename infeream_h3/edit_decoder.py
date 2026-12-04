"""Quintic tile assembly for the single-reference H3 image edit decoder."""

import torch
from torch import Tensor

from infeream.module.codecs.visual import ImageCodec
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
