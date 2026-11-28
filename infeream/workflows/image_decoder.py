"""Read the native H3 Image VAE decoder during the final phase of a request."""

from dataclasses import fields
import json
from pathlib import Path
from typing import Union

from safetensors import safe_open
import torch

from infeream.module.codecs.visual import ImageCodec, ImageCodecConfig


@torch.no_grad()
def load_image_decoder(
    image_directory: Path,
    device: Union[str, torch.device],
    *,
    preallocate_tiles: bool = False,
) -> ImageCodec:
    """Use the Diffusers geometry and copy only decode weights from the native VAE."""
    settings = json.loads((image_directory / "vae_diffusers/config.json").read_text())
    config = ImageCodecConfig(
        **{
            f.name: settings[f.name]
            for f in fields(ImageCodecConfig)
            if f.name in settings
        }
    )
    with torch.device(device):
        codec = ImageCodec(config, decode_only=True)
    codec.preallocate_decode_tiles = preallocate_tiles
    targets = dict(codec.named_parameters())

    def copy(name: str, value: torch.Tensor) -> None:
        param = targets.pop(name)
        if value.shape != param.shape or value.dtype != torch.float32:
            raise ValueError(f"Incompatible native VAE parameter: {name}")
        param.copy_(value)

    path = image_directory / "vae/diffusion_pytorch_model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as source:
        for key in source.keys():
            if (
                not key.startswith(("decoder.", "post_quant_conv."))
                or key == "decoder.mask_token"
            ):
                continue
            value = source.get_tensor(key)
            if ".attn.to_qkv." in key:
                # Native order groups Q/K/V inside each head.
                parts = value.unflatten(
                    0,
                    (
                        config.decoder_num_attention_heads,
                        3,
                        config.decoder_attention_head_dim,
                    ),
                ).unbind(1)
                for suffix, part in zip(("q", "k", "v"), parts, strict=True):
                    copy(key.replace("to_qkv", f"to_{suffix}"), part.flatten(0, 1))
            elif ".ff.w1." in key:
                # Native SwiGLU activates the first half; the local projection gates the second.
                gate, linear = value.chunk(2)
                copy(
                    key.replace(".ff.w1.", ".ff.net.0.proj."), torch.cat((linear, gate))
                )
            else:
                name = key.replace("decoder.x_embedder.", "decoder.proj_in.")
                name = name.replace(".attn.to_out.", ".attn.to_out.0.")
                copy(name.replace(".ff.w2.", ".ff.net.2."), value)
    if targets:
        raise ValueError(f"Missing native VAE parameters: {sorted(targets)}")
    return codec.eval()
