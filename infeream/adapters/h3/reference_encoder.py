"""Bind the spatial part of the native H3 causal encoder for a single image."""

from pathlib import Path
from typing import Union

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from infeream.adapters.h3.configuration import read_image_codec_config
from infeream.module.codecs.visual import CausalConv, ImageCodecConfig, VisualEncoder


class _SingleFrameConv(nn.Conv2d):
    """A causal temporal convolution with one real frame and two zero predecessors."""

    def __init__(self, original: CausalConv):
        super().__init__(
            original.in_channels,
            original.out_channels,
            (original.kernel_size[1], original.kernel_size[2]),
            (original.stride[1], original.stride[2]),
        )
        self.spatial_pad = original.pad_spatial[:4]
        self.mode = original.mode

    def forward(self, input: Tensor) -> Tensor:
        image = input.squeeze(2)
        if any(self.spatial_pad):
            image = F.pad(image, self.spatial_pad, mode=self.mode)
        return super().forward(image).unsqueeze(2)


class ReferenceEncoder(nn.Module):
    def __init__(self, config: ImageCodecConfig):
        super().__init__()
        self.config = config
        self.encoder = VisualEncoder(config)
        for name, layer in list(self.encoder.named_modules()):
            if isinstance(layer, CausalConv):
                self.encoder.set_submodule(name, _SingleFrameConv(layer))
        width = 2 * config.latent_channels
        self.quant_conv = nn.Conv3d(width, width, 1)

    def forward(self, image: Tensor) -> Tensor:
        return self.quant_conv(self.encoder(image.unsqueeze(2))).squeeze(2)


@torch.no_grad()
def load_reference_encoder(
    image_directory: Path,
    device: Union[str, torch.device],
    *,
    fp16_checkpoint: Path | None = None,
) -> ReferenceEncoder:
    cfg = read_image_codec_config(image_directory)
    with torch.device("meta"):
        model = ReferenceEncoder(cfg).to(dtype=torch.float32)
    model.to_empty(device=device)
    targets = dict(model.named_parameters())
    path = (
        fp16_checkpoint or image_directory / "vae/diffusion_pytorch_model.safetensors"
    )
    source_dtype = torch.float16 if fp16_checkpoint is not None else torch.float32
    with safe_open(path, framework="pt", device="cpu") as source:
        for key in source.keys():  # noqa: SIM118 - safe_open is not iterable.
            if not key.startswith(("encoder.", "quant_conv.")):
                continue
            name = (
                key.replace("encoder.down.", "encoder.down_blocks.")
                .replace(".block.", ".resnets.")
                .replace(".nin_shortcut.", ".conv_shortcut.")
                .replace(".downsample.conv.", ".downsamplers.0.conv.")
            )
            param = targets.pop(name, None)
            if param is None:
                raise ValueError(f"Unexpected native VAE encoder parameter: {key}")
            value = source.get_tensor(key)
            if param.ndim == 4:
                expected = (*param.shape[:2], 3, *param.shape[-2:])
                if tuple(value.shape) != expected:
                    raise ValueError(f"Invalid causal kernel: {key}")
                value = value[:, :, -1]
            if value.dtype != source_dtype or value.shape != param.shape:
                raise ValueError(f"Incompatible native VAE encoder parameter: {key}")
            param.copy_(value)
    if targets:
        raise ValueError(f"Missing native VAE encoder parameters: {sorted(targets)}")
    return model.eval()
