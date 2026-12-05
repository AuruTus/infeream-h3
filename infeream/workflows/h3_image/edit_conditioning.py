"""Prepare and stream a single H3 Image reference through vision and Qwen."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image
from tokenizers import Tokenizer
from torch import Tensor

from infeream.adapters.h3.reference_pixels import prepare_reference_pixels
from infeream.adapters.h3.vision_weights import stream_vision
from infeream.module.encoders.conditioner import media_positions
from infeream.module.encoders.vision import VisionConfig
from infeream.workflows.h3_image.text import Q4TextEncoder, QwenVisualInputs


def verify_edit_processor(path: Path) -> str:
    """Bind the native processor to the H3 Image release's trained configuration."""
    # The pinned file is 390 bytes. Include one extra byte to reject a valid
    # prefix with appended data without reading an arbitrarily large wrong asset.
    with path.open("rb") as stream:
        data = stream.read(391)
    digest = hashlib.sha256(data).hexdigest()
    if digest != "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516":
        raise ValueError(
            f"Reference processor {path} differs from the pinned H3 Image configuration"
        )
    return digest


@dataclass(frozen=True)
class EditConditioning:
    features: Tensor
    token_ids: Tensor
    vision_mask: Tensor


@dataclass(frozen=True)
class EditPresentation:
    lookup_ids: Tensor
    token_ids: Tensor
    image_start: int
    vision_mask: Tensor
    positions: Tensor


def pack_image_patches(pixels: Tensor, config: VisionConfig) -> Tensor:
    """Arrange a normalized still frame by merged tile, patch, channel, time and space."""
    _, channels, h, w = pixels.shape
    p, m = config.patch_size, config.spatial_merge_size
    if (
        pixels.size(0) != 1
        or channels != config.in_channels
        or h % (m * p)
        or w % (m * p)
    ):
        raise ValueError("Expected one RGB frame aligned to the merged patch size")
    tiles = pixels.reshape(channels, h // (m * p), m, p, w // (m * p), m, p).permute(
        1, 4, 2, 5, 0, 3, 6
    )
    return (
        tiles.unsqueeze(-3)
        .expand(*tiles.shape[:-2], config.temporal_patch_size, p, p)
        .reshape(-1, channels * config.temporal_patch_size * p * p)
    )


def prepare_edit_presentation(
    tokenizer: Tokenizer, instruction: str, height: int, width: int, merge: int
) -> EditPresentation:
    """Build the single-reference marker sequence used by the stock MiniMax H3 Image conditioner."""
    start, pad, end = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
    if not instruction.strip() or any(
        marker in instruction for marker in (start, pad, end)
    ):
        raise ValueError(
            "Supply one nonempty instruction without visual control tokens"
        )
    lookup = tokenizer.encode(
        "Picture 1: " + start + pad + end + instruction, add_special_tokens=False
    ).ids
    markers = [tokenizer.token_to_id(marker) for marker in (start, pad, end)]
    pad_id = markers[1]
    if pad_id is None or None in markers or lookup.count(pad_id) != 1:
        raise ValueError("Tokenizer does not encode a unique image marker")
    at = lookup.index(pad_id)
    if (
        lookup[at - 1 : at + 2] != markers
        or min(width, height, merge) <= 0
        or width % merge
        or height % merge
    ):
        raise ValueError("Invalid visual marker layout or patch grid")
    count = (height // merge) * (width // merge)
    tokens = torch.tensor(
        [lookup[:at] + [lookup[at]] * count + lookup[at + 1 :]], dtype=torch.int64
    )
    image = torch.zeros_like(tokens)
    image[:, at : at + count] = 1
    positions = media_positions(image, torch.tensor([[1, height, width]]), None, merge)
    image[:, at - 1 : at + count + 1] = 1
    return EditPresentation(torch.tensor([lookup]), tokens, at, image.bool(), positions)


@torch.inference_mode()
def encode_edit_conditioning(
    encoder: Q4TextEncoder,
    tokenizer: Tokenizer,
    instruction: str,
    rgb: Union[Image.Image, Tensor],
    *,
    vision: VisionConfig,
    witness: Optional[Callable[[str, Tensor], None]] = None,
) -> EditConditioning:
    pixels = (
        prepare_reference_pixels(
            rgb, alignment=vision.patch_size * vision.spatial_merge_size
        )
        .clamp(0, 1)
        .mul_(2)
        .sub_(1)
    )
    height, width = (n // vision.patch_size for n in pixels.shape[-2:])
    presentation = prepare_edit_presentation(
        tokenizer, instruction, height, width, vision.spatial_merge_size
    )
    if witness:
        witness("vision_pixels", pixels)
        witness("token_ids_i32", presentation.lookup_ids.to(torch.int32))
        positions = presentation.positions[:, 0].to(torch.int32)
        witness(
            "qwen_positions_i32",
            torch.cat((positions, torch.zeros_like(positions[:1]))).flatten(),
        )
        witness("text_tags_i32", (~presentation.vision_mask).to(torch.int32))
    patches = pack_image_patches(pixels, vision).to(encoder.device, encoder.dtype)
    merged, deep = stream_vision(encoder.weights, vision, patches, height, width)
    del patches
    if witness:
        witness("vision_merged", merged)
        for i, value in enumerate(deep):
            witness(f"deepstack_{i}", value)
    visual = QwenVisualInputs(
        presentation.image_start, presentation.positions, merged, deep
    )
    features = encoder(presentation.token_ids, depth=50, visual=visual)
    if witness:
        witness("qwen50", features)
    return EditConditioning(features, presentation.token_ids, presentation.vision_mask)
