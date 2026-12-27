"""Prepare and stream ordered H3 Image references through vision and Qwen."""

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


@dataclass(frozen=True)
class MultiEditPresentation:
    lookup_ids: Tensor
    token_ids: Tensor
    image_starts: tuple[int, ...]
    grids: tuple[tuple[int, int], ...]
    vision_mask: Tensor
    positions: Tensor


def prepare_edit_presentations(
    tokenizer: Tokenizer,
    instruction: str,
    grids: tuple[tuple[int, int], ...],
    merge: int,
) -> MultiEditPresentation:
    """Expand each numbered marker using its own ordered (height, width) patch grid."""
    start, pad, end = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
    if not instruction.strip() or any(
        marker in instruction for marker in (start, pad, end)
    ):
        raise ValueError(
            "Supply one nonempty instruction without visual control tokens"
        )
    if (
        not grids
        or merge <= 0
        or any(min(h, w) <= 0 or h % merge or w % merge for h, w in grids)
    ):
        raise ValueError("Invalid visual patch grid")
    prefix = "".join(
        f"Picture {i}: {start}{pad}{end}" for i in range(1, len(grids) + 1)
    )
    lookup = tokenizer.encode(prefix + instruction, add_special_tokens=False).ids
    markers = [tokenizer.token_to_id(marker) for marker in (start, pad, end)]
    pad_id = markers[1]
    if pad_id is None or None in markers or lookup.count(pad_id) != len(grids):
        raise ValueError("Tokenizer must encode one image marker per reference")
    expanded: list[int] = []
    starts: list[int] = []
    cursor = 0
    for h, w in grids:
        at = lookup.index(pad_id, cursor)
        if lookup[at - 1 : at + 2] != markers:
            raise ValueError("Invalid visual marker layout")
        expanded.extend(lookup[cursor:at])
        starts.append(len(expanded))
        expanded.extend([pad_id] * ((h // merge) * (w // merge)))
        cursor = at + 1
    expanded.extend(lookup[cursor:])
    tokens = torch.tensor([expanded], dtype=torch.int64)
    # Qwen rotates only pad rows as image patches. DiT also tags both delimiters.
    positions = media_positions(
        (tokens == pad_id).long(),
        torch.tensor([[1, h, w] for h, w in grids]),
        None,
        merge,
    )
    mask = torch.isin(tokens, torch.tensor(markers))
    return MultiEditPresentation(
        torch.tensor([lookup]), tokens, tuple(starts), grids, mask, positions
    )


def prepare_edit_presentation(
    tokenizer: Tokenizer, instruction: str, height: int, width: int, merge: int
) -> EditPresentation:
    """Preserve the Q4 single-image presentation interface."""
    p = prepare_edit_presentations(tokenizer, instruction, ((height, width),), merge)
    return EditPresentation(
        p.lookup_ids, p.token_ids, p.image_starts[0], p.vision_mask, p.positions
    )


@torch.inference_mode()
def prepare_ordered_visual_inputs(
    encoder: Q4TextEncoder,
    presentation: MultiEditPresentation,
    pixels: tuple[Tensor, ...],
    *,
    vision: VisionConfig,
    witness: Optional[Callable[[str, Tensor], None]] = None,
) -> tuple[QwenVisualInputs, ...]:
    """Stream one tower at a time, preserving the original VAE pixels and span order."""
    if not pixels or len(pixels) != len(presentation.grids):
        raise ValueError("Supply one RGB frame per presentation grid")
    spans = []
    for start, (height, width), frame in zip(
        presentation.image_starts, presentation.grids, pixels, strict=True
    ):
        if frame.shape[-2:] != (height * vision.patch_size, width * vision.patch_size):
            raise ValueError("Reference pixels disagree with the ordered vision grid")
        normalized = frame.clamp(0, 1).mul_(2).sub_(1)
        if witness:
            witness("vision_pixels", normalized)
            witness("token_ids_i32", presentation.lookup_ids.to(torch.int32))
            positions = presentation.positions[:, 0].to(torch.int32)
            witness(
                "qwen_positions_i32",
                torch.cat((positions, torch.zeros_like(positions[:1]))).flatten(),
            )
            witness("text_tags_i32", (~presentation.vision_mask).to(torch.int32))

        patches = pack_image_patches(normalized, vision).to(
            encoder.device, encoder.dtype
        )
        merged, deep = stream_vision(encoder.weights, vision, patches, height, width)
        del patches, normalized
        if witness:
            witness("vision_merged", merged)
            for i, value in enumerate(deep):
                witness(f"deepstack_{i}", value)
        spans.append(QwenVisualInputs(start, presentation.positions, merged, deep))
    return tuple(spans)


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
    pixels = prepare_reference_pixels(
        rgb, alignment=vision.patch_size * vision.spatial_merge_size
    )
    height, width = (n // vision.patch_size for n in pixels.shape[-2:])
    presentation = prepare_edit_presentations(
        tokenizer, instruction, ((height, width),), vision.spatial_merge_size
    )
    spans = prepare_ordered_visual_inputs(
        encoder, presentation, (pixels,), vision=vision, witness=witness
    )
    features = encoder(presentation.token_ids, depth=50, visual=spans[0])
    if witness:
        witness("qwen50", features)
    return EditConditioning(features, presentation.token_ids, presentation.vision_mask)
