"""CPU admission for ordered references on the pruned H3 Image path."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from infeream.adapters.h3.reference_geometry import (
    ReferenceGeometry,
    reference_geometry,
)
from infeream.planning.resources import AttentionBackendKind, estimate_qwen_encode_bytes
from infeream.workflows.h3_image.artifacts import (
    _open_edit_reference,
    _validate_edit_output,
)

if TYPE_CHECKING:
    from infeream.module.encoders.qwen import QwenConfig
    from infeream.module.encoders.vision import VisionConfig


def inspect_references(
    paths: tuple[Path, ...], output: Path, width: int, height: int
) -> tuple[ReferenceGeometry, ...]:
    """Only the first picture constrains the target aspect ratio."""
    geometries = []
    for i, path in enumerate(paths):
        _validate_edit_output(path, output)
        if output.exists() and path.samefile(output):
            raise ValueError("Supply a separate output path for the edited image")
        with _open_edit_reference(
            path, target=None if i else (width, height)
        ) as source:
            geometries.append(reference_geometry(*source.size))
    return tuple(geometries)


def reference_host_bytes(images: tuple[ReferenceGeometry, ...]) -> int:
    """Keep prepared canvases, decode and resample one source at a time."""
    canvases = sum(12 * g.width * g.height for g in images)
    # PIL/NumPy RGB conversion, then FP64 Lanczos taps and accumulator for
    # horizontal and vertical passes. Include packing the doubled temporal axis.
    return canvases + max(
        32 * g.source_width * g.source_height
        + 72 * g.content_width * g.source_height
        + 96 * g.width * g.height
        for g in images
    )


def edit_phase_bytes(
    images: tuple[ReferenceGeometry, ...],
    tokens: int,
    text: QwenConfig,
    vision: VisionConfig,
    arena: int,
    chunk: int,
    attention_backend: AttentionBackendKind = AttentionBackendKind.CONSERVATIVE_DENSE,
) -> dict[str, int]:
    """Device bounds for the released FP32 projection and 256px encoder tiles."""
    from infeream.module.encoders.vision import VisionConfig

    if vision != VisionConfig() or text.hidden_size != vision.out_hidden_size:
        raise ValueError("Uncalibrated H3 vision configuration")
    patches = [g.height * g.width // vision.patch_size**2 for g in images]
    merged = sum(patches) // vision.spatial_merge_size**2
    planes = (
        4 * merged * vision.out_hidden_size * (1 + len(vision.deepstack_visual_indexes))
    )
    # One visual block plus merger, positions and patch kernel at FP32 sizes.
    d = vision.hidden_size
    m = d * vision.spatial_merge_size**2
    tower = 4 * (
        4 * d * d
        + 2 * d * vision.intermediate_size
        + m * (m + vision.out_hidden_size)
        + d
        * (
            vision.num_position_embeddings
            + vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
            + 64
        )
    )
    vision_work = 4 * max(patches) * (12 * d + 3 * vision.intermediate_size)
    h = text.hidden_size
    # Official 118 single-frame FP32 parameters, plus tile workspace and
    # retained prompt, clean latents and current posterior intermediates.
    latent = 4 * 24 * 4
    vae = (
        242_386_816
        + (512 << 20)
        + tokens * (4 * h + 1)
        + latent * (merged + 8 * max(patches) // 4)
    )
    return {
        "vision": tower + vision_work + planes + chunk,
        "encode": estimate_qwen_encode_bytes(
            tokens,
            backend=attention_backend,
            hidden_size=h,
            intermediate_size=text.intermediate_size,
            heads=text.num_attention_heads,
            head_dim=text.head_dim,
            gqa_kv_heads=text.num_key_value_heads,
            arena_bytes=arena,
            chunk_bytes=chunk,
            visual_bytes=planes,
        ),
        "reference_vae": vae,
    }
