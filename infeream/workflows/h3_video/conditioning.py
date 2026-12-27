"""CPU admission and isolated conditioning phases for H3 video."""

import gc
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from infeream.adapters.h3.configuration import read_config_object
from infeream.adapters.h3.reference_geometry import reference_geometry
from infeream.adapters.h3.reference_pixels import prepare_reference_pixels
from infeream.adapters.h3.text_weights import weight_groups
from infeream.adapters.h3.video_geometry import VideoGeometry, resolve_video_geometry
from infeream.adapters.h3.vision_weights import stream_vision
from infeream.module.encoders.conditioner import media_positions
from infeream.module.encoders.qwen import QwenConfig, QwenLayer
from infeream.module.encoders.vision import QwenVisionEncoder, VisionConfig
from infeream.planning.resources import estimate_qwen_encode_bytes
from infeream.workflows.h3_video.codec import load_video_vae_encoder

_CHUNK = 16 << 20


def prompt_assets(pack: Path) -> tuple[Path, Path, Path, Path]:
    """Return the model and metadata paths consumed by video conditioning."""
    return (
        pack / "text/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        pack / "image/text_encoder/config.json",
        pack / "image/tokenizer/tokenizer.json",
        pack / "image/processor/preprocessor_config.json",
    )


@dataclass(frozen=True)
class VideoPrompt:
    weights: Path
    config: QwenConfig
    ids: tuple[int, ...]
    estimated_bytes: int
    text_tags: tuple[int, ...] | None = None
    vision_config: VisionConfig | None = None
    keyframe_path: Path | None = None
    grid_thw: tuple[int, int, int] | None = None
    image_start: int = 0


def prepare_prompt(
    pack: Path, prompt: str, text_dim: int, *, keyframe: Path | None = None
) -> VideoPrompt:
    """Tokenize on CPU and estimate projection streaming without opening the GGUF."""
    from tokenizers import Tokenizer

    weights, settings_path, tokenizer_path, processor = prompt_assets(pack)
    if not weights.is_file():
        raise FileNotFoundError(f"Missing Qwen weights: {weights}")
    settings = read_config_object(settings_path, "text_config")
    config = QwenConfig.from_dict(settings)
    if config.hidden_size != text_dim or config.num_hidden_layers < 50:
        raise ValueError("Qwen configuration disagrees with H3 video conditioning")
    try:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        ids = tuple(tokenizer.encode(prompt, add_special_tokens=False).ids[:4096])
    except Exception as exc:
        raise ValueError("Cannot tokenize H3 video prompt") from exc
    if not ids:
        raise ValueError("Empty Qwen token sequence")
    vision = None
    grid = None
    tags = None
    image_start = 0
    visual_bytes = 0
    if keyframe is not None and processor.is_file() and "vision_config" in settings:
        read_config_object(processor)
        vision = VisionConfig.from_dict(
            read_config_object(settings_path, "vision_config")
        )
        if vision.out_hidden_size != text_dim:
            raise ValueError("Vision merger width disagrees with H3 video conditioning")
        with Image.open(keyframe) as image:
            width, height = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                width, height = height, width
            geometry = reference_geometry(
                width, height, alignment=vision.patch_size * vision.spatial_merge_size
            )
        h, w = geometry.height // vision.patch_size, geometry.width // vision.patch_size
        grid = (1, h, w)
        markers = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
        if any(marker in prompt for marker in markers):
            raise ValueError("Supply a video prompt without visual control tokens")
        marker_ids = tuple(tokenizer.token_to_id(marker) for marker in markers)
        if any(value is None for value in marker_ids):
            raise ValueError("Tokenizer is missing Qwen vision markers")
        start, pad, end = (int(value) for value in marker_ids if value is not None)
        prefix = tuple(tokenizer.encode("<Picture 1>: ", add_special_tokens=False).ids)
        merged = (h // vision.spatial_merge_size) * (w // vision.spatial_merge_size)
        image_start = len(prefix) + 1
        ids = (*prefix, start, *([pad] * merged), end, *ids)
        tags = (
            (1,) * len(prefix)
            + (0,) * (merged + 2)
            + (1,) * (len(ids) - len(prefix) - merged - 2)
        )
        # Conservative FP32 tower bound: all weights plus dense attention/work,
        # packed pixels and retained merger/DeepStack outputs. No GGUF is opened.
        with torch.device("meta"):
            tower = QwenVisionEncoder(vision)
        visual_bytes = sum(p.numel() * 4 for p in tower.parameters())
        visual_bytes += (
            4
            * h
            * w
            * (
                6 * vision.hidden_size
                + 3 * vision.intermediate_size
                + vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
            )
            + 8 * vision.num_heads * (h * w) ** 2
        )
        visual_bytes += (
            4 * merged * text_dim * (1 + len(vision.deepstack_visual_indexes))
        )
    with torch.device("meta"):
        groups = weight_groups(QwenLayer(config))
    arena = max(sum(p.numel() * 4 for _, p in group) for group in groups.values())
    estimated = (
        estimate_qwen_encode_bytes(
            len(ids),
            hidden_size=text_dim,
            intermediate_size=config.intermediate_size,
            heads=config.num_attention_heads,
            head_dim=config.head_dim,
            gqa_kv_heads=config.num_key_value_heads,
            arena_bytes=arena,
            chunk_bytes=_CHUNK,
            visual_bytes=visual_bytes,
        )
        + _CHUNK
    )  # Separate pinned host staging chunk.
    return VideoPrompt(
        weights,
        config,
        ids,
        estimated,
        tags,
        vision,
        keyframe if vision is not None else None,
        grid,
        image_start,
    )


def release_cuda_cache() -> None:
    """Collect cyclic owners before returning idle device and pinned blocks."""
    gc.collect()
    torch.cuda.synchronize()
    clear_cublas = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if callable(clear_cublas):
        clear_cublas()
    torch.accelerator.memory.empty_host_cache()
    torch.cuda.empty_cache()


def encode_prompt(prompt: VideoPrompt, *, device: str) -> torch.Tensor:
    """Stream Qwen projections, retaining only CPU FP32 rows for the sampler."""
    from infeream.quant.gguf.weights import GGUFWeights
    from infeream.workflows.h3_image.text import Q4TextEncoder, QwenVisualInputs

    def forward() -> torch.Tensor:
        encoder = Q4TextEncoder(
            GGUFWeights(
                prompt.weights,
                cuda_decode=device == "cuda",
                decode_chunk_bytes=_CHUNK,
                cuda_host_buffers=1,
            ),
            prompt.config,
            device=device,
            placement="projection",
        )
        tokens = torch.tensor([prompt.ids], device="cpu")
        visual = None
        vision = prompt.vision_config
        if vision is not None:
            if prompt.keyframe_path is None or prompt.grid_thw is None:
                raise ValueError("Missing keyframe vision metadata")
            with Image.open(prompt.keyframe_path) as image:
                pixels = prepare_reference_pixels(
                    ImageOps.exif_transpose(image).convert("RGB"),
                    alignment=vision.patch_size * vision.spatial_merge_size,
                )
            _, h, w = prompt.grid_thw
            if pixels.shape[-2:] != (h * vision.patch_size, w * vision.patch_size):
                raise ValueError("Keyframe geometry changed after admission")
            p, m = vision.patch_size, vision.spatial_merge_size
            normalized = pixels.clamp(0, 1).mul_(2).sub_(1)
            tiles = normalized.reshape(
                vision.in_channels, h // m, m, p, w // m, m, p
            ).permute(1, 4, 2, 5, 0, 3, 6)
            patches = (
                tiles.unsqueeze(-3)
                .expand(*tiles.shape[:-2], vision.temporal_patch_size, p, p)
                .reshape(-1, vision.in_channels * vision.temporal_patch_size * p * p)
            )
            merged, deep = stream_vision(
                encoder.weights, vision, patches.to(encoder.device, encoder.dtype), h, w
            )
            types = torch.zeros_like(tokens)
            types[:, prompt.image_start : prompt.image_start + merged.size(0)] = 1
            positions = media_positions(types, torch.tensor([prompt.grid_thw]), None, m)
            visual = QwenVisualInputs(prompt.image_start, positions, merged, deep)
        return encoder(tokens, visual=visual)[0].cpu().contiguous()

    baseline = torch.cuda.memory_allocated() if device == "cuda" else 0
    try:
        features = forward()
    finally:
        if device == "cuda":
            original = sys.exception()
            try:
                release_cuda_cache()
            except RuntimeError as cleanup:
                if original is None:
                    raise
                original.add_note(f"Qwen CUDA cleanup failed: {cleanup!r}")
    if device == "cuda" and torch.cuda.memory_allocated() > baseline:
        raise RuntimeError("Qwen CUDA allocations remain before video sampling")
    if (
        features.shape != (len(prompt.ids), prompt.config.hidden_size)
        or not features.isfinite().all()
    ):
        raise ValueError(
            "Expected finite Qwen features matching the video text projection"
        )
    return features


def keyframe_bytes(path: Path, checkpoint: Path, geometry: VideoGeometry) -> int:
    """Check the image header and estimate FP32 encoder weights and tiled work."""
    with Image.open(path) as image:
        image.verify()
    return _encoder_bytes(checkpoint, geometry, 1)


def _encoder_bytes(checkpoint: Path, geometry: VideoGeometry, frames: int) -> int:
    codec = load_video_vae_encoder(checkpoint, device="meta")
    window = 1 if frames == 1 else codec.clip_length
    tile = min(geometry.width, codec.tile_size) * min(geometry.height, codec.tile_size)
    return sum(p.nbytes for p in codec.parameters()) + 4 * (
        6 * frames * geometry.width * geometry.height
        + 6 * window * tile * max(codec.config.block_out_channels)
    )


@torch.inference_mode()
def encode_keyframe(
    path: Path,
    checkpoint: Path,
    geometry: VideoGeometry,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Fit the first RGB frame to the target grid and return normalized CPU means."""
    with Image.open(path) as image:
        rgb = ImageOps.fit(
            ImageOps.exif_transpose(image).convert("RGB"),
            (geometry.width, geometry.height),
            method=Image.Resampling.LANCZOS,
        )
        pixels = torch.from_numpy(np.array(rgb, dtype=np.float32)).permute(2, 0, 1)
    pixels = pixels.div_(127.5).sub_(1)[None, :, None]
    return _encode_pixels(pixels, checkpoint, geometry, 1, device)


def _encode_pixels(
    pixels: torch.Tensor,
    checkpoint: Path,
    geometry: VideoGeometry,
    latent_t: int,
    device: str | torch.device,
) -> torch.Tensor:
    cuda = torch.device(device).type == "cuda"
    baseline = torch.cuda.memory_allocated(device) if cuda else 0
    codec = None
    try:
        codec = load_video_vae_encoder(checkpoint, device=device)
        latent = codec.encode_normalized(pixels.to(device))
        if cuda:
            latent = latent.to(device="cpu", dtype=torch.float32).contiguous()
    finally:
        del codec
        if cuda:
            original = sys.exception()
            try:
                release_cuda_cache()
            except RuntimeError as cleanup:
                if original is None:
                    raise
                original.add_note(f"Keyframe CUDA cleanup failed: {cleanup!r}")
    if cuda and torch.cuda.memory_allocated(device) > baseline:
        raise RuntimeError("Keyframe CUDA allocations remain before video sampling")
    if (
        latent.shape != (1, 24, latent_t, geometry.latent_h, geometry.latent_w)
        or not latent.isfinite().all()
    ):
        raise ValueError(
            "Expected finite normalized conditioning latents matching the video grid"
        )
    return latent


def _read_video(path: Path, pixels: torch.Tensor | None = None) -> tuple[int, int]:
    """Inspect a bounded prefix, optionally filling an admitted [1,3,T,H,W] buffer."""
    try:
        import av
    except ImportError as exc:
        raise ValueError("Install PyAV (av) to use --reference-video") from exc

    limit = 22 if pixels is None else pixels.size(2)
    count = 0
    try:
        with path.open("rb") as source, av.open(source, mode="r") as container:
            if not container.streams.video:
                raise ValueError(f"No video stream in {path}")
            stream = container.streams.video[0]
            fps = stream.average_rate
            if fps is None or not math.isfinite(float(fps)) or fps <= 0:
                raise ValueError(f"Invalid reference video FPS in {path}")
            width, height = stream.codec_context.width, stream.codec_context.height
            if min(width, height) <= 0:
                raise ValueError(f"Invalid reference video dimensions in {path}")
            for count, frame in enumerate(container.decode(stream), 1):
                if (frame.width, frame.height) != (width, height):
                    raise ValueError(f"Reference video dimensions changed in {path}")
                if pixels is not None:
                    rgb = ImageOps.fit(
                        frame.to_image(),
                        (pixels.size(4), pixels.size(3)),
                        method=Image.Resampling.LANCZOS,
                    )
                    pixels[0, :, count - 1].copy_(
                        torch.from_numpy(np.array(rgb)).permute(2, 0, 1)
                    )
                if count == limit:
                    break
    except av.error.FFmpegError as exc:
        raise ValueError(f"Cannot decode reference video {path}") from exc
    if not count or (pixels is not None and count != limit):
        raise ValueError(f"Missing reference video frames in {path}")
    return count, width * height


def reference_video_plan(
    path: Path, checkpoint: Path, target: VideoGeometry
) -> tuple[VideoGeometry, int]:
    """Use the longest complete H3 prefix of at most 22 source frames."""
    count, area = _read_video(path)
    frames = 22 if count == 22 else 5 if count >= 5 else 1
    grid = resolve_video_geometry(target.width, target.height, frames)
    return grid, _encoder_bytes(checkpoint, grid, frames) + 12 * area


@torch.inference_mode()
def encode_reference_video(
    path: Path, checkpoint: Path, geometry: VideoGeometry
) -> torch.Tensor:
    """Encode visual frames only, in source order, with the stock CPU encoder."""
    pixels = torch.empty(
        (1, 3, geometry.frames, geometry.height, geometry.width),
        dtype=torch.float32,
        device="cpu",
    )
    _read_video(path, pixels)
    return _encode_pixels(
        pixels.div_(127.5).sub_(1), checkpoint, geometry, geometry.latent_t, "cpu"
    )
