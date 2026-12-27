"""H3 video orchestration for a caller-owned codec or stock VAE checkpoint."""

from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from importlib.util import find_spec
from math import prod
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from infeream.adapters.h3.video_attention import AttentionPolicy
from infeream.adapters.h3.video_checkpoint import (
    VideoCheckpointIndex,
    inspect_video_checkpoint,
)
from infeream.adapters.h3.video_geometry import (
    Keyframe,
    Reference,
    VideoGeometry,
    resolve_video_geometry,
)
from infeream.adapters.lora import inspect_video_loras
from infeream.module.codecs.visual import VideoCodec, VideoCodecConfig
from infeream.module.denoisers.video_stream_block import (
    MAX_RESIDENT_HEADS,
    plan_resident_group,
)
from infeream.planning.loop import ResourceEnvelope, pinned_allocation_bytes
from infeream.planning.resources import (
    AdmissionDecision,
    AttentionBackendKind,
    DomainBudget,
    PhasePlan,
    Pool,
    ResourceSpan,
    estimate_attention_workspace,
    estimate_streamed_video_workspace,
    estimate_video_block_workspace,
    sparse_group_token_limits,
    streamed_video_staging,
)
from infeream.runtime.streaming.ring import RingProfileStats, SubBlockTilePlan
from infeream.workflows.h3_video.audio import (
    decode_audio_latents,
    inspect_audio_vae_checkpoint,
    load_audio_vae_decoder,
    save_audio_wav,
    save_video_mp4,
)
from infeream.workflows.h3_video.block import cached_conditioning_specs
from infeream.workflows.h3_video.codec import (
    decode_video_latents,
    decode_video_latents_streamed,
    is_video_frame,
    load_video_vae_decoder,
    save_video_frames,
    save_video_gif,
    streamed_video_vae_bytes,
    validate_gif_destination,
)
from infeream.workflows.h3_video.conditioning import (
    VideoPrompt,
    encode_keyframe,
    encode_prompt,
    encode_reference_video,
    keyframe_bytes,
    prepare_prompt,
    prompt_assets,
    reference_video_plan,
    release_cuda_cache,
)
from infeream.workflows.h3_video.sampler import (
    _HOST_SLOTS,
    DEFAULT_ATTENTION_POLICY,
    DEFAULT_TEACACHE_POLICY,
    TeaCachePolicy,
    VideoConditioningLatents,
    VideoLatents,
    VideoResidencyPlan,
    VideoSamplerInputs,
    VideoSamplerStats,
    sample_video,
)
from infeream.workflows.h3_video.token_merge import (
    DEFAULT_TOKEN_MERGE_POLICY,
    TokenMergePolicy,
)
from infeream.workflows.stage_metrics import StageRecorder

# Upper bound for automatic resident attention, independent of allocator enforcement.
_RESIDENT_CEILING = 4 << 30
_QKV_HOST_SLOTS = 3
_VAE_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


@dataclass(frozen=True)
class VideoRequestSpec:
    checkpoint: Path
    output_dir: Path
    width: int
    height: int
    frames: int
    sigmas: tuple[float, ...]
    device: str = "cpu"
    vae_checkpoint: Path | None = None
    prompt: str | None = None
    text_encoder_pack: Path | None = None
    keyframe: Path | None = None
    vae_device: Literal["cpu", "cuda"] = "cpu"
    vae_dtype: Literal["fp32", "fp16", "bf16"] = "fp32"
    preview_gif: Path | None = None
    sigma_shift: float = 1.0
    vae_streaming: bool = False
    loras: tuple[tuple[Path, float], ...] = ()
    audio_vae_checkpoint: Path | None = None
    output_wav: Path | None = None
    output_mp4: Path | None = None
    attention_policy: AttentionPolicy = DEFAULT_ATTENTION_POLICY
    teacache_policy: TeaCachePolicy = DEFAULT_TEACACHE_POLICY
    token_merge_policy: TokenMergePolicy = DEFAULT_TOKEN_MERGE_POLICY

    last_keyframe: Path | None = None
    host_weight_slots: int = _HOST_SLOTS
    reference_images: tuple[Path, ...] = ()
    reference_videos: tuple[Path, ...] = ()
    profile_ring: bool = False

    def __post_init__(self) -> None:
        if type(self.host_weight_slots) is not int or self.host_weight_slots < 1:
            raise ValueError("host_weight_slots must be an integer >= 1")
        if self.reference_images or self.reference_videos:
            if self.keyframe is not None or self.last_keyframe is not None:
                raise ValueError(
                    "Remove --keyframe and --last-keyframe (FL2VA) when using --reference-image or --reference-video (Ref2VA)"
                )
            stem = self.checkpoint.stem.lower()
            if "fl2va" in stem and "ref2va" not in stem:
                raise ValueError(
                    "Reference conditioning requires a Ref2VA checkpoint. Replace the FL2VA --checkpoint."
                )
            if self.vae_checkpoint is None:
                raise ValueError(
                    "Reference conditioning requires a full --vae-checkpoint with encoder"
                )
        if self.last_keyframe is not None and self.vae_checkpoint is None:
            raise ValueError("--last-keyframe requires --vae-checkpoint")
        if (
            self.frames == 1
            and self.keyframe is not None
            and self.last_keyframe is not None
        ):
            raise ValueError("First and last keyframes require more than one frame")
        if self.output_wav is not None and self.audio_vae_checkpoint is None:
            raise ValueError("--output-wav requires --audio-vae-checkpoint")
        if self.vae_streaming and self.vae_checkpoint is None:
            raise ValueError("--vae-streaming requires --vae-checkpoint")

    @property
    def audio_decoder(self) -> Path | None:
        if self.output_wav is None and self.output_mp4 is None:
            return None
        return self.audio_vae_checkpoint


class VideoPublicationError(Exception):
    """A destination check or an artifact writer failed."""


@contextmanager
def _publishing() -> Generator[None]:
    try:
        yield
    except (MemoryError, torch.OutOfMemoryError):
        raise
    except Exception as exc:
        # PIL, wave and the MP4 backends use different encoder exception types.
        raise VideoPublicationError(str(exc)) from exc


def _validate_destinations(spec: VideoRequestSpec) -> None:
    """Reserve the numbered frame sequence and reject path and inode aliases."""
    pack = spec.text_encoder_pack
    assets = (
        spec.checkpoint,
        spec.vae_checkpoint,
        spec.audio_vae_checkpoint,
        spec.keyframe,
        spec.last_keyframe,
        *spec.reference_images,
        *spec.reference_videos,
        *(path for path, _ in spec.loras),
        *(prompt_assets(pack) if pack is not None else ()),
    )

    def resolve(path: Path) -> Path:
        try:
            return path.resolve()
        except RuntimeError as exc:
            raise ValueError(f"Cannot resolve video path: {path}") from exc

    directory = resolve(spec.output_dir)
    paths: set[Path] = set()
    files: set[tuple[int, int]] = set()

    def register(path: Path, *, output: str | None = None) -> None:
        resolved = resolve(path)
        if (
            resolved == directory
            or (resolved.parent == directory and is_video_frame(resolved))
            or (output and (resolved in paths or path.is_symlink()))
        ):
            raise ValueError(
                f"Video destinations must be distinct from other files: {path}"
            )
        paths.add(resolved)
        try:
            info = resolved.stat()
        except FileNotFoundError:
            return
        if output and not S_ISREG(info.st_mode):
            raise ValueError(f"Unsafe {output} destination: {path}")
        identity = info.st_dev, info.st_ino
        if output and identity in files:
            raise ValueError(
                f"Video destinations must be distinct from other files: {path}"
            )
        files.add(identity)

    for asset in assets:
        if asset is not None:
            register(asset)
    try:
        for dest, kind in (
            (spec.preview_gif, "GIF"),
            (spec.output_wav, "WAV"),
            (spec.output_mp4, "MP4"),
        ):
            if dest is not None:
                register(dest, output=kind)
        for frame in directory.glob("frame_*.png"):
            if not is_video_frame(frame):
                continue
            info = frame.lstat()
            if not S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) in files:
                raise ValueError(f"Unsafe video frame destination: {frame}")
        if spec.preview_gif is not None:
            validate_gif_destination(spec.preview_gif)
    except OSError as exc:
        raise VideoPublicationError(str(exc)) from exc


@dataclass(frozen=True)
class VideoBudget:
    """Estimated live tensor limit, in bytes. No native allocator enforcement."""

    max_bytes: int
    device_bytes: int | None = None
    pinned_bytes: int | None = None
    host_bytes: int | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("max_bytes", self.max_bytes),
            ("device_bytes", self.device_bytes),
            ("pinned_bytes", self.pinned_bytes),
            ("host_bytes", self.host_bytes),
        ):
            if value is None and name != "max_bytes":
                continue
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if (
            self.pinned_bytes is not None
            and self.host_bytes is not None
            and self.pinned_bytes > self.host_bytes
        ):
            raise ValueError(
                f"pinned_bytes ({self.pinned_bytes}) cannot exceed host_bytes ({self.host_bytes})"
            )


@dataclass(frozen=True)
class VideoAdmissionEstimate:
    tokens: int
    device_ring_bytes: int
    host_ring_bytes: int
    ffn_scratch_bytes: int
    sampling_bytes: int
    decode_bytes: int
    conditioning_bytes: int = 0
    admission: AdmissionDecision | None = None
    resident_vram_blocks: int = 0
    resident_host_blocks: int = 0
    resident_pinned_host_blocks: int = 0
    resident_pageable_host_blocks: int = 0
    resident_attention_bytes: int = 0
    persistent_weight_reader: bool = False
    resident_max_heads: int | None = None
    scheduling_policy: Literal["greedy"] = "greedy"
    schedule_model_version: str | None = None
    host_weight_slots: int = _HOST_SLOTS
    stream_qkv: bool = False

    @property
    def peak_bytes(self) -> int:
        return max(self.sampling_bytes, self.decode_bytes, self.conditioning_bytes)


@dataclass(frozen=True)
class VideoExecutionResult:
    estimate: VideoAdmissionEstimate
    phase_seconds: dict[str, float]
    block_visits: tuple[tuple[int, str], ...]
    frame_sha256s: tuple[str, ...]
    audio_latent_shape: tuple[int, ...] = ()
    audio_latent_rms: float | None = None
    audio_wav_sha256: str | None = None
    sampler_stats: VideoSamplerStats = field(default_factory=VideoSamplerStats)
    stages: dict[str, dict[str, int | float]] = field(default_factory=dict)

    @property
    def completed_blocks(self) -> int:
        return len(self.block_visits)

    @property
    def frame_count(self) -> int:
        return len(self.frame_sha256s)


def _scale_sizes(checkpoint: VideoCheckpointIndex, layer: str) -> tuple[int, ...]:
    return tuple(
        4 * prod(checkpoint.tensors[m.weight_scale][0])
        for m in checkpoint.matrices[layer].values()
        if m.weight_scale is not None
    )


def _int8_workspace(
    checkpoint: VideoCheckpointIndex,
    plan: SubBlockTilePlan,
    tokens: int,
    *,
    streamed: bool,
    cuda: bool,
    triton_fused: bool | None = None,
) -> int:
    """Additional projection scratch beyond the normal block destinations.

    On CUDA SM75+ with fused Triton INT8 GEMM, the epilogue rescales in
    registers directly into the output destination with no `[M, N]` INT32
    scratch and no 32-row padding, so only `CodedActivation` (`M * (K + 4)`)
    is allocated. Fallback CUDA (`int_mm`) and CPU paths also allocate the
    INT32 accumulator and fallback temporaries.
    """
    quantized = {
        name
        for layer in checkpoint.matrices.values()
        for name, matrix in layer.items()
        if matrix.dtype == torch.int8
    }
    if not quantized:
        return 0
    fused = (
        (cuda and find_spec("triton") is not None)
        if triton_fused is None
        else (cuda and triton_fused)
    )
    peak = 0
    for name in quantized:
        tiles = [tile for tile in plan.tiles if tile.matrix == name]
        k = tiles[0].columns
        attention = name in ("qkv", "o")
        tiled = attention and not streamed
        n = max(t.rows for t in tiles) if tiled else sum(t.rows for t in tiles)
        m = tokens if tiled else min(tokens, 2048 if attention else 256)
        if fused:
            scratch = m * (k + 4)
        elif cuda:
            # Fallback `int_mm` path pads small chunks to 32 rows and allocates
            # an INT32 [rows, n] accumulator plus CodedActivation.
            rows = max(32, m)
            scratch = rows * (k + 4 + 4 * n)
            if rows != m:
                scratch += rows * n * checkpoint.dtype.itemsize
        else:
            # CPU path: CodedActivation, INT32 sums, and widened dot/rescale/butterfly.
            scratch = m * (k + 4 + 4 * n) + max(4 * (m + n) * k, 4 * m * n, 16 * m * k)
            if tiled:
                scratch += m * n * checkpoint.dtype.itemsize
        peak = max(peak, scratch)
    return peak


def _resident_block_bytes(
    checkpoint: VideoCheckpointIndex, *, pinned: bool = False
) -> int:
    """Uniform slot bound over main blocks, using each cached tensor's dtype.

    A ring slot can carry the widest matrix in the file, including refiners.
    A cache allocation instead uses that matrix's own storage dtype. Only
    pinned host capacity rounds each separate allocation before summing.
    """

    def charge(nbytes: int) -> int:
        return pinned_allocation_bytes(nbytes) if pinned else nbytes

    conditioning = sum(
        charge(prod(shape) * dtype.itemsize)
        for shape, dtype in cached_conditioning_specs(checkpoint).values()
    )
    return conditioning + max(
        sum(charge(m.nbytes) for m in checkpoint.matrices[name].values())
        + sum(charge(size) for size in _scale_sizes(checkpoint, name))
        for name in checkpoint.block_names
    )


def _resident_pinned_block_bytes(checkpoint: VideoCheckpointIndex) -> int:
    return _resident_block_bytes(checkpoint, pinned=True)


def _cache_reserves(hidden: int, device_bytes: int | None) -> tuple[int, int]:
    """Device and host margins for optional video weight caches."""
    reserve = min(512 << 20, (512 << 20) * hidden // 5376)
    # Leave room for CUDA context and allocator fragmentation.
    device = (
        1 << 30 if device_bytes is not None and device_bytes >= 4 << 30 else reserve
    )
    return device, reserve


def plan_video_residency(
    checkpoint: VideoCheckpointIndex,
    base_sampling_device: int,
    base_sampling_host: int,
    budget: VideoBudget,
    *,
    steps: int,
    device: str,
    device_cache_limit: int | None = None,
    base_sampling_pinned: int = 0,
    base_sampling_logical: int | None = None,
) -> VideoResidencyPlan:
    """Prefer device, then pinned, then pageable blocks under all caps.

    Host totals already include the pinned subset. If a caller has only
    domain totals, their sum is a conservative logical base.
    """
    if budget.device_bytes is None or steps <= 1 or torch.device(device).type != "cuda":
        return VideoResidencyPlan()
    charge = _resident_block_bytes(checkpoint)
    if base_sampling_logical is None:
        base_sampling_logical = base_sampling_device + base_sampling_host
    slots = min(
        checkpoint.num_layers,
        max(0, budget.max_bytes - base_sampling_logical) // charge,
    )
    device_reserve, reserve = _cache_reserves(checkpoint.hidden, budget.device_bytes)
    device_free = max(0, budget.device_bytes - base_sampling_device - device_reserve)
    if device_cache_limit is not None:
        device_free = min(device_free, max(0, device_cache_limit))
    host_free = (
        max(0, budget.host_bytes - base_sampling_host - 2 * reserve)
        if budget.host_bytes is not None
        else 0
    )
    vram = min(slots, device_free // charge)
    remaining = slots - vram
    pinned_host = 0
    if budget.pinned_bytes is not None and remaining:
        pinned_charge = _resident_pinned_block_bytes(checkpoint)
        pinned_free = max(0, budget.pinned_bytes - base_sampling_pinned)
        if budget.host_bytes is not None:
            pinned_free = min(pinned_free, host_free)
        pinned_host = min(remaining, pinned_free // pinned_charge)
        host_free = max(0, host_free - pinned_host * pinned_charge)
    pageable_host = min(remaining - pinned_host, host_free // charge)
    return VideoResidencyPlan(
        vram,
        pinned_host + pageable_host,
        pinned_host_blocks=pinned_host,
        pageable_host_blocks=pageable_host,
    )


def _streamed_qkv_peak(
    checkpoint: VideoCheckpointIndex,
    budget: VideoBudget,
    base: ResourceEnvelope,
    *,
    tile: int,
    tokens: int,
    retained_device: int,
    sampling: int,
    table: int,
) -> int | None:
    """Require the full resident width and an unchanged rounded host allocation."""
    if (
        not checkpoint.native
        or checkpoint.dtype != torch.bfloat16
        or checkpoint.ring_dtype != torch.int8
        or checkpoint.head_dim != 128
        or checkpoint.inner != 2 * MAX_RESIDENT_HEADS * checkpoint.head_dim
        or any(
            checkpoint.matrices[name]["qkv"].nbytes != _QKV_HOST_SLOTS * tile
            or any(
                matrix.dtype != torch.int8 or not matrix.convrot_groupsize
                for matrix in checkpoint.matrices[name].values()
            )
            for name in checkpoint.block_names
        )
        or pinned_allocation_bytes(_QKV_HOST_SLOTS * tile)
        != pinned_allocation_bytes(_HOST_SLOTS * tile)
    ):
        return None
    # The input hidden is retained. Its private residual, block gains and the
    # assembled INT8 projection exist when the runtime queries live allocations.
    residual = tokens * checkpoint.hidden * checkpoint.dtype.itemsize
    gains = 2 * (checkpoint.hidden + checkpoint.head_dim) * checkpoint.dtype.itemsize
    live = retained_device + residual + gains + _QKV_HOST_SLOTS * tile
    # The CPU banks and device peak of the staged retry must still fit.
    width, scratch = plan_resident_group(
        tokens,
        checkpoint.hidden,
        checkpoint.inner,
        checkpoint.head_dim,
        _RESIDENT_CEILING - live - table,
    )
    peak = max(base.device_bytes, live + scratch) + table
    if (
        width == MAX_RESIDENT_HEADS
        and peak <= _RESIDENT_CEILING
        and sampling + tile + (peak - base.device_bytes) <= budget.max_bytes
        and (budget.device_bytes is None or peak <= budget.device_bytes)
        and (budget.pinned_bytes is None or base.pinned_bytes <= budget.pinned_bytes)
        and (budget.host_bytes is None or base.host_bytes <= budget.host_bytes)
    ):
        return peak
    return None


def estimate_video_request(
    checkpoint: VideoCheckpointIndex,
    geometry: VideoGeometry,
    inputs: VideoSamplerInputs,
    codec: VideoCodec,
    budget: VideoBudget,
    *,
    steps: int,
    loras: tuple[tuple[Path, float], ...] = (),
    token_merge_policy: TokenMergePolicy = DEFAULT_TOKEN_MERGE_POLICY,
    teacache_policy: TeaCachePolicy = DEFAULT_TEACACHE_POLICY,
    attention_policy: AttentionPolicy = DEFAULT_ATTENTION_POLICY,
    host_weight_slots: int = _HOST_SLOTS,
    conditioning_bytes: int = 0,
    device: str = "cuda",
    vae_device: str = "cpu",
    vae_streaming: bool = False,
    audio_vae_checkpoint: Path | None = None,
    conditioning_spans: tuple[ResourceSpan, ...] = (),
) -> VideoAdmissionEstimate:
    """Estimate logical tensor peaks with the selected attention and D1's 256-row FFN.

    Counts both rings across host and device. Only caller-owned codecs remain
    resident during sampling. Excludes backend workspaces, allocator slack
    and filesystem cache. Legacy totals retain their historical logical charges.
    Include custom attention scratch before placing resident weight blocks.
    Domain admission separately places the two device slots, configured host slots,
    CPU inputs and pixel canvas. Pinned host charges use fresh-allocation rounding
    and are included in the host limit. Placement is declarative, never probed.
    """
    if type(host_weight_slots) is not int or host_weight_slots < 1:
        raise ValueError("host_weight_slots must be an integer >= 1")
    g = resolve_video_geometry(geometry.width, geometry.height, geometry.frames)
    if g != geometry or steps < 1:
        raise ValueError("Expected exact geometry and positive sampling steps")
    if (
        attention_policy.mode != "dense"
        and torch.device(device).type == "cuda"
        and checkpoint.head_dim not in (64, 128)
    ):
        raise ValueError(
            "CUDA stream_kv, sparse_stream_kv and sparse_3d require head dimension 64 or 128"
        )
    if codec.post_quant_conv.weight.device.type not in ("cpu", "meta"):
        raise ValueError("D2 requires a CPU video codec")
    patches = g.latent_h * g.latent_w // 4
    tokens = len(inputs.text) + g.latent_t * patches + 2 * g.audio_t
    tokens += sum(k.latent_t * patches + 2 * k.audio_t for k, _ in inputs.keyframes)
    tokens += sum(
        r.latent_t * r.latent_h * r.latent_w // 4 + 2 * r.audio_t
        for r, _ in inputs.references
    )
    codec_bytes = (
        streamed_video_vae_bytes(codec)
        if vae_streaming
        else sum(p.nbytes for p in codec.parameters())
        + sum(b.nbytes for b in codec.buffers())
    )
    resident = (
        inputs.text.nbytes + inputs.latents.video.nbytes + inputs.latents.audio.nbytes
    )
    if inputs.text_tags is not None:
        resident += inputs.text_tags.nbytes
    for _, condition in (*inputs.references, *inputs.keyframes):
        resident += sum(
            x.nbytes for x in (condition.video, condition.audio) if x is not None
        )

    h, i, f = checkpoint.hidden, checkpoint.inner, checkpoint.ffn
    size = checkpoint.dtype.itemsize
    tile_plan = SubBlockTilePlan(h, i, f, checkpoint.ring_dtype)
    tile = tile_plan.tile_bytes
    boundary = sum(
        prod(shape) * dtype.itemsize for shape, dtype in checkpoint.boundaries.values()
    )
    block = sum(
        prod(shape) * dtype.itemsize
        for name, (shape, dtype) in checkpoint.block.items()
        if name.startswith(("norm", "adaln", "attn.q_norm", "attn.k_norm"))
    )
    # Assembled FC1 and FC2 survive until all token chunks have consumed them.
    scratch = min(tokens, 256) * 4 * f * size
    # Mixed checkpoints cast dense tiles to the hidden dtype on assembly.
    # Use the largest live pair, separately from ring capacity and decode scratch.
    assembled = max(
        sum(
            matrix.nbytes
            if matrix.dtype in (torch.int8, torch.float8_e4m3fn)
            else matrix.nbytes // matrix.dtype.itemsize * size
            for matrix in (matrices["fc1"], matrices["fc2"])
        )
        for matrices in checkpoint.matrices.values()
    )
    sparse_stream = attention_policy.mode == "sparse_stream_kv"
    streamed = sparse_stream or attention_policy.mode == "stream_kv"
    # At group selection both device slots, boundary weights, modulation
    # and scales survive. Keep the staged bound for mixed-storage casts.
    retained_weights = boundary + 2 * tile
    curve = checkpoint.time_dim
    if checkpoint.native:
        retained_weights += sum(
            prod(shape) * max(0, 4 - dtype.itemsize)
            for shape, dtype in checkpoint.boundaries.values()
        )
        retained_weights += 4 * 4 * 18 * h  # Four FP32 clock rows.
        retained_weights += max(
            sum(_scale_sizes(checkpoint, layer)) for layer in checkpoint.matrices
        )
    weights = retained_weights + block + host_weight_slots * tile
    if checkpoint.native:
        # Temporary AdaLN projection and PDD head.
        weights += 4 * (18 * h * (curve + 1) + 2 * 96 * (h + 1))
        # One compute-dtype tile for FP8 dequantization or a dense cast.
        weights += max(tile, tile // checkpoint.ring_dtype.itemsize * size)
    # Full hidden and fixed conditioning survive a block. The private
    # residual and assembled matrices are charged at their phase peak below.
    fixed = tokens - g.latent_t * patches - 2 * g.audio_t
    activations = (tokens + fixed) * h * size
    if not streamed:
        activations += tokens * h * size  # Private block residual.
    activations += tokens * 4 * (3 * 96 + 128) + (steps + 1) * curve * 16
    adapters = inspect_video_loras(loras, checkpoint, dtype=checkpoint.dtype)
    lora_bytes = sum(index.device_bytes for index in adapters)
    sampling = resident + weights + activations + lora_bytes

    if not codec.post_quant_conv.weight.is_meta:
        sampling += codec_bytes
    cfg = codec.config
    side = codec.tile_size // 16
    window = codec.chunk + (codec.overlap if g.latent_t > 1 else 0)
    rows = (
        window * min(side, g.latent_h) * min(side, g.latent_w)
        + cfg.decoder_num_register_tokens
        + 1
    )
    width = cfg.decoder_num_attention_heads * cfg.decoder_attention_head_dim
    # FP32 allowance for tile attention, gated MLP and pixel rearrangement.
    workspace = (
        4 * rows * (width * (10 + 4 * cfg.decoder_ffn_mult) + 2 * 3 * 4 * 16 * 16)
    )
    plane = 3 * g.width * g.height * 4
    # Full CPU result plus raw canvas, blend strips and conversion temporaries.
    pixels = plane * (g.frames + 3 * window * codec.temporal_compression_ratio)
    latent = 4 * 24 * g.latent_h * g.latent_w * (3 * g.latent_t + window)
    decode = codec_bytes + resident + workspace + pixels + latent + 4 * 64 * g.audio_t
    phases = ("conditioning", "sampling", "decode")
    spans = list(conditioning_spans)

    def add(name: str, pool: Pool, nbytes: int, category: str, *active: str) -> None:
        spans.append(ResourceSpan(name, pool, nbytes, frozenset(active), category))

    sampling_pool = (
        Pool.DEVICE if torch.device(device).type == "cuda" else Pool.PAGEABLE
    )
    heads = i // checkpoint.head_dim
    cuda = sampling_pool == Pool.DEVICE
    merged = 0
    if (
        steps > token_merge_policy.start_step
        and checkpoint.num_layers > 2 * token_merge_policy.boundary_blocks
    ):
        merged = int((g.latent_t // 2) * patches * token_merge_policy.ratio)
    if streamed:
        fp8 = attention_policy.kv_dtype == "fp8"
        kv_size = 1 if fp8 else size
        scale_bytes = 8 * tokens * heads if fp8 else 0
        bank = 2 * tokens * i * (size + kv_size) + scale_bytes
        add("QKV and output banks", Pool.PAGEABLE, bank, "workspace", "sampling")
        sampling += bank
        kv_block = attention_policy.kv_block
        lengths = (tokens,)
        if sparse_stream:
            if cuda and merged:
                lengths = (
                    sparse_group_token_limits(
                        tokens - merged,
                        tokens,
                        heads,
                        checkpoint.head_dim,
                        size,
                        kv_size,
                    )
                    if token_merge_policy.motion_threshold > 0
                    else (tokens, tokens - merged)
                )
            # Only CPU execution materializes full brick-ordered banks.
            packed = 16 * tokens + (0 if cuda else bank)
            add(
                "Brick permutations"
                if cuda
                else "Brick-ordered banks and permutations",
                Pool.PAGEABLE,
                packed,
                "workspace",
                "sampling",
            )
            sampling += packed
            kv_block = max(kv_block, attention_policy.block_size)
        dense_stream = (
            not sparse_stream
            or attention_policy.dense_sigma > 0
            or attention_policy.dense_boundary_blocks > 0
        )

        def workspace_for(kind: AttentionBackendKind, length: int) -> int:
            scratch_bytes, _ = estimate_attention_workspace(
                length,
                heads,
                checkpoint.head_dim,
                kind,
                dtype_bytes=size,
                q_block=attention_policy.q_block,
                kv_block=kv_block,
                block_size=attention_policy.block_size,
                kv_dtype_bytes=kv_size,
                cuda=cuda,
            )
            if fp8 and (not cuda or kind == AttentionBackendKind.STREAM_KV):
                # Both decoded tiles and one FP32 conversion temporary.
                scratch_bytes += min(length, kv_block) * i * (2 * size + 4)
                if cuda:
                    scratch_bytes += scale_bytes
            return scratch_bytes

        kind = AttentionBackendKind(attention_policy.mode)
        attention_scratch = max(workspace_for(kind, length) for length in lengths)
        if sparse_stream and dense_stream:
            attention_scratch = max(
                attention_scratch, workspace_for(AttentionBackendKind.STREAM_KV, tokens)
            )
        extra = estimate_streamed_video_workspace(
            tokens,
            g.latent_t * patches,
            h,
            i,
            size,
            attention=attention_scratch,
            ffn=assembled + scratch,
        )
        if cuda:
            exact_tokens = (
                tokens
                if dense_stream
                else (len(inputs.text) if checkpoint.refiner_names else 0)
            )
            stages = tuple(
                streamed_video_staging(
                    length,
                    heads,
                    checkpoint.head_dim,
                    size,
                    kv_size,
                    sparse=sparse_stream,
                    kv_rows=min(exact_tokens, attention_policy.kv_block),
                )
                for length in lengths
            )
            staging, _, pinned = max(stages, key=lambda stage: stage[2])
            add(staging, Pool.PINNED, pinned, "workspace", "sampling")
            sampling += max(logical for _, logical, _ in stages)
    else:
        backend = (
            AttentionBackendKind.SPARSE_3D
            if attention_policy.mode == "sparse_3d"
            else AttentionBackendKind.FLASH_SDPA
        )
        attention_scratch, _ = estimate_attention_workspace(
            tokens,
            heads,
            checkpoint.head_dim,
            backend,
            dtype_bytes=size,
            block_size=attention_policy.block_size,
            cuda=cuda,
        )
        extra = estimate_video_block_workspace(
            tokens,
            h,
            i,
            size,
            attention=attention_scratch,
            ffn=assembled + scratch,
        )
    extra += _int8_workspace(
        checkpoint, tile_plan, tokens, streamed=streamed, cuda=cuda
    )
    if merged:
        # A gated step can keep all but one row (zero merges skip snapshots).
        if token_merge_policy.motion_threshold > 0:
            merged = 1
        # Full input plus compressed snapshot survive all interior blocks.
        snapshots = (2 * tokens - merged) * h * size
        add(
            "Temporal merge snapshots",
            Pool.PAGEABLE,
            snapshots,
            "activations",
            "sampling",
        )
        sampling += snapshots
        # Index maps and compressed RoPE coexist with the block workspace.
        # Restoration instead holds compressed input, output, delta and odd rows
        # in addition to the full hidden already charged above.
        compressed = tokens - merged
        metadata = 8 * (tokens + 3 * merged) + 2 * compressed * 48 * (
            size if checkpoint.native else 4
        )
        restore = (3 * compressed + merged) * h * size
        extra = metadata + max(extra, restore)
    add(
        "block or final head scratch" if streamed else "attention or FFN scratch",
        sampling_pool,
        extra,
        "workspace",
        "sampling",
    )
    sampling += extra
    # A non-meta codec is caller-owned and stays on CPU throughout the request.
    decoder_pool = (
        Pool.DEVICE
        if codec.post_quant_conv.weight.is_meta
        and torch.device(vae_device).type == "cuda"
        else Pool.PAGEABLE
    )
    if not conditioning_spans:
        add(
            "conditioning work",
            sampling_pool,
            conditioning_bytes,
            "encoder",
            "conditioning",
        )
    add("CPU sampler inputs", Pool.PAGEABLE, resident, "inputs", "sampling", "decode")
    cache_bytes = teacache_policy.host_bytes(tokens, h, size)
    if cache_bytes:
        add(
            "TeaCache residual and scratch",
            Pool.PAGEABLE,
            cache_bytes,
            "activations",
            "sampling",
        )
        sampling += cache_bytes
    if lora_bytes:
        add("LoRA factors", sampling_pool, lora_bytes, "weights", "sampling")
    add("device ring", sampling_pool, 2 * tile, "weights", "sampling")
    add(
        "host ring",
        Pool.PINNED if sampling_pool == Pool.DEVICE else Pool.PAGEABLE,
        pinned_allocation_bytes(host_weight_slots * tile)
        if sampling_pool == Pool.DEVICE
        else host_weight_slots * tile,
        "weights",
        "sampling",
    )
    add(
        "boundaries and projection workspace",
        sampling_pool,
        weights - (2 + host_weight_slots) * tile,
        "weights",
        "sampling",
    )
    add("sampler activations", sampling_pool, activations, "activations", "sampling")
    if vae_streaming:
        # Largest pread tensor plus its CPU SwiGLU reorder, both stock FP16.
        reorder = 8 * cfg.decoder_ffn_mult * width**2
        add("VAE CPU staging", Pool.PAGEABLE, reorder, "weights", "decode")
        decode += reorder
        if decoder_pool == Pool.DEVICE:
            # The reader in codec._load_stock double-buffers each parameter,
            # including separate Q/K/V projections and FP32 norm gains.
            layer = codec.decoder.transformer_blocks[0]
            sizes = tuple(p.nbytes for p in layer.parameters())
            add(
                "VAE pinned layer buffers",
                Pool.PINNED,
                2 * sum(map(pinned_allocation_bytes, sizes)),
                "weights",
                "decode",
            )
            decode += 2 * sum(sizes)
    add("decoder weights", decoder_pool, codec_bytes, "weights", "decode")
    if not codec.post_quant_conv.weight.is_meta:
        add("resident CPU codec", Pool.PAGEABLE, codec_bytes, "weights", "sampling")
    add("decoder tile workspace", decoder_pool, workspace, "workspace", "decode")
    add("CPU pixel canvas", Pool.PAGEABLE, plane * g.frames, "output", "decode")
    add(
        "decoder pixel temporaries",
        decoder_pool,
        pixels - plane * g.frames,
        "workspace",
        "decode",
    )
    add("decoder latent workspace", decoder_pool, latent, "latents", "decode")
    add("CPU audio result", Pool.PAGEABLE, 4 * 64 * g.audio_t, "output", "decode")
    if audio_vae_checkpoint is not None:
        audio = inspect_audio_vae_checkpoint(audio_vae_checkpoint)
        phases = (*phases, "audio")
        audio_weights = sum(t.nbytes for t in audio.state_dict().values())
        waveform = 2 * g.audio_t * audio.samples_per_latent * 4
        # The last 2x resampler holds residuals and expanded SnakeBeta intermediates.
        channels = audio.config.decoder_dim // (2 ** len(audio.config.decoder_rates))
        scratch_audio = 10 * channels * waveform
        carry = resident + inputs.latents.video.nbytes + inputs.latents.audio.nbytes
        if not codec.post_quant_conv.weight.is_meta:
            carry += codec_bytes
        add("audio decoder weights", Pool.PAGEABLE, audio_weights, "weights", "audio")
        add("audio activations", Pool.PAGEABLE, scratch_audio, "workspace", "audio")
        add("stereo waveform", Pool.PAGEABLE, waveform, "output", "audio")
        add("retained CPU inputs and results", Pool.PAGEABLE, carry, "inputs", "audio")
        decode = max(decode, carry + audio_weights + scratch_audio + waveform)
    base = next(
        row
        for row in PhasePlan(phases, tuple(spans)).envelopes
        if row.phase == "sampling"
    )
    # Only the qualified cache layouts use split QKV. Keep greedy placement
    # for both the candidate and the original staged retry.
    residency = None
    if (
        cuda
        and sparse_stream
        and attention_policy.kv_dtype == "bf16"
        and host_weight_slots == _HOST_SLOTS
        and not inputs.keyframes
        and not inputs.references
        and not loras
        and not teacache_policy.threshold
        and not token_merge_policy.ratio
        and not attention_policy.dense_sigma
        and not attention_policy.dense_boundary_blocks
    ):
        # Three axes of 16 frequencies, four copies per fused row.
        table = tokens * 48 * 4 * size
        peak = _streamed_qkv_peak(
            checkpoint,
            budget,
            base,
            tile=tile,
            tokens=tokens,
            retained_device=retained_weights + activations,
            sampling=sampling,
            table=table,
        )
        if peak is not None:
            expansion = peak - base.device_bytes - table
            logical = sampling + tile + table + expansion
            candidate = plan_video_residency(
                checkpoint,
                peak,
                base.host_bytes,
                budget,
                steps=steps,
                device=device,
                device_cache_limit=_RESIDENT_CEILING - peak,
                base_sampling_pinned=base.pinned_bytes,
                base_sampling_logical=logical,
            )
            if candidate.vram_blocks in (0, 3) and not candidate.host_blocks:
                residency = candidate
                host_weight_slots = _QKV_HOST_SLOTS
                sampling = logical
                add(
                    "fused rotation table",
                    Pool.DEVICE,
                    table,
                    "activations",
                    "sampling",
                )
                if expansion:
                    add(
                        "resident attention headroom",
                        Pool.DEVICE,
                        expansion,
                        "workspace",
                        "sampling",
                    )

    stream_qkv = residency is not None
    if residency is None:
        residency = plan_video_residency(
            checkpoint,
            base.device_bytes,
            base.host_bytes,
            budget,
            steps=steps,
            device=device,
            base_sampling_pinned=base.pinned_bytes,
            base_sampling_logical=sampling,
        )
    vram = residency.vram_blocks
    host = residency.host_blocks
    pinned_host = residency.pinned_host_blocks
    pageable_host = residency.pageable_host_blocks
    charge = _resident_block_bytes(checkpoint) if vram or host else 0
    sampling += (vram + host) * charge
    if vram:
        add("resident device blocks", Pool.DEVICE, vram * charge, "weights", "sampling")
    if pinned_host:
        add(
            "resident pinned host blocks",
            Pool.PINNED,
            pinned_host * _resident_pinned_block_bytes(checkpoint),
            "weights",
            "sampling",
        )
    if pageable_host:
        add(
            "resident pageable host blocks",
            Pool.PAGEABLE,
            pageable_host * charge,
            "weights",
            "sampling",
        )
    admission = PhasePlan(
        phases,
        tuple(spans),
        assumptions=(
            "Legacy logical peaks retained independently of domain admission",
            (
                "Flash SDPA"
                if attention_policy.mode == "dense"
                else attention_policy.mode
            )
            + " and 256-row FFN; excludes backend workspaces, allocator slack and file cache",
            "Host includes pinned allocations, rounded separately per fresh tensor",
        ),
    ).admit(
        DomainBudget(
            device_bytes=budget.device_bytes,
            pinned_bytes=budget.pinned_bytes,
            host_bytes=budget.host_bytes,
            max_combined_bytes=None,
        )
    )
    if not admission.feasible:
        contributors = ", ".join(
            f"{span.name}={span.nbytes}" for span in admission.peak_contributors[:3]
        )
        raise MemoryError(
            f"{admission.rejection_reason}; top contributors: {contributors}"
        )
    estimate = VideoAdmissionEstimate(
        tokens,
        2 * tile,
        host_weight_slots * tile,
        scratch,
        sampling,
        decode,
        conditioning_bytes,
        admission,
        vram,
        host,
        pinned_host,
        pageable_host,
        persistent_weight_reader=stream_qkv,
        host_weight_slots=host_weight_slots,
        stream_qkv=stream_qkv,
        resident_max_heads=MAX_RESIDENT_HEADS if stream_qkv else None,
    )
    if estimate.peak_bytes > budget.max_bytes:
        raise MemoryError(
            f"Video budget {budget.max_bytes} bytes exceeded: conditioning={conditioning_bytes}, sampling={sampling}, decode={decode}"
        )
    if stream_qkv:
        # Include cached weights in the limit and retain the staged fallback.
        envelope = next(row for row in admission.envelopes if row.phase == "sampling")
        estimate = replace(estimate, resident_attention_bytes=envelope.device_bytes)
    return estimate


def _export_media(
    spec: VideoRequestSpec, latents: torch.Tensor, recorder: StageRecorder
) -> str | None:
    checkpoint = spec.audio_decoder
    if checkpoint is None:
        if spec.output_mp4 is not None:
            with _publishing():
                save_video_mp4(
                    spec.output_dir, spec.output_mp4, frame_count=spec.frames
                )
        return None
    decoder = load_audio_vae_decoder(checkpoint)
    recorder.finish("audio_vae_load")
    waveform = decode_audio_latents(decoder, latents)
    del decoder
    recorder.finish("audio_vae_decode")
    with _publishing(), TemporaryDirectory(dir=spec.output_dir) as temp:
        wav = spec.output_wav or Path(temp) / "audio.wav"
        digest = save_audio_wav(waveform, wav)
        recorder.finish("wav_save")
        if spec.output_mp4 is not None:
            save_video_mp4(
                spec.output_dir, spec.output_mp4, wav_path=wav, frame_count=spec.frames
            )
    return digest if spec.output_wav is not None else None


def run_video_request(
    spec: VideoRequestSpec,
    inputs: VideoSamplerInputs,
    codec: VideoCodec,
    budget: VideoBudget,
    *,
    conditioning_bytes: int = 0,
    conditioning_seconds: float = 0,
    conditioning_spans: tuple[ResourceSpan, ...] = (),
) -> VideoExecutionResult:
    """Admit before loading weights. A stock VAE takes precedence over the supplied codec."""
    recorder = StageRecorder(
        "cuda" in (torch.device(spec.device).type, spec.vae_device)
    )
    start = perf_counter()
    checkpoint = inspect_video_checkpoint(spec.checkpoint)
    geometry = resolve_video_geometry(spec.width, spec.height, spec.frames)
    if spec.vae_checkpoint is not None and not codec.post_quant_conv.weight.is_meta:
        codec = load_video_vae_decoder(
            spec.vae_checkpoint,
            device="meta",
            include_encoder=False,
            dtype=_VAE_DTYPES[spec.vae_dtype],
        )
    estimate = estimate_video_request(
        checkpoint,
        geometry,
        inputs,
        codec,
        budget,
        steps=len(spec.sigmas) - 1,
        loras=spec.loras,
        attention_policy=spec.attention_policy,
        teacache_policy=spec.teacache_policy,
        token_merge_policy=spec.token_merge_policy,
        host_weight_slots=spec.host_weight_slots,
        conditioning_bytes=conditioning_bytes,
        device=spec.device,
        vae_device=spec.vae_device,
        vae_streaming=spec.vae_streaming,
        audio_vae_checkpoint=spec.audio_decoder,
        conditioning_spans=conditioning_spans,
    )
    stats = VideoSamplerStats()
    if spec.profile_ring:
        stats.ring_profile = RingProfileStats()
    recorder.finish("admission")
    admitted = perf_counter()
    # Disallow quadratic attention score allocations on CUDA; CPU uses math SDPA.
    attention = (
        sdpa_kernel(SDPBackend.FLASH_ATTENTION)
        if torch.device(spec.device).type == "cuda"
        else nullcontext()
    )
    with attention:
        latents = sample_video(
            checkpoint,
            geometry,
            inputs,
            spec.sigmas,
            stats=stats,
            loras=spec.loras,
            attention_policy=spec.attention_policy,
            teacache_policy=spec.teacache_policy,
            token_merge_policy=spec.token_merge_policy,
            host_weight_slots=estimate.host_weight_slots,
            device=spec.device,
            residency=VideoResidencyPlan(
                estimate.resident_vram_blocks,
                estimate.resident_host_blocks,
                resident_attention_bytes=estimate.resident_attention_bytes,
                pinned_host_blocks=estimate.resident_pinned_host_blocks,
                pageable_host_blocks=estimate.resident_pageable_host_blocks,
                resident_max_heads=estimate.resident_max_heads,
                stream_qkv=estimate.stream_qkv,
            ),
        )
    sampled = perf_counter()
    recorder.finish("sampling")
    if spec.vae_checkpoint is not None and torch.device(spec.device).type == "cuda":
        release_cuda_cache()
    # The VAE may need math SDPA (including CUDA FP32).
    if spec.vae_streaming and spec.vae_checkpoint is not None:
        rgb = decode_video_latents_streamed(
            spec.vae_checkpoint,
            latents.video,
            device=spec.vae_device,
            dtype=_VAE_DTYPES[spec.vae_dtype],
            frames=geometry.frames,
        )
    else:
        if spec.vae_checkpoint is not None:
            codec = load_video_vae_decoder(
                spec.vae_checkpoint,
                device=spec.vae_device,
                dtype=_VAE_DTYPES[spec.vae_dtype],
                include_encoder=False,
            )
            recorder.finish("video_vae_load")
        rgb = decode_video_latents(codec, latents.video, frames=geometry.frames)
    recorder.finish("video_vae_decode")
    del codec
    if spec.vae_device == "cuda":
        release_cuda_cache()
    recorder.finish("video_vae_release")
    decoded = perf_counter()
    audio_rms = latents.audio.float().square().mean().sqrt()
    if not torch.isfinite(audio_rms):
        raise ValueError("Non-finite audio latents")
    _validate_destinations(spec)
    with _publishing():
        hashes = save_video_frames(rgb, spec.output_dir)
        if spec.preview_gif is not None:
            save_video_gif(rgb, spec.preview_gif)
    del rgb
    published = perf_counter()
    recorder.finish("frame_publication")
    digest = _export_media(spec, latents.audio, recorder)
    recorder.finish("media_export")
    timings = {
        "admission": admitted - start,
        "sampling": sampled - admitted,
        "decode": decoded - sampled,
        "publication": published - decoded,
    }
    if spec.output_wav is not None or spec.output_mp4 is not None:
        timings["media_export"] = perf_counter() - published
    if conditioning_bytes:
        timings["conditioning"] = conditioning_seconds
    return VideoExecutionResult(
        estimate,
        timings,
        tuple(stats.block_visits),
        tuple(hashes),
        tuple(latents.audio.shape),
        audio_rms.item(),
        digest,
        stats,
        recorder.phases,
    )


@dataclass(frozen=True)
class SyntheticVideo:
    """CPU admission state for seeded noise and optional trained conditioning."""

    spec: VideoRequestSpec
    budget: VideoBudget
    estimate: VideoAdmissionEstimate
    shapes: VideoSamplerInputs
    codec: VideoCodec
    prompt: VideoPrompt | None = None
    conditioning_spans: tuple[ResourceSpan, ...] = ()

    def run(self, seed: int) -> VideoExecutionResult:
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def noise(shape: torch.Tensor) -> torch.Tensor:
            return torch.randn(
                shape.size(), dtype=shape.dtype, device="cpu", generator=generator
            )

        spec = self.spec
        recorder = StageRecorder(torch.device(spec.device).type == "cuda")
        start = perf_counter()
        text = (
            noise(self.shapes.text)
            if self.prompt is None
            else encode_prompt(self.prompt, device=spec.device)
        )
        recorder.finish("text_encode")
        keys = ()
        for frame_index, path in (
            (0, spec.keyframe),
            (spec.frames - 1, spec.last_keyframe),
        ):
            if path is None or spec.vae_checkpoint is None:
                continue
            g = resolve_video_geometry(spec.width, spec.height, spec.frames)
            latent = encode_keyframe(path, spec.vae_checkpoint, g, device=spec.device)
            keys += ((Keyframe(frame_index), VideoConditioningLatents(video=latent)),)
        references: list[tuple[Reference, VideoConditioningLatents]] = []
        if spec.vae_checkpoint is not None:
            for path, (ref, _) in zip(
                (*spec.reference_images, *spec.reference_videos),
                self.shapes.references,
                strict=True,
            ):
                grid = resolve_video_geometry(
                    spec.width, spec.height, latent_t=ref.latent_t
                )
                encode = encode_keyframe if ref.image else encode_reference_video
                latent = encode(path, spec.vae_checkpoint, grid)
                references.append((ref, VideoConditioningLatents(video=latent)))
        recorder.finish("ref_or_keyframe_encode")
        elapsed = perf_counter() - start
        latents = self.shapes.latents
        inputs = VideoSamplerInputs(
            text,
            VideoLatents(noise(latents.video), noise(latents.audio)),
            keyframes=keys,
            references=tuple(references),
            text_tags=(
                torch.tensor(self.prompt.text_tags, dtype=torch.long)
                if self.prompt is not None and self.prompt.text_tags is not None
                else None
            ),
            seed=seed,
        )
        recorder.finish("input_setup")
        result = run_video_request(
            self.spec,
            inputs,
            self.codec,
            self.budget,
            conditioning_bytes=self.estimate.conditioning_bytes,
            conditioning_seconds=elapsed,
            **(
                {"conditioning_spans": self.conditioning_spans}
                if self.conditioning_spans
                else {}
            ),
        )

        return replace(result, stages={**recorder.phases, **result.stages})


def prepare_synthetic_video(
    spec: VideoRequestSpec,
    budget: VideoBudget,
    *,
    dtype: str,
    text_tokens: int,
    audio_tokens: int | None,
    precision: str | None = None,
) -> SyntheticVideo:
    """Admit with shape-only inputs before allocating noise or opening CUDA."""
    g = resolve_video_geometry(spec.width, spec.height, spec.frames)
    _validate_destinations(spec)
    if audio_tokens is not None and audio_tokens != 2 * g.audio_t:
        raise ValueError(
            f"Expected {2 * g.audio_t} packed stereo audio tokens for {g.frames} frames"
        )
    index = inspect_video_checkpoint(spec.checkpoint)
    if precision is not None:
        expected = {"pruned-int8": torch.int8, "pruned-bf16": torch.bfloat16}.get(
            precision
        )
        if expected is None or any(
            matrix.dtype != expected
            for layer in index.block_names
            for matrix in index.matrices[layer].values()
        ):
            raise ValueError(f"Video checkpoint projections do not match {precision}")
    if str(index.dtype) != f"torch.{dtype}":
        raise ValueError(
            f"Requested dtype {dtype} does not match checkpoint {index.dtype}"
        )
    if spec.vae_checkpoint is not None:
        codec = load_video_vae_decoder(
            spec.vae_checkpoint,
            device="meta",
            include_encoder=False,
            dtype=_VAE_DTYPES[spec.vae_dtype],
        )
    else:
        # Keep the test decoder fixed across seeds and preserve the caller's RNG.
        config = VideoCodecConfig(
            decoder_num_layers=1,
            decoder_num_attention_heads=1,
            decoder_attention_head_dim=16,
        )
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(42)
            codec = VideoCodec(config, decode_only=True).eval()

    def shape(*dims: int) -> torch.Tensor:
        return torch.empty(dims, dtype=index.dtype, device="meta")

    prompt = None
    conditioning_device = conditioning_pinned = conditioning_host = 0
    conditioning = 0
    text = shape(text_tokens, index.text_dim)
    if spec.prompt is not None and spec.text_encoder_pack is not None:
        prompt = prepare_prompt(
            spec.text_encoder_pack, spec.prompt, index.text_dim, keyframe=spec.keyframe
        )
        text = torch.empty(
            (len(prompt.ids), index.text_dim), device="meta", dtype=torch.float32
        )
        conditioning = prompt.estimated_bytes
        if torch.device(spec.device).type == "cuda":
            # prepare_prompt includes one device chunk and one pinned staging chunk.
            conditioning_pinned = 16 << 20
            conditioning_device = conditioning - conditioning_pinned
            conditioning_host = text.nbytes
        else:
            conditioning_host = conditioning
    keys = ()
    retained_latent_bytes = 0
    for frame_index, path in (
        (0, spec.keyframe),
        (spec.frames - 1, spec.last_keyframe),
    ):
        if path is None or spec.vae_checkpoint is None:
            continue
        latent = torch.empty(
            (1, 24, 1, g.latent_h, g.latent_w), device="meta", dtype=torch.float32
        )
        encoder_bytes = keyframe_bytes(path, spec.vae_checkpoint, g)
        key_work = text.nbytes + retained_latent_bytes + encoder_bytes
        if torch.device(spec.device).type == "cuda":
            # Qwen releases its device allocations before the VAE starts.
            conditioning_device = max(conditioning_device, encoder_bytes)
            host = (
                text.nbytes
                + retained_latent_bytes
                + 4 * 3 * g.width * g.height
                + latent.nbytes
            )
            conditioning_host = max(conditioning_host, host)
            key_work = host + encoder_bytes
        else:
            conditioning_host = max(conditioning_host, key_work)
        conditioning = max(conditioning, key_work)
        keys += ((Keyframe(frame_index), VideoConditioningLatents(video=latent)),)
        retained_latent_bytes += latent.nbytes
    references: list[tuple[Reference, VideoConditioningLatents]] = []
    if spec.vae_checkpoint is not None:
        for image, paths in (
            (True, spec.reference_images),
            (False, spec.reference_videos),
        ):
            for path in paths:
                if image:
                    grid = resolve_video_geometry(g.width, g.height, 1)
                    encoder_bytes = keyframe_bytes(path, spec.vae_checkpoint, grid)
                else:
                    grid, encoder_bytes = reference_video_plan(
                        path, spec.vae_checkpoint, g
                    )
                ref = Reference(
                    grid.latent_t, grid.latent_h, grid.latent_w, image=image
                )
                latent = torch.empty(
                    (1, 24, grid.latent_t, grid.latent_h, grid.latent_w),
                    device="meta",
                    dtype=torch.float32,
                )
                retained_latent_bytes += latent.nbytes
                work = text.nbytes + retained_latent_bytes + encoder_bytes
                conditioning_host = max(conditioning_host, work)
                conditioning = max(conditioning, work)
                references.append((ref, VideoConditioningLatents(video=latent)))
    shapes = VideoSamplerInputs(
        text,
        VideoLatents(
            # Keep solver carry in FP32 independently of model execution dtype.
            torch.empty(
                (1, 24, g.latent_t, g.latent_h, g.latent_w),
                dtype=torch.float32,
                device="meta",
            ),
            torch.empty((1, 32, 2, g.audio_t), dtype=torch.float32, device="meta"),
        ),
        keyframes=keys,
        references=tuple(references),
        text_tags=(
            torch.empty(len(prompt.ids), dtype=torch.long, device="meta")
            if prompt is not None and prompt.text_tags is not None
            else None
        ),
    )
    conditioning_spans = tuple(
        ResourceSpan(name, pool, charge, frozenset({"conditioning"}), "encoder")
        for name, pool, charge in (
            ("Device conditioning work", Pool.DEVICE, conditioning_device),
            (
                "Qwen pinned staging",
                Pool.PINNED,
                pinned_allocation_bytes(conditioning_pinned),
            ),
            ("CPU conditioning work", Pool.PAGEABLE, conditioning_host),
        )
        if charge
    )
    estimate = estimate_video_request(
        index,
        g,
        shapes,
        codec,
        budget,
        steps=len(spec.sigmas) - 1,
        loras=spec.loras,
        attention_policy=spec.attention_policy,
        teacache_policy=spec.teacache_policy,
        token_merge_policy=spec.token_merge_policy,
        host_weight_slots=spec.host_weight_slots,
        conditioning_bytes=conditioning,
        device=spec.device,
        vae_device=spec.vae_device,
        vae_streaming=spec.vae_streaming,
        audio_vae_checkpoint=spec.audio_decoder,
        conditioning_spans=conditioning_spans,
    )
    return SyntheticVideo(
        spec, budget, estimate, shapes, codec, prompt, conditioning_spans
    )
