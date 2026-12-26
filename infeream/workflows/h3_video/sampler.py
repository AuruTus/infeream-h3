"""Streamed audiovisual latent denoising with one checkpoint and one projection ring."""

import math
import os
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from infeream.adapters.h3.video_attention import (
    AttentionPolicy,
    build_video_attention_fn,
    build_video_chunked_attention_fn,
)
from infeream.adapters.h3.video_checkpoint import VideoCheckpointIndex
from infeream.adapters.h3.video_geometry import (
    Keyframe,
    Reference,
    VideoGeometry,
    build_video_layout,
    build_video_rotation,
    pack_audio,
    patchify_video,
    resolve_video_geometry,
    unpack_audio,
    unpatchify_video,
)
from infeream.adapters.lora import load_video_loras
from infeream.graph.loop import LoopRegion
from infeream.graph.model import GraphNode, ModelDAG, TensorDependency
from infeream.module.denoisers.image_pruned import interpolate_adaln_curve
from infeream.module.denoisers.video_stream_block import (
    AttentionFn,
    RefinerCondition,
    VideoCondition,
)
from infeream.runtime.streaming.ring import (
    RingProfileStats,
    SubBlockStreamPipeline,
    SubBlockTilePlan,
    clear_borrowed_frames,
    is_pinned_allocation_error,
)
from infeream.workflows.h3_video.block import (
    BlockLoras,
    CachedBlockWeights,
    cached_conditioning_specs,
    run_cached_video_block,
    run_video_block,
)
from infeream.workflows.h3_video.flow import VISUAL_TIME, FlowClock, native_velocity
from infeream.workflows.h3_video.scheduler import (
    SchedulingPolicy,
    VideoResearchOverrides,
)
from infeream.workflows.h3_video.temporal_kv import temporal_kv_attention
from infeream.workflows.h3_video.token_merge import (
    DEFAULT_TOKEN_MERGE_POLICY,
    AdaptiveSchedule,
    ResidualHistory,
    TokenMergePolicy,
    apply_temporal_merge,
    plan_temporal_merge,
    unmerge_temporal_residual,
)

DEFAULT_ATTENTION_POLICY = AttentionPolicy()
_LATENT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_HOST_SLOTS = 2
_FINAL_HEAD_CHUNK = 2048
_DEVICE_SLOTS = 2
_DENOISING_BODY = ModelDAG(
    nodes=(GraphNode("update", ("latents", "step"), ("next_latents",)),),
    inputs=("latents", "step"),
    tensor_dependencies=(
        TensorDependency(None, "latents", "update", "latents"),
        TensorDependency(None, "step", "update", "step"),
    ),
)


@dataclass(frozen=True)
class VideoLatents:
    """Unpacked public latents, or packed video/audio rows inside the loop."""

    video: Tensor
    audio: Tensor


@dataclass(frozen=True)
class VideoConditioningLatents:
    """Optional unpacked video and audio, as specified by a keyframe or reference."""

    video: Tensor | None = None
    audio: Tensor | None = None


@dataclass(frozen=True)
class VideoSamplerInputs:
    """Precomputed CPU text [N,text_dim] and initial audiovisual latents."""

    text: Tensor
    latents: VideoLatents
    keyframes: tuple[tuple[Keyframe, VideoConditioningLatents], ...] = ()
    references: tuple[tuple[Reference, VideoConditioningLatents], ...] = ()
    text_tags: Tensor | None = None
    seed: int = 0


@dataclass(frozen=True)
class VideoResidencyPlan:
    """Consecutive main blocks on device, then pinned host RAM, then pageable RAM."""

    vram_blocks: int = 0
    host_blocks: int = 0
    resident_attention_bytes: int = 0
    pinned_host_blocks: int = 0
    pageable_host_blocks: int = 0
    resident_max_heads: int | None = None

    def __post_init__(self) -> None:
        if any(
            type(n) is not int or n < 0
            for n in (
                self.vram_blocks,
                self.host_blocks,
                self.resident_attention_bytes,
                self.pinned_host_blocks,
                self.pageable_host_blocks,
            )
        ):
            raise ValueError("Expected nonnegative integer residency counts and bytes")
        if self.resident_max_heads is not None and (
            type(self.resident_max_heads) is not int or self.resident_max_heads < 1
        ):
            raise ValueError("resident_max_heads must be a positive integer or None")
        if (
            self.host_blocks
            and self.pinned_host_blocks == 0
            and self.pageable_host_blocks == 0
        ):
            object.__setattr__(self, "pageable_host_blocks", self.host_blocks)
        if self.host_blocks != self.pinned_host_blocks + self.pageable_host_blocks:
            raise ValueError(
                "host_blocks must equal pinned_host_blocks + pageable_host_blocks"
            )


_RESEARCH_VIDEO_OVERRIDES: ContextVar[VideoResearchOverrides | None] = ContextVar(
    "infeream_h3_video_research_overrides", default=None
)


def active_research_video_overrides() -> VideoResearchOverrides | None:
    """Return the active research-only override scope, or None."""
    return _RESEARCH_VIDEO_OVERRIDES.get()


@contextmanager
def research_video_overrides(
    *,
    max_resident_heads: int | None = None,
    max_vram_blocks: int | None = None,
    max_pinned_host_blocks: int | None = None,
    max_pageable_host_blocks: int | None = None,
    scheduling_policy: SchedulingPolicy | None = None,
) -> Generator[VideoResearchOverrides]:
    """Bind downward-only research caps and scheduling policy for this context."""
    overrides = VideoResearchOverrides(
        max_resident_heads=max_resident_heads,
        max_vram_blocks=max_vram_blocks,
        max_pinned_host_blocks=max_pinned_host_blocks,
        max_pageable_host_blocks=max_pageable_host_blocks,
        scheduling_policy=scheduling_policy,
    )
    token = _RESEARCH_VIDEO_OVERRIDES.set(overrides)
    try:
        yield overrides
    finally:
        _RESEARCH_VIDEO_OVERRIDES.reset(token)


def parse_sm89_r1_bytes() -> int:
    """Read an unsigned decimal byte count. Unset disables the hint."""
    raw = os.environ.get("INFEREAM_SM89_R1")
    if raw is None:
        return 0
    if not raw.isascii() or not raw.isdecimal():
        raise ValueError(
            f"INFEREAM_SM89_R1 must be a nonnegative integer byte count, got {raw!r}"
        )
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError("INFEREAM_SM89_R1 byte count is too long") from error


def parse_sm89_r3_enabled() -> bool:
    """Parse INFEREAM_SM89_R3 as a strict flag (unset/''/'0' -> False, '1' -> True)."""
    raw = os.environ.get("INFEREAM_SM89_R3")
    if raw in (None, "", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"INFEREAM_SM89_R3 must be '0', '1', or empty/unset, got {raw!r}")


@dataclass(frozen=True)
class VideoStreamingSettings:
    """Snapshot streaming controls and research caps once per request."""

    attention_hint_bytes: int = field(init=False, default_factory=parse_sm89_r1_bytes)
    persistent_weight_reader: bool = field(
        init=False, default_factory=parse_sm89_r3_enabled
    )
    overrides: VideoResearchOverrides = field(
        init=False,
        default_factory=lambda: (
            active_research_video_overrides() or VideoResearchOverrides()
        ),
    )


@dataclass(frozen=True)
class TeaCachePolicy:
    """Approximate reuse below an accumulated relative L1 threshold (zero disables)."""

    threshold: float = 0.0
    start_step: int = 2
    max_consecutive: int = 1

    def __post_init__(self) -> None:
        if (
            type(self.threshold) not in (int, float)
            or not 0 <= self.threshold < math.inf
        ):
            raise ValueError("Expected a finite nonnegative TeaCache threshold")
        for name in ("start_step", "max_consecutive"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"Expected TeaCache {name} >= 1")

    def host_bytes(self, tokens: int, hidden: int, itemsize: int) -> int:
        """Residual plus the larger of blocking transfer and probe scratch."""
        if not self.threshold:
            return 0
        probe = min(tokens, _PROBE_ROWS) * 4
        transfer = min(tokens, _TRANSFER_ROWS) * itemsize
        return hidden * (tokens * itemsize + max(transfer + probe, 3 * probe))


DEFAULT_TEACACHE_POLICY = TeaCachePolicy()
_PROBE_ROWS = 256
_TRANSFER_ROWS = 2048


@dataclass
class VideoSamplerStats:
    """Ordered block visits and host wall times without additional CUDA fences.

    Step times include existing block drains but asynchronous final updates
    can overlap the next step or CPU readback. Refiner time covers fixed
    conditioning, including text and any keyframe/reference projections.
    Ring cache counters count main block visits, excluding text refiners.
    """

    block_visits: list[tuple[int, str]] = field(default_factory=list)
    disk_block_reads: int = 0
    vram_cache_hits: int = 0
    host_cache_hits: int = 0
    teacache_skips: int = 0
    teacache_diffs: list[float] = field(default_factory=list)
    token_merge_steps: int = 0
    merged_tokens_saved: int = 0
    step_seconds: list[float] = field(default_factory=list)
    refiner_seconds: float = 0.0
    ring_profile: RingProfileStats | None = None
    host_pin_fallbacks: int = 0
    pinned_host_blocks_allocated: int = 0
    pageable_host_blocks_allocated: int = 0


@dataclass
class _TeaCache:
    """One trajectory owns the CPU probe and residual. All copies are blocking."""

    policy: TeaCachePolicy
    previous: Tensor | None = None
    residual: Tensor | None = None
    accumulated: float = 0.0
    consecutive: int = 0

    def reuse(
        self,
        hidden: Tensor,
        condition: VideoCondition,
        video: slice,
        step: int,
        final: int,
        stats: VideoSamplerStats | None,
    ) -> bool:
        # Target video has its own AdaLN row. Exclude invariant prefix tokens.
        count = min(_PROBE_ROWS, video.stop - video.start)
        start = video.start + (video.stop - video.start - count) // 2
        probe = (
            condition.normalized_slice(hidden, 0, start, start + count).cpu().float()
        )
        previous, self.previous = self.previous, probe
        if previous is not None and self.residual is not None:
            diff = (
                (probe - previous).abs_().mean()
                / previous.abs_().mean().clamp_min_(1e-8)
            ).item()
            if stats is not None:
                stats.teacache_diffs.append(diff)
            del previous
            self.accumulated += diff
            if (
                self.policy.start_step <= step < final
                and self.consecutive < self.policy.max_consecutive
                and self.accumulated < self.policy.threshold
            ):
                for rows, delta in zip(
                    hidden.split(_TRANSFER_ROWS),
                    self.residual.split(_TRANSFER_ROWS),
                    strict=True,
                ):
                    rows.copy_(rows.cpu().add_(delta))
                self.consecutive += 1
                if stats is not None:
                    stats.teacache_skips += 1
                return True

        # Snapshot before any block can mutate hidden. Reuse the same CPU storage
        # for the output-minus-input residual after the last block.
        if self.residual is None:
            self.residual = torch.empty_like(hidden, device="cpu")
        self.residual.copy_(hidden)
        self.consecutive = 0
        self.accumulated = 0.0
        return False

    def finish(self, hidden: Tensor) -> None:
        assert self.residual is not None
        for rows, original in zip(
            hidden.split(_TRANSFER_ROWS),
            self.residual.split(_TRANSFER_ROWS),
            strict=True,
        ):
            torch.sub(rows.cpu(), original, out=original)


class _BlockOptions(TypedDict, total=False):
    attention_fn: AttentionFn | None
    chunked_attention: AttentionFn
    resident_bytes: int
    resident_max_heads: int | None
    loras: BlockLoras


def _merged_sparse_attention(
    policy: AttentionPolicy,
    device: str,
    prefix: int,
    video_tokens: int,
    copy_stream: torch.cuda.Stream | None = None,
) -> AttentionFn | None:
    """Selected rows no longer form a rectangular spatiotemporal grid."""
    if policy.mode not in ("sparse_stream_kv", "sparse_3d"):
        return None
    linear = replace(policy, brick=(1, 1, policy.block_size))
    grid = (1, 1, video_tokens)
    if policy.mode == "sparse_stream_kv":
        return build_video_chunked_attention_fn(
            linear,
            device=device,
            grid=grid,
            prefix_tokens=prefix,
            copy_stream=copy_stream,
        )
    return build_video_attention_fn(linear, grid=grid, prefix_tokens=prefix)


def _validate_cpu_tensor(tensor: Tensor, shape: tuple[int, ...], name: str) -> None:
    if (
        tensor.shape != shape
        or tensor.device.type != "cpu"
        or tensor.dtype not in _LATENT_DTYPES
        or tensor.layout != torch.strided
    ):
        raise ValueError(f"Expected CPU floating {name} with shape {shape}")


def _pack_conditioning(
    name: str,
    latents: VideoConditioningLatents,
    t: int,
    h: int,
    w: int,
    audio_t: int,
) -> dict[str, Tensor]:
    rows = {}
    for modality, frames, tensor, shape, pack in (
        ("video", t, latents.video, (1, 24, t, h, w), patchify_video),
        ("audio", audio_t, latents.audio, (1, 32, 2, audio_t), pack_audio),
    ):
        if (tensor is None) != (frames == 0):
            raise ValueError(f"{name} {modality} presence must match the layout")
        if tensor is not None:
            _validate_cpu_tensor(tensor, shape, f"{name} {modality}")
            rows[modality] = pack(tensor)
    return rows


@contextmanager
def _closing(close: Callable[[], None]) -> Generator[None]:
    primary = None
    try:
        yield
    except BaseException as error:
        primary = error
        # Unwound callbacks can retain borrowed tiles and private CUDA tensors.
        # Keep the traceback's stack and release its frame locals before closing.
        clear_borrowed_frames(error)
        raise
    finally:
        try:
            close()
        except BaseException as cleanup:
            if primary is None:
                raise
            primary.add_note(f"Video sampler cleanup failed: {cleanup}")


def _release_cuda_memory() -> None:
    if torch.cuda.is_initialized():
        with (
            _closing(torch.accelerator.memory.empty_host_cache),
            _closing(torch.cuda.empty_cache),
        ):
            clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if clear_workspaces is not None:
                clear_workspaces()


class _PinnedAllocationFailed(MemoryError):
    """Only raised by the optional host cache's pinned allocator."""


def _alloc_cached_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    target: str,
    *,
    pin_memory: bool = False,
    fallback: bool = True,
) -> Tensor:
    """Allocate cached block storage, pinning CPU host buffers when requested."""
    if pin_memory and torch.device(target).type == "cpu":
        try:
            return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        except (RuntimeError, MemoryError) as error:
            if not is_pinned_allocation_error(error):
                raise
            if not fallback:
                raise _PinnedAllocationFailed("Unable to pin host cache") from error
    return torch.empty(shape, dtype=dtype, device=target)


def _move_cached_tensor(
    tensor: Tensor,
    target: str | torch.device,
    *,
    pin_memory: bool = False,
    fallback: bool = True,
) -> Tensor:
    """Move a cached auxiliary tensor to target, pinning CPU copies when requested."""
    if not pin_memory or torch.device(target).type != "cpu":
        return tensor.to(target)
    # Allocate the final destination directly. A D2H/copy failure, including
    # OOM, must never be mistaken for a recoverable pin allocation failure.
    destination = _alloc_cached_tensor(
        tuple(tensor.shape), tensor.dtype, "cpu", pin_memory=True, fallback=fallback
    )
    return destination.copy_(tensor)


def _can_pin_host(device: str) -> bool:
    return torch.device(device).type == "cuda"


def _allocate_cached_block(
    checkpoint: VideoCheckpointIndex,
    block: str,
    scales: dict[str, Tensor],
    convrot: dict[str, int],
    *,
    device: str,
    on_device: bool,
    pin_memory: bool,
    stats: VideoSamplerStats | None,
) -> CachedBlockWeights:
    """Reserve a whole block before capture. Only the sampler publishes it."""
    h, i, f = checkpoint.hidden, checkpoint.inner, checkpoint.ffn
    target = device if on_device else "cpu"
    pinned = not on_device and pin_memory and _can_pin_host(device)

    def build(pin: bool) -> CachedBlockWeights:
        def matrix(key: str, rows: int, cols: int) -> Tensor:
            return _alloc_cached_tensor(
                (rows, cols),
                checkpoint.matrices[block][key].dtype,
                target,
                pin_memory=pin,
                fallback=False,
            )

        # Reserve even the last norm before publishing the block. A late
        # failure can then discard private storage without copying unfilled
        # matrices or holding two blocks. Other tiers keep lazy conditioning.
        return CachedBlockWeights(
            matrix("qkv", 3 * i, h),
            matrix("o", h, i),
            matrix("fc1", 2 * f, h),
            matrix("fc2", h, f),
            {
                key: _move_cached_tensor(scale, target, pin_memory=pin, fallback=False)
                for key, scale in scales.items()
            },
            conditioning={
                name: _alloc_cached_tensor(
                    shape, dtype, target, pin_memory=True, fallback=False
                )
                for name, (shape, dtype) in cached_conditioning_specs(
                    checkpoint
                ).items()
            }
            if pin
            else {},
            convrot=convrot,
        )

    try:
        allocated = build(pinned)
    except _PinnedAllocationFailed as error:
        # Drop every traceback-held tensor before trying pageable storage.
        clear_borrowed_frames(error)
        allocated = build(False)
        pinned = False
        if stats is not None:
            stats.host_pin_fallbacks += 1
    if stats is not None and not on_device:
        if pinned:
            stats.pinned_host_blocks_allocated += 1
        else:
            stats.pageable_host_blocks_allocated += 1
    return allocated


def sample_video(
    checkpoint: VideoCheckpointIndex,
    geometry: VideoGeometry,
    inputs: VideoSamplerInputs,
    sigmas: Sequence[float],
    *,
    stats: VideoSamplerStats | None = None,
    device: str = "cpu",
    residency: VideoResidencyPlan = VideoResidencyPlan(),
    loras: tuple[tuple[Path, float], ...] = (),
    attention_policy: AttentionPolicy = DEFAULT_ATTENTION_POLICY,
    teacache_policy: TeaCachePolicy = DEFAULT_TEACACHE_POLICY,
    token_merge_policy: TokenMergePolicy = DEFAULT_TOKEN_MERGE_POLICY,
    host_weight_slots: int = _HOST_SLOTS,
    adaptive: AdaptiveSchedule | None = None,
    kv_correction: bool | None = None,
    streaming: VideoStreamingSettings | None = None,
) -> VideoLatents:
    """Run the velocity-Euler loop and return fresh, unpacked CPU latents.

    Native checkpoints take video sigmas and unscaled audio latents at the
    schedule endpoints. Internally audio runs on its own clock and is carried
    on the video schedule. Visual conditions use seeded 0.999 augmentation.
    For compact checkpoints text and target rows use model time 1-sigma. Keyframes and references use
    clean model time 1. Each block has video/text/audio AdaLN groups in tag
    order. The final affine heads predict velocity and only masked target
    rows carry across steps. Updates use FP32 arithmetic and retain each
    input latent dtype. Strided inputs are accepted and never mutated.

    The sampler owns the checkpoint descriptor and ring. The existing ring
    owns tile buffers. Persistent readers fence reuse by event and drain on close.
    Adaptive windows use device snapshots on the block stream. kv_correction=None
    merges full states, False/True compress only KV without/with log multiplicity.
    host_weight_slots defaults to two for double buffering; one is supported
    with less prefetch overlap. Ring pinned allocation failures are reported
    without retry; host-cached block pin failures fall back cleanly per block
    to pageable storage and increment stats.host_pin_fallbacks.
    """
    if type(host_weight_slots) is not int or host_weight_slots < 1:
        raise ValueError("host_weight_slots must be an integer >= 1")
    streaming = streaming or VideoStreamingSettings()
    exact = resolve_video_geometry(geometry.width, geometry.height, geometry.frames)
    if geometry != exact:
        raise ValueError("Video geometry does not match the exact target grid")
    if residency.vram_blocks + residency.host_blocks > checkpoint.num_layers:
        raise ValueError("Residency exceeds main block count")
    cuda = torch.device(device).type == "cuda"
    attention = (
        sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
        if cuda and checkpoint.native and torch.backends.cuda.math_sdp_enabled()
        else nullcontext()
    )
    with _closing(_release_cuda_memory) if cuda else nullcontext(), attention:
        return _sample_video(
            checkpoint,
            exact,
            inputs,
            sigmas,
            stats,
            device,
            residency,
            loras,
            attention_policy,
            teacache_policy,
            token_merge_policy,
            host_weight_slots,
            adaptive=adaptive,
            kv_correction=kv_correction,
            persistent=streaming.persistent_weight_reader,
        )


def _sample_video(
    checkpoint: VideoCheckpointIndex,
    exact: VideoGeometry,
    inputs: VideoSamplerInputs,
    sigmas: Sequence[float],
    stats: VideoSamplerStats | None,
    device: str,
    residency: VideoResidencyPlan,
    loras: tuple[tuple[Path, float], ...],
    attention_policy: AttentionPolicy,
    teacache_policy: TeaCachePolicy,
    token_merge_policy: TokenMergePolicy = DEFAULT_TOKEN_MERGE_POLICY,
    host_weight_slots: int = _HOST_SLOTS,
    adaptive: AdaptiveSchedule | None = None,
    kv_correction: bool | None = None,
    *,
    persistent: bool,
) -> VideoLatents:
    schedule = tuple(sigmas)
    if adaptive is not None:
        adaptive.validate(len(schedule) - 1, checkpoint.num_layers)
        if (
            attention_policy.mode != "dense"
            and (
                attention_policy.mode != "sparse_stream_kv" or kv_correction is not None
            )
        ) or token_merge_policy.ratio:
            raise ValueError(
                "Adaptive reduction requires dense attention or sparse_stream_kv without KV compression, and legacy merging off"
            )
    elif kv_correction is not None:
        raise ValueError("KV compression requires an adaptive schedule")
    history = ResidualHistory()
    if (
        len(schedule) < 2
        or any(not 0.0 <= sigma <= 1.0 for sigma in schedule)
        or any(a <= b for a, b in pairwise(schedule))
    ):
        raise ValueError("Expected at least two strictly decreasing sigmas in [0, 1]")

    t, h, w = exact.latent_t, exact.latent_h, exact.latent_w
    _validate_cpu_tensor(inputs.latents.video, (1, 24, t, h, w), "target video")
    _validate_cpu_tensor(
        inputs.latents.audio, (1, 32, 2, exact.audio_t), "target audio"
    )
    if inputs.text.ndim != 2:
        raise ValueError("Expected text conditioning with shape [N,text_dim]")
    text_len = len(inputs.text)
    _validate_cpu_tensor(inputs.text, (text_len, checkpoint.text_dim), "text")
    layout = build_video_layout(
        exact,
        text_len,
        keyframes=tuple(key for key, _ in inputs.keyframes),
        references=tuple(ref for ref, _ in inputs.references),
        text_tags=inputs.text_tags,
    )

    grid = (t, h // 2, w // 2)
    prefix_tokens = next(start for start, _, kind in layout.segments if kind == "video")
    # One private DMA stream across both grids. Each sparse visit drains
    # it before publishing CPU output, so no slot survives into the next.
    sparse_copy = (
        torch.cuda.Stream(device=device)
        if adaptive is not None
        and attention_policy.mode == "sparse_stream_kv"
        and torch.device(device).type == "cuda"
        else None
    )
    chunked_attention = build_video_chunked_attention_fn(
        attention_policy,
        copy_stream=sparse_copy,
        device=device,
        grid=grid,
        prefix_tokens=prefix_tokens,
    )
    exact_stream = (
        build_video_chunked_attention_fn(
            replace(attention_policy, mode="stream_kv"), device=device
        )
        if attention_policy.mode == "sparse_stream_kv"
        else None
    )
    attention_fn = (
        None
        if chunked_attention is not None
        else build_video_attention_fn(
            attention_policy, grid=grid, prefix_tokens=prefix_tokens
        )
    )

    # Keep invariant conditioning in the order used by build_video_layout.
    conditioning: list[tuple[str, Tensor]] = []
    for key, latents in inputs.keyframes:
        rows = _pack_conditioning("Keyframe", latents, key.latent_t, h, w, key.audio_t)
        for modality in ("video", "audio"):
            if modality in rows:
                conditioning.append((f"{modality}_patch_proj", rows[modality]))
    for ref, latents in inputs.references:
        rows = _pack_conditioning(
            "Reference", latents, ref.latent_t, ref.latent_h, ref.latent_w, ref.audio_t
        )
        for modality in ("audio", "video"):
            if modality in rows:
                conditioning.append((f"{modality}_patch_proj", rows[modality]))

    # Text follows the video clock even where its modality tags change.
    time_rows = torch.zeros_like(layout.modality_tags)
    for a, b, kind in layout.segments:
        if checkpoint.native:
            time_rows[a:b] = {
                "text": 0,
                "video": 0,
                "audio": 1,
                "cond": 2,
                "ref_img": 2,
                "cond_audio": 3,
                "ref_audio": 3,
            }[kind]
        else:
            time_rows[a:b] = int(kind in ("text", "video", "audio"))
    groups, counts = torch.unique_consecutive(
        layout.modality_tags + 3 * time_rows, return_counts=True
    )
    start = 0
    segments = []
    for group, count in zip(groups.tolist(), counts.tolist(), strict=True):
        segments.append((start, start + count, group))
        start += count
    runs = tuple(segments)
    targets = {
        kind: (slice(a, b), layout.update_mask[a:b].to(device))
        for a, b, kind in layout.segments
        if kind in ("video", "audio")
    }

    state = VideoLatents(
        patchify_video(inputs.latents.video).to(device),
        pack_audio(inputs.latents.audio).to(device),
    )
    loop = LoopRegion(
        _DENOISING_BODY,
        len(schedule) - 1,
        "latents",
        ("update", "next_latents"),
        "step",
    )
    plan = SubBlockTilePlan(
        checkpoint.hidden, checkpoint.inner, checkpoint.ffn, checkpoint.ring_dtype
    )
    fd = os.open(checkpoint.path, os.O_RDONLY)
    with _closing(lambda: os.close(fd)):
        checkpoint.validate_source(os.fstat(fd))
        with safe_open(
            checkpoint.path, framework="pt", device="cpu", backend="pread"
        ) as source:
            checkpoint.validate_source(checkpoint.path.stat())
            dtype = checkpoint.dtype

            def load(name: str) -> Tensor:
                tensor = source.get_tensor(checkpoint.prefix + name)
                if not checkpoint.native:
                    return tensor.to(device)
                fp32 = name.startswith(
                    (
                        "video_patch_proj.",
                        "audio_patch_proj.",
                        "final_layer.video_out.",
                        "final_layer.audio_out.",
                        "time_embedder.",
                        "adaln_t_table",
                    )
                )
                if "adaln_proj." in name and "adaln_t_table" in checkpoint.boundaries:
                    fp32 = True
                return tensor.to(device=device, dtype=torch.float32 if fp32 else dtype)

            def projection_scales(layer: str) -> dict[str, Tensor]:
                scales = {}
                for key, matrix in checkpoint.matrices[layer].items():
                    if matrix.weight_scale is not None:
                        scale = source.get_tensor(
                            checkpoint.prefix + matrix.weight_scale
                        )
                        if matrix.dtype != torch.int8:
                            scale = scale.reshape(())
                        elif scale.ndim > 1:
                            scale = scale.reshape(-1)
                        scales[key] = scale.to(device)
                return scales

            def rotations(layer: str) -> dict[str, int]:
                return {
                    key: matrix.convrot_groupsize
                    for key, matrix in checkpoint.matrices[layer].items()
                    if matrix.convrot_groupsize
                }

            weights = {
                name: load(name)
                for name in checkpoint.boundaries
                if name != "rope.inv_freq"
            }

            def affine(name: str, x: Tensor) -> Tensor:
                weight = weights[f"{name}.weight"]
                return F.linear(x.to(weight), weight, weights[f"{name}.bias"])

            def project(name: str, rows: Tensor) -> Tensor:
                return affine(name, rows).to(dtype)

            def block_options(
                block: str,
                step: int = 0,
                idx: int | None = None,
                sparse_override: AttentionFn | None = None,
            ) -> _BlockOptions:
                # Preserve the original callback signature for unadapted blocks.
                options: _BlockOptions = {}
                if block in adapters:
                    options["loras"] = adapters[block]
                # Text refiners have no video grid. Keep them on exact streaming.
                exact = idx is None or attention_policy.use_dense_for(
                    sigma=schedule[step],
                    block_index=idx,
                    num_blocks=checkpoint.num_layers,
                )
                if chunked_attention is not None:
                    if residency.resident_attention_bytes and idx is not None:
                        options["resident_bytes"] = residency.resident_attention_bytes
                        if residency.resident_max_heads is not None:
                            options["resident_max_heads"] = residency.resident_max_heads
                    options["chunked_attention"] = (
                        exact_stream
                        if exact and exact_stream is not None
                        else sparse_override or chunked_attention
                    )
                    options["attention_fn"] = None
                elif attention_fn is not None and idx is not None:
                    options["attention_fn"] = (
                        None if exact else sparse_override or attention_fn
                    )
                return options

            def prepare_fixed() -> list[Tensor]:
                text = project("condition_proj", inputs.text)
                for layer in checkpoint.refiner_names:
                    condition = RefinerCondition(
                        load(layer + ".norm1.weight"),
                        load(layer + ".norm2.weight"),
                        load(layer + ".attn.q_norm.weight"),
                        load(layer + ".attn.k_norm.weight"),
                    )
                    text = run_video_block(
                        text,
                        condition,
                        ring,
                        fd,
                        matrices=checkpoint.matrices[layer],
                        scales=projection_scales(layer),
                        convrot=rotations(layer),
                        **block_options(layer),
                    )
                    del condition
                if "token_refiner.final_norm.weight" in weights:
                    gain = weights["token_refiner.final_norm.weight"]
                    text = F.rms_norm(text, gain.shape, gain, 1e-5)
                result = [text]
                for name, rows in conditioning:
                    if checkpoint.native and name == "video_patch_proj":
                        rng = torch.Generator(device="cpu").manual_seed(inputs.seed)
                        rows = VISUAL_TIME * rows.float() + (
                            1 - VISUAL_TIME
                        ) * torch.randn(
                            rows.shape, device="cpu", dtype=torch.float32, generator=rng
                        )
                    result.append(project(name, rows))
                return result

            cos, sin = build_video_rotation(
                layout.position_ids,
                source.get_tensor(checkpoint.prefix + "rope.inv_freq"),
            )
            rotation_dtype = dtype if checkpoint.native else torch.float32
            cos, sin = cos.to(device, rotation_dtype), sin.to(device, rotation_dtype)
            if checkpoint.native:
                state = VideoLatents(
                    state.video, FlowClock.at(schedule[0]).pack(state.audio)
                )
            else:
                table = weights["adaln_t_table"]
                times = table.new_tensor(
                    [1.0, *(1.0 - sigma for sigma in schedule[:-1])]
                )
                embeddings = interpolate_adaln_curve(table, times).to(dtype)

            cache: list[CachedBlockWeights] = []
            tea = _TeaCache(teacache_policy) if teacache_policy.threshold else None

            def denoise(step: int, carried: VideoLatents) -> VideoLatents:
                started = perf_counter() if stats is not None else 0.0
                if checkpoint.native:
                    clock = FlowClock.at(schedule[step])
                    audio = clock.unpack(carried.audio)
                    time = clock.embedding(weights, dtype)
                else:
                    audio = carried.audio
                    time = embeddings[[0, step + 1]]
                hidden = torch.cat(
                    (
                        *fixed,
                        project("audio_patch_proj", audio),
                        project("video_patch_proj", carried.video),
                    )
                )
                boundary = token_merge_policy.boundary_blocks
                merge_at = (
                    boundary
                    if token_merge_policy.ratio > 0
                    and step >= token_merge_policy.start_step
                    and checkpoint.num_layers > 2 * boundary
                    else None
                )
                active_runs, active_cos, active_sin = runs, cos, sin
                end_block = checkpoint.num_layers - boundary - 1
                kv_plan = None
                capture = None
                snapshots = None
                sparse_override = None
                for idx, block in enumerate(checkpoint.block_names):
                    hit = idx < len(cache)
                    on_device = idx < residency.vram_blocks
                    entry = cache[idx] if hit else None
                    scales = {} if hit else projection_scales(block)
                    if not hit and idx < residency.vram_blocks + residency.host_blocks:
                        entry = _allocate_cached_block(
                            checkpoint,
                            block,
                            scales,
                            rotations(block),
                            device=device,
                            on_device=on_device,
                            pin_memory=idx
                            < residency.vram_blocks + residency.pinned_host_blocks,
                            stats=stats,
                        )
                        cache.append(entry)

                    def weight(
                        name: str,
                        prefix: str = block,
                        owned: CachedBlockWeights | None = entry,
                        cache_hit: bool = hit,
                    ) -> Tensor:
                        if cache_hit and owned is not None:
                            cached_cond = owned.conditioning[name]
                            if cached_cond.device == torch.device(device):
                                return cached_cond
                            return cached_cond.to(
                                device, non_blocking=cached_cond.is_pinned()
                            )
                        tensor = load(f"{prefix}.{name}")
                        if owned is not None:
                            if name in owned.conditioning:
                                owned.conditioning[name].copy_(tensor)
                            else:
                                owned.conditioning[name] = tensor.to(owned.qkv.device)
                        return tensor

                    condition = VideoCondition(
                        F.linear(
                            time,
                            weight("adaln_proj.linear.weight"),
                            weight("adaln_proj.linear.bias"),
                        ).reshape(-1, 6, checkpoint.hidden),
                        active_runs,
                        weight("norm1.weight"),
                        weight("norm2.weight"),
                        weight("attn.q_norm.weight"),
                        weight("attn.k_norm.weight"),
                        active_cos,
                        active_sin,
                        native=checkpoint.native,
                    )
                    # Only block zero's small conditioning is needed to decide.
                    # Break before acquiring any main projection tiles.
                    if (
                        tea is not None
                        and idx == 0
                        and tea.reuse(
                            hidden,
                            condition,
                            targets["video"][0],
                            step,
                            len(schedule) - 2,
                            stats,
                        )
                    ):
                        del condition
                        break
                    # TeaCache must see the full sequence even with zero boundary blocks.
                    if adaptive is not None:
                        last = adaptive.start(step, idx)
                        if last is not None:
                            end_block = last
                            video = targets["video"][0]
                            span = (video.start, video.stop)
                            selected = history.plan(
                                adaptive, step, idx, hidden, span, t
                            )
                            if kv_correction is not None:
                                kv_plan = selected
                            elif selected is not None:
                                full = hidden.clone()
                                hidden, active_cos, active_sin, active_runs = (
                                    apply_temporal_merge(
                                        hidden, cos, sin, runs, selected
                                    )
                                )
                                if attention_policy.mode == "sparse_stream_kv":
                                    sparse_override = _merged_sparse_attention(
                                        attention_policy,
                                        device,
                                        video.start,
                                        video.stop
                                        - video.start
                                        - selected.merged_pairs,
                                        sparse_copy,
                                    )
                                snapshots = (selected, full, hidden.clone())
                                del full
                                condition = replace(
                                    condition,
                                    segments=active_runs,
                                    cos=active_cos,
                                    sin=active_sin,
                                )
                            if adaptive.capture(step):
                                capture = (
                                    idx,
                                    span,
                                    hidden.clone()
                                    if snapshots is None
                                    else snapshots[2],
                                )
                            del selected
                    if idx == merge_at:
                        video = targets["video"][0]
                        merge = plan_temporal_merge(
                            hidden,
                            (video.start, video.stop),
                            t,
                            token_merge_policy.ratio,
                            motion_threshold=token_merge_policy.motion_threshold,
                            grid_hw=(h // 2, w // 2),
                            brick=attention_policy.brick
                            if attention_policy.mode
                            in ("sparse_stream_kv", "sparse_3d")
                            else None,
                        )
                        if merge is not None:
                            full = hidden.to("cpu", copy=True)
                            hidden, active_cos, active_sin, active_runs = (
                                apply_temporal_merge(hidden, cos, sin, runs, merge)
                            )
                            snapshots = (merge, full, hidden.to("cpu", copy=True))
                            del full
                            condition = replace(
                                condition,
                                segments=active_runs,
                                cos=active_cos,
                                sin=active_sin,
                            )
                            sparse_override = _merged_sparse_attention(
                                attention_policy,
                                device,
                                video.start,
                                video.stop - video.start - merge.merged_pairs,
                            )
                        del merge
                    options = block_options(block, step, idx, sparse_override)
                    if kv_plan is not None and kv_correction is not None:
                        options["attention_fn"] = temporal_kv_attention(
                            kv_plan, correction=kv_correction
                        )
                    if hit and entry is not None:
                        hidden = run_cached_video_block(
                            hidden,
                            condition,
                            entry,
                            device=device,
                            **options,
                        )
                    elif not checkpoint.native and entry is None:
                        hidden = run_video_block(
                            hidden,
                            condition,
                            ring,
                            fd,
                            base=checkpoint.projections[block].offset,
                            **options,
                        )
                    else:
                        hidden = run_video_block(
                            hidden,
                            condition,
                            ring,
                            fd,
                            matrices=checkpoint.matrices[block],
                            next_matrices=(
                                checkpoint.matrices[checkpoint.block_names[idx + 1]]
                                if persistent and idx + 1 < checkpoint.num_layers
                                else None
                            ),
                            direct_capture=persistent,
                            scales=scales,
                            convrot=entry.convrot if entry else rotations(block),
                            capture=entry,
                            **options,
                        )
                    del condition
                    if idx == end_block:
                        kv_plan = None
                        if capture is not None:
                            history.observe(
                                step,
                                capture[0],
                                capture[2],
                                hidden,
                                capture[1],
                                t,
                                None if snapshots is None else snapshots[0],
                            )
                            capture = None
                    if snapshots is not None and idx == end_block:
                        merge, full, compressed = snapshots
                        hidden = unmerge_temporal_residual(
                            full.to(device), compressed.to(device), hidden, merge
                        )
                        if stats is not None:
                            stats.token_merge_steps += 1
                            stats.merged_tokens_saved += merge.merged_pairs
                        active_runs, active_cos, active_sin = runs, cos, sin
                        sparse_override = None
                        snapshots = None
                        del merge, full, compressed
                    if stats is not None:
                        if not hit:
                            stats.disk_block_reads += 1
                        elif on_device:
                            stats.vram_cache_hits += 1
                        else:
                            stats.host_cache_hits += 1
                        stats.block_visits.append((step, block))
                        if stats.ring_profile is not None:
                            if hit:
                                stats.ring_profile.cache_hits += 1
                            else:
                                stats.ring_profile.cache_misses += 1
                else:
                    if tea is not None:
                        tea.finish(hidden)

                if checkpoint.native:
                    final_mod = affine("final_layer.adaln_proj.linear", time)

                def update(kind: str, rows: Tensor) -> Tensor:
                    span, mask = targets[kind]
                    target = hidden[span][mask]
                    if checkpoint.native:

                        def predict(part: Tensor) -> Tensor:
                            return native_velocity(
                                weights,
                                part,
                                final_mod,
                                kind,
                                checkpoint.pdd_steps,
                                clock,
                                schedule[step + 1],
                                rows.dtype,
                            )

                        # Native modulation can promote both intermediates to
                        # FP32. Retain only narrow velocity rows across chunks.
                        if (
                            chunked_attention is not None
                            and len(target) > _FINAL_HEAD_CHUNK
                        ):
                            velocity = torch.cat(
                                [
                                    predict(part)
                                    for part in target.split(_FINAL_HEAD_CHUNK)
                                ]
                            )
                        else:
                            velocity = predict(target)
                        if kind == "audio":
                            velocity = clock.derivative(audio[mask], velocity)
                    else:
                        velocity = affine(f"final_layer.{kind}_out", target)
                    result = rows.clone()
                    delta = schedule[step + 1] - schedule[step]
                    result[mask] = torch.add(
                        rows[mask].float(), velocity.float(), alpha=delta
                    ).to(rows.dtype)
                    return result

                updated = VideoLatents(
                    update("video", carried.video), update("audio", carried.audio)
                )

                if stats is not None:
                    stats.step_seconds.append(perf_counter() - started)
                return updated

            ring = SubBlockStreamPipeline(
                plan,
                device=device,
                host_slots=host_weight_slots,
                device_slots=_DEVICE_SLOTS,
                persistent=persistent,
                profiler=stats.ring_profile if stats is not None else None,
            )
            with _closing(cache.clear), _closing(ring.close):
                adapters = load_video_loras(
                    loras, checkpoint, device=device, dtype=dtype
                )
                with _closing(adapters.clear):
                    refiner_start = perf_counter() if stats is not None else 0.0
                    fixed = prepare_fixed()
                    if stats is not None:
                        stats.refiner_seconds += perf_counter() - refiner_start
                    state = loop.run(state, denoise)
                    if checkpoint.native:
                        state = VideoLatents(
                            state.video, FlowClock.at(schedule[-1]).unpack(state.audio)
                        )
                    checkpoint.validate_source(os.fstat(fd))
    result = VideoLatents(
        unpatchify_video(state.video.cpu(), exact), unpack_audio(state.audio.cpu())
    )
    del state
    return result
