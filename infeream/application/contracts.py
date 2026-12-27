"""Immutable request, execution and result contracts for H3 image and video operations."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Optional, Union

from infeream.workflows.h3_image.edit_policy import DECODERS as EDIT_ASSEMBLIES
from infeream.workflows.h3_image.edit_policy import FC1Precision
from infeream.workflows.h3_image.resource_geometry import GeometryEstimate

if TYPE_CHECKING:
    from infeream.workflows.h3_video.sampler import VideoSamplerStats

DECODERS = EDIT_ASSEMBLIES


class InvalidRequest(ValueError):
    """Request inputs or manifest are invalid."""

    exit_code = 2


class UnsupportedConfiguration(InvalidRequest):
    """Requested execution settings cannot be combined."""


class StaticAdmissionError(UnsupportedConfiguration):
    """The implementation exists but its requested resource budget is insufficient."""

    def __init__(
        self, message: str, geometry: Optional[GeometryEstimate] = None
    ) -> None:
        super().__init__(message)
        self.geometry = geometry


class ExecutionFailure(RuntimeError):
    """Execution failed without a more specific verified cause."""

    exit_code = 4


class AdmissionRejected(ExecutionFailure):
    """No eligible policy was admitted."""

    exit_code = 1


class ResourceExhausted(ExecutionFailure):
    """The backend verified memory exhaustion."""

    exit_code = 3


class NumericalValidationFailure(ExecutionFailure):
    """A tensor finiteness or requested numerical check failed."""


class ArtifactPublicationFailure(ExecutionFailure):
    """The requested output could not be verified or published."""


RequestError = InvalidRequest
ExecutionError = ExecutionFailure


@dataclass(frozen=True)
class RequestSpec:
    pack: Path
    prompt: str
    output: Path
    width: int = 512
    height: int = 512
    seed: int = 2026
    denoiser: str = "q4"
    reference_image: Optional[Path] = None
    diagnostics: Optional[Path] = None
    references: tuple[Path, ...] = ()
    loras: tuple[tuple[Path, float], ...] = ()


@dataclass(frozen=True)
class ExecutionPolicy:
    mode: str = "explicit"
    device: str = "cuda"
    decoder: str = "native"
    execution: str = "dag"
    unpack: str = "cuda"
    chunk_mib: Union[int, Literal["auto"]] = 8
    dit_dtype: Optional[str] = None
    dit_slots: Optional[int] = None
    block_row_chunk: Optional[int] = None
    attention_query_rows: Optional[int] = None
    host_buffers: Optional[int] = None
    packed_cache_mib: Optional[int] = None
    qwen_placement: Optional[str] = None
    dit_partition: Optional[str] = None
    calibration_reports: tuple[Path, ...] = ()
    reference_rgb_sha256: Optional[str] = None
    fc1_precision: FC1Precision = "fp32_highest"
    attention_mode: Literal["dense", "stream_kv", "sparse_3d", "sparse_stream_kv"] = (
        "dense"
    )
    attention_keep_ratio: float = 0.5
    attention_q_block: int = 8192
    attention_kv_block: int = 4096
    attention_dense_sigma: float = 0.0
    attention_dense_boundary_blocks: int = 0
    attention_kv_dtype: Literal["bf16", "fp8"] = "bf16"
    teacache_threshold: float = 0.0
    teacache_start_step: int = 2
    teacache_max_consecutive: int = 1
    token_merge_ratio: float = 0.0
    token_merge_start_step: int = 2
    token_merge_boundary_blocks: int = 1
    token_merge_motion_threshold: float = 0.0


@dataclass(frozen=True)
class ResourceBudget:
    allocator_cap_mib: Optional[int] = None
    gpu_budget_mib: Optional[int] = None
    pinned_budget_mib: Optional[int] = None
    gpu_margin_mib: int = 0
    pinned_margin_mib: int = 0
    host_budget_mib: Optional[int] = None


@dataclass(frozen=True)
class PlanAssessment:
    selection_basis: Literal[
        "explicit_policy", "runtime_observations", "calibration_reports"
    ]
    admission: Literal["not_requested", "runtime_check_pending"]
    calibration_inputs: tuple[Path, ...]


@dataclass(frozen=True)
class ExecutionPlan:
    request: RequestSpec
    policy: ExecutionPolicy
    budget: ResourceBudget
    selected_policy: Optional[ExecutionPolicy] = None

    geometry_estimate: Optional[GeometryEstimate] = None

    @property
    def assessment(self) -> PlanAssessment:
        """Describe the static decision without implying a hardware fit."""
        if self.policy.mode == "auto":
            return PlanAssessment("runtime_observations", "runtime_check_pending", ())
        if self.policy.mode == "recommended":
            return PlanAssessment(
                "calibration_reports",
                "runtime_check_pending",
                self.policy.calibration_reports,
            )
        return PlanAssessment(
            "explicit_policy",
            "runtime_check_pending"
            if self.budget.allocator_cap_mib is not None
            else "not_requested",
            (),
        )


@dataclass(frozen=True)
class RunResult:
    exit_code: int
    report_json: str
    execution_plan: Optional[ExecutionPlan] = None

    @property
    def failure(self) -> Optional[Exception]:
        if self.exit_code == 0:
            return None
        row = self.report
        inner = self.render_report
        message = str(
            inner.get("publication_error")
            or inner.get("error")
            or row.get("error")
            or row.get("outcome")
            or "Request failed"
        )
        if inner.get("publication_error"):
            return ArtifactPublicationFailure(message)
        if "nonfinite" in message.lower() or row.get("rgb_exact") is False:
            return NumericalValidationFailure(message)
        kind = {1: AdmissionRejected, 2: InvalidRequest, 3: ResourceExhausted}.get(
            self.exit_code, ExecutionFailure
        )
        return kind(message)

    @property
    def phases(self) -> tuple["PhaseMeasurement", ...]:
        return tuple(
            PhaseMeasurement(
                k,
                v.get("seconds"),
                v.get("peak_allocated_bytes"),
                v.get("peak_reserved_bytes"),
            )
            for k, v in self.render_report.get("phases", {}).items()
        )

    @property
    def evidence(self) -> "RunEvidence":
        row = self.render_report
        identity = row.get("render_identity") or {}
        allocator = row.get("allocator_limit") or {}
        return RunEvidence(
            identity.get("runtime_sha256"),
            identity.get("pack_stat_sha256"),
            allocator.get("outcome"),
            self.report.get("target_rgb_sha256", row.get("target_rgb_sha256")),
        )

    @property
    def outcome(self) -> str:
        if self.exit_code == 0:
            return "completed"
        return {1: "refused", 2: "invalid", 3: "out_of_memory"}.get(
            self.exit_code, "failed"
        )

    @property
    def render_report(self) -> dict:
        record = self.report
        if isinstance(record.get("render"), dict):
            record = record["render"]
        elif record.get("attempts"):
            record = record["attempts"][-1].get("render") or {}
        return record

    @property
    def measurements(self) -> "RunMeasurements":
        record = self.render_report
        return RunMeasurements(
            record.get("seconds_to_device_rgb"),
            record.get("seconds_to_return"),
            record.get("request_peak_allocated_bytes"),
            record.get("request_peak_reserved_bytes"),
            record.get("request_pinned_reserved_peak_bytes"),
        )

    @property
    def observed_policy(self) -> dict:
        record = self.render_report
        observed = {
            k: record[k]
            for k in (
                "device",
                "decoder",
                "execution",
                "dit_backend",
                "qwen_backend",
                "attention_backend",
                "unpack",
                "chunk_mib",
                "dit_dtype",
                "fc1_precision",
                "dit_slots",
                "block_row_chunk",
                "attention_query_rows",
                "host_buffers",
                "qwen_placement",
                "dit_partition",
            )
            if k in record
        }

        packed = record.get("packed_cache")
        if isinstance(packed, dict) and type(packed.get("max_bytes")) is int:
            observed["packed_cache_mib"] = packed["max_bytes"] // (1 << 20)
        return observed

    @property
    def report(self) -> dict:
        return json.loads(self.report_json)


ResourceExhaustedError = ResourceExhausted


class AssetError(ExecutionError):
    """A request asset or its destination could not be accessed."""


@dataclass(frozen=True)
class RunMeasurements:
    seconds_to_device_rgb: Optional[float]
    seconds_to_return: Optional[float]
    peak_allocated_bytes: Optional[int]
    peak_reserved_bytes: Optional[int]
    peak_pinned_reserved_bytes: Optional[int]


@dataclass(frozen=True)
class PhaseMeasurement:
    name: str
    seconds: Optional[float]
    peak_allocated_bytes: Optional[int]
    peak_reserved_bytes: Optional[int]


@dataclass(frozen=True)
class RunEvidence:
    runtime_sha256: Optional[str]
    pack_stat_sha256: Optional[str]
    allocator_outcome: Optional[str]
    target_rgb_sha256: Optional[str]


@dataclass(frozen=True)
class VideoRequest:
    """H3 video request with trained text conditioning and a stock VAE."""

    checkpoint: Path
    output_dir: Path
    width: int = 32
    height: int = 32
    frames: int = 5
    steps: int = 2
    audio_tokens: int | None = None
    text_tokens: int = 3
    device: Literal["cpu", "cuda"] = "cpu"
    dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    seed: int = 2026
    max_bytes: int = 1 << 30
    vae_checkpoint: Path | None = None
    prompt: str | None = None
    text_encoder_pack: Path | None = None
    keyframe: Path | None = None
    vae_device: Literal["cpu", "cuda"] = "cpu"
    vae_dtype: Literal["fp32", "fp16", "bf16"] = "fp32"
    preview_gif: Path | None = None
    sigma_shift: float = 1.0
    device_bytes: int | None = None
    pinned_bytes: int | None = None
    host_bytes: int | None = None
    vae_streaming: bool = False
    loras: tuple[tuple[Path, float], ...] = ()
    audio_vae_checkpoint: Path | None = None
    output_wav: Path | None = None
    output_mp4: Path | None = None
    attention_mode: Literal["dense", "stream_kv", "sparse_3d", "sparse_stream_kv"] = (
        "dense"
    )
    attention_keep_ratio: float = 0.5
    attention_q_block: int = 8192
    attention_kv_block: int = 4096
    attention_dense_sigma: float = 0.0
    attention_dense_boundary_blocks: int = 0
    attention_kv_dtype: Literal["bf16", "fp8"] = "bf16"
    teacache_threshold: float = 0.0
    teacache_start_step: int = 2
    teacache_max_consecutive: int = 1
    token_merge_ratio: float = 0.0
    token_merge_start_step: int = 2
    token_merge_boundary_blocks: int = 1
    token_merge_motion_threshold: float = 0.0

    last_keyframe: Path | None = None
    reference_images: tuple[Path, ...] = ()
    reference_videos: tuple[Path, ...] = ()
    profile_ring: bool = False
    precision: Literal["pruned-int8", "pruned-bf16"] | None = None
    host_weight_slots: int = 2

    def __post_init__(self) -> None:
        # Upstream also supports synthetic text and a fixed decoder for tests.
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise RequestError("H3 video requires a nonempty prompt")
        if self.text_encoder_pack is None or self.vae_checkpoint is None:
            raise RequestError(
                "H3 video requires a text encoder pack and a video VAE checkpoint"
            )


@dataclass(frozen=True)
class VideoPhaseEnvelope:
    """Immutable per-phase byte envelope for a planned video request."""

    phase: str
    device_bytes: int
    pinned_bytes: int
    host_bytes: int


@dataclass(frozen=True)
class VideoPlan:
    """Logical host plus device estimate, excluding allocator and backend overhead.

    Revalidation checks the greedy cache placement, budgets and streaming plan.
    stream_qkv requests a persistent host ring, owned QKV before attention
    and request-local rotation packing. Sampler stats report actual dispatch.
    """

    request: VideoRequest
    sigmas: tuple[float, ...]
    audio_tokens: int
    tokens: int
    sampling_bytes: int
    decode_bytes: int
    conditioning_bytes: int = 0
    envelopes: tuple[VideoPhaseEnvelope, ...] = ()
    peak_phase: str | None = None
    resident_vram_blocks: int = 0
    resident_host_blocks: int = 0
    planning_metrics: dict[str, int | float] = field(
        default_factory=dict, compare=False
    )
    resident_pinned_host_blocks: int = 0
    resident_pageable_host_blocks: int = 0
    resident_attention_bytes: int = 0
    persistent_weight_reader: bool = False
    resident_max_heads: int | None = None
    scheduling_policy: Literal["greedy"] = "greedy"
    schedule_model_version: str | None = None
    host_weight_slots: int = 2
    stream_qkv: bool = False

    @property
    def peak_bytes(self) -> int:
        return max(self.sampling_bytes, self.decode_bytes, self.conditioning_bytes)


@dataclass(frozen=True)
class VideoResult:
    plan: VideoPlan
    phase_seconds: dict[str, float]
    block_visits: tuple[tuple[int, str], ...]
    frame_sha256s: tuple[str, ...]
    cuda_allocated_before: int | None
    cuda_peak_allocated_bytes: int | None
    cuda_allocated_after: int | None
    audio_latent_shape: tuple[int, ...] = ()
    audio_latent_rms: float | None = None
    audio_wav_sha256: str | None = None
    sampler_stats: "VideoSamplerStats | None" = None
    stages: dict[str, dict[str, int | float]] = field(default_factory=dict)
    cuda_peak_reserved_bytes: int | None = None
    process_rss_high_water_bytes: int | None = None
    process_storage_read_bytes: int | None = None
    process_rchar: int | None = None

    @property
    def frame_count(self) -> int:
        return len(self.frame_sha256s)
