"""Streamed H3 Image sampler for raw Qwen features and the official mixed checkpoint."""

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from math import prod
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from infeream.adapters.h3.bf16_checkpoint import (
    PrunedImageIndex,
    TensorSchema,
    inspect_image_checkpoint,
)
from infeream.adapters.h3.geometry import validate_target_dimensions
from infeream.adapters.h3.video_attention import (
    AttentionPolicy,
    build_video_attention_fn,
)
from infeream.adapters.lora import inspect_image_bf16_loras, load_image_bf16_loras
from infeream.module.denoisers.image_bf16 import (
    Int8BlockOps,
    curve_projection,
    image_bf16_block,
    refine_text,
    rotation_table,
)
from infeream.module.denoisers.video_stream_block import VideoCondition
from infeream.planning.loop import (
    BlockVisit,
    Lifetime,
    LoopBudget,
    Pool,
    ResidentResource,
    SingleSlotEstimate,
    WeightPath,
    estimate_single_slot_loop,
    pinned_allocation_bytes,
)
from infeream.quant.int8 import (
    CodedActivation,
    int8_w8a8_linear,
    multiply_coded,
    multiply_coded_residual_gate,
    multiply_coded_swiglu,
    quantize_activation,
    quantize_rmsnorm_adaln,
)
from infeream.runtime.mixed_weights import (
    MixedShardPlan,
    MixedWeightLayout,
    MixedWeightPrefetch,
    MixedWeightSlot,
    WeightTransferStats,
)
from infeream.workflows.generate_image import _prepare_image_sampling, h3_denoising_loop
from infeream.workflows.h3_video.sampler import (
    TeaCachePolicy,
    VideoSamplerStats,
    _TeaCache,
)
from infeream.workflows.h3_video.token_merge import (
    TokenMergePolicy,
    apply_temporal_merge,
    plan_temporal_merge,
    unmerge_temporal_residual,
)

_INT8_BLOCK_OPS: Int8BlockOps[CodedActivation] = Int8BlockOps(
    linear=int8_w8a8_linear,
    quantize_activation=quantize_activation,
    multiply_coded=multiply_coded,
    quantize_rmsnorm_adaln=quantize_rmsnorm_adaln,
    multiply_coded_residual_gate=multiply_coded_residual_gate,
    multiply_coded_swiglu=multiply_coded_swiglu,
)


@dataclass
class BF16SamplerStats:
    """Host wall intervals for one invocation, including submission stalls.

    Load measures acquisition until the slot yields. Compute runs through
    lease exit, which synchronizes one slot but only records an event for
    prefetch. Later acquisitions can include waits for earlier GPU work.
    Read and H2D intervals can overlap these timers.
    """

    transfers: WeightTransferStats = field(default_factory=WeightTransferStats)
    attention_backend: str | None = None
    checkpoint_precision: str | None = None
    linear_precision: str | None = None
    block_slot_bytes: int = 0
    int8_linear_scratch_bytes: int = 0
    dit_slots: int = 1
    resident_blocks: int = 0
    resident_block_hits: int = 0
    host_resident_blocks: int = 0
    host_resident_block_hits: int = 0
    disk_block_reads: int = 0
    completed_blocks: int = 0
    block_load_seconds: float = 0.0
    block_compute_seconds: float = 0.0
    step_seconds: list[float] = field(default_factory=list)
    sampler_seconds: float = 0.0
    estimate: SingleSlotEstimate | None = None

    attention_mode: str = "dense"
    attention_kv_dtype: str = "bf16"
    teacache_skips: int = 0
    teacache_diffs: list[float] = field(default_factory=list)
    token_merge_steps: int = 0

    def collect(self, slot: MixedWeightSlot | MixedWeightPrefetch) -> None:
        src, dest = slot.stats, self.transfers
        dest.file_bytes += src.file_bytes
        dest.staging_bytes += src.staging_bytes
        dest.h2d_bytes += src.h2d_bytes
        dest.read_seconds += src.read_seconds
        dest.h2d_seconds += src.h2d_seconds


@contextmanager
def _measured_slot(
    plan: MixedShardPlan,
    device: torch.device,
    chunk_bytes: int,
    report: BF16SamplerStats,
    slots: int = 1,
    host_blocks: tuple[str, ...] | None = None,
) -> Generator[MixedWeightSlot | MixedWeightPrefetch]:
    owner = MixedWeightSlot if slots == 1 else MixedWeightPrefetch
    with owner(plan, device, chunk_bytes) as slot:
        cache = slot.pageable_cache
        cache.selected = host_blocks or ()
        try:
            yield slot
        finally:
            # A later read or consumer can fail after earlier chunks completed.
            if host_blocks is not None:
                report.host_resident_blocks = len(cache.buffers)
                report.host_resident_block_hits = cache.hits
                report.disk_block_reads = cache.reads
            cache.clear()
            report.collect(slot)


def _clone_resident_block(
    layout: MixedWeightLayout,
    params: Mapping[str, Tensor],
    device: torch.device,
) -> tuple[Tensor, dict[str, Tensor]]:
    buf = torch.empty(layout.block_bytes, dtype=torch.uint8, device=device)
    views = layout.state_views(buf)
    for key, value in params.items():
        views[key].copy_(value)
    return buf, views


def _storage_bytes(schema: TensorSchema) -> int:
    return sum(prod(shape) * dtype.itemsize for shape, dtype in schema.values())


def _int8_linear_scratch_bytes(rows: int, hidden: int, inner: int, ffn_dim: int) -> int:
    """Activation quantization buffer [rows, K] INT8 plus [rows] FP32 scales."""
    max_k = max(hidden, inner, ffn_dim)
    return rows * max_k + 4 * rows


def _attention_workspace_bytes(
    rows: int, heads: int, head_dim: int, backend: str | None
) -> int:
    """Extra scratch beyond the BF16 projections and output, batch one."""
    if backend in (None, "conservative"):
        return 2 * 4 * heads * rows**2
    if backend == "flash_sdpa":
        # One FP32 log-sum-exp per query and head, assuming forced Flash.
        return 4 * heads * rows
    if backend != "comfy_kitchen_int8":
        raise ValueError(f"Unknown attention_backend: {backend!r}")
    # Comfy Kitchen 0.2.42, unmasked H3. Count visible tensors only.
    if head_dim != 128:
        raise ValueError("INT8 workspace calibrated only for H3 head dimension 128")
    k_tile = 128 if rows > 1024 else 64
    q_tiles = (rows + 127) // 128
    k_tiles = (rows + k_tile - 1) // k_tile
    quantized = heads * head_dim * (2 * rows + k_tiles * k_tile)
    scales_and_anchors = 4 * heads * (32 * q_tiles + 4 * k_tiles + head_dim + 1)
    return quantized + scales_and_anchors


_RESIDENT_HEADROOM_BYTES = 512 << 20
_HOST_RESERVE = 4608 << 20


def available_host_bytes() -> int | None:
    """Return Linux reclaimable capacity, or disable optional caching if unknown."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _validate_slots(slots: int) -> None:
    if type(slots) is not int or slots not in (1, 2):
        raise ValueError("BF16 slots must be 1 or 2")


def _validate_resident_blocks(resident_blocks: int) -> None:
    if type(resident_blocks) is not int or resident_blocks < 0:
        raise ValueError("resident_blocks must be a non-negative integer")


def _validate_max_resident_blocks(max_resident_blocks: int | None) -> None:
    if max_resident_blocks is not None and (
        type(max_resident_blocks) is not int or max_resident_blocks < 0
    ):
        raise ValueError("max_resident_blocks must be a non-negative integer or None")


def compute_resident_block_count(
    index: PrunedImageIndex,
    estimate: SingleSlotEstimate,
    budget: LoopBudget,
    *,
    device_type: str = "cuda",
    headroom_bytes: int = _RESIDENT_HEADROOM_BYTES,
) -> int:
    """Conservatively compute how many INT8 blocks can stay resident in VRAM."""
    if device_type != "cuda" or not index.is_int8:
        return 0
    block_bytes = max(
        (_storage_bytes(schema) for schema in index.blocks.values()),
        default=_storage_bytes(index.block),
    )
    if block_bytes <= 0:
        return 0
    # Block visits include live activations and workspace missing from the
    # sampling boundary. Refiner and decode never coexist with cached weights.
    sampling_peak = max(
        (
            env.device_bytes
            for env in estimate.envelopes
            if env.phase not in ("request", "refiner", "decode")
        ),
        default=0,
    )
    # Floor the logical estimate at the supplied 1024² two-slot reserved peak.
    # Larger shapes retain their higher per-visit workspace estimates.
    sampling_peak = max(sampling_peak, 1258 << 20)
    margin = max(_RESIDENT_HEADROOM_BYTES, headroom_bytes, (sampling_peak + 3) // 4)
    available = budget.device_bytes - sampling_peak - margin
    if budget.device_bytes <= 2048 << 20 or estimate.iterations <= 1:
        return 0
    return min(len(index.block_names), max(0, available // block_bytes))


def plan_block_cache(
    index: PrunedImageIndex,
    base: SingleSlotEstimate,
    budget: LoopBudget,
    device_type: str,
    max_resident_blocks: int | None,
    max_host_resident_blocks: int | None,
) -> tuple[SingleSlotEstimate, int, int]:
    """Charge only block-loop phases. CPU tests can emulate device residency."""
    if not index.is_int8 or base.iterations <= 1:
        return base, 0, 0
    size = _storage_bytes(index.block)
    count = len(index.block_names)
    gpu = compute_resident_block_count(index, base, budget, device_type=device_type)
    if max_resident_blocks is not None:
        gpu = min(count if device_type == "cpu" else gpu, max_resident_blocks)
    device_charge = gpu * size if device_type == "cuda" else 0
    cpu_charge = gpu * size - device_charge
    host = 0
    if max_host_resident_blocks != 0 and count > gpu and size:
        available = available_host_bytes() or 0
        live = max(row.host_bytes for row in base.envelopes) + cpu_charge
        spare = min(budget.host_bytes, available - _HOST_RESERVE) - live
        host = min(count - gpu, max(0, spare // size))
        if max_host_resident_blocks is not None:
            host = min(host, max_host_resident_blocks)
    repeats = base.iterations - 1
    estimate = replace(
        base,
        read_bytes=base.read_bytes - repeats * (gpu + host) * size,
        transfer_bytes=base.transfer_bytes - repeats * device_charge,
        envelopes=tuple(
            row
            if row.phase in ("request", "refiner", "decode")
            else replace(
                row,
                live_device_bytes=row.live_device_bytes + device_charge,
                pageable_bytes=row.pageable_bytes + cpu_charge + host * size,
            )
            for row in base.envelopes
        ),
    )
    return estimate, gpu, host


def bf16_attention_backend(device: torch.device) -> str:
    """Use the checkpoint preference only when the compiled kernel supports the device."""
    if device.type == "cuda":
        import comfy_kitchen

        if comfy_kitchen.int8_attention_is_available(device):
            return "comfy_kitchen_int8"
    return "conservative"


def estimate_bf16_sampler(
    index: PrunedImageIndex,
    *,
    width: int,
    height: int,
    text_tokens: int,
    chunk_bytes: int,
    loras: tuple[tuple[Path, float], ...] = (),
    references: Sequence[Tensor] = (),
    visual_tokens: Tensor | None = None,
    slots: int = 1,
    resident_blocks: int = 0,
    device_type: str = "cuda",
    attention_backend: str | None = None,
) -> SingleSlotEstimate:
    """Estimate sampler-only capacity. The caller supplies capacity net of external use.

    VRAM includes all dense arenas, all boundary bytes, the larger of attention
    and FFN intermediates, and dense FP32 scores by default. Explicit backend
    estimates assume enforced dispatch and exclude unmeasured native scratch.
    They do not select a kernel or change request admission. Pinned bytes
    cover the boundary source plus the larger of refiner and block staging.
    Excludes external encoder, VAE, driver, allocator slack, RSS and OS file cache;
    subtract these separately observed/reserved bytes when constructing LoopBudget.
    """
    validate_target_dimensions(width, height)
    _validate_slots(slots)
    _validate_resident_blocks(resident_blocks)
    if (
        type(text_tokens) is not int
        or text_tokens < 1
        or type(chunk_bytes) is not int
        or chunk_bytes < 1
    ):
        raise ValueError("Positive text length and staging chunk required")
    if device_type not in ("cpu", "cuda"):
        raise ValueError("Choose CPU or CUDA for BF16 admission")
    lora_indexes = inspect_image_bf16_loras(loras, index)
    lora_bytes = sum(item.device_bytes for item in lora_indexes)
    cfg = index.config
    patches = (height // 32) * (width // 32)
    if references:
        if (
            not isinstance(visual_tokens, Tensor)
            or visual_tokens.dtype != torch.bool
            or visual_tokens.shape != (1, text_tokens)
        ):
            raise ValueError(
                "Expected a Boolean visual mask [1,T] for edit conditioning"
            )
    elif visual_tokens is not None:
        raise ValueError("Visual mask requires reference latents")
    ref_rows = 0
    for z in references:
        if (
            not isinstance(z, Tensor)
            or z.ndim != 4
            or z.shape[:2] != (1, cfg.in_channels)
            or z.dtype != torch.float32
            or any(n < 2 or n % 2 for n in z.shape[-2:])
        ):
            raise ValueError(
                "Expected clean FP32 reference [1,C,H,W] with even spatial dimensions"
            )
        ref_rows += z.size(2) * z.size(3) // 4
    rows = patches + ref_rows + text_tokens
    hidden, inner = cfg.hidden_size, cfg.num_attention_heads * cfg.attention_head_dim
    block = max(
        (_storage_bytes(schema) for schema in index.blocks.values()),
        default=_storage_bytes(index.block),
    )
    boundary, refiner = _storage_bytes(index.boundaries), _storage_bytes(index.refiner)
    packed = patches * (cfg.in_channels * 4)
    # FP32 solver state, initial noise, positive velocity and Euler temporaries.
    fixed = 8 * 4 * packed + rows * (3 * 8 + 3 * 8 + cfg.rope_freq_dim * 3 * 4 * 2)
    fixed += 4 * text_tokens * cfg.text_dim + 2 * text_tokens * hidden
    fixed += (len(index.sigmas) - 1) * (4 * cfg.time_embed_dim + 2 * hidden * 4)
    if ref_rows:
        # Clean, augmented and joint projection rows. Euler carries only the target.
        fixed += 3 * 4 * cfg.in_channels * 4 * ref_rows + text_tokens
        fixed += 4 * cfg.time_embed_dim
    activation = 2 * rows * hidden * 6
    # Includes fresh normalized rows, gates, QKV, BF16 casts and operator output.
    attention = 2 * rows * (6 * inner + 4 * hidden) + _attention_workspace_bytes(
        rows, cfg.num_attention_heads, cfg.attention_head_dim, attention_backend
    )
    feed_forward = 2 * rows * (5 * cfg.ffn_dim + 4 * hidden)
    modulation = 4 * (18 * hidden) * (cfg.time_embed_dim + 2 + 2 * bool(ref_rows))
    # Ordered residuals need one rank intermediate and one projection output.
    lora_scratch = max(
        (
            2 * rows * (spec.rank + spec.shape[0])
            for item in lora_indexes
            for spec in item.specs
        ),
        default=0,
    )
    int8_linear_scratch = (
        _int8_linear_scratch_bytes(rows, hidden, inner, cfg.ffn_dim)
        if index.is_int8
        else 0
    )
    scratch = (
        max(attention, feed_forward) + modulation + lora_scratch + int8_linear_scratch
    )
    separate_refiner = bool(ref_rows) or refiner > slots * block
    arena = slots * block if separate_refiner else max(slots * block, refiner)
    visits = tuple(
        BlockVisit(name, arena, block, block, 0, activation, scratch)
        for name in index.block_names
    )

    # Refiner exits before the block ring opens. Each live chunk rounds independently.
    def staging(size: int) -> int:
        chunk = min(chunk_bytes, size)
        return pinned_allocation_bytes(chunk) if device_type == "cuda" else chunk

    staging_bytes = staging(boundary) + slots * staging(block)
    if not separate_refiner:
        staging_bytes = max(staging_bytes, staging(boundary) + staging(refiner))
    residents_list = [
        ResidentResource("LoRA factors", Lifetime.SAMPLING, Pool.DEVICE, lora_bytes),
        ResidentResource(
            "boundary arena and fixed states",
            Lifetime.SAMPLING,
            Pool.DEVICE,
            boundary + fixed,
        ),
        ResidentResource(
            "live staging allocations",
            Lifetime.SAMPLING,
            Pool.PINNED,
            staging_bytes,
        ),
    ]
    if resident_blocks > 0:
        residents_list.append(
            ResidentResource(
                "resident DiT blocks",
                Lifetime.SAMPLING,
                Pool.DEVICE,
                min(resident_blocks, len(index.block_names)) * block,
            )
        )
    residents = tuple(residents_list)
    estimate = estimate_single_slot_loop(
        h3_denoising_loop(len(index.sigmas) - 1),
        WeightPath.SAFETENSORS_DIRECT,
        visits,
        residents,
    )
    if separate_refiner:
        # The refiner always runs SDPA, even with INT8 dispatch in the block ring.
        ref_attention = 2 * text_tokens * (
            6 * inner + 4 * hidden
        ) + _attention_workspace_bytes(
            text_tokens, cfg.num_attention_heads, cfg.attention_head_dim, None
        )
        ref_ffn = 2 * text_tokens * (5 * cfg.ffn_dim + 4 * hidden)
        ref_peak = (
            boundary
            + lora_bytes
            + lora_scratch
            + fixed
            + refiner
            + 2 * text_tokens * hidden * 6
            + max(ref_attention, ref_ffn)
        )
        envelope = replace(
            estimate.envelopes[1],
            phase="refiner",
            live_device_bytes=ref_peak,
            pinned_bytes=staging(boundary) + staging(refiner),
        )
        estimate = replace(
            estimate,
            envelopes=(estimate.envelopes[0], envelope, *estimate.envelopes[1:]),
        )
    if device_type == "cpu":
        # CPU parity workers hold the same working storage in pageable RAM.
        return replace(
            estimate,
            transfer_bytes=0,
            envelopes=tuple(
                replace(
                    row,
                    pageable_bytes=row.pageable_bytes
                    + row.live_device_bytes
                    + row.pinned_bytes,
                    live_device_bytes=0,
                    pinned_bytes=0,
                )
                for row in estimate.envelopes
            ),
        )
    return estimate


def _model_embeddings(
    table: Tensor, sigmas: tuple[float, ...], *, edit: bool = False
) -> Tensor:
    # ModelSamplingDiscreteFlow.timestep multiplies the FP32 sigma by 1000.
    # MiniMaxH3ImageModel converts that result to a Python float before division.
    scaled = (torch.tensor(sigmas[:-1], dtype=torch.float32) * 1000).tolist()
    times = table.new_tensor(
        [1.0 - t / 1000.0 for t in scaled] + ([0.999] if edit else [])
    )
    pos = times.clamp(0, 1) * (table.size(0) - 1)
    i = pos.floor().long().clamp(max=table.size(0) - 2)
    return torch.lerp(table[i], table[i + 1], (pos - i).unsqueeze(1))


def _pdd_velocity(
    boundaries: Mapping[str, Tensor],
    target: Tensor,
    embedding: Tensor,
    step: int,
    count: int,
    eps: float,
) -> Tensor:
    mod = curve_projection(
        {
            "adaln_proj.linear.weight": boundaries[
                "final_layer.adaln_proj.linear.weight"
            ],
            "adaln_proj.linear.bias": boundaries["final_layer.adaln_proj.linear.bias"],
        },
        embedding,
    )
    shift, scale = mod.chunk(2, dim=-1)
    norm = F.rms_norm(
        target, (target.size(-1),), boundaries["final_layer.norm.weight"], eps
    )
    h = norm * (1.0 + scale) + shift
    rows = boundaries["final_layer.video_out.weight"].reshape(
        count, -1, target.size(-1)
    )
    biases = boundaries["final_layer.video_out.bias"].reshape(count, -1)
    w, b = rows[0], biases[0]
    if step:
        w, b = w + rows[step], b + biases[step]
    # The model returns negative velocity cast to its BF16 input dtype. CONST
    # and Euler consume it as FP32. Expose the positive velocity to the solver.
    return F.linear(h, w, b).to(torch.bfloat16).float().unsqueeze(0)


def _joint_layout(
    index: PrunedImageIndex,
    positions: Tensor,
    tags: Tensor,
    references: Sequence[Tensor],
    visual_tokens: Tensor | None,
    seed: int,
) -> tuple[Tensor, Tensor, list[Tensor]]:
    """Extend the private target layout once. All six steps reuse the same FP32 rows."""
    device = positions.device
    reference_rows = []
    if visual_tokens is not None:
        length = visual_tokens.size(1)
        grids = [positions[:length]]
        modalities = [(~visual_tokens[0]).to(device, torch.long)]
        for i, latent in enumerate(references):
            ref = _prepare_image_sampling(latent, index.config, 0, index.sigmas)
            rows = ref.patches[0]
            # ComfyUI intentionally restarts the CPU generator for each image.
            jitter = torch.randn(
                rows.shape,
                generator=torch.Generator(device="cpu").manual_seed(seed),
                dtype=torch.float32,
                device="cpu",
            )
            reference_rows.append(
                (0.999 * rows + (1.0 - 0.999) * jitter.to(rows.device)).to(device)
            )
            ref.positions[:, 0] = length + i
            grids.append(ref.positions.to(device))
            modalities.append(
                torch.full((len(rows),), 3, dtype=torch.long, device=device)
            )
            del ref, rows, jitter
        positions[length:, 0] += len(references)
        positions = torch.cat((*grids, positions[length:]))
        tags = torch.cat((*modalities, tags[length:]))

    return positions, tags, reference_rows


@torch.inference_mode()
def sample_bf16_image_latents(
    path: Path,
    prompt: Tensor,
    noise: Tensor,
    *,
    device: torch.device,
    budget: LoopBudget,
    chunk_bytes: int,
    loras: tuple[tuple[Path, float], ...] = (),
    references: Sequence[Tensor] = (),
    visual_tokens: Tensor | None = None,
    seed: int = 0,
    slots: int = 1,
    max_resident_blocks: int | None = None,
    max_host_resident_blocks: int | None = None,
    int8_attention: bool | None = None,
    stats: BF16SamplerStats | None = None,
    on_step: Callable[[int, Tensor, Tensor], None] | None = None,
    attention_policy: AttentionPolicy | None = None,
    teacache_policy: TeaCachePolicy | None = None,
    token_merge_policy: TokenMergePolicy | None = None,
) -> Tensor:
    """Return normalized FP32 NCHW latents for one six-step Euler request.

    Supply raw Qwen features [1,T,D] and normalized FP32 solver noise [1,C,H,W].
    Supply ordered clean FP32 reference latents and delimiter-inclusive visual tags.
    The callback borrows read-only [1,N,P] positive velocity and updated patches
    after each successful step. The estimate covers sampler allocations only.
    The caller owns device selection, admission against actual available memory,
    the native allocator cap and any external encoder/decoder allocations.
    """
    start = perf_counter()
    if noise.ndim != 4 or noise.shape[0] != 1 or noise.dtype != torch.float32:
        raise ValueError("Expected one FP32 NCHW noise tensor")
    height, width = noise.size(2) * 16, noise.size(3) * 16
    validate_target_dimensions(width, height)
    _validate_slots(slots)
    _validate_max_resident_blocks(max_resident_blocks)
    _validate_max_resident_blocks(max_host_resident_blocks)
    index = inspect_image_checkpoint(path)
    if not index.has_uniform_blocks:
        raise ValueError(
            "Non-uniform per-block schemas are not supported by uniform block slot streaming"
        )
    cfg = index.config
    if (
        noise.size(1) != cfg.in_channels
        or prompt.ndim != 3
        or prompt.shape[0] != 1
        or prompt.size(2) != cfg.text_dim
        or prompt.size(1) < 1
        or not prompt.is_floating_point()
        or device.type not in ("cpu", "cuda")
    ):
        raise ValueError("Invalid H3 noise, raw Qwen features or sampler device")
    default_backend = bf16_attention_backend(device)
    if int8_attention is None:
        use_int8 = default_backend == "comfy_kitchen_int8"
    elif int8_attention:
        if default_backend != "comfy_kitchen_int8":
            raise ValueError(
                "INT8 attention requested but comfy_kitchen_int8 is unavailable on this device"
            )
        use_int8 = True
    else:
        use_int8 = False
    backend = "comfy_kitchen_int8" if use_int8 else "conservative"
    region = h3_denoising_loop(len(index.sigmas) - 1)
    base = estimate_bf16_sampler(
        index,
        width=width,
        height=height,
        text_tokens=prompt.size(1),
        chunk_bytes=chunk_bytes,
        device_type=device.type,
        slots=slots,
        attention_backend=backend,
        loras=loras,
        references=references,
        visual_tokens=visual_tokens,
    )
    estimate, resident_count, host_count = plan_block_cache(
        index, base, budget, device.type, max_resident_blocks, max_host_resident_blocks
    )
    estimate.check_capacity(budget)
    report = stats if stats is not None else BF16SamplerStats()
    if report.estimate is not None:
        raise ValueError("Supply a fresh BF16SamplerStats for each request")
    report.estimate = estimate
    report.attention_backend = backend if use_int8 else "pytorch_sdpa"
    attention = attention_policy or AttentionPolicy()
    merge = token_merge_policy or TokenMergePolicy()
    tea = (
        _TeaCache(teacache_policy)
        if teacache_policy and teacache_policy.threshold
        else None
    )
    tea_stats = VideoSamplerStats(teacache_diffs=report.teacache_diffs)
    report.attention_mode = attention.mode
    report.attention_kv_dtype = attention.kv_dtype
    report.checkpoint_precision = index.precision
    report.linear_precision = index.precision
    report.dit_slots = slots
    boundary_plan = MixedShardPlan.subset(path, "boundaries", index.boundaries)
    refiner_names = tuple(
        f"token_refiner.blocks.{i}" for i in range(cfg.num_refiner_layers)
    )
    block_names = index.block_names
    refiner_plan = MixedShardPlan(path, {k: k for k in refiner_names}, index.refiner)
    block_plan = MixedShardPlan(path, {k: k for k in block_names}, index.block)
    report.block_slot_bytes = block_plan.layout.block_bytes
    state = _prepare_image_sampling(noise.to(device), cfg, prompt.size(1), index.sigmas)
    positions, tags, reference_rows = _joint_layout(
        index, state.positions, state.tags, references, visual_tokens, seed
    )
    prefix = len(positions) - state.patches.size(1)
    grid_h, grid_w = height // 32, width // 32
    attend = build_video_attention_fn(
        attention, grid=(1, grid_h, grid_w), prefix_tokens=prefix
    )
    report.int8_linear_scratch_bytes = (
        _int8_linear_scratch_bytes(
            len(positions),
            cfg.hidden_size,
            cfg.num_attention_heads * cfg.attention_head_dim,
            cfg.ffn_dim,
        )
        if index.is_int8
        else 0
    )
    block_convrot: dict[str, dict[str, int]] = (
        {
            name: {
                proj: quant.convrot_groupsize
                for proj, quant in index.block_quant.get(name, {}).items()
                if quant.is_int8
            }
            for name in block_names
        }
        if index.is_int8
        else {}
    )
    int8_ops = _INT8_BLOCK_OPS if index.is_int8 else None
    int8_workspace: tuple[Tensor, Tensor] | None = None
    resident_blocks: dict[str, tuple[Tensor, dict[str, Tensor]]] = {}
    sigmas = torch.tensor(index.sigmas, dtype=torch.float32, device=device)
    loaded_loras = load_image_bf16_loras(loras, index, device=device)
    try:
        with (
            _measured_slot(boundary_plan, device, chunk_bytes, report) as boundary_slot,
            boundary_slot.acquire("boundaries") as w,
        ):
            text = F.linear(
                prompt[0].to(device, torch.bfloat16),
                w["condition_proj.weight"],
                w["condition_proj.bias"],
            )
            with _measured_slot(
                refiner_plan, device, chunk_bytes, report
            ) as refiner_slot:
                for name in refiner_names:
                    with refiner_slot.acquire(name) as params:
                        text = refine_text(
                            params, text, cfg.norm_eps, loaded_loras.get(name)
                        )
                    del params
            text = F.rms_norm(
                text,
                (cfg.hidden_size,),
                w["token_refiner.final_norm.weight"],
                cfg.final_norm_eps,
            )
            embeddings = _model_embeddings(
                w["adaln_t_table"], index.sigmas, edit=bool(references)
            )
            rotation = rotation_table(positions, w["rope.inv_freq"])
            if index.is_int8:
                max_rows = len(positions)
                max_k = max(
                    cfg.hidden_size,
                    cfg.num_attention_heads * cfg.attention_head_dim,
                    cfg.ffn_dim,
                )
                int8_workspace = (
                    torch.empty((max_rows, max_k), dtype=torch.int8, device=device),
                    torch.empty((max_rows,), dtype=torch.float32, device=device),
                )
            with _measured_slot(
                block_plan,
                device,
                chunk_bytes,
                report,
                slots,
                block_names[resident_count : resident_count + host_count],
            ) as block_slot:

                def execute_step(step: int, patches: Tensor) -> Tensor:
                    step_start = perf_counter()
                    # Model_base casts input to BF16 before H3 patchifies back to FP32.
                    target = patches[0].to(torch.bfloat16).float()
                    projected = F.linear(
                        torch.cat((*reference_rows, target))
                        if reference_rows
                        else target,
                        w["video_patch_proj.weight"],
                        w["video_patch_proj.bias"],
                    )
                    hidden = torch.cat((text, projected.to(torch.bfloat16)))
                    del projected, target
                    embedding = embeddings[step : step + 1]
                    block_times = (
                        torch.cat((embedding, embeddings[-1:]))
                        if reference_rows
                        else embedding
                    )
                    active_tags, active_rotation, active_attention = (
                        tags,
                        rotation,
                        attend,
                    )
                    snapshots = None
                    boundary = merge.boundary_blocks
                    for block_idx, name in enumerate(block_names):
                        cached = resident_blocks.get(name)
                        before_load = perf_counter()
                        with (
                            nullcontext(cached[1])
                            if cached is not None
                            else block_slot.acquire(name) as params
                        ):
                            before_compute = perf_counter()
                            if cached is None:
                                report.block_load_seconds += (
                                    before_compute - before_load
                                )
                                if step == 0 and block_idx < resident_count:
                                    resident_blocks[name] = _clone_resident_block(
                                        block_plan.layout, params, device
                                    )
                                    report.resident_blocks += 1
                            if tea is not None and block_idx == 0:
                                # Only the target (AdaLN row zero) participates in the probe.
                                condition = VideoCondition(
                                    curve_projection(params, block_times).reshape(
                                        -1, 6, cfg.hidden_size
                                    ),
                                    ((prefix, len(hidden), 0),),
                                    params["norm1.weight"],
                                    params["norm2.weight"],
                                    params["attn.q_norm.weight"],
                                    params["attn.k_norm.weight"],
                                    rotation[0, :, 0, :, 0, 0],
                                    rotation[0, :, 0, :, 1, 0],
                                )
                                reuse = tea.reuse(
                                    hidden,
                                    condition,
                                    slice(prefix, len(hidden)),
                                    step,
                                    region.iterations - 1,
                                    tea_stats,
                                )
                                del condition
                                if reuse:
                                    report.teacache_skips = tea_stats.teacache_skips
                                    break
                            if (
                                merge.ratio
                                and step >= merge.start_step
                                and block_idx == boundary
                                and len(block_names) > 2 * boundary
                            ):
                                # Treat adjacent scanlines as frame pairs at matching columns.
                                sparse = attention.mode in (
                                    "sparse_3d",
                                    "sparse_stream_kv",
                                )
                                plan = plan_temporal_merge(
                                    hidden,
                                    (prefix, len(hidden)),
                                    grid_h,
                                    merge.ratio,
                                    motion_threshold=merge.motion_threshold,
                                    grid_hw=(1, grid_w),
                                    brick=(attention.brick[1], 1, attention.brick[2])
                                    if sparse
                                    else None,
                                )
                                if plan is not None:
                                    full = hidden
                                    # Both image metadata tensors are indexed by packed row.
                                    hidden, active_tags, rot, _ = apply_temporal_merge(
                                        hidden, tags, rotation[0], (), plan
                                    )
                                    active_rotation = rot.unsqueeze(0)
                                    snapshots = (plan, full, hidden)
                                    if sparse:
                                        active_attention = build_video_attention_fn(
                                            replace(
                                                attention,
                                                brick=(1, 1, attention.block_size),
                                            ),
                                            grid=(1, 1, len(hidden) - prefix),
                                            prefix_tokens=prefix,
                                        )
                            dense = attention.use_dense_for(
                                sigma=index.sigmas[step],
                                block_index=block_idx,
                                num_blocks=len(block_names),
                            )
                            hidden = image_bf16_block(
                                params,
                                hidden,
                                block_times,
                                active_tags,
                                active_rotation,
                                int8_attention=use_int8,
                                attention_fn=None if dense else active_attention,
                                eps=cfg.norm_eps,
                                loras=loaded_loras.get(name),
                                int8_ops=int8_ops,
                                int8_workspace=int8_workspace,
                                convrot_groupsizes=block_convrot.get(name),
                            )
                        if cached is not None:
                            report.resident_block_hits += 1
                        report.block_compute_seconds += perf_counter() - before_compute
                        report.completed_blocks += 1
                        if (
                            snapshots is not None
                            and block_idx + 1 == len(block_names) - boundary
                        ):
                            plan, full, compressed = snapshots
                            hidden = unmerge_temporal_residual(
                                full, compressed, hidden, plan
                            )
                            report.token_merge_steps += 1
                            active_tags, active_rotation, active_attention = (
                                tags,
                                rotation,
                                attend,
                            )
                            del full, compressed, rot, plan
                            snapshots = None
                    else:
                        if tea is not None:
                            tea.finish(hidden)
                    velocity = _pdd_velocity(
                        w,
                        hidden[-patches.size(1) :],
                        embedding,
                        step,
                        region.iterations,
                        cfg.final_norm_eps,
                    )
                    sigma = sigmas[step]
                    denoised = patches - (-velocity) * sigma
                    derivative = (patches - denoised) / sigma
                    updated = patches + derivative * (sigmas[step + 1] - sigma)
                    if on_step is not None:
                        on_step(step, velocity, updated)
                    if device.type == "cuda" and stats is not None:
                        torch.cuda.current_stream(device).synchronize()
                    report.step_seconds.append(perf_counter() - step_start)
                    return updated

                output = state._unpack(region.run(state.patches, execute_step))
    finally:
        for _, views in resident_blocks.values():
            views.clear()
        resident_blocks.clear()
        int8_workspace = None
        loaded_loras.clear()
    report.sampler_seconds = perf_counter() - start
    return output
