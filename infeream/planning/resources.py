"""CPU-only, batch-one capacity planning. All sizes and signed margins are bytes."""

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

from infeream.adapters.h3.geometry import validate_target_dimensions
from infeream.planning.loop import (
    LoopBudget,
    Pool,
    ResourceEnvelope,
    WeightPath,
    pinned_allocation_bytes,
)


def _validate(*values: int, minimum: int = 0) -> None:
    if any(type(v) is not int or v < minimum for v in values):
        raise ValueError(f"Expected integers >= {minimum}")


class WeightStreamingMode(StrEnum):
    SINGLE_SLOT_BLOCK = "single_slot_block"
    DOUBLE_BUFFERED_BLOCK = "double_buffered_block"
    SUBBLOCK_RING = "subblock_ring"


class FFNExecutionMode(StrEnum):
    ASSEMBLED = "assembled"
    CHUNKED = "chunked"


class DecoderPlacement(StrEnum):
    STREAMED_CUDA = "streamed_cuda"
    RESIDENT_CUDA = "resident_cuda"
    OFFLOADED_CPU = "offloaded_cpu"


class AttentionBackendKind(StrEnum):
    SPARSE_3D = "sparse_3d"
    STREAM_KV = "stream_kv"
    SPARSE_STREAM_KV = "sparse_stream_kv"
    FLASH_SDPA = "flash_sdpa"
    EFFICIENT_SDPA = "efficient_sdpa"
    COMFY_KITCHEN_INT8 = "comfy_kitchen_int8"
    CONSERVATIVE_DENSE = "conservative_dense"


@dataclass(frozen=True)
class ExecutionPolicySpec:
    """Sampler policy. Chunked FFN streams intermediate channels in groups."""

    streaming: WeightStreamingMode
    device_slots: int
    host_slots: int
    tile_bytes: int
    ffn: FFNExecutionMode = FFNExecutionMode.ASSEMBLED
    ffn_chunk_size: int | None = None
    decoder: DecoderPlacement = DecoderPlacement.RESIDENT_CUDA
    attention: AttentionBackendKind = AttentionBackendKind.CONSERVATIVE_DENSE
    weight_path: WeightPath = WeightPath.SAFETENSORS_DIRECT
    q_block: int = 8192
    kv_block: int = 4096
    block_size: int = 64

    def __post_init__(self) -> None:
        _validate(self.q_block, self.kv_block, self.block_size, minimum=1)
        _validate(self.device_slots, self.host_slots, self.tile_bytes, minimum=1)
        for value, kind in (
            (self.streaming, WeightStreamingMode),
            (self.ffn, FFNExecutionMode),
            (self.decoder, DecoderPlacement),
            (self.attention, AttentionBackendKind),
            (self.weight_path, WeightPath),
        ):
            if not isinstance(value, kind):
                raise TypeError(f"Expected {kind.__name__}")
        if (
            self.streaming == WeightStreamingMode.SINGLE_SLOT_BLOCK
            and self.device_slots != 1
        ):
            raise ValueError("Single-slot blocks require one device slot")
        if (
            self.streaming == WeightStreamingMode.DOUBLE_BUFFERED_BLOCK
            and self.device_slots != 2
        ):
            raise ValueError("Double buffering requires two device slots")
        if (
            self.streaming == WeightStreamingMode.SUBBLOCK_RING
            and min(self.device_slots, self.host_slots) < 2
        ):
            raise ValueError("A streaming ring needs at least two slots per side")
        if (self.ffn == FFNExecutionMode.CHUNKED) != (self.ffn_chunk_size is not None):
            raise ValueError("Specify a chunk size only for chunked FFN")
        if self.ffn_chunk_size is not None:
            _validate(self.ffn_chunk_size, minimum=1)


@dataclass(frozen=True)
class ResourceSpan:
    """One physical allocation. Carry describes reuse, never an iteration multiplier."""

    name: str
    pool: Pool
    nbytes: int
    active_phases: frozenset[str]
    category: str
    loop_carried: bool = False
    note: str = ""

    def __post_init__(self) -> None:
        _validate(self.nbytes)
        if not self.name or not self.category or not isinstance(self.pool, Pool):
            raise ValueError("Expected a named, categorized pool allocation")
        if not isinstance(self.active_phases, frozenset) or not self.active_phases:
            raise ValueError("Declare a nonempty frozen set of phases")


@dataclass(frozen=True)
class DomainBudget:
    device_bytes: int | None = None
    pinned_bytes: int | None = None
    host_bytes: int | None = None
    max_combined_bytes: int | None = None

    def __post_init__(self) -> None:
        for size in (
            self.device_bytes,
            self.pinned_bytes,
            self.host_bytes,
            self.max_combined_bytes,
        ):
            if size is not None:
                _validate(size)


@dataclass(frozen=True)
class AdmissionDecision:
    feasible: bool
    limiting_domain: str | None
    peak_phase: str
    envelopes: tuple[ResourceEnvelope, ...]
    peak_contributors: tuple[ResourceSpan, ...]
    margins: dict[str, int]
    assumptions: tuple[str, ...]
    rejection_reason: str | None
    policy: ExecutionPolicySpec | None


_DEVICE = {Pool.DEVICE, Pool.ALLOCATOR_SLACK, Pool.DRIVER}
_HOST = {Pool.PINNED, Pool.PAGEABLE, Pool.FILE_CACHE}
_POOLS = {
    "device": _DEVICE,
    "pinned": {Pool.PINNED},
    "host": _HOST,
    "combined": _DEVICE | _HOST,
}


@dataclass(frozen=True)
class PhasePlan:
    phases: tuple[str, ...]
    spans: tuple[ResourceSpan, ...]
    policy: ExecutionPolicySpec | None = None
    assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        phases = set(self.phases)
        if not phases or len(phases) != len(self.phases) or not all(phases):
            raise ValueError("Expected distinct nonempty phases")
        if len({span.name for span in self.spans}) != len(self.spans):
            raise ValueError("Duplicate allocation name")
        if any(not s.active_phases <= phases for s in self.spans):
            raise ValueError("Unknown allocation phase")

    @property
    def envelopes(self) -> tuple[ResourceEnvelope, ...]:
        totals = {phase: Counter[Pool]() for phase in self.phases}
        for span in self.spans:
            for phase in span.active_phases:
                totals[phase][span.pool] += span.nbytes
        return tuple(ResourceEnvelope.from_pools(p, t) for p, t in totals.items())

    def admit(self, budget: DomainBudget | LoopBudget) -> AdmissionDecision:
        """Use the smallest signed margin across capped domains. Ties favor phase order.

        Uncapped plans report the largest simultaneous combined charge.
        """
        rows = self.envelopes
        limits = {
            "device": budget.device_bytes,
            "pinned": budget.pinned_bytes,
            "host": budget.host_bytes,
            "combined": budget.max_combined_bytes
            if isinstance(budget, DomainBudget)
            else None,
        }
        margins: dict[str, int] = {}
        peaks: dict[str, tuple[int, str]] = {}
        for row in rows:
            for domain, charge in (
                ("device", row.device_bytes),
                ("pinned", row.pinned_bytes),
                ("host", row.host_bytes),
                ("combined", row.device_bytes + row.host_bytes),
            ):
                if domain not in peaks or charge > peaks[domain][0]:
                    peaks[domain] = (charge, row.phase)
        for domain, limit in limits.items():
            if limit is not None:
                margins[domain] = limit - peaks[domain][0]
        limiting = min(
            margins,
            key=lambda d: (margins[d], self.phases.index(peaks[d][1])),
            default=None,
        )
        selected = limiting or "combined"
        peak, phase = peaks[selected]
        contributors = tuple(
            sorted(
                (
                    s
                    for s in self.spans
                    if phase in s.active_phases
                    and s.pool in _POOLS[selected]
                    and s.nbytes
                ),
                key=lambda s: s.nbytes,
                reverse=True,
            )
        )
        reason = None
        if margins.get(selected, 0) < 0:
            reason = f"{phase} needs {peak} {selected} bytes, limit {limits[selected]}"
        return AdmissionDecision(
            reason is None,
            limiting,
            phase,
            rows,
            contributors,
            margins,
            self.assumptions,
            reason,
            self.policy,
        )


_SPARSE_SLOT_BYTES = 128 << 20  # Matches _RESIDENT_BYTES in ops.stream_attention.


def _sparse_group(
    tokens: int, heads: int, dim: int, size: int, kv: int
) -> tuple[int, int]:
    # Mirror the per-batch pinned arena in ops.stream_attention. Budget
    # per-token FP32 scales even when a caller can use per-head scales.
    inputs = tokens * (dim * (size + 2 * kv) + (8 if kv == 1 else 0))
    return max(1, min(heads, _SPARSE_SLOT_BYTES // inputs)), inputs


def sparse_group_token_limits(
    minimum: int, maximum: int, heads: int, dim: int, size: int, kv: int
) -> tuple[int, ...]:
    """Longest sequence for each possible head group after motion gating.

    Within one group width, both the staging arena and device workspace
    grow monotonically. A shorter sequence can fit a wider group.
    """
    _validate(minimum, heads, dim, size, kv, minimum=1)
    _validate(maximum, minimum=minimum)
    narrow, inputs = _sparse_group(maximum, heads, dim, size, kv)
    wide, _ = _sparse_group(minimum, heads, dim, size, kv)
    per_token = inputs // maximum
    return (maximum,) + tuple(
        _SPARSE_SLOT_BYTES // (width * per_token)
        for width in range(narrow + 1, wide + 1)
    )


def sparse_staging_bytes(
    tokens: int, heads: int, dim: int, size: int, kv: int, *, rounded: bool = True
) -> int:
    """Two pinned arenas, each reused for output after its upload."""
    chunk, inputs = _sparse_group(tokens, heads, dim, size, kv)
    slot = min(_SPARSE_SLOT_BYTES, chunk * inputs)
    return 2 * (pinned_allocation_bytes(slot) if rounded else slot)


def streamed_video_staging(
    tokens: int,
    heads: int,
    dim: int,
    size: int,
    kv: int,
    *,
    sparse: bool,
    kv_rows: int,
) -> tuple[str, int, int]:
    """Return the largest pinned contributor, logical peak and rounded peak.

    Projection download, attention and output upload drain in sequence.
    _download_chunks owns separate two-slot Q, K and V tensors, plus two
    per-head FP32 scale pairs for FP8. The later output pair fits inside Q.
    kv_rows includes any exact streaming work, including text refinement.
    """
    rows = 2 * min(2048, tokens)
    width = heads * dim
    pairs = [rows * width * size, rows * width * kv, rows * width * kv]
    if kv == 1:
        pairs.extend((2 * heads * 4, 2 * heads * 4))
    stages = {
        "QKV download staging": (sum(pairs), sum(map(pinned_allocation_bytes, pairs)))
    }
    if sparse:
        stages["Sparse head staging"] = (
            sparse_staging_bytes(tokens, heads, dim, size, kv, rounded=False),
            sparse_staging_bytes(tokens, heads, dim, size, kv),
        )
    if kv_rows:
        pair = 2 * kv_rows * width * kv
        stages["KV staging"] = (2 * pair, 2 * pinned_allocation_bytes(pair))
    peak = max(stages, key=lambda name: stages[name][1])
    return peak, max(logical for logical, _ in stages.values()), stages[peak][1]


def estimate_attention_workspace(
    tokens: int,
    heads: int,
    head_dim: int,
    backend: AttentionBackendKind,
    *,
    dtype_bytes: int = 2,
    gqa_kv_heads: int | None = None,
    q_block: int = 8192,
    kv_block: int = 4096,
    block_size: int = 64,
    kv_dtype_bytes: int | None = None,
    cuda: bool = True,
) -> tuple[int, str]:
    """Extra scratch beyond projections and output, conditional on forced dispatch."""
    kv = heads if gqa_kv_heads is None else gqa_kv_heads
    _validate(tokens, heads, head_dim, dtype_bytes, kv, minimum=1)
    if heads % kv:
        raise ValueError("Expected equal query groups")
    if backend == AttentionBackendKind.SPARSE_3D:
        _validate(block_size, minimum=1)
        if heads != kv:
            raise ValueError("Sparse attention requires equal Q/KV heads")
        blocks = (tokens + block_size - 1) // block_size
        width = heads * head_dim
        # Packed QKV/output, permutation, LSE, pooled QK, scores, mask and top-k.
        extra = tokens * (4 * width * dtype_bytes + 8 + 4 * heads)
        extra += 8 * blocks * width + 17 * heads * blocks**2
        if not cuda:
            extra += 16 * heads * tokens**2
        return extra, "Sparse 3D packing and block selection"
    sparse_stream = backend == AttentionBackendKind.SPARSE_STREAM_KV
    if sparse_stream or backend == AttentionBackendKind.STREAM_KV:
        storage = dtype_bytes if kv_dtype_bytes is None else kv_dtype_bytes
        _validate(q_block, kv_block, storage, minimum=1)
        if heads != kv:
            raise ValueError("Streamed attention requires equal Q/KV heads")
        if sparse_stream:
            _validate(block_size, minimum=1)
            if cuda:
                chunk, inputs = _sparse_group(
                    tokens, heads, head_dim, dtype_bytes, storage
                )
                output = tokens * head_dim * dtype_bytes
                blocks = (tokens + block_size - 1) // block_size
                rows = min(blocks, max(1, q_block // block_size))
                nq = min(tokens, rows * block_size)
                # Q/K FP32 means persist throughout the group,
                # then either top-k selection or output/LSE and two masks.
                pool = 4 * blocks * head_dim
                selection = 17 * rows * blocks
                flash = nq * (dtype_bytes * head_dim + 4) + 2 * rows * blocks
                scratch = 2 * pool + max(selection, flash)
                # Two groups in flight. The current output allowance covers
                # the largest single reorder while packing. Drop QKV before
                # unpacking. Both int64 permutations stay device resident.
                peak = 16 * tokens + chunk * (2 * (inputs + output) + scratch)
                return (
                    peak,
                    f"Resident sparse attention, {chunk} heads with pools and query tile",
                )
            # Sparse tiles round down to whole blocks (at least one).
            # Exact scheduled steps can still use the full requested sizes.
            q_block = max(q_block, block_size)
            kv_block = max(kv_block, block_size)
        nq, nk = min(tokens, q_block), min(tokens, kv_block)
        width = heads * head_dim
        # Running output, new output and promoted partial in FP32, plus
        # the original partial and eight FP32 LSE/merge scalars per head.
        merge = nq * (width * (12 + dtype_bytes) + 32 * heads)
        if cuda:
            tiles = (nq * dtype_bytes + 4 * nk * storage) * width
            note = "Query tile, two KV pairs and FP32 merge"
        else:
            tiles = (16 if sparse_stream else 8) * heads * nq * nk
            note = "CPU streamed scores and FP32 merge"
        if sparse_stream:
            blocks = (tokens + block_size - 1) // block_size
            rows = (nq + block_size - 1) // block_size
            # FP32 Q/K means persist. Charge scores, top-k values and int64
            # indices at full retention plus the bool mask for one Q tile.
            tiles += 8 * blocks * width + 17 * heads * rows * blocks
            note += ", pooled Q/K and per-query-tile sparse selection"
        return tiles + merge, note
    if backend == AttentionBackendKind.CONSERVATIVE_DENSE:
        return 8 * heads * tokens**2, "Dense FP32 scores and probabilities"
    if backend == AttentionBackendKind.FLASH_SDPA:
        return 4 * heads * tokens, "Flash SDPA FP32 log-sum-exp per query head"
    if backend == AttentionBackendKind.EFFICIENT_SDPA:
        rows = (tokens + 31) // 32 * 32
        return rows * heads * (
            4 + head_dim * dtype_bytes
        ), "Efficient SDPA allowance for padded LSE and one tiled output buffer"
    if backend != AttentionBackendKind.COMFY_KITCHEN_INT8 or head_dim != 128:
        raise ValueError("Expected a supported backend and head_dim=128 for INT8")
    k_tile = 128 if tokens > 1024 else 64
    q_tiles = (tokens + 127) // 128
    k_tiles = (tokens + k_tile - 1) // k_tile
    quantized = heads * head_dim * (2 * tokens + k_tiles * k_tile)
    scales = 4 * heads * (32 * q_tiles + 4 * k_tiles + head_dim + 1)
    return quantized + scales, "Comfy Kitchen 0.2.42 unmasked H3 visible INT8 tensors"


def estimate_video_block_workspace(
    tokens: int, hidden: int, inner: int, dtype_bytes: int, *, attention: int, ffn: int
) -> int:
    """Peak beyond packed hidden, private residual and fixed conditioning."""
    h = tokens * hidden * dtype_bytes
    i = tokens * inner * dtype_bytes
    # Norm1 input dies before attention. QKV dies after allocating O's destination.
    projection = 4 * i + h
    rotation = min(tokens, 256) * inner * 16
    attend = 4 * i + max(rotation, attention)
    # Only norm2 input and the update overlap assembled FC weights and chunk scratch.
    return max(projection, attend, 2 * h + ffn)


def estimate_streamed_video_workspace(
    tokens: int,
    target_tokens: int,
    hidden: int,
    inner: int,
    dtype_bytes: int,
    *,
    attention: int,
    ffn: int,
) -> int:
    """Additional peak beyond packed hidden, fixed conditioning and weight ring.

    One private residual survives all block phases. Assembled QKV, O and
    FC weights have disjoint lifetimes. The final native head instead selects
    target rows, normalizes/modulates and casts them to FP32.
    """
    rows = min(tokens, 2048)
    norm = min(rows, 512) * hidden * 12
    rotation = min(rows, 256) * inner * 16
    qkv = 3 * inner * hidden * dtype_bytes
    qkv += rows * (hidden + 3 * inner) * dtype_bytes + max(norm, rotation)
    out = (inner * hidden + rows * (inner + hidden)) * dtype_bytes
    residual = tokens * hidden * dtype_bytes
    ffn += min(tokens, 256) * hidden * (2 * dtype_bytes + 12)
    # The target selection stays live across 2048-row FP32 modulation.
    # The list of velocity chunks and concatenated rows can coexist.
    final_head = target_tokens * (hidden * dtype_bytes + 2 * 96 * 4)
    final_head += min(target_tokens, 2048) * hidden * 8
    return max(residual + max(qkv, attention, out, ffn), final_head)


def estimate_qwen_encode_bytes(
    tokens: int,
    *,
    backend: AttentionBackendKind = AttentionBackendKind.CONSERVATIVE_DENSE,
    hidden_size: int = 5120,
    intermediate_size: int = 25600,
    heads: int = 64,
    head_dim: int = 128,
    gqa_kv_heads: int = 8,
    arena_bytes: int | None = None,
    chunk_bytes: int = 8 << 20,
    visual_bytes: int = 0,
) -> int:
    """FP32 projection arena plus retained visual planes and the larger transient.

    Pass the actual arena for non-stock weight groups. GQA can expand K/V.
    Host staging is billed separately by the caller.
    """
    _validate(hidden_size, intermediate_size, minimum=1)
    _validate(chunk_bytes, visual_bytes)
    workspace, _ = estimate_attention_workspace(
        tokens, heads, head_dim, backend, dtype_bytes=4, gqa_kv_heads=gqa_kv_heads
    )
    q, kv = heads * head_dim, gqa_kv_heads * head_dim
    h = hidden_size
    if arena_bytes is None:
        arena_bytes = 4 * max(
            h * intermediate_size, 2 * h * (q + kv) + 2 * h + 2 * head_dim
        )
    _validate(arena_bytes)
    attention = workspace + 4 * tokens * (3 * h + 4 * q + 2 * kv)
    operands = 4 * tokens * (4 * h + 6 * max(intermediate_size, q))
    return arena_bytes + chunk_bytes + visual_bytes + max(attention, operands)


# Stock FL2VA widths and FP16 decoder-only tensor payload, from the released
# headers identified by bf16-migration/video-official-header-verification.json.
_H, _I, _F = 5376, 7168, 14336
_VIDEO_POLICY = ExecutionPolicySpec(
    WeightStreamingMode.SUBBLOCK_RING,
    2,
    4,
    2 * _H * _I,
    attention=AttentionBackendKind.FLASH_SDPA,
)


@dataclass(frozen=True)
class VideoPhasePlanInput:
    """Stock BF16 FL2VA, FP32 Qwen and FP16 VAE. Count target-grid still keys."""

    width: int
    height: int
    frames: int
    text_tokens: int = 43
    keyframes: int = 1
    steps: int = 8
    policy: ExecutionPolicySpec = _VIDEO_POLICY
    allocator_slack_bytes: int = 256 << 20
    driver_headroom_bytes: int = 1024 << 20
    decoder_bytes: int = 4_847_066_288

    def __post_init__(self) -> None:
        validate_target_dimensions(self.width, self.height)
        _validate(self.frames, self.text_tokens, self.steps, minimum=1)
        _validate(
            self.keyframes,
            self.allocator_slack_bytes,
            self.driver_headroom_bytes,
            self.decoder_bytes,
        )
        if self.frames != 1 and (self.frames < 5 or (self.frames - 5) % 17):
            raise ValueError("Expected 1 or 17k+5 video frames")
        if self.keyframes > self.frames:
            raise ValueError("Too many keyframes")
        if (
            self.policy.streaming != WeightStreamingMode.SUBBLOCK_RING
            or self.policy.weight_path != WeightPath.SAFETENSORS_DIRECT
        ):
            raise ValueError("Video requires a direct sub-block ring")
        if self.policy.tile_bytes < _VIDEO_POLICY.tile_bytes:
            raise ValueError("Slot cannot hold the stock projection tile")
        if (self.policy.ffn_chunk_size or _F) > _F:
            raise ValueError("FFN chunk exceeds intermediate width")


def estimate_video_phase_plan(spec: VideoPhasePlanInput) -> PhasePlan:
    """Estimate phase-local peaks for serial conditioning, streaming and tiled decode.

    Each pool bounds its own peak within a phase. Summing these bounds can be
    conservative when host and device peak at different times. A CPU decoder
    uses the supplied weight bytes and the same FP32 workspace allowance.
    """
    policy = spec.policy
    phases = ("conditioning", "sampling", "decode")
    spans: list[ResourceSpan] = []

    def add(
        name: str,
        pool: Pool,
        size: int,
        category: str,
        *active: str,
        carry: bool = False,
        note: str = "",
    ) -> None:
        spans.append(
            ResourceSpan(name, pool, size, frozenset(active), category, carry, note)
        )

    area = spec.width * spec.height
    spatial = area // 256
    t = 1 if spec.frames == 1 else 2 + 5 * ((spec.frames - 5) // 17)
    audio_t = (5 * spec.frames + 1) // 3
    tokens = spec.text_tokens + (t + spec.keyframes) * spatial // 4 + 2 * audio_t
    video = 4 * 24 * t * spatial
    audio = 4 * 64 * audio_t
    text = 4 * 5120 * spec.text_tokens
    keys = 4 * 24 * spec.keyframes * spatial
    add("prompt and key latents", Pool.PAGEABLE, text + keys, "conditioning", *phases)
    add(
        "Qwen projections and work",
        Pool.DEVICE,
        estimate_qwen_encode_bytes(spec.text_tokens, chunk_bytes=16 << 20),
        "encoder",
        "conditioning",
    )
    add(
        "GGUF staging",
        Pool.PINNED,
        pinned_allocation_bytes(16 << 20),
        "staging",
        "conditioning",
    )
    if spec.keyframes:
        tile_area = min(spec.width, 256) * min(spec.height, 256)
        add(
            "serial FP32 key encoder",
            Pool.PAGEABLE,
            721_351_552 + 24 * (area + 1024 * tile_area),
            "encoder",
            "conditioning",
        )

    add(
        "CPU latent inputs",
        Pool.PAGEABLE,
        video + audio,
        "inputs",
        "sampling",
        "decode",
    )
    add(
        "layout and boundary staging",
        Pool.PAGEABLE,
        2 * _H * 5120 + tokens * (48 * 16 + 96 * 32),
        "staging",
        "sampling",
    )
    add(
        "host ring",
        Pool.PINNED,
        pinned_allocation_bytes(policy.host_slots * policy.tile_bytes),
        "weights",
        "sampling",
        note="One contiguous allocation before unbind",
    )
    add(
        "device ring",
        Pool.DEVICE,
        policy.device_slots * policy.tile_bytes,
        "weights",
        "sampling",
    )
    add("FP32 video state", Pool.DEVICE, video, "solver", "sampling", carry=True)
    add("FP32 audio state", Pool.DEVICE, audio, "solver", "sampling", carry=True)
    add("solver updates", Pool.DEVICE, 2 * (video + audio), "solver", "sampling")
    add(
        "boundaries and PDD",
        Pool.DEVICE,
        116_133_472 + 4 * 2 * 96 * (_H + 1),
        "weights",
        "sampling",
    )
    add(
        "AdaLN, clocks and gains",
        Pool.DEVICE,
        4 * 18 * _H * (8 + 1 + 4) + 2 * (2 * _H + 256) + (spec.steps + 1) * 8 * 16,
        "modulation",
        "sampling",
    )
    add("RoPE tables", Pool.DEVICE, 4 * tokens * 128, "rotation", "sampling")
    workspace, attention_note = estimate_attention_workspace(
        tokens,
        56,
        128,
        policy.attention,
        q_block=policy.q_block,
        kv_block=policy.kv_block,
        block_size=policy.block_size,
    )
    rows = min(tokens, 256)
    channels = policy.ffn_chunk_size or _F
    fc1 = 2 * 2 * _H * channels
    fc2 = 2 * _H * channels
    ffn = fc1 + fc2 + rows * 4 * channels * 2
    fixed = spec.text_tokens + spec.keyframes * spatial // 4
    activations = 2 * (tokens + fixed) * _H
    sparse_stream = policy.attention == AttentionBackendKind.SPARSE_STREAM_KV
    if sparse_stream or policy.attention == AttentionBackendKind.STREAM_KV:
        target = t * spatial // 4
        scratch = estimate_streamed_video_workspace(
            tokens, target, _H, _I, 2, attention=workspace, ffn=ffn
        )
        add(
            "QKV and output banks",
            Pool.PAGEABLE,
            4 * tokens * _I * 2,
            "workspace",
            "sampling",
        )
        if sparse_stream:
            add(
                "Brick permutations",
                Pool.PAGEABLE,
                16 * tokens,
                "workspace",
                "sampling",
            )
        staging, _, pinned = streamed_video_staging(
            tokens,
            56,
            128,
            2,
            2,
            sparse=sparse_stream,
            kv_rows=min(policy.kv_block, spec.text_tokens if sparse_stream else tokens),
        )
        add(staging, Pool.PINNED, pinned, "workspace", "sampling")
        note = f"Streamed attention={workspace}, FC1={fc1}, FC2={fc2}, disjoint block and final head peaks"
    else:
        activations += 2 * tokens * _H
        scratch = estimate_video_block_workspace(
            tokens, _H, _I, 2, attention=workspace, ffn=ffn
        )
        note = f"{attention_note}, FFN={ffn} (FC1={fc1}, FC2={fc2})"
    add("projection cast tile", Pool.DEVICE, policy.tile_bytes, "workspace", "sampling")
    add(
        "packed and residual activations",
        Pool.DEVICE,
        activations,
        "activations",
        "sampling",
    )
    add(
        "attention or FFN scratch",
        Pool.DEVICE,
        scratch,
        "workspace",
        "sampling",
        note=note,
    )

    cuda = policy.decoder != DecoderPlacement.OFFLOADED_CPU
    pool = Pool.DEVICE if cuda else Pool.PAGEABLE
    window = 5 if t == 1 else 7
    rows = window * min(spec.height // 16, 16) * min(spec.width // 16, 16) + 5
    plane = 12 * area
    decoder_bytes = spec.decoder_bytes
    if policy.decoder == DecoderPlacement.STREAMED_CUDA:
        # Stock FP16 block: attention + SwiGLU matrices, biases, scales and
        # RMSNorm gains. The retained slot promotes both gains to FP32.
        width = 2048
        block_bytes = 2 * (16 * width**2 + 17 * width)
        # The file also includes an unused FP16 mask token and omits
        # the eight generated FP32 RoPE frequencies.
        boundaries = decoder_bytes - 36 * block_bytes - 2 * width + 8 * 4
        loaded_block = block_bytes + 4 * width
        decoder_bytes = boundaries + loaded_block
        # At stock width every parameter, including each split projection
        # and the FP32 gains, already occupies a power of two bytes.
        add(
            "VAE pinned layer buffers",
            Pool.PINNED,
            2 * loaded_block,
            "weights",
            "decode",
        )
        add(
            "FP16 SwiGLU source and reorder",
            Pool.PAGEABLE,
            32 * width**2,
            "weights",
            "decode",
        )
    add("decoder weights", pool, decoder_bytes, "weights", "decode")
    add(
        "tile attention and gated MLP",
        pool,
        4 * rows * (2048 * 26 + 2 * 3 * 4 * 256),
        "workspace",
        "decode",
    )
    add(
        "normalized latent windows",
        pool,
        4 * 24 * spatial * (2 * t + window),
        "latents",
        "decode",
    )
    add("CPU solver results", Pool.PAGEABLE, video + audio, "solver", "decode")
    add("FP32 RGB canvas", Pool.PAGEABLE, plane * spec.frames, "output", "decode")
    add("raw window", pool, plane * 4 * window, "pixels", "decode")
    add(
        "spatial blend and temporal conversion",
        pool,
        plane * 8 * window,
        "workspace",
        "decode",
    )
    add(
        "allocator allowance",
        Pool.ALLOCATOR_SLACK,
        spec.allocator_slack_bytes,
        "reserve",
        *(phases if cuda else phases[:2]),
    )
    add("driver allowance", Pool.DRIVER, spec.driver_headroom_bytes, "reserve", *phases)
    return PhasePlan(
        phases,
        tuple(spans),
        policy,
        (
            f"{tokens} packed tokens, {t} video and {audio_t} stereo latent positions",
            attention_note,
            "Dense FP32 Qwen bound, serial CPU keyframes, phase-local decoder",
            "FFN channel chunking is hypothetical. Token scratch uses up to 256 rows.",
            "Fresh pinned arenas, idle cache released between phases. Excludes process baseline and file cache.",
        ),
    )


class DiscrepancyClass(StrEnum):
    WITHIN_MARGIN = "within_margin"
    CONSERVATIVE_OVERESTIMATION = "conservative_overestimation"
    UNSAFE_UNDERESTIMATION = "unsafe_underestimation"
    ALLOCATOR_CACHING = "allocator_caching"
    BACKEND_WORKSPACE = "backend_workspace"
    CROSS_PHASE_RETENTION = "cross_phase_retention"
    DIFFERENT_MEASUREMENT_SCOPE = "different_measurement_scope"


@dataclass(frozen=True)
class ResourceObservation:
    """Comparable phase peaks. None denotes unavailable telemetry, zero is measured."""

    phase: str
    allocated_device_bytes: int | None = None
    reserved_device_bytes: int | None = None
    driver_device_bytes: int | None = None
    pinned_bytes: int | None = None
    rss_bytes: int | None = None
    anon_rss_bytes: int | None = None
    file_rss_bytes: int | None = None

    def __post_init__(self) -> None:
        for key, size in vars(self).items():
            if key != "phase" and size is not None:
                _validate(size)


@dataclass(frozen=True)
class PlannedVsObservedReport:
    envelope: ResourceEnvelope
    observation: ResourceObservation
    classification: DiscrepancyClass
    deltas: dict[str, int]


def compare_plan_to_observation(
    envelope: ResourceEnvelope,
    observation: ResourceObservation,
    *,
    margin_bytes: int = 0,
    same_scope: bool = True,
    backend_changed: bool = False,
    retained_bytes: int = 0,
) -> PlannedVsObservedReport:
    """Signed observed minus planned bytes. Supply baseline-adjusted RSS and driver use.

    Counters overlap and are compared separately. Attribute excess live memory
    only with external evidence of retention or a backend change.
    """
    _validate(margin_bytes, retained_bytes)
    planned = {
        "allocated_device_bytes": envelope.live_device_bytes,
        "reserved_device_bytes": envelope.live_device_bytes
        + envelope.allocator_slack_bytes,
        "driver_device_bytes": envelope.device_bytes,
        "pinned_bytes": envelope.pinned_bytes,
        "rss_bytes": envelope.host_bytes,
        "anon_rss_bytes": envelope.pageable_bytes + envelope.pinned_bytes,
        "file_rss_bytes": envelope.cache_bytes,
    }
    deltas = {
        key: value - limit
        for key, limit in planned.items()
        if (value := getattr(observation, key)) is not None
    }
    excess = {key for key, value in deltas.items() if value > margin_bytes}
    if not same_scope or observation.phase != envelope.phase or not deltas:
        return PlannedVsObservedReport(
            envelope, observation, DiscrepancyClass.DIFFERENT_MEASUREMENT_SCOPE, {}
        )
    device_excess = excess <= {
        "allocated_device_bytes",
        "reserved_device_bytes",
        "driver_device_bytes",
    }
    if (
        "allocated_device_bytes" in excess
        and device_excess
        and retained_bytes >= deltas["allocated_device_bytes"]
    ):
        result = DiscrepancyClass.CROSS_PHASE_RETENTION
    elif "allocated_device_bytes" in excess and device_excess and backend_changed:
        result = DiscrepancyClass.BACKEND_WORKSPACE
    elif (
        excess == {"reserved_device_bytes"}
        and observation.allocated_device_bytes is not None
    ):
        result = DiscrepancyClass.ALLOCATOR_CACHING
    elif excess:
        result = DiscrepancyClass.UNSAFE_UNDERESTIMATION
    elif min(deltas.values()) < -margin_bytes:
        result = DiscrepancyClass.CONSERVATIVE_OVERESTIMATION
    else:
        result = DiscrepancyClass.WITHIN_MARGIN
    return PlannedVsObservedReport(envelope, observation, result, deltas)
