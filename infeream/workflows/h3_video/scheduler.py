"""CPU-only joint scheduling for H3 video resident attention and weight caches."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Literal

from infeream.module.denoisers.video_stream_block import (
    MAX_RESIDENT_HEADS,
    plan_resident_group,
)

type SchedulingPolicy = Literal["greedy", "joint"]

VIDEO_COST_MODEL_VERSION = "sm89-joint-delta-v1"
_REF_TOKENS = 10_717


@dataclass(frozen=True)
class VideoResearchOverrides:
    """Research-only downward caps and opt-in scheduling policy for ablations."""

    max_resident_heads: int | None = None
    max_vram_blocks: int | None = None
    max_pinned_host_blocks: int | None = None
    max_pageable_host_blocks: int | None = None
    scheduling_policy: SchedulingPolicy | None = None

    def __post_init__(self) -> None:
        if self.max_resident_heads is not None and (
            type(self.max_resident_heads) is not int or self.max_resident_heads < 1
        ):
            raise ValueError("max_resident_heads must be a positive integer or None")
        for name, value in (
            ("max_vram_blocks", self.max_vram_blocks),
            ("max_pinned_host_blocks", self.max_pinned_host_blocks),
            ("max_pageable_host_blocks", self.max_pageable_host_blocks),
        ):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        if self.scheduling_policy not in (None, "greedy", "joint"):
            raise ValueError("scheduling_policy must be 'greedy', 'joint', or None")


@dataclass(frozen=True)
class VideoCostModel:
    """Heuristic sampling deltas for comparing schedules within one request.

    The calibration domain is the 4-step, 10,717-token probe on an SM89
    RTX 4060 Ti. S4.2 layer-0 attention measurements and S4.1 residency
    runs (4 GiB device, 10 GiB host including 4 GiB pinned) inform the
    coefficients. Linear token scaling, full reuse on every later step and
    the 16 GiB eviction threshold are assumptions. Dense overrides, skipped
    visits and runtime fallback can change the realized work. The uncached
    streaming and FFN baseline is unknown.
    """

    c_enc: float = 1.05
    a_gemm: float = 14.8
    b_gemm: float = 0.17
    a_rope: float = 0.40
    b_rope: float = 1.30
    a_attn: float = 58.2
    b_attn: float = 0.27
    low_group_gemm_penalty_ms: float = 0.65
    low_group_head_knee: int = 7
    tail_head_penalty_ms: float = 0.80

    vram_capture_ms: float = 260.0
    vram_hit_saving_ms: float = 200.0

    host_capture_ms: float = 220.0
    host_hit_saving_ms: float = 95.0
    host_sync_h2d_penalty_ms: float = 65.0
    host_rss_eviction_penalty_ms: float = 80.0
    pinned_hit_bonus_ms: float = 25.0

    def attention_block_ms(
        self,
        *,
        tokens: int,
        total_heads: int,
        resident_heads: int,
    ) -> float:
        """Modeled resident attention per block, before reference subtraction."""
        groups = ceil(total_heads / resident_heads)
        tail = total_heads % resident_heads
        scale = tokens / _REF_TOKENS
        gemm = self.a_gemm + self.b_gemm * groups
        if resident_heads < self.low_group_head_knee:
            knee_groups = ceil(total_heads / self.low_group_head_knee)
            gemm += self.low_group_gemm_penalty_ms * max(0, groups - knee_groups)
        rope = self.a_rope + self.b_rope * groups
        attn = self.a_attn + self.b_attn * groups
        tail_pen = self.tail_head_penalty_ms if tail else 0.0
        return scale * (self.c_enc + gemm + rope + attn + tail_pen)

    def vram_net_delta_ms(self, *, steps: int, vram_blocks: int) -> float:
        """Charge one capture and credit every subsequent main-block hit."""
        if vram_blocks <= 0:
            return 0.0
        reuse_steps = max(0, steps - 1)
        return vram_blocks * (
            self.vram_capture_ms - reuse_steps * self.vram_hit_saving_ms
        )

    def host_net_delta_ms(
        self,
        *,
        steps: int,
        pinned_blocks: int,
        pageable_blocks: int,
        r3_enabled: bool,
        eviction_risk: bool,
    ) -> float:
        """Apply the R3 overlap penalty to both host tiers on every reuse.

        A pin bonus offsets part of that penalty only for pinned hits. A
        runtime demotion or skipped block can change the realized savings.
        """
        total = pinned_blocks + pageable_blocks
        reuse_steps = max(0, steps - 1)
        evict = self.host_rss_eviction_penalty_ms if eviction_risk else 0.0
        sync = self.host_sync_h2d_penalty_ms if r3_enabled else 0.0
        return total * self.host_capture_ms + reuse_steps * (
            total * (sync + evict - self.host_hit_saving_ms)
            - pinned_blocks * self.pinned_hit_bonus_ms
        )


DEFAULT_VIDEO_COST_MODEL = VideoCostModel()


@dataclass(frozen=True, slots=True)
class VideoScheduleCandidate:
    """One feasible placement. Negative deltas mean modeled savings in ms."""

    resident_heads: int
    groups_per_block: int
    tail_heads: int
    vram_blocks: int
    pinned_host_blocks: int
    pageable_host_blocks: int
    device_bytes: int
    pinned_bytes: int
    host_bytes: int
    logical_bytes: int
    attention_delta_ms: float
    vram_delta_ms: float
    host_delta_ms: float
    estimated_sampling_delta_ms: float

    def _rank(self) -> tuple[float, int, int, int, int, int, int, int, int]:
        return (
            self.estimated_sampling_delta_ms,
            self.pinned_host_blocks + self.pageable_host_blocks,
            self.groups_per_block,
            self.device_bytes,
            self.pinned_bytes,
            self.resident_heads,
            self.vram_blocks,
            self.pinned_host_blocks,
            self.pageable_host_blocks,
        )


@dataclass(frozen=True)
class VideoScheduleDecision:
    """Exact minimum under the model, with an optional full feasibility trace."""

    policy: SchedulingPolicy
    model_version: str
    reference_schedule: VideoScheduleCandidate
    selected: VideoScheduleCandidate
    candidate_count: int
    candidates: tuple[VideoScheduleCandidate, ...]
    reason: str


def _resident_groups(
    tokens: int,
    hidden: int,
    inner: int,
    head_dim: int,
    ceiling: int,
    live: int,
    max_heads: int | None,
) -> list[tuple[int, int]]:
    """Feasible (width, resident peak) pairs, widest first, or only staged."""
    upper = min(MAX_RESIDENT_HEADS, inner // head_dim)
    if max_heads is not None:
        upper = min(upper, max_heads)
    groups: list[tuple[int, int]] = []
    for width in range(upper, 0, -1):
        admitted, scratch = plan_resident_group(
            tokens, hidden, inner, head_dim, ceiling - live, max_heads=width
        )
        if admitted == width:
            groups.append((width, live + scratch))
    # There is no measured cost offset for comparing staged and resident paths.
    return groups or [(0, 0)]


def select_joint_video_schedule(
    *,
    tokens: int,
    hidden: int,
    inner: int,
    head_dim: int,
    num_layers: int,
    steps: int,
    block_bytes: int,
    pinned_block_bytes: int,
    device_reserve: int,
    host_reserve: int,
    live_at_group_select: int,
    base_sampling_device: int,
    base_sampling_pinned: int,
    base_sampling_host: int,
    base_sampling_logical: int,
    hint: int,
    device_bytes: int | None,
    pinned_bytes: int | None,
    host_bytes: int | None,
    max_bytes: int,
    r3_enabled: bool,
    max_resident_heads: int | None = None,
    max_vram_blocks: int | None = None,
    max_pinned_host_blocks: int | None = None,
    max_pageable_host_blocks: int | None = None,
    cost_model: VideoCostModel = DEFAULT_VIDEO_COST_MODEL,
    include_candidates: bool = False,
) -> VideoScheduleDecision:
    """Score every feasible width and (VRAM, pinned, pageable) placement.

    Compare unrounded changes from the widest feasible uncached group. If
    no group fits, compare only staged placements against uncached staging.
    Keep the minimum and count by default. Set include_candidates for a full
    trace, which can hold hundreds of thousands of entries for 50 layers.
    Ties prefer fewer host blocks, fewer groups, lower device and pinned
    charges, then lexicographic (width, VRAM, pinned, pageable) counts.
    """
    limits = VideoResearchOverrides(
        max_resident_heads=max_resident_heads,
        max_vram_blocks=max_vram_blocks,
        max_pinned_host_blocks=max_pinned_host_blocks,
        max_pageable_host_blocks=max_pageable_host_blocks,
    )
    dimensions = (tokens, hidden, inner, head_dim, num_layers, steps)
    if any(
        type(n) is not int or n < 1
        for n in (*dimensions, block_bytes, pinned_block_bytes)
    ):
        raise ValueError(
            "Expected positive integer dimensions, steps and block charges"
        )
    for domain, used, limit in (
        ("device", base_sampling_device, device_bytes),
        ("pinned", base_sampling_pinned, pinned_bytes),
        ("host", base_sampling_host, host_bytes),
        ("logical", base_sampling_logical, max_bytes),
    ):
        if limit is not None and used > limit:
            raise MemoryError(f"sampling needs {used} {domain} bytes, limit {limit}")

    # The staged path must still fit after a resident allocation failure.
    # Only expansion above that device peak consumes extra logical bytes.
    logical_free = max_bytes - base_sampling_logical
    ceiling = min(hint, base_sampling_device + logical_free)
    if device_bytes is not None:
        ceiling = min(ceiling, device_bytes)
    widths = _resident_groups(
        tokens,
        hidden,
        inner,
        head_dim,
        ceiling,
        live_at_group_select,
        limits.max_resident_heads,
    )
    total_heads = inner // head_dim

    def attention(width: int) -> float:
        if not width:
            return 0.0
        return cost_model.attention_block_ms(
            tokens=tokens, total_heads=total_heads, resident_heads=width
        )

    reference_attention = attention(widths[0][0])
    slots = min(num_layers, logical_free // block_bytes)
    if device_bytes is None or steps == 1:
        slots = 0

    def capped(limit: int | None) -> int:
        return slots if limit is None else min(slots, limit)

    # Reserves apply only to nonempty caches. A pinned block needs a
    # pinned cap and consumes the same rounded charge in the host pool.
    vram_limit = capped(limits.max_vram_blocks)
    pinned_limit = capped(limits.max_pinned_host_blocks)
    pageable_limit = capped(limits.max_pageable_host_blocks)
    pinned_free = 0 if pinned_bytes is None else pinned_bytes - base_sampling_pinned
    pinned_limit = min(pinned_limit, pinned_free // pinned_block_bytes)
    host_free = 0
    if host_bytes is not None:
        host_free = max(0, host_bytes - base_sampling_host - 2 * host_reserve)
        pinned_limit = min(pinned_limit, host_free // pinned_block_bytes)

    # Each row prices *all* pageable counts for that pinned prefix. The
    # remaining layer and logical limits are applied again for each (g, v).
    eviction_risk = host_bytes is None or host_bytes <= 16 << 30
    host_costs: list[list[float]] = []
    for pinned in range(pinned_limit + 1):
        remaining_host = max(0, host_free - pinned * pinned_block_bytes)
        pageable_max = min(
            pageable_limit, slots - pinned, remaining_host // block_bytes
        )
        host_costs.append(
            [
                cost_model.host_net_delta_ms(
                    steps=steps,
                    pinned_blocks=pinned,
                    pageable_blocks=pageable,
                    r3_enabled=r3_enabled,
                    eviction_risk=eviction_risk,
                )
                for pageable in range(pageable_max + 1)
            ]
        )
    vram_costs = [
        cost_model.vram_net_delta_ms(steps=steps, vram_blocks=vram)
        for vram in range(vram_limit + 1)
    ]

    trace: list[VideoScheduleCandidate] = []
    reference: VideoScheduleCandidate | None = None
    selected: VideoScheduleCandidate | None = None
    count = 0
    for width, resident_peak in widths:
        groups = ceil(total_heads / width) if width else 0
        tail = total_heads % width if width else 0
        attention_delta = steps * num_layers * (attention(width) - reference_attention)
        device_peak = max(base_sampling_device, resident_peak)
        logical = base_sampling_logical + (device_peak - base_sampling_device)
        width_slots = min(slots, (max_bytes - logical) // block_bytes)
        device_free = max(0, (device_bytes or 0) - device_peak - device_reserve)
        if width:
            device_free = min(device_free, hint - resident_peak)
        vram_max = min(vram_limit, width_slots, device_free // block_bytes)
        for vram in range(vram_max + 1):
            device = device_peak + vram * block_bytes
            prefix_delta = attention_delta + vram_costs[vram]
            remaining = width_slots - vram
            for pinned in range(min(pinned_limit, remaining) + 1):
                row = host_costs[pinned]
                choices = min(len(row), remaining - pinned + 1)
                count += choices
                for pageable in range(choices):
                    delta = prefix_delta + row[pageable]
                    # Skip object construction only after scoring. Equal
                    # scores always participate in the complete tie-break.
                    if (
                        not include_candidates
                        and selected is not None
                        and delta > selected.estimated_sampling_delta_ms
                    ):
                        continue
                    pin_charge = pinned * pinned_block_bytes
                    candidate = VideoScheduleCandidate(
                        resident_heads=width,
                        groups_per_block=groups,
                        tail_heads=tail,
                        vram_blocks=vram,
                        pinned_host_blocks=pinned,
                        pageable_host_blocks=pageable,
                        device_bytes=device,
                        pinned_bytes=base_sampling_pinned + pin_charge,
                        host_bytes=base_sampling_host
                        + pin_charge
                        + pageable * block_bytes,
                        logical_bytes=logical
                        + (vram + pinned + pageable) * block_bytes,
                        attention_delta_ms=attention_delta,
                        vram_delta_ms=vram_costs[vram],
                        host_delta_ms=row[pageable],
                        estimated_sampling_delta_ms=delta,
                    )
                    if include_candidates:
                        trace.append(candidate)
                    if reference is None:
                        # Widths descend and each cache count starts at zero.
                        reference = candidate
                    if selected is None or candidate._rank() < selected._rank():
                        selected = candidate

    assert reference is not None and selected is not None
    path = (
        f"width {selected.resident_heads}"
        if selected.resident_heads
        else "staged fallback"
    )
    baseline = (
        f"width {reference.resident_heads}" if reference.resident_heads else "staged"
    )
    return VideoScheduleDecision(
        policy="joint",
        model_version=VIDEO_COST_MODEL_VERSION,
        reference_schedule=reference,
        selected=selected,
        candidate_count=count,
        candidates=tuple(trace),
        reason=(
            f"joint selected {path}, vram={selected.vram_blocks}, "
            f"pinned={selected.pinned_host_blocks}, pageable={selected.pageable_host_blocks}, "
            f"estimated sampling delta {selected.estimated_sampling_delta_ms:+.6g} ms "
            f"vs uncached {baseline} (R3={int(r3_enabled)})"
        ),
    )
