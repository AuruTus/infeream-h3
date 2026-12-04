"""Capacity and latency estimates for a single streamed, sequential DiT block pass."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum
from math import isfinite
from typing import Optional


class ByteUnit(IntEnum):
    """Binary unit multipliers for byte counts and transfer rates."""

    KiB = 1 << 10
    MiB = 1 << 20
    GiB = 1 << 30


def budget_mib(
    free_bytes: int, total_bytes: int, user_cap_mib: Optional[int] = None
) -> int:
    """Leave 10% of total VRAM or 512 MiB outside the native allocator."""
    if (
        type(total_bytes) is not int
        or total_bytes <= 0
        or type(free_bytes) is not int
        or free_bytes < 0
        or free_bytes > total_bytes
    ):
        raise ValueError("Invalid free/total device bytes")
    if user_cap_mib is not None and (type(user_cap_mib) is not int or user_cap_mib < 1):
        raise ValueError("GPU limit must be a positive integer in MiB")
    reserve = max(512 * ByteUnit.MiB, (total_bytes + 9) // 10)
    cap = (free_bytes - reserve) // ByteUnit.MiB
    if cap <= 0:
        raise ValueError("No usable VRAM remains after device headroom")
    return min(cap, user_cap_mib) if user_cap_mib is not None else cap


def _bytes(value: int, name: str):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer byte count")


@dataclass(frozen=True)
class BlockEstimate:
    stage_id: str
    weight_bytes: int
    compute_seconds: float
    activation_bytes: int
    workspace_bytes: int

    def __post_init__(self):
        for name in ("weight_bytes", "activation_bytes", "workspace_bytes"):
            _bytes(getattr(self, name), name)
        if not self.stage_id or self.weight_bytes == 0:
            raise ValueError("A DiT block requires an ID and positive weight size")
        if not isfinite(self.compute_seconds) or self.compute_seconds <= 0:
            raise ValueError("Block compute time must be finite and positive")


@dataclass(frozen=True)
class ResourceBudget:
    vram_bytes: int
    ram_bytes: int
    h2d_bytes_per_second: float
    reserved_vram_bytes: int = 0
    reserved_ram_bytes: int = 0
    transfer_setup_seconds: float = 0
    stage_setup_seconds: float = 0

    def __post_init__(self):
        for name in (
            "vram_bytes",
            "ram_bytes",
            "reserved_vram_bytes",
            "reserved_ram_bytes",
        ):
            _bytes(getattr(self, name), name)
        if not isfinite(self.h2d_bytes_per_second) or self.h2d_bytes_per_second <= 0:
            raise ValueError("H2D bandwidth must be finite and positive")
        for delay in (self.transfer_setup_seconds, self.stage_setup_seconds):
            if not isfinite(delay) or delay < 0:
                raise ValueError("Setup time must be finite and nonnegative")


@dataclass(frozen=True)
class PlannedStage:
    block_ids: tuple[str, ...]
    weight_bytes: int
    working_bytes: int
    copy_start: float
    copy_end: float
    compute_start: float
    compute_end: float


@dataclass(frozen=True)
class PartitionPlan:
    stages: tuple[PlannedStage, ...]
    prefetch_depth: int
    peak_vram_bytes: int
    peak_ram_bytes: int
    transfer_seconds: float
    compute_seconds: float

    @property
    def estimated_seconds(self) -> float:
        return self.stages[-1].compute_end


def estimate_partition(
    groups: Iterable[Iterable[BlockEstimate]],
    budget: ResourceBudget,
    prefetch_depth: int,
) -> PartitionPlan:
    """Simulate one serial copy lane and one compute lane, with bounded lookahead."""
    if type(prefetch_depth) is not int or prefetch_depth < 0:
        raise ValueError("prefetch_depth must be a nonnegative integer")
    stages = []
    changes = defaultdict(int)
    peak_ram = budget.reserved_ram_bytes
    copy_end = compute_end = total_copy = total_compute = 0.0
    for group in groups:
        group = tuple(group)
        if not group:
            raise ValueError("Empty stage group")
        weights = sum(b.weight_bytes for b in group)
        working = max(b.activation_bytes + b.workspace_bytes for b in group)
        copy_time = (
            budget.transfer_setup_seconds + weights / budget.h2d_bytes_per_second
        )
        compute_time = budget.stage_setup_seconds + sum(
            b.compute_seconds for b in group
        )
        # Reuse a weight slot only after its previous consumer has finished.
        if len(stages) > prefetch_depth:
            copy_start = max(copy_end, stages[-(prefetch_depth + 1)].compute_end)
        else:
            copy_start = copy_end
        copy_end = copy_start + copy_time
        compute_start = max(copy_end, compute_end)
        compute_end = compute_start + compute_time
        changes[copy_start] += weights
        changes[compute_start] += working
        changes[compute_end] -= weights + working
        peak_ram = max(peak_ram, budget.reserved_ram_bytes + weights)
        stages.append(
            PlannedStage(
                tuple(b.stage_id for b in group),
                weights,
                working,
                copy_start,
                copy_end,
                compute_start,
                compute_end,
            )
        )
        total_copy += copy_time
        total_compute += compute_time
    if not stages:
        raise ValueError("A partition requires at least one group")
    live = peak_vram = budget.reserved_vram_bytes
    for t in sorted(changes):
        live += changes[t]
        peak_vram = max(peak_vram, live)
    return PartitionPlan(
        tuple(stages), prefetch_depth, peak_vram, peak_ram, total_copy, total_compute
    )
