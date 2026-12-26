"""Capacity envelope for a serial, one-slot denoising loop.

Estimates use caller-supplied bytes. Logical reads and conversion volumes are
kept distinct from physical I/O, kernel duration and measured allocator peaks.
"""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Self

from infeream.graph.loop import LoopRegion


class Lifetime(StrEnum):
    REQUEST = "request"
    SAMPLING = "sampling"
    STEP = "step"
    BLOCK = "block"
    DECODE = "decode"


class Pool(StrEnum):
    DEVICE = "device"
    ALLOCATOR_SLACK = "allocator_unused_reserve"
    DRIVER = "driver_headroom"
    PINNED = "pinned"
    PAGEABLE = "pageable"
    MAPPED = "mapped_address_space"
    FILE_CACHE = "resident_file_cache"


def _check_bytes(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("Supply nonnegative integer byte counts")


def pinned_allocation_bytes(size: int) -> int:
    """Upper bound for one fresh PyTorch caching host allocation.

    ATen/core/CachingHostAllocator.h rounds eligible sizes to a power of two.
    Sizes exempted by its configured thresholds consume their requested bytes.
    Previously cached blocks, external users and page-level OS charges are
    separate from this estimate.
    """
    _check_bytes(size)
    return 1 << (size - 1).bit_length() if size else 0


@dataclass(frozen=True)
class ResidentResource:
    """A named allocation billed while its declared scope is open."""

    name: str
    lifetime: Lifetime
    pool: Pool
    nbytes: int

    def __post_init__(self) -> None:
        _check_bytes(self.nbytes)
        if (
            not self.name
            or not isinstance(self.pool, Pool)
            or not isinstance(self.lifetime, Lifetime)
        ):
            raise ValueError("Invalid resource declaration")


class WeightPath(StrEnum):
    GGUF_DEQUANTIZE = "gguf_dequantize"
    SAFETENSORS_DIRECT = "safetensors_direct"


@dataclass(frozen=True)
class BlockVisit:
    """Bytes per visit. Working storage includes all live input/output activations."""

    name: str
    slot_bytes: int
    read_bytes: int
    transfer_bytes: int
    decode_input_bytes: int
    activation_bytes: int
    workspace_bytes: int

    def __post_init__(self) -> None:
        for value in (
            self.slot_bytes,
            self.read_bytes,
            self.transfer_bytes,
            self.decode_input_bytes,
            self.activation_bytes,
            self.workspace_bytes,
        ):
            _check_bytes(value)
        if not self.name or not self.slot_bytes:
            raise ValueError("A block must have a name and positive slot size")


@dataclass(frozen=True)
class LoopBudget:
    device_bytes: int
    pinned_bytes: int
    host_bytes: int

    def __post_init__(self) -> None:
        for value in (self.device_bytes, self.pinned_bytes, self.host_bytes):
            _check_bytes(value)


@dataclass(frozen=True)
class ResourceEnvelope:
    """Byte charges at one request boundary or one representative block visit."""

    phase: str
    live_device_bytes: int
    allocator_slack_bytes: int
    driver_headroom_bytes: int
    pinned_bytes: int
    pageable_bytes: int
    mapped_bytes: int
    cache_bytes: int

    @classmethod
    def from_pools(cls, phase: str, pools: Mapping[Pool, int]) -> Self:
        """Build a phase from disjoint pool totals, treating absent pools as empty."""
        for size in pools.values():
            _check_bytes(size)
        return cls(
            phase,
            pools.get(Pool.DEVICE, 0),
            pools.get(Pool.ALLOCATOR_SLACK, 0),
            pools.get(Pool.DRIVER, 0),
            pools.get(Pool.PINNED, 0),
            pools.get(Pool.PAGEABLE, 0),
            pools.get(Pool.MAPPED, 0),
            pools.get(Pool.FILE_CACHE, 0),
        )

    @property
    def device_bytes(self) -> int:
        return (
            self.live_device_bytes
            + self.allocator_slack_bytes
            + self.driver_headroom_bytes
        )

    @property
    def host_bytes(self) -> int:
        return self.pinned_bytes + self.pageable_bytes + self.cache_bytes


@dataclass(frozen=True)
class SingleSlotEstimate:
    backend: WeightPath
    iterations: int
    block_visits: int
    read_bytes: int
    transfer_bytes: int
    decode_input_bytes: int
    envelopes: tuple[ResourceEnvelope, ...]

    def check_capacity(self, budget: LoopBudget) -> None:
        """Reject at the first over-budget phase, including concurrent host charges."""
        for row in self.envelopes:
            for domain, charge, limit in (
                ("device", row.device_bytes, budget.device_bytes),
                ("pinned", row.pinned_bytes, budget.pinned_bytes),
                ("host", row.host_bytes, budget.host_bytes),
            ):
                if charge > limit:
                    raise ValueError(
                        f"{row.phase} needs {charge} {domain} bytes, limit {limit}"
                    )


def estimate_single_slot_loop(
    region: LoopRegion,
    backend: WeightPath,
    visits: Sequence[BlockVisit],
    residents: Sequence[ResidentResource],
) -> SingleSlotEstimate:
    """Evaluate the repeated block pass without multiplying live capacity by steps.

    Callers supply a conservative working set for conditioning, sampler boundaries
    and decode through residents. Charge the reusable pinned arena as SAMPLING.
    Slot capacity is reserved over SAMPLING, while its weight identity changes at
    each BLOCK. The serial policy has no lookahead, retention or asynchronous
    overlap across slots. Per-block transfer counts exclude boundary weights.
    """
    if not visits or len({visit.name for visit in visits}) != len(visits):
        raise ValueError("Supply one entry per distinct ordered block")
    if len({r.name for r in residents}) != len(residents):
        raise ValueError("Duplicate resident resource")
    if not isinstance(backend, WeightPath):
        raise TypeError("Unknown weight path")
    if backend == WeightPath.SAFETENSORS_DIRECT and any(
        v.decode_input_bytes for v in visits
    ):
        raise ValueError("Direct Safetensors weights have no packed decode stage")

    slot_bytes = max(v.slot_bytes for v in visits)

    def rows() -> Iterator[ResourceEnvelope]:
        phases = [
            ("request", {Lifetime.REQUEST}, 0),
            ("sampling", {Lifetime.REQUEST, Lifetime.SAMPLING}, slot_bytes),
            ("step", {Lifetime.REQUEST, Lifetime.SAMPLING, Lifetime.STEP}, slot_bytes),
        ]
        phases.extend(
            (
                visit.name,
                {Lifetime.REQUEST, Lifetime.SAMPLING, Lifetime.STEP, Lifetime.BLOCK},
                slot_bytes + visit.activation_bytes + visit.workspace_bytes,
            )
            for visit in visits
        )
        phases.append(("decode", {Lifetime.REQUEST, Lifetime.DECODE}, 0))
        for phase, live, extra_device in phases:
            pools = Counter[Pool]()
            for res in residents:
                if res.lifetime in live:
                    pools[res.pool] += res.nbytes
            pools[Pool.DEVICE] += extra_device
            yield ResourceEnvelope.from_pools(phase, pools)

    count = region.iterations
    return SingleSlotEstimate(
        backend,
        count,
        len(visits) * count,
        count * sum(v.read_bytes for v in visits),
        count * sum(v.transfer_bytes for v in visits),
        count * sum(v.decode_input_bytes for v in visits),
        tuple(rows()),
    )
