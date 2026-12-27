"""Bounded positional reads into a reusable, native-dtype Safetensors slot."""

import dataclasses
from collections.abc import Callable, Generator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import prod
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import TracebackType
from typing import Self

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from infeream.runtime.streaming.shards import (
    ByteRange,
    ShardReader,
    TensorRange,
    coalesce_ranges,
    read_shard_header,
    safetensor_dtype,
)

__all__ = [
    "MixedShardPlan",
    "MixedWeightArena",
    "MixedWeightLayout",
    "MixedWeightPrefetch",
    "MixedWeightSlot",
    "TensorSchema",
    "WeightTransferStats",
]

type TensorSchema = Mapping[str, tuple[tuple[int, ...], torch.dtype]]


@dataclass(frozen=True)
class _Field:
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    size: int


class MixedWeightLayout:
    """Contiguous native views over one byte arena. No tensor payload padding."""

    dtype = torch.uint8

    def __init__(self, schema: TensorSchema) -> None:
        fields: list[_Field] = []
        size = 0
        # Safetensors may place U8 metadata before an unaligned BF16 field.
        # Pack widest element sizes first so every destination view is aligned.
        for name in sorted(schema, key=lambda n: (-schema[n][1].itemsize, n)):
            shape, dtype = schema[name]
            if not name or any(type(dim) is not int or dim < 0 for dim in shape):
                raise ValueError(f"Invalid tensor schema for {name!r}")
            nbytes = prod(shape) * dtype.itemsize
            fields.append(_Field(name, torch.Size(shape), dtype, size, nbytes))
            size += nbytes
        if not size:
            raise ValueError("A mixed slot requires a nonempty tensor payload")
        self.fields = tuple(fields)
        self.block_bytes = size

    def state_views(self, arena: torch.Tensor) -> dict[str, torch.Tensor]:
        if (
            arena.dtype != torch.uint8
            or arena.shape != (self.block_bytes,)
            or not arena.is_contiguous()
        ):
            raise ValueError(
                "Expected a contiguous byte arena of exactly the slot size"
            )
        return {
            f.name: arena.narrow(0, f.offset, f.size).view(f.dtype).view(f.shape)
            for f in self.fields
        }


class MixedShardPlan:
    """Validate exhaustive uniform-schema groups in one immutable Safetensors file."""

    def __init__(
        self, path: Path, prefixes: Mapping[str, str], schema: TensorSchema
    ) -> None:
        self._prepare(Path(path), prefixes, schema, exhaustive=True)

    @classmethod
    def subset(cls, path: Path, group_id: str, schema: TensorSchema) -> Self:
        """Select a named subset using exact full checkpoint keys as view names."""
        plan = cls.__new__(cls)
        plan._prepare(Path(path), {group_id: ""}, schema, exhaustive=False)
        return plan

    def _prepare(
        self,
        path: Path,
        prefixes: Mapping[str, str],
        schema: TensorSchema,
        *,
        exhaustive: bool,
    ) -> None:
        if not prefixes or len(set(prefixes.values())) != len(prefixes):
            raise ValueError("Expected distinct checkpoint groups")
        self.layout = MixedWeightLayout(schema)
        header, start, size = read_shard_header(path)
        header.pop("__metadata__", None)
        self.sizes: dict[Path, int] = {path: size}
        self.fields: dict[str, tuple[TensorRange, ...]] = {}
        self.runs: dict[str, tuple[ByteRange, ...]] = {}
        for group, prefix in prefixes.items():
            ns = prefix + "." if prefix else ""
            if exhaustive and {
                n.removeprefix(ns) for n in header if n.startswith(ns)
            } != set(schema):
                raise ValueError(
                    f"{group}: checkpoint keys differ from the declared schema"
                )
            ranges = []
            for field in self.layout.fields:
                name = ns + field.name
                if name not in header:
                    raise ValueError(f"Missing {name} from {path}")
                meta = header[name]
                if (
                    tuple(meta["shape"]) != tuple(field.shape)
                    or safetensor_dtype(meta["dtype"]) != field.dtype
                ):
                    raise ValueError(f"{name}: incompatible checkpoint shape or dtype")
                begin, end = meta["data_offsets"]
                if begin < 0 or end - begin != field.size or start + end > size:
                    raise ValueError(f"Invalid byte range for {name}")
                ranges.append(
                    TensorRange(
                        path,
                        start + begin,
                        field.offset,
                        field.size,
                        name,
                        field.shape,
                        field.dtype,
                    )
                )
            self.fields[group] = tuple(ranges)
            self.runs[group] = coalesce_ranges(ranges)


@dataclass
class WeightTransferStats:
    """Logical bytes and host intervals. Async H2D measures submission only."""

    file_bytes: int = 0
    staging_bytes: int = 0
    h2d_bytes: int = 0
    read_seconds: float = 0.0
    h2d_seconds: float = 0.0


@dataclass
class _PageableCache:
    """Owned by one slot ring. The producer fills each selected block in order."""

    selected: tuple[str, ...] = ()
    buffers: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)
    hits: int = 0
    reads: int = 0
    _pending: torch.Tensor | None = None

    def stage(
        self,
        reader: ShardReader,
        stats: WeightTransferStats,
        block_id: str,
        offset: int,
        chunk: torch.Tensor,
        size: int,
    ) -> None:
        # The caller has joined any prior DMA on this chunk. CPU copies finish
        # before submission, so only staging memory needs a CUDA completion fence.
        buffer = self.buffers.get(block_id)
        if buffer is not None:
            if offset == 0:
                self.hits += 1
            chunk.copy_(buffer.narrow(0, offset, chunk.numel()))
        else:
            if offset == 0:
                self._pending = None
                self.reads += 1
                if block_id in self.selected:
                    self._pending = torch.empty(
                        size, dtype=torch.uint8, device="cpu", pin_memory=False
                    )
            start = perf_counter()
            reader.read_into((block_id,), offset, chunk)
            stats.read_seconds += perf_counter() - start
            stats.file_bytes += chunk.numel()
            if self._pending is not None:
                self._pending.narrow(0, offset, chunk.numel()).copy_(chunk)
                if offset + chunk.numel() == size:
                    self.buffers[block_id] = self._pending
                    self._pending = None
        stats.staging_bytes += chunk.numel()

    def clear(self) -> None:
        self.buffers.clear()
        self._pending = None


class _ProcessDeviceQuarantine:
    """Own storage that the worker cannot yet return to either allocator.

    This owner lives beyond any request, slot or exception traceback. A slot
    can retire its own ticket after proving completion. Abandoned tickets are
    terminal worker resources and stay held until process teardown.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._held: dict[object, tuple[torch.Tensor, torch.Tensor]] = {}

    def retain(
        self, ticket: object, arena: torch.Tensor, staging: torch.Tensor
    ) -> None:
        with self._lock:
            self._held[ticket] = (arena, staging)

    def retire(self, ticket: object) -> None:
        with self._lock:
            del self._held[ticket]


_PROCESS_QUARANTINE = _ProcessDeviceQuarantine()


class MixedWeightSlot:
    """One exclusive, synchronous inference slot and one bounded host chunk.

    acquire() yields borrowed, read-only-by-contract tensors. Clone any weight
    needed after the lease. Managed aliases (including views and DLPack) block
    overwrite and close until released. The borrowed dictionary is cleared on
    exit. External naked pointers, remote devices/processes or late submissions
    without a live managed storage owner are outside this interface.

    A blocking H2D finishes before publication and host reuse. Lease exit joins
    all submitted streams on this CUDA device, including auxiliary streams used
    inside the lease. The device-wide barrier can include unrelated process-local
    work in synchronous compute timings. Failed completion poisons the slot.
    Storage with unproven completion stays in process quarantine until successful
    shutdown or worker exit.
    """

    def __init__(
        self, plan: MixedShardPlan, device: str | torch.device, chunk_bytes: int
    ) -> None:
        device = torch.device(device)
        if (
            device.type not in ("cpu", "cuda")
            or type(chunk_bytes) is not int
            or chunk_bytes <= 0
        ):
            raise ValueError("Choose CPU or CUDA and a positive staging budget")
        self.plan = plan
        self._stream = (
            torch.cuda.current_stream(device) if device.type == "cuda" else None
        )
        self._arena: torch.Tensor | None = torch.empty(
            plan.layout.block_bytes, dtype=torch.uint8, device=device
        )
        self._stage: torch.Tensor | None = torch.empty(
            min(chunk_bytes, plan.layout.block_bytes),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=self._stream is not None,
        )
        self._reader = ShardReader(plan, "pread")
        self._lock = Lock()
        self._poisoned = False
        self._borrow: StorageWeakRef | None = None
        self._owner = object()
        self._quarantined = False
        self.stats = WeightTransferStats()
        self.pageable_cache = _PageableCache()

    def __enter__(self) -> Self:
        if self._arena is None:
            raise RuntimeError("Mixed weight slot is closed")
        return self

    def __exit__(
        self,
        typ: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            self.close()
        except BaseException as cleanup:
            if error is None:
                raise
            error.add_note(f"Mixed weight slot cleanup failed: {cleanup}")

    def _retain_storage(self) -> None:
        if self._stream is None or self._quarantined:
            return
        assert self._arena is not None and self._stage is not None
        _PROCESS_QUARANTINE.retain(self._owner, self._arena, self._stage)
        self._quarantined = True

    def _drain(self) -> None:
        # A raw tensor can be consumed on a temporary auxiliary stream even if
        # the owning stream is current again when the caller leaves the lease.
        live_alias = self._borrow is not None and not self._borrow.expired()
        if live_alias:
            self._retain_storage()
        if self._stream is not None:
            try:
                torch.cuda.synchronize(self._stream.device)
            except BaseException:
                self._poisoned = True
                self._retain_storage()
                raise
        if not live_alias:
            self._borrow = None
            if self._quarantined:
                _PROCESS_QUARANTINE.retire(self._owner)
                self._quarantined = False

    def _retire_borrow(self) -> None:
        if self._borrow is not None and not self._borrow.expired():
            raise RuntimeError(
                "Release escaped mixed weight views before slot reuse or close"
            )
        # An alias could have queued more work between lease exit and its last
        # managed reference being dropped. Join again after observing expiration.
        self._drain()

    def close(self) -> None:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Mixed weight slot has an active consumer")
        try:
            if self._arena is not None:
                try:
                    self._retire_borrow()
                except BaseException as failure:
                    self._poisoned = True
                    self._retain_storage()
                    try:
                        self._reader.close()
                    except BaseException as cleanup:
                        failure.add_note(f"Mixed weight reader close failed: {cleanup}")
                        raise failure from cleanup
                    raise
                self._arena = None
                self._stage = None
            self._reader.close()
        finally:
            self._lock.release()

    @contextmanager
    def acquire(self, block_id: str) -> Generator[dict[str, torch.Tensor]]:
        """Read the group and lend its typed parameter views until context exit."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Mixed weight slot already in use")
        try:
            arena, stage = self._arena, self._stage
            if arena is None or stage is None or self._poisoned:
                raise RuntimeError("Mixed weight slot is closed or failed to drain")
            if (
                self._stream is not None
                and torch.cuda.current_stream(arena.device) != self._stream
            ):
                raise ValueError("Mixed weight slot requires its owning CUDA stream")
            if self._borrow is not None:
                self._retire_borrow()
            if block_id not in self.plan.fields:
                raise KeyError(block_id)
            try:
                for offset in range(0, arena.numel(), stage.numel()):
                    chunk = stage[: min(stage.numel(), arena.numel() - offset)]
                    self.pageable_cache.stage(
                        self._reader, self.stats, block_id, offset, chunk, arena.numel()
                    )
                    begin = perf_counter()
                    arena.narrow(0, offset, chunk.numel()).copy_(
                        chunk, non_blocking=False
                    )
                    if self._stream is not None:
                        self.stats.h2d_seconds += perf_counter() - begin
                        self.stats.h2d_bytes += chunk.numel()
                # DLPack supplies a distinct zero-copy StorageImpl for this
                # lease. Its weak handle tracks tensors, derived views and
                # exported managed aliases independently of our persistent arena.
                borrowed = torch.from_dlpack(arena)
                self._borrow = StorageWeakRef(borrowed.untyped_storage())
                fields = self.plan.layout.state_views(borrowed)
                del borrowed
                try:
                    yield fields
                finally:
                    fields.clear()
            except BaseException as failure:
                try:
                    self._drain()
                except BaseException as cleanup:
                    failure.add_note(f"Mixed weight slot drain failed: {cleanup}")
                    raise failure from cleanup
                raise
            else:
                self._drain()
        finally:
            self._lock.release()


@dataclass
class MixedWeightArena:
    """One prefetch buffer, reusable by the copy stream after compute_done.

    The final staging copy event releases the buffer to the compute stream.
    CPU transfers and consumers complete synchronously.
    """

    buffer: torch.Tensor
    compute_done: torch.cuda.Event | None = None


class MixedWeightPrefetch:
    """Single-producer ring for sequential, current-stream-only block consumers.

    The caller borrows views only inside acquire and must leave on any failure.
    CPU executes the same two independent rotations with blocking copies.
    CUDA times measure host submission and stalls, not device execution.
    """

    def __init__(
        self, plan: MixedShardPlan, device: torch.device, chunk_bytes: int
    ) -> None:
        if type(chunk_bytes) is not int or chunk_bytes < 1:
            raise ValueError("Positive staging chunk required")
        self.plan = plan
        self.stats = WeightTransferStats()
        self.pageable_cache = _PageableCache()
        self._compute = (
            torch.cuda.current_stream(device) if device.type == "cuda" else None
        )
        self._copy = (
            torch.cuda.Stream(device=device) if self._compute is not None else None
        )
        size = plan.layout.block_bytes
        self._arenas = [
            MixedWeightArena(torch.empty(size, dtype=torch.uint8, device=device))
            for _ in range(2)
        ]
        self._stages = [
            torch.empty(
                min(size, chunk_bytes),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=self._copy is not None,
            )
            for _ in range(2)
        ]
        if self._copy is not None and self._compute is not None:
            # Even first writes must respect reuse by the caching allocator.
            self._copy.wait_stream(self._compute)
            for arena in self._arenas:
                arena.buffer.record_stream(self._copy)
        self._copy_done: list[torch.cuda.Event | None] = [None, None]
        self._block = self._chunk = 0
        self._reader = ShardReader(plan, "pread")

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        typ: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        def cleanup(action: Callable[[], None]) -> None:
            try:
                action()
            except BaseException as exc:
                if error is None:
                    raise
                error.add_note(f"Prefetch cleanup failed: {exc!r}")

        # Drain both streams even if submission stopped before recording a fence.
        with ExitStack() as stack:
            stack.callback(cleanup, self._reader.close)
            stack.callback(self._stages.clear)
            stack.callback(self._arenas.clear)
            for stream in (self._compute, self._copy):
                if stream is not None:
                    stack.callback(cleanup, stream.synchronize)

    def _load(self, block_id: str, arena: torch.Tensor) -> None:
        stride = self._stages[0].numel()
        for offset in range(0, arena.numel(), stride):
            j = self._chunk
            previous = self._copy_done[j]
            if previous is not None:
                previous.synchronize()  # DMA releases the pinned source to pread.
            chunk = self._stages[j][: arena.numel() - offset]
            self.pageable_cache.stage(
                self._reader, self.stats, block_id, offset, chunk, arena.numel()
            )
            start = perf_counter()
            arena.narrow(0, offset, chunk.numel()).copy_(
                chunk, non_blocking=self._copy is not None
            )
            if self._copy is not None:
                self._copy_done[j] = self._copy.record_event()
                self.stats.h2d_seconds += perf_counter() - start
                self.stats.h2d_bytes += chunk.numel()
            self._chunk = 1 - j

    @contextmanager
    def acquire(self, block_id: str) -> Generator[dict[str, torch.Tensor]]:
        i = self._block
        slot = self._arenas[i]
        arena = slot.buffer
        copy, compute = self._copy, self._compute
        if copy is not None and compute is not None:
            if torch.cuda.current_stream(arena.device) != compute:
                raise ValueError("Prefetch requires its owning CUDA stream")
            previous = slot.compute_done
            if previous is not None:
                copy.wait_event(previous)
            with torch.cuda.stream(copy):
                self._load(block_id, arena)
            ready = self._copy_done[1 - self._chunk]
            assert ready is not None
            compute.wait_event(ready)
        else:
            self._load(block_id, arena)
        fields = self.plan.layout.state_views(arena)
        del arena
        try:
            yield fields
        finally:
            fields.clear()
        if compute is not None:
            slot.compute_done = compute.record_event()
        self._block = 1 - i
