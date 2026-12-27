"""Standalone H3 projection streaming. Caller owns the file and activation tensors.

The producer owns each host slot until publication, then waits for its H2D
event before refilling. The copy stream owns a device slot until H2D completes.
The consumer borrows a contiguous read-only matrix on the compute stream only.
All uses must be submitted there before return (no auxiliary streams, raw
pointers or autograd). Its completion event fences the next overwrite.
Only metadata, including a fresh managed storage lease, changes per tile.
"""

import os
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from math import gcd, lcm
from threading import Event, Lock
from time import perf_counter
from traceback import clear_frames
from typing import Protocol

import torch
from torch.multiprocessing.reductions import StorageWeakRef


@dataclass(frozen=True)
class WeightTileSpec:
    matrix: str
    row_start: int
    rows: int
    columns: int
    offset: int
    nbytes: int


@dataclass(frozen=True, init=False)
class SubBlockTilePlan:
    """Offsets in a contiguous row-major QKV, O, packed gate/up, FC2 file.

    Use the largest common whole-row tile that respects Q/K/V and gate/up
    boundaries. For incompatible dimensions use fixed capacity with short
    final tiles. Only valid bytes are read and copied.
    """

    tiles: tuple[WeightTileSpec, ...]
    tile_bytes: int
    dtype: torch.dtype

    def __init__(
        self,
        hidden: int = 5376,
        inner: int = 7168,
        ffn: int = 14336,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if min(hidden, inner, ffn) <= 0 or (
            not dtype.is_floating_point and dtype != torch.int8
        ):
            raise ValueError(
                "positive dimensions and floating or INT8 weights required"
            )
        size = dtype.itemsize
        capacity = hidden * gcd(inner, ffn)
        if capacity % lcm(hidden, inner, ffn):
            capacity = max(hidden * inner, ffn)
        tiles = []
        offset = 0
        for name, groups, height, width in (
            ("qkv", 3, inner, hidden),
            ("o", 1, hidden, inner),
            ("fc1", 2, ffn, hidden),
            ("fc2", 1, hidden, ffn),
        ):
            step = capacity // width
            for start in range(0, height, step):
                rows = min(step, height - start)
                for group in range(groups):
                    row = group * height + start
                    tiles.append(
                        WeightTileSpec(
                            name,
                            row,
                            rows,
                            width,
                            offset + row * width * size,
                            rows * width * size,
                        )
                    )
            offset += groups * height * width * size
        object.__setattr__(self, "tiles", tuple(tiles))
        object.__setattr__(self, "tile_bytes", capacity * size)
        object.__setattr__(self, "dtype", dtype)


class _Token(Protocol):
    def record(self) -> None: ...
    def wait(self) -> None: ...
    def synchronize(self) -> None: ...


class _Immediate:
    def record(self) -> None:
        pass

    def wait(self) -> None:
        pass

    def synchronize(self) -> None:
        pass


class RingStreams:
    """Current-stream event operations, injectable for deterministic CPU tests."""

    def __init__(self, device: torch.device, serial: bool = False) -> None:
        self.device = device
        self.compute = (
            torch.cuda.current_stream(device) if device.type == "cuda" else None
        )
        self.copy = (
            self.compute
            if serial or self.compute is None
            else torch.cuda.Stream(device=device)
        )

    def scope(self, copy: bool) -> AbstractContextManager:
        stream = self.copy if copy else self.compute
        return nullcontext() if stream is None else torch.cuda.stream(stream)

    def token(self) -> _Token:
        return _Immediate() if self.compute is None else torch.cuda.Event()

    def drain(self) -> None:
        if self.compute is not None:
            torch.cuda.synchronize(self.compute.device)


@dataclass
class RingProfileStats:
    """Cumulative, single-pipeline counters. Overlapping intervals are not additive.

    The reader waits for a free host slot and then its DMA completion. The
    submitting thread waits for ready slots and joins the reader on exit.
    Device seconds are CUDA event intervals around stream dependencies or
    transfers (zero on CPU), resolved only after the existing run drain.
    Block cache counts come from the caller, outside the tile pipeline.
    """

    runs: int = 0
    tiles: int = 0
    logical_bytes: int = 0
    preadv_calls: int = 0
    preadv_seconds: float = 0.0
    reuse_waits: int = 0
    host_slot_wait_seconds: float = 0.0
    dma_completion_wait_seconds: float = 0.0
    reader_startup_seconds: float = 0.0
    reader_ready_wait_seconds: float = 0.0
    executor_join_seconds: float = 0.0
    h2d_submit_seconds: float = 0.0
    h2d_seconds: float = 0.0
    compute_wait_seconds: float = 0.0
    copy_wait_seconds: float = 0.0
    copy_wait_calls: int = 0
    drain_calls: int = 0
    drain_seconds: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0


class _DeviceTimes:
    """Record three copy and two compute timestamps per tile on current streams."""

    def __init__(self) -> None:
        self.events: list[torch.cuda.Event] = []

    def stamp(self) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append(event)

    def accumulate(self, stats: RingProfileStats, devices: int) -> None:
        for i in range(0, len(self.events), 5):
            before_copy, start, end, before_compute, ready = self.events[i : i + 5]
            if i // 5 >= devices:
                stats.copy_wait_seconds += before_copy.elapsed_time(start) / 1000
            stats.h2d_seconds += start.elapsed_time(end) / 1000
            stats.compute_wait_seconds += before_compute.elapsed_time(ready) / 1000


def is_pinned_allocation_error(error: RuntimeError | MemoryError) -> bool:
    """Recognize exhaustion only at a CPU pin_memory allocation boundary.

    Some CUDA builds surface allocator exhaustion as a plain RuntimeError.
    Match the diagnostic line exactly. An unrelated CUDA error (including
    one from earlier asynchronous work) must still escape unchanged.
    """
    if isinstance(error, (MemoryError, torch.OutOfMemoryError)):
        return True
    return str(error).partition("\n")[0].lower().rstrip(".") in {
        "cuda error: out of memory",
        "cuda error: memory allocation",
        "cudahostalloc failed: out of memory",
        "cudahostregister failed: out of memory",
        "need to provide pin_memory allocator to use pin memory",
    }


class PinnedHostRing:
    """Private fixed host storage. The producer never publishes partial reads."""

    def __init__(
        self,
        tile_bytes: int,
        slots: int = 4,
        *,
        pinned: bool = True,
        fallback_slots: int | None = None,
    ) -> None:
        if min(slots, tile_bytes) < 1:
            raise ValueError("invalid host ring dimensions")
        if fallback_slots is not None and not 1 <= fallback_slots < slots:
            raise ValueError("fallback_slots must be positive and smaller than slots")
        # Retry only a recognized failure of the optional pinned allocation.
        # Device and stream setup errors must propagate unchanged.
        while True:
            try:
                storage = torch.empty(
                    (slots, tile_bytes),
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=pinned,
                )
            except (RuntimeError, MemoryError) as error:
                if not pinned or not is_pinned_allocation_error(error):
                    raise
                if fallback_slots is None:
                    raise MemoryError(
                        f"Unable to allocate pinned weight ring ({slots} slots, "
                        f"{slots * tile_bytes} logical bytes). Reduce host_weight_slots "
                        "or attention staging sizes, or free pinned memory from other requests."
                    ) from error
                slots, fallback_slots = fallback_slots, None
            else:
                break
        self.slots = slots
        self._buffers = storage.unbind()
        self._views = tuple(memoryview(t.numpy()) for t in self._buffers)
        self.pinned_bytes = slots * tile_bytes if pinned else 0

    def _read(
        self,
        index: int,
        fd: int,
        tile: WeightTileSpec,
        base: int,
        profiler: RingProfileStats | None = None,
    ) -> None:
        target = self._views[index]
        done = 0
        while done < tile.nbytes:
            started = perf_counter() if profiler else 0.0
            count = os.preadv(
                fd, [target[done : tile.nbytes]], base + tile.offset + done
            )
            if profiler:
                profiler.preadv_seconds += perf_counter() - started
                profiler.preadv_calls += 1
                profiler.logical_bytes += count
            if not count:
                raise EOFError(f"short read at byte {base + tile.offset + done}")
            done += count


def clear_borrowed_frames(error: BaseException) -> None:
    """Release unwound callback arguments, including those in chained errors."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if current.__traceback__ is not None:
            clear_frames(current.__traceback__)
        for cause in (current.__cause__, current.__context__):
            if cause is not None:
                pending.append(cause)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


class DeviceTileRing:
    """Fixed device arena with independently tracked managed borrows."""

    def __init__(
        self, tile_bytes: int, slots: int = 2, *, device: torch.device
    ) -> None:
        if min(slots, tile_bytes) < 1:
            raise ValueError("invalid device ring dimensions")
        self._buffers = torch.empty(
            (slots, tile_bytes), dtype=torch.uint8, device=device
        ).unbind()
        self._lease: StorageWeakRef | None = None

    def _check(self) -> None:
        if self._lease is not None and not self._lease.expired():
            raise RuntimeError("escaped weight alias must be released")

    def _consume(
        self,
        index: int,
        tile: WeightTileSpec,
        dtype: torch.dtype,
        consume: Callable[[WeightTileSpec, torch.Tensor], None],
    ) -> None:
        borrowed = torch.from_dlpack(self._buffers[index])
        self._lease = StorageWeakRef(borrowed.untyped_storage())
        try:
            consume(
                tile, borrowed[: tile.nbytes].view(dtype).view(tile.rows, tile.columns)
            )
        except BaseException as error:
            # Retain the traceback and keep checking genuinely escaped aliases.
            clear_borrowed_frames(error)
            raise
        finally:
            del borrowed
        self._check()
        self._lease = None


# Keep DMA storage alive even if a caller drops a poisoned pipeline.
class _Quarantine:
    def __init__(self) -> None:
        self._held: dict[object, tuple[PinnedHostRing, DeviceTileRing]] = {}
        self._lock = Lock()

    def retain(self, key: object, host: PinnedHostRing, device: DeviceTileRing) -> None:
        with self._lock:
            self._held[key] = host, device

    def retire(self, key: object) -> None:
        with self._lock:
            self._held.pop(key, None)


_QUARANTINE = _Quarantine()


def _source_identity(fd: int) -> tuple[int, int, int, int, int]:
    """A descriptor number can be reused between dispatches."""
    stat = os.fstat(fd)
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@dataclass(frozen=True)
class _PendingPrefix:
    generation: int
    fd: int
    base: int
    source: tuple[int, int, int, int, int]
    tiles: tuple[tuple[WeightTileSpec, torch.dtype], ...]
    jobs: tuple[Future[bool], ...]


def _retire_prefix(
    jobs: Iterable[Future[bool]], primary: BaseException | None = None
) -> None:
    """Join every host writer before draining or reusing its destination."""
    first = primary
    for job in jobs:
        try:
            error = job.exception()
        except CancelledError as cancelled:
            error = cancelled
        if error is None:
            continue
        if first is None:
            first = error
        elif first is not error:
            first.add_note(f"additional prefetch failure: {error!r}")
    if primary is None and first is not None:
        raise first


class SubBlockStreamPipeline:
    """Synchronous run boundary around a bounded asynchronous pipeline.

    Construct on the intended compute stream. cancel() is cooperative between
    tiles. Default runs join the reader and drain submitted work. Persistent
    runs on the constructing CUDA stream publish by stream order unless
    profiling. Cross-stream runs wait for the caller's prior writes on the
    compute stream and drain before returning. A speculative prefix may
    outlive run, fenced by close or the next dispatch. Keep the file open
    and immutable through close. A failed drain permanently disallows
    execution. close() can retry safe retirement.
    """

    def __init__(
        self,
        plan: SubBlockTilePlan,
        *,
        device: str | torch.device = "cpu",
        host_slots: int = 4,
        fallback_host_slots: int | None = None,
        device_slots: int = 2,
        serial: bool = False,
        streams: RingStreams | None = None,
        profiler: RingProfileStats | None = None,
        persistent: bool = False,
    ) -> None:
        self._pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="subblock-pread")
            if persistent
            else None
        )
        self._generation = 0
        self._pending: _PendingPrefix | None = None
        self.qkv_releases = 0
        self.profiler = profiler
        self.plan = plan
        target = torch.device(device)
        if target.type not in ("cpu", "cuda"):
            raise ValueError("expected CPU or CUDA")
        self._streams = streams or RingStreams(target, serial)
        if self._streams.device != target:
            raise ValueError("stream device mismatch")
        self.host = PinnedHostRing(
            plan.tile_bytes,
            host_slots,
            pinned=target.type == "cuda",
            fallback_slots=fallback_host_slots,
        )
        self.device = DeviceTileRing(plan.tile_bytes, device_slots, device=target)
        self._h2d_done_event = tuple(
            self._streams.token() for _ in range(self.host.slots)
        )
        self._compute_done_event = tuple(
            self._streams.token() for _ in range(device_slots)
        )
        if target.type == "cuda":
            # The allocator may have recycled storage still in use on the
            # allocating stream. Join it before the first side-stream write.
            allocating = torch.cuda.current_stream(target)
            with self._streams.scope(True):
                torch.cuda.current_stream(target).wait_stream(allocating)
                for token in self._h2d_done_event:
                    token.record()
            with self._streams.scope(False):
                for token in self._compute_done_event:
                    token.record()
        self._lock = Lock()
        self._stop = Event()
        self._owner = object()
        self._closed = False
        self._poisoned = False

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    def cancel(self) -> None:
        self._stop.set()

    def _drain(self) -> None:
        try:
            started = perf_counter() if self.profiler else 0.0
            self._streams.drain()
            if self.profiler:
                self.profiler.drain_calls += 1
                self.profiler.drain_seconds += perf_counter() - started
        except BaseException:
            self._poisoned = True
            _QUARANTINE.retain(self._owner, self.host, self.device)
            raise
        if self.device._lease is not None and not self.device._lease.expired():
            _QUARANTINE.retain(self._owner, self.host, self.device)
        else:
            _QUARANTINE.retire(self._owner)
            self.device._lease = None

    def close(self) -> None:
        if not self._lock.acquire(False):
            raise RuntimeError("ring busy")
        try:
            if not self._closed:
                if self._pool:
                    self.cancel()
                    self._pool.shutdown(wait=True)
                    self._pool = None
                pending, self._pending = self._pending, None
                try:
                    self.device._check()
                    self._drain()
                    self._closed = True
                    self.host._views = ()
                    self.host._buffers = ()
                    self.device._buffers = ()
                except BaseException as error:
                    if pending is not None:
                        _retire_prefix(pending.jobs, error)
                    raise
                # Shutdown joins all readers but does not report fence failures.
                if pending is not None:
                    _retire_prefix(pending.jobs)
        finally:
            self._lock.release()

    def _prefetch(self, h: int, spec: WeightTileSpec, fd: int, base: int) -> bool:
        """Wait for prior DMA, then stage bytes only. The caller submits all copies."""
        self._h2d_done_event[h].synchronize()
        if self._stop.is_set():
            return False
        try:
            self.host._read(h, fd, spec, base, self.profiler)
        except (OSError, EOFError, RuntimeError):
            # Retry a speculative read miss on demand. Fence failures are fatal.
            return False
        return not self._stop.is_set()

    @torch.inference_mode()
    def run(
        self,
        fd: int,
        consume: Callable[[WeightTileSpec, torch.Tensor], None],
        *,
        base: int = 0,
        mark: Callable[[int, str], None] | None = None,
        matrices: Mapping[str, tuple[int, torch.dtype]] | None = None,
        next_matrices: Mapping[str, tuple[int, torch.dtype]] | None = None,
        host_capture: Mapping[str, torch.Tensor] | None = None,
        after_qkv: Callable[[], None] | None = None,
    ) -> None:
        """Read packed tiles or independent (byte offset, storage dtype) matrices.

        Offsets are relative to base. Each storage row must fit a slot.
        Persistent rings prefetch at most one host ring from next_matrices
        using the same fd and base. Host capture writes caller-owned CPU
        matrices in storage dtype before release of each staging slot.

        after_qkv runs on the compute stream once the final QKV borrow has
        expired and its last-use event has been recorded. It must use owned
        storage only. The copy stream can reuse that slot during attention.
        qkv_releases counts callback invocations across this ring's lifetime.
        """
        if not self._lock.acquire(False):
            raise RuntimeError("ring busy")
        try:
            if self._closed or self.poisoned:
                raise RuntimeError("closed or poisoned ring")
            self.device._check()
            if self.device._lease is not None:
                self._drain()
            discard = self._stop.is_set()
            pending, self._pending = self._pending, None
            # Keep all outstanding jobs reachable through stream setup and
            # demand-reader submission, including partially submitted prefixes.
            jobs: list[Future[bool]] = []
            try:
                tiles = self._tiles(matrices)
                prefix = ()
                if self._pool and next_matrices is not None:
                    prefix = self._tiles(next_matrices)[: len(self._h2d_done_event)]
                self._generation += 1
                staged = ()
                identity = _source_identity(fd) if prefix or pending else None
                if pending is not None:
                    if (
                        not discard
                        and pending.generation == self._generation
                        and pending.fd == fd
                        and pending.base == base
                        and pending.source == identity
                        and pending.tiles == tiles[: len(pending.tiles)]
                    ):
                        staged = pending.jobs
                    else:
                        obsolete, pending = pending, None
                        _retire_prefix(obsolete.jobs)
                if discard:
                    self._stop.clear()
                compute = self._streams.compute
                cross_stream = False
                if compute is not None:
                    caller = torch.cuda.current_stream(self._streams.device)
                    cross_stream = caller != compute
                    if cross_stream:
                        compute.wait_stream(caller)
                timing = self._dispatch(
                    fd, base, consume, mark, tiles, staged, host_capture, after_qkv
                )
                pending = None
                if self._pool and prefix:
                    assert identity is not None
                    for h, (spec, _) in enumerate(prefix):
                        jobs.append(
                            self._pool.submit(self._prefetch, h, spec, fd, base)
                        )
                    self._pending = _PendingPrefix(
                        self._generation + 1, fd, base, identity, prefix, tuple(jobs)
                    )
            except BaseException as error:
                self.cancel()
                if pending is not None:
                    _retire_prefix(pending.jobs, error)
                _retire_prefix(jobs, error)
                try:
                    self._drain()
                except BaseException as cleanup:
                    error.add_note(f"ring drain failed: {cleanup}")
                    if error.__cause__ is None:
                        raise error from cleanup
                raise
            if not self._pool or self.profiler or compute is None or cross_stream:
                self._drain()
            if timing and self.profiler:
                timing.accumulate(
                    self.profiler,
                    0
                    if self._pool and self._generation > 1
                    else len(self._compute_done_event),
                )
        finally:
            self._lock.release()

    def _tiles(
        self, matrices: Mapping[str, tuple[int, torch.dtype]] | None
    ) -> tuple[tuple[WeightTileSpec, torch.dtype], ...]:
        tiles = []
        for tile in self.plan.tiles:
            dtype = self.plan.dtype
            if matrices is not None:
                offset, dtype = matrices[tile.matrix]
                stride = tile.columns * dtype.itemsize
                if (
                    offset < 0
                    or (not dtype.is_floating_point and dtype != torch.int8)
                    or stride > self.plan.tile_bytes
                ):
                    raise ValueError("Invalid matrix offset, dtype or tile capacity")
                capacity = self.plan.tile_bytes // stride
                for start in range(0, tile.rows, capacity):
                    rows = min(capacity, tile.rows - start)
                    row = tile.row_start + start
                    tiles.append(
                        (
                            replace(
                                tile,
                                row_start=row,
                                rows=rows,
                                offset=offset + row * stride,
                                nbytes=rows * stride,
                            ),
                            dtype,
                        )
                    )
                continue
            tiles.append((tile, dtype))
        return tuple(tiles)

    def _dispatch(
        self,
        fd: int,
        base: int,
        consume: Callable[[WeightTileSpec, torch.Tensor], None],
        mark: Callable[[int, str], None] | None,
        tiles: tuple[tuple[WeightTileSpec, torch.dtype], ...],
        staged: tuple[Future[bool], ...],
        host_capture: Mapping[str, torch.Tensor] | None,
        after_qkv: Callable[[], None] | None,
    ) -> _DeviceTimes | None:
        profile = self.profiler
        timing = (
            _DeviceTimes() if profile and self._streams.device.type == "cuda" else None
        )
        hosts = len(self._h2d_done_event)
        devices = len(self._compute_done_event)
        ready = [Event() for _ in range(hosts)]
        free = [Event() for _ in range(hosts)]

        def wait(signal: Event) -> bool:
            while not self._stop.is_set():
                if signal.wait(0.02):
                    signal.clear()
                    return True
            return False

        def produce() -> None:
            try:
                if profile:
                    profile.reader_startup_seconds += perf_counter() - submitted
                for i, (tile, _) in enumerate(tiles):
                    h = i % hosts
                    if i < len(staged) and staged[i].result():
                        continue
                    if self._pool and i < hosts:
                        self._h2d_done_event[h].synchronize()
                    if i >= hosts:
                        started = perf_counter() if profile else 0.0
                        if not wait(free[h]):
                            return
                        if profile:
                            now = perf_counter()
                            profile.host_slot_wait_seconds += now - started
                            started = now
                        self._h2d_done_event[h].synchronize()
                        if profile:
                            profile.reuse_waits += 1
                            profile.dma_completion_wait_seconds += (
                                perf_counter() - started
                            )
                    if self._stop.is_set():
                        return
                    self.host._read(h, fd, tile, base, profile)
                    ready[h].set()
            except BaseException:
                self.cancel()
                raise

        if profile:
            profile.runs += 1
        submitted = perf_counter() if profile else 0.0
        pool = self._pool or ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="subblock-pread"
        )
        reader = pool.submit(produce)
        try:
            for i, (tile, dtype) in enumerate(tiles):
                h, d = i % hosts, i % devices
                started = perf_counter() if profile else 0.0
                prefetched = i < len(staged) and staged[i].result()
                if (not prefetched and not wait(ready[h])) or self._stop.is_set():
                    # Surface the reader failure only for a cooperative stop.
                    # A callback exception remains primary during the join.
                    reader.result()
                    raise CancelledError()
                if profile:
                    profile.reader_ready_wait_seconds += perf_counter() - started
                with self._streams.scope(True):
                    if timing:
                        timing.stamp()
                    if i >= devices or (self._pool and self._generation > 1):
                        self._compute_done_event[d].wait()
                        if profile:
                            profile.copy_wait_calls += 1
                    if mark:
                        mark(i, "h2d_start")
                    if timing:
                        timing.stamp()
                    started = perf_counter() if profile else 0.0
                    self.device._buffers[d][: tile.nbytes].copy_(
                        self.host._buffers[h][: tile.nbytes], non_blocking=True
                    )
                    if profile:
                        profile.h2d_submit_seconds += perf_counter() - started
                        profile.tiles += 1
                    if timing:
                        timing.stamp()
                    if mark:
                        mark(i, "h2d_end")
                    self._h2d_done_event[h].record()
                with self._streams.scope(False):
                    if timing:
                        timing.stamp()
                    self._h2d_done_event[h].wait()
                    if timing:
                        timing.stamp()
                    if host_capture is not None:
                        target = host_capture[tile.matrix]
                        if target.device.type != "cpu" or target.dtype != dtype:
                            raise ValueError("expected CPU cache in storage dtype")
                        # A byte slot can start at an unaligned offset for
                        # wider matrices. View the destination as bytes instead.
                        rows = target.narrow(0, tile.row_start, tile.rows)
                        rows.unsqueeze(-1).view(torch.uint8).copy_(
                            self.host._buffers[h][: tile.nbytes].view(
                                tile.rows, tile.columns, dtype.itemsize
                            )
                        )
                    free[h].set()
                    if mark:
                        mark(i, "compute_start")
                    self.device._consume(d, tile, dtype, consume)
                    if mark:
                        mark(i, "compute_end")
                    self._compute_done_event[d].record()
                    if (
                        after_qkv is not None
                        and tile.matrix == "qkv"
                        and tiles[i + 1][0].matrix != "qkv"
                        and not self._stop.is_set()
                    ):
                        self.qkv_releases += 1
                        after_qkv()
                if self._stop.is_set():
                    reader.result()
                    raise CancelledError()
        except BaseException:
            self.cancel()
            raise
        finally:
            started = perf_counter() if profile else 0.0
            if self._pool:
                reader.exception()
            else:
                pool.shutdown(wait=True)
            if profile:
                profile.executor_join_seconds += perf_counter() - started
        return timing


def dequantize_fp8_weight(
    weight: torch.Tensor, scale: torch.Tensor | None, dtype: torch.dtype
) -> torch.Tensor:
    """Decode a borrowed E4M3 tile on the current stream into fresh compute storage."""
    if weight.dtype != torch.float8_e4m3fn or scale is None or scale.numel() != 1:
        raise ValueError("Expected E4M3 weight and scalar weight_scale")
    return weight.to(dtype).mul_(scale.reshape(()).to(dtype))


def _supports_scaled_mm(device: torch.device, dtype: torch.dtype) -> bool:
    return (
        device.type == "cuda"
        and dtype in (torch.bfloat16, torch.float16)
        and torch.cuda.get_device_capability(device) >= (8, 9)
    )


def _can_scaled_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    *,
    allow_padding: bool = False,
) -> bool:
    return (
        weight.dtype == torch.float8_e4m3fn
        and scale is not None
        and scale.numel() == 1
        and x.ndim == weight.ndim == 2
        and x.size(0) > 0
        and (allow_padding or x.size(0) % 16 == 0)
        and x.size(1) == weight.size(1) > 0
        and weight.size(0) > 0
        and weight.size(0) % 16 == weight.size(1) % 16 == 0
        and x.device == weight.device
        and weight.is_contiguous()
        and _supports_scaled_mm(x.device, x.dtype)
    )


def _chunk_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    tile_elements: int | None,
    *,
    use_scaled_mm: bool = True,
) -> torch.Tensor:
    """Project [M,K] by [N,K] on the current stream without mutating inputs.

    Native FP8 rounds activations per chunk, so [M,N] results in x's dtype
    approximate decoded linear. Zero padding leaves the activation scale intact.
    """
    if weight.dtype != torch.float8_e4m3fn:
        return torch.nn.functional.linear(x, weight)
    if (
        use_scaled_mm
        and scale is not None
        and _can_scaled_mm(x, weight, scale, allow_padding=True)
    ):
        pad = -x.size(0) % 16
        rows_in = torch.nn.functional.pad(x, (0, 0, 0, pad)) if pad else x
        s_a = (rows_in.abs().amax().float().clamp_min(1e-12) / 448.0).reshape(1)
        x_q = (rows_in.float() / s_a).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        s_b = scale.reshape(1).to(device=x.device, dtype=torch.float32)
        return torch._scaled_mm(
            x_q.contiguous(),
            weight.t(),
            scale_a=s_a,
            scale_b=s_b,
            out_dtype=x.dtype,
            use_fast_accum=True,
        )[: x.size(0)]
    # Bound decoded scratch to one projection tile, including for packed gate/up.
    rows = (
        weight.size(0)
        if tile_elements is None
        else max(1, tile_elements // weight.size(1))
    )
    if rows >= weight.size(0):
        return torch.nn.functional.linear(
            x, dequantize_fp8_weight(weight, scale, x.dtype)
        )
    out = x.new_empty((*x.shape[:-1], weight.size(0)))
    for start in range(0, weight.size(0), rows):
        span = slice(start, start + rows)
        out[..., span] = torch.nn.functional.linear(
            x, dequantize_fp8_weight(weight[span], scale, x.dtype)
        )
    return out


@torch.inference_mode()
def chunked_swiglu_ffn(
    x: torch.Tensor,
    fc1: torch.Tensor,
    fc2: torch.Tensor,
    chunk_size: int,
    fc1_scale: torch.Tensor | None = None,
    fc2_scale: torch.Tensor | None = None,
    *,
    tile_elements: int | None = None,
    use_scaled_mm: bool = True,
) -> torch.Tensor:
    """Evaluate packed gate/up then down over [..., sequence, hidden].

    Returns x's device/dtype, no mutation. E4M3 weights use multiplicative
    per-matrix scales with dynamic FP8 activations or one decoded row tile. Only output and one chunk's
    intermediates are live. Uses current stream and native linear/SiLU
    arithmetic. Backend GEMM selection may vary with row count.
    """
    if chunk_size <= 0 or x.ndim < 2 or fc1.shape[0] != 2 * fc2.shape[1]:
        raise ValueError("invalid chunk size or SwiGLU shape")
    out = x.new_empty((*x.shape[:-1], fc2.shape[0]))
    for start in range(0, x.size(-2), chunk_size):
        part = slice(start, start + chunk_size)
        gate, up = _chunk_linear(
            x[..., part, :], fc1, fc1_scale, tile_elements, use_scaled_mm=use_scaled_mm
        ).chunk(2, dim=-1)
        out[..., part, :] = _chunk_linear(
            torch.nn.functional.silu(gate) * up,
            fc2,
            fc2_scale,
            tile_elements,
            use_scaled_mm=use_scaled_mm,
        )
        del gate, up
    return out
