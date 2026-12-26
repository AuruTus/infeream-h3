"""Repeated CUDA passes over an ordered block chain in shared checkpoint shards."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
from typing import Optional, Self, Union

import torch
from torch.func import functional_call

from infeream.runtime.cuda import (
    StageTiming,
    StreamingResult,
    drain_stage_streams,
    timed_event,
)
from infeream.runtime.graph import schedule_ordered_groups
from infeream.runtime.streaming.shards import ShardReader, ShardReadPlan


@dataclass(frozen=True)
class ChunkStageTiming(StageTiming):
    copy_intervals_ms: tuple[tuple[float, float], ...] = ()
    compute_wait_ms: float = 0.0
    slot_wait_ms: float = 0.0
    host_wait_ms: float = 0.0


@dataclass(frozen=True)
class SessionResult(StreamingResult):
    timings: tuple[ChunkStageTiming, ...]

    @property
    def overlap_ms(self) -> float:
        """Intersection of chunk-copy and block-compute CUDA event intervals."""
        overlap = 0.0
        compute_idx = 0
        for stage in self.timings:
            for start, end in stage.copy_intervals_ms:
                while compute_idx < len(self.timings):
                    run = self.timings[compute_idx]
                    overlap += max(
                        0.0,
                        min(end, run.compute_end_ms) - max(start, run.compute_start_ms),
                    )
                    if run.compute_end_ms > end:
                        break
                    compute_idx += 1
        return overlap


EventPair = tuple[torch.cuda.Event, torch.cuda.Event]


@dataclass
class _StageEvents:
    blocks: tuple[str, ...]
    slot: int
    copies: list[EventPair]
    compute: EventPair
    slot_wait: Optional[EventPair]
    read_ms: float
    host_wait_ms: float

    def resolve(
        self, origin: torch.cuda.Event, previous_end_ms: float
    ) -> ChunkStageTiming:
        copies = tuple(
            (origin.elapsed_time(a), origin.elapsed_time(b)) for a, b in self.copies
        )
        # Weight starvation includes the time the compute lane is empty because
        # Python is still staging chunks and has yet to enqueue a stream wait.
        return ChunkStageTiming(
            self.blocks,
            self.slot,
            copies[0][0],
            copies[-1][1],
            origin.elapsed_time(self.compute[0]),
            origin.elapsed_time(self.compute[1]),
            self.read_ms,
            copies,
            max(0.0, copies[-1][1] - previous_end_ms),
            self.slot_wait[0].elapsed_time(self.slot_wait[1])
            if self.slot_wait
            else 0.0,
            self.host_wait_ms,
        )


class StreamingSession:
    """Own the supplied reader, pinned chunk ring and device stage slots until close."""

    def __init__(
        self,
        template: torch.nn.Module,
        reader: ShardReader[ShardReadPlan],
        stages: Sequence[Sequence[str]],
        *,
        pinned_cap_bytes: int,
        slots: int = 2,
        chunk_count: int = 2,
        device: Union[str, torch.device] = "cuda",
    ):
        self.reader = reader
        self.stages = tuple(tuple(group) for group in stages)
        self.layout = reader.plan.layout
        if not self.stages or any(not stage for stage in self.stages):
            raise ValueError("Supply nonempty block groups in execution order")
        for group in self.stages:
            for block in group:
                if block not in reader.plan.fields:
                    raise ValueError(f"Block {block} is missing from the read plan")
        if slots not in (1, 2) or chunk_count < 1:
            raise ValueError("Use one or two device slots and a positive chunk count")
        dtype = self.layout.dtype
        fields = tuple(
            (k, t.shape, t.numel()) for k, t in template.state_dict().items()
        )
        if fields != self.layout.fields or any(
            t.device.type != "meta" or t.dtype != dtype
            for t in template.state_dict().values()
        ):
            raise ValueError("Session requires a meta template matching the read plan")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Streaming execution requires a CUDA device")
        self._schedule = schedule_ordered_groups(self.stages, prefetch_depth=slots - 1)
        capacities = [0] * min(slots, len(self._schedule))
        for stage in self._schedule:
            size = len(stage.block_ids) * self.layout.elements
            capacities[stage.slot] = max(capacities[stage.slot], size)
        per_chunk = pinned_cap_bytes // (chunk_count * dtype.itemsize)
        if per_chunk < 1:
            raise ValueError(
                "Pinned cap must fit at least one weight element per chunk"
            )
        # The CUDA host allocator rounds cached allocations up to a power of
        # two. Choose an exact bucket within the cap, even for odd limits.
        self.chunk_elements = 1 << min(
            per_chunk.bit_length() - 1, (max(capacities) - 1).bit_length()
        )
        self.pinned_bytes = self.chunk_elements * chunk_count * dtype.itemsize
        self.device_weight_bytes = sum(capacities) * dtype.itemsize
        self.block = deepcopy(template).eval()
        self._lock = Lock()
        self._closed = False
        self._drain_failed = False
        with torch.cuda.device(device):
            self.device = torch.device("cuda", torch.cuda.current_device())
            self.compute_stream = torch.cuda.current_stream(self.device)
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self._chunks = [
                torch.empty(
                    self.chunk_elements, device="cpu", dtype=dtype, pin_memory=True
                )
                for _ in range(chunk_count)
            ]
            self._slots = [
                torch.empty(count, device=self.device, dtype=dtype)
                for count in capacities
            ]

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError("Session is closed")
        if self._drain_failed:
            raise RuntimeError("Session cannot run after a failed stream drain")
        return self

    def __exit__(self, exc_type, failure, traceback) -> None:
        try:
            self.close()
        except BaseException as error:
            if failure is None:
                raise
            failure.add_note(f"Session close failed: {error}")
            for note in getattr(error, "__notes__", ()):
                failure.add_note(note)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._drain_failed:
                failure = RuntimeError(
                    "Cannot release session storage until both streams drain"
                )
                if not drain_stage_streams(
                    failure, self.copy_stream, self.compute_stream
                ):
                    raise failure
            self.reader.close()
            self._slots.clear()
            self._chunks.clear()
            self._closed = True

    def _stage(
        self,
        blocks: tuple[str, ...],
        index: int,
        slot: torch.Tensor,
        consumed: Optional[torch.cuda.Event],
        chunk_fences: list[Optional[torch.cuda.Event]],
        next_chunk: int,
    ) -> tuple[list[EventPair], Optional[EventPair], float, float, int]:
        copies: list[EventPair] = []
        slot_wait = None
        host_wait_ms = read_ms = 0.0
        size = len(blocks) * self.layout.elements
        with torch.cuda.stream(self.copy_stream):
            for offset in range(0, size, self.chunk_elements):
                count = min(size - offset, self.chunk_elements)
                host = self._chunks[next_chunk][:count]
                label = f"{index}/{offset}"
                with torch.cuda.nvtx.range(f"pinned_chunk/{label}"):
                    fence = chunk_fences[next_chunk]
                    if fence is not None:
                        with torch.cuda.nvtx.range(f"host_chunk_wait/{label}"):
                            begin = perf_counter()
                            fence.synchronize()
                            host_wait_ms += (perf_counter() - begin) * 1000
                    with (
                        torch.cuda.nvtx.range(f"checkpoint_read/{label}"),
                        torch.profiler.record_function("infeream.stage_to_pinned"),
                    ):
                        begin = perf_counter()
                        self.reader.read_into(
                            blocks, offset * self.layout.dtype.itemsize, host
                        )
                        read_ms += (perf_counter() - begin) * 1000
                    if offset == 0 and consumed is not None:
                        with torch.cuda.nvtx.range(f"slot_wait/{index}"):
                            before = timed_event(self.copy_stream)
                            self.copy_stream.wait_event(consumed)
                            slot_wait = before, timed_event(self.copy_stream)
                    with torch.cuda.nvtx.range(f"h2d/{label}"):
                        start = timed_event(self.copy_stream)
                        slot.narrow(0, offset, count).copy_(host, non_blocking=True)
                        end = timed_event(self.copy_stream)
                    copies.append((start, end))
                    chunk_fences[next_chunk] = end
                    next_chunk = (next_chunk + 1) % len(chunk_fences)
        return copies, slot_wait, read_ms, host_wait_ms, next_chunk

    @torch.inference_mode()
    def run(
        self,
        hidden: torch.Tensor,
        shared_inputs: tuple[torch.Tensor, ...] = (),
    ) -> SessionResult:
        with self._lock:
            if self._closed:
                raise RuntimeError("Session is closed")
            if self._drain_failed:
                raise RuntimeError("Session cannot run after a failed stream drain")
            if hidden.dtype != self.layout.dtype:
                raise ValueError("Input dtype differs from the block template")
            if any(
                t.device.type != "cpu" and t.device != self.device
                for t in (hidden, *shared_inputs)
            ):
                raise ValueError("Inputs must be on CPU or the execution device")
            with torch.cuda.device(self.device):
                try:
                    self.compute_stream.wait_stream(
                        torch.cuda.current_stream(self.device)
                    )
                    with torch.cuda.stream(self.compute_stream):
                        return self._run(hidden, shared_inputs)
                except BaseException as failure:
                    self._drain_failed = not drain_stage_streams(
                        failure, self.copy_stream, self.compute_stream
                    )
                    raise

    def _run(
        self, hidden: torch.Tensor, shared_inputs: tuple[torch.Tensor, ...]
    ) -> SessionResult:
        hidden = hidden.to(self.device)
        shared = tuple(t.to(self.device) for t in shared_inputs)
        origin = timed_event(self.compute_stream)
        self.copy_stream.wait_event(origin)
        chunk_fences: list[Optional[torch.cuda.Event]] = [None] * len(self._chunks)
        next_chunk = 0
        records: list[_StageEvents] = []
        for index, stage in enumerate(self._schedule):
            slot = self._slots[stage.slot]
            predecessor = stage.copy_after_compute
            consumed = (
                records[predecessor].compute[1] if predecessor is not None else None
            )
            copies, wait, read_ms, host_ms, next_chunk = self._stage(
                stage.block_ids,
                index,
                slot,
                consumed,
                chunk_fences,
                next_chunk,
            )
            with torch.cuda.nvtx.range(f"weight_wait/{index}"):
                self.compute_stream.wait_event(copies[-1][1])
            begin = timed_event(self.compute_stream)
            for j, name in enumerate(stage.block_ids):
                with torch.cuda.nvtx.range(f"block_execute/{index}/{name}"):
                    hidden = functional_call(
                        self.block,
                        self.layout.state_views(slot, j),
                        (hidden, *shared),
                        strict=True,
                    )
                    if (
                        not isinstance(hidden, torch.Tensor)
                        or hidden.device != self.device
                    ):
                        raise ValueError("Block must return a CUDA activation tensor")
                    if (
                        hidden.untyped_storage().data_ptr()
                        == slot.untyped_storage().data_ptr()
                    ):
                        raise ValueError(
                            "Block output aliases recyclable weight storage"
                        )
            end = timed_event(self.compute_stream)
            records.append(
                _StageEvents(
                    stage.block_ids,
                    stage.slot,
                    copies,
                    (begin, end),
                    wait,
                    read_ms,
                    host_ms,
                )
            )
        records[-1].compute[1].synchronize()
        timings: list[ChunkStageTiming] = []
        for record in records:
            timings.append(
                record.resolve(origin, timings[-1].compute_end_ms if timings else 0.0)
            )
        return SessionResult(
            hidden, tuple(timings), self.device_weight_bytes, self.pinned_bytes
        )
