"""CUDA storage ownership and event handoffs for the block-chain runtime."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Optional, Union

import torch
from torch.func import functional_call

from infeream.planning import PartitionPlan
from infeream.runtime.graph import ExecutionDAG, ExecutionStage
from infeream.runtime.weights import WeightLoader


def timed_event(stream: torch.cuda.Stream) -> torch.cuda.Event:
    event = torch.cuda.Event(enable_timing=True)
    event.record(stream)
    return event


def drain_stage_streams(
    failure: BaseException, loader: torch.cuda.Stream, compute: torch.cuda.Stream
) -> bool:
    """Attempt both lanes after partial submission, preserving the originating exception."""
    drained = True
    for name, stream in (("loader", loader), ("compute", compute)):
        try:
            stream.synchronize()
        except BaseException as error:  # noqa: BLE001 - attempt both drains and preserve the original failure
            failure.add_note(f"{name} stream drain failed: {error}")
            drained = False
    return drained


@dataclass(frozen=True)
class StageTiming:
    block_ids: tuple[str, ...]
    slot: int
    copy_start_ms: float
    copy_end_ms: float
    compute_start_ms: float
    compute_end_ms: float
    host_load_ms: float = 0.0


@dataclass(frozen=True)
class StreamingResult:
    output: torch.Tensor
    timings: tuple[StageTiming, ...]
    device_weight_bytes: int
    pinned_bytes: int

    @property
    def overlap_ms(self) -> float:
        # Each lane runs in order on one CUDA stream. Walk both timelines once.
        copied = computed = 0
        overlap = 0.0
        while copied < len(self.timings) and computed < len(self.timings):
            copy = self.timings[copied]
            run = self.timings[computed]
            start = max(copy.copy_start_ms, run.compute_start_ms)
            end = min(copy.copy_end_ms, run.compute_end_ms)
            overlap += max(0.0, end - start)
            if copy.copy_end_ms <= run.compute_end_ms:
                copied += 1
            else:
                computed += 1
        return overlap


@dataclass
class StageEvents:
    copy_start: torch.cuda.Event
    copy_end: torch.cuda.Event
    compute_start: torch.cuda.Event
    compute_end: torch.cuda.Event
    host_load_ms: float

    def timing(self, origin: torch.cuda.Event, stage: ExecutionStage) -> StageTiming:
        events = (self.copy_start, self.copy_end, self.compute_start, self.compute_end)
        return StageTiming(
            stage.block_ids,
            stage.slot,
            *(origin.elapsed_time(e) for e in events),
            self.host_load_ms,
        )


class BufferManager:
    def __init__(
        self, capacities: Sequence[int], loader: WeightLoader, device: torch.device
    ):
        self.host = torch.empty(
            max(capacities) // loader.dtype.itemsize,
            dtype=loader.dtype,
            device="cpu",
            pin_memory=True,
        )
        self.slots = [
            torch.empty(n // loader.dtype.itemsize, dtype=loader.dtype, device=device)
            for n in capacities
        ]


class PrefetchScheduler:
    def __init__(
        self, buffers: BufferManager, loader: WeightLoader, stream: torch.cuda.Stream
    ):
        self.buffers = buffers
        self.loader = loader
        self.stream = stream

    def enqueue(
        self,
        blocks: tuple[str, ...],
        slot: torch.Tensor,
        host_available: Optional[torch.cuda.Event],
        slot_available: Optional[torch.cuda.Event],
    ) -> tuple[torch.cuda.Event, torch.cuda.Event, float]:
        stage = ",".join(blocks)
        if host_available is not None:
            with torch.cuda.nvtx.range(f"host_chunk_wait/{stage}"):
                host_available.synchronize()
        begin = perf_counter()
        with (
            torch.profiler.record_function("infeream.stage_to_pinned"),
            torch.cuda.nvtx.range(f"pinned_chunk/{stage}"),
            torch.cuda.nvtx.range(f"checkpoint_read/{stage}"),
        ):
            source = self.loader.load(blocks, self.buffers.host)
        load_ms = (perf_counter() - begin) * 1000
        with torch.cuda.stream(self.stream):
            if slot_available is not None:
                with torch.cuda.nvtx.range(f"slot_wait/{stage}"):
                    self.stream.wait_event(slot_available)
            start = timed_event(self.stream)
            with torch.cuda.nvtx.range(f"h2d/{stage}"):
                slot[: source.numel()].copy_(source, non_blocking=True)
            host_available = timed_event(self.stream)
        return start, host_available, load_ms


def execute_cuda(
    template: torch.nn.Module,
    loader: WeightLoader,
    execution: ExecutionDAG,
    plan: PartitionPlan,
    capacities: Sequence[int],
    hidden: torch.Tensor,
    shared_inputs: tuple[torch.Tensor, ...],
    device: Union[str, torch.device],
) -> StreamingResult:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Streaming execution requires a CUDA device")
    with torch.cuda.device(device):
        device = torch.device("cuda", torch.cuda.current_device())
        if hidden.device.type != "cpu" and hidden.device != device:
            raise ValueError("Input must be on CPU or the execution device")
        if hidden.dtype != loader.dtype:
            raise ValueError("Input dtype differs from the block template")
        free, _ = torch.cuda.mem_get_info(device)
        if (
            sum(capacities)
            + max(s.working_bytes for s in plan.stages)
            + sum(
                t.numel() * t.element_size()
                for t in shared_inputs
                if t.device != device
            )
            > free
        ):
            raise ValueError(
                "Insufficient free CUDA memory for slots and planned working set"
            )
        block = deepcopy(template).eval()
        compute = torch.cuda.current_stream(device)
        copy = torch.cuda.Stream(device=device)
        buffers = BufferManager(capacities, loader, device)
        # Slots allocated on compute may outlive the stack frame on a failed drain.
        for slot in buffers.slots:
            slot.record_stream(copy)
        prefetch = PrefetchScheduler(buffers, loader, copy)
        hidden = hidden.to(device)
        context = tuple(t.to(device) for t in shared_inputs)
        origin = timed_event(compute)
        copy.wait_event(origin)
        records = []
        try:
            for stage in execution.stages:
                slot = buffers.slots[stage.slot]
                host_fence = (
                    None
                    if stage.load_after_copy is None
                    else records[stage.load_after_copy].copy_end
                )
                slot_fence = (
                    None
                    if stage.copy_after_compute is None
                    else records[stage.copy_after_compute].compute_end
                )
                start, loaded, load_ms = prefetch.enqueue(
                    stage.block_ids, slot, host_fence, slot_fence
                )
                with torch.cuda.nvtx.range(f"weight_wait/{','.join(stage.block_ids)}"):
                    compute.wait_event(loaded)
                if stage.compute_after_compute is not None:
                    compute.wait_event(records[stage.compute_after_compute].compute_end)
                begin = timed_event(compute)
                for j, block_id in enumerate(stage.block_ids):
                    with torch.cuda.nvtx.range(f"block_execute/{block_id}"):
                        hidden = functional_call(
                            block,
                            loader.state_views(slot, j),
                            (hidden, *context),
                            strict=True,
                        )
                    if not isinstance(hidden, torch.Tensor) or hidden.device != device:
                        raise ValueError("Block must return a CUDA activation tensor")
                    if (
                        hidden.untyped_storage().data_ptr()
                        == slot.untyped_storage().data_ptr()
                    ):
                        raise ValueError(
                            "Block output aliases recyclable weight storage"
                        )
                consumed = timed_event(compute)
                records.append(StageEvents(start, loaded, begin, consumed, load_ms))
            copy.synchronize()
            compute.synchronize()
        except BaseException as failure:
            # A loader fault (including its final fence) must not skip the compute drain.
            drain_stage_streams(failure, copy, compute)
            raise
        timings = tuple(
            record.timing(origin, stage)
            for record, stage in zip(records, execution.stages, strict=True)
        )
        return StreamingResult(hidden, timings, sum(capacities), max(capacities))
