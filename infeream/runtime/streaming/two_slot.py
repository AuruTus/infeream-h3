"""Execute a serial activation chain while reloading its alternate dense slot."""

from collections.abc import Callable
from typing import Optional, TypeVar

import torch

from infeream.runtime.cuda import drain_stage_streams
from infeream.runtime.graph import ExecutionDAG

_Activation = TypeVar("_Activation")


class TwoSlotBlockRunner:
    """Request-owned slots are allocated and consumed on the caller's stream."""

    def __init__(self, program: ExecutionDAG, device: torch.device) -> None:
        stages = program.stages
        if len(stages) < 2 or any(
            len(stage.block_ids) != 1
            or stage.slot != i % 2
            or stage.copy_after_compute != (i - 2 if i >= 2 else None)
            or stage.compute_after_compute != (i - 1 if i else None)
            or stage.load_after_copy != (i - 1 if i else None)
            for i, stage in enumerate(stages)
        ):
            raise ValueError("Expected a depth-one DAG with one block per stage")
        self.program = program
        self.compute = torch.cuda.current_stream(device)
        self.loader = torch.cuda.Stream(device=device)
        # Slot storage can come from a previous allocation on the caller's stream.
        self.loader.wait_stream(self.compute)
        self._drain_failed = False
        self.last_use: list[Optional[torch.cuda.Event]] = [None, None]

    def run(
        self,
        hidden: _Activation,
        load: Callable[[str, int], None],
        compute: Callable[[_Activation, int], _Activation],
    ) -> _Activation:
        if self._drain_failed:
            raise RuntimeError("Two-slot chain cannot run after a failed stream drain")
        if torch.cuda.current_stream(self.compute.device) != self.compute:
            raise ValueError("Two-slot chain must run on its owning compute stream")
        finished: list[torch.cuda.Event] = []
        try:
            for stage in self.program.stages:
                with torch.cuda.stream(self.loader):
                    previous = stage.copy_after_compute
                    consumed = (
                        self.last_use[stage.slot]
                        if previous is None
                        else finished[previous]
                    )
                    if consumed is not None:
                        self.loader.wait_event(consumed)
                    # All loads share this stream, satisfying load_after_copy. Public
                    # synchronous reads can drain it while prior compute is in flight.
                    load(stage.block_ids[0], stage.slot)
                    ready = self.loader.record_event()
                self.compute.wait_event(ready)
                # compute_after_compute is ordered by the single activation stream.
                hidden = compute(hidden, stage.slot)
                done = self.compute.record_event()
                finished.append(done)
                self.last_use[stage.slot] = done  # includes the preceding solver pass
            return hidden
        except BaseException as failure:
            # A partial load/forward may have queued work before recording its event.
            self._drain_failed = not drain_stage_streams(
                failure, self.loader, self.compute
            )
            raise
