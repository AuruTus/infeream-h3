"""Resource intervals shared by video planning and execution."""

import sys
from time import perf_counter

from infeream.runtime.storage_stats import process_io, read_delta


class StageRecorder:
    """Sequential wall intervals, process high water RSS and optional CUDA peaks.

    CUDA measurements reset the current device's allocator peaks at boundaries.
    No synchronization is added. Outstanding work can span intervals.
    """

    def __init__(self, cuda: bool = False) -> None:
        self.cuda = cuda
        self.phases: dict[str, dict[str, int | float]] = {}
        self.before = process_io()
        self.start = perf_counter()

    def finish(self, name: str) -> None:
        metrics: dict[str, int | float] = {
            "seconds": perf_counter() - self.start,
            **read_delta(self.before),
        }
        if sys.platform.startswith("linux"):
            import resource

            metrics["process_rss_high_water_bytes"] = (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            )
        if self.cuda:
            import torch

            metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            metrics["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            torch.cuda.reset_peak_memory_stats()
        self.phases[name] = metrics
        self.before = process_io()
        self.start = perf_counter()
