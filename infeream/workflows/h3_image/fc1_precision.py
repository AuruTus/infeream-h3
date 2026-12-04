"""Request-owned FC1 dispatch observations for the six trained H3 edit steps."""

from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from infeream.workflows.h3_image.edit_policy import require_isolated_fc1_worker


@contextmanager
def _high_fc1_precision() -> Generator[None]:
    # Only the isolated edit renderer may call this with live model operands.
    # PyTorch reads the process-wide setting when dispatching the GEMM.
    require_isolated_fc1_worker()
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        _require_matmul_mode("high")
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _require_matmul_mode(mode: str) -> None:
    if (
        torch.get_float32_matmul_precision() != mode
        or torch.backends.cuda.matmul.allow_tf32 != (mode == "high")
    ):
        raise RuntimeError(f"H3 edit requires {mode} FP32 matmul at this dispatch")


@contextmanager
def _optional_profiler_api() -> Generator[None]:
    try:
        yield
    except (AttributeError, ImportError, NotImplementedError):
        pass
    except (AssertionError, RuntimeError) as error:
        # Stopping the profiler can also surface an asynchronous device failure.
        message = str(error).lower().replace("_", " ")
        if (
            isinstance(
                error,
                (torch.AcceleratorError, torch.cuda.CudaError, torch.OutOfMemoryError),
            )
            or any(
                issue in message
                for issue in (
                    "out of memory",
                    "cuda error",
                    "illegal memory access",
                    "device-side assert",
                )
            )
            or not any(
                label in message
                for label in ("profiler", "profiling", "kineto", "cupti")
            )
        ):
            raise


@contextmanager
def _sample_fc1_kernels(names: list[str]) -> Generator[None]:
    stack = ExitStack()
    profile = None
    with _optional_profiler_api():
        activity = torch.profiler.ProfilerActivity
        if activity.CUDA in torch.profiler.supported_activities():
            profile = stack.enter_context(
                torch.profiler.profile(activities=[activity.CPU, activity.CUDA])
            )
    try:
        yield
    except BaseException as failure:
        try:
            stack.close()
        except BaseException as cleanup_error:
            failure.add_note(f"FC1 profiler cleanup also failed: {cleanup_error}")
            if failure.__cause__ is None and failure.__context__ is None:
                raise failure from cleanup_error
        raise
    with _optional_profiler_api():
        stack.close()
        if profile is not None:
            names[:] = [
                name
                for event in profile.events()
                if getattr(event, "name", None) == "aten::mm"
                and not getattr(event, "is_legacy", True)
                for kernel in getattr(event, "kernels", ()) or ()
                if isinstance(name := getattr(kernel, "name", None), str)
                and name.strip()
            ]


@dataclass
class _Step:
    solver_step: int
    block_projections: int = 0
    fc1_tf32_calls: int = 0
    fc1_highest_calls: int = 0
    fc2_highest_calls: int = 0


class FC1Dispatch:
    """Count completed PyTorch submissions without a CUDA event or a device read."""

    def __init__(
        self,
        policy: str,
        layers: int,
        rows: int,
        row_chunk: int,
        *,
        diagnostics: bool = False,
    ) -> None:
        self.policy = policy
        self.layers = layers
        self.chunks = (rows + row_chunk - 1) // row_chunk if row_chunk else 1
        self.steps: list[_Step] = []
        self.diagnostics = diagnostics
        self.samples: dict[tuple[int, int], list[str]] = {}

    def begin_step(self, index: int) -> None:
        if not 0 <= index < 6 or index != len(self.steps):
            raise RuntimeError("Unexpected H3 FC1 solver step")
        if self.steps and self.steps[-1].block_projections != self.layers:
            raise RuntimeError("Incomplete H3 FC1 block coverage")
        _require_matmul_mode("highest")
        self.steps.append(_Step(index + 1))

    def project(self, linear: nn.Linear, hidden: Tensor) -> Tensor:
        step = self.steps[-1]
        key = (step.solver_step, hidden.size(1))
        if (
            self.diagnostics
            and step.solver_step in (1, 6)
            and step.block_projections == 0
            and key not in self.samples
        ):
            # One regular chunk and, where present, one differently sized tail.
            # Only kernels Kineto correlates to aten::mm in this one projection count.
            self.samples[key] = []
            with _sample_fc1_kernels(self.samples[key]):
                return self._linear(linear, hidden, step)
        return self._linear(linear, hidden, step)

    def _linear(self, linear: nn.Linear, hidden: Tensor, step: _Step) -> Tensor:
        _require_matmul_mode("highest")
        if self.policy == "tf32_first_five" and step.solver_step <= 5:
            with _high_fc1_precision():
                output = linear(hidden)
            step.fc1_tf32_calls += 1
        else:
            output = linear(hidden)
            step.fc1_highest_calls += 1
        return output

    def observe_fc2(
        self, module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
    ) -> None:
        _require_matmul_mode("highest")
        self.steps[-1].fc2_highest_calls += 1

    def finish_block(self) -> None:
        step = self.steps[-1]
        expected = (step.block_projections + 1) * self.chunks
        if expected != step.fc1_tf32_calls + step.fc1_highest_calls or (
            expected != step.fc2_highest_calls
        ):
            raise RuntimeError("FC1/FC2 dispatch counts differ from H3 block geometry")
        step.block_projections += 1

    def verify_complete(self) -> None:
        if len(self.steps) != 6 or self.steps[-1].block_projections != self.layers:
            raise RuntimeError("Incomplete six-step H3 FC1 dispatch")

    def report(self) -> dict:
        highest = sum(s.fc1_highest_calls for s in self.steps)
        high = sum(s.fc1_tf32_calls for s in self.steps)
        fc2 = sum(s.fc2_highest_calls for s in self.steps)
        return {
            "evidence": "completed_linear_calls_and_matmul_mode_readback",
            "block_projections": sum(s.block_projections for s in self.steps),
            "fc1_calls": highest + high,
            "fc1_tf32_calls": high,
            "fc1_highest_calls": highest,
            "fc2_highest_calls": fc2,
            "fc2_matmul_precision": "highest" if fc2 else None,
            "other_operator_precision": "unmodified",
            "steps": [asdict(s) for s in self.steps],
            "kernel_samples": [
                {
                    "solver_step": step,
                    "block_index": 0,
                    "rows": rows,
                    "status": "observed" if names else "unavailable",
                    "cuda_kernels": names,
                }
                for (step, rows), names in self.samples.items()
            ]
            if self.diagnostics
            else None,
        }
