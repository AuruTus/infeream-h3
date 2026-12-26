"""Execute one explicitly approximate edit in a fresh, single-request interpreter."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from infeream.workflows.h3_image.edit_policy import require_isolated_fc1_worker
from infeream.workflows.h3_image.probing.recommended import _worker


def _edit_backend_settings() -> dict[str, bool | int | str]:
    """Read numerical dispatch controls that the fresh interpreter cannot inherit."""
    import torch
    from torch.backends.cudnn import CudnnModule

    cuda = torch.backends.cuda
    # PyTorch exposes the operator-level conv control through this module proxy.
    cudnn = cast(CudnnModule, torch.backends.cudnn)
    return {
        "cuda_ordinal": torch.cuda.current_device()
        if torch.cuda.is_initialized()
        else 0,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_autocast": torch.is_autocast_enabled("cuda"),
        "default_dtype": str(torch.get_default_dtype()),
        "deterministic_mode": torch.get_deterministic_debug_mode(),
        "blas_backend": str(cuda.preferred_blas_library()),
        "bf16_reduced_precision_reduction": cuda.matmul.allow_bf16_reduced_precision_reduction,
        "flash_sdp": cuda.flash_sdp_enabled(),
        "efficient_sdp": cuda.mem_efficient_sdp_enabled(),
        "math_sdp": cuda.math_sdp_enabled(),
        "cudnn_sdp": cuda.cudnn_sdp_enabled(),
        "reduced_precision_math_sdp": cuda.fp16_bf16_reduction_math_sdp_allowed(),
        "cudnn_enabled": cudnn.enabled,
        "cudnn_conv_precision": str(cudnn.conv.fp32_precision),
        "cudnn_deterministic": cudnn.deterministic,
        "cudnn_benchmark": cudnn.benchmark,
    }


def run_isolated_edit(arguments: dict, cap_mib: int) -> dict:
    """Keep PyTorch's process-global matmul switch out of the caller's interpreter."""
    with TemporaryDirectory(prefix="infeream-edit-") as tmp:
        spec = Path(tmp) / "request.json"
        spec.write_text(
            json.dumps(
                {"arguments": arguments, "backend_settings": _edit_backend_settings()},
                default=os.fspath,
            )
        )
        status, result = _worker(
            {"request": spec, "cap": cap_mib},
            module="infeream.workflows.h3_image.edit_worker",
        )
    if status:
        # Also covers a killed worker that could not emit its terminal receipt.
        from infeream.workflows.h3_image.capped_request import _unobserved_edit

        result = _unobserved_edit(arguments, cap_mib) | result
        result.setdefault("worker_returncode", status)
        result["worker_exit_status"] = status
        result.setdefault("completion_status", "failed")
        result.setdefault("allocator_limit", None)
    return result


def _main() -> int:
    import torch

    from infeream.workflows.h3_image.capped_request import (
        capped_render_status,
        render_capped,
    )
    from infeream.workflows.h3_image.request import run_request

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--cap", type=int, required=True)
    args = parser.parse_args()
    spec = json.loads(args.request.read_text())
    arguments = spec["arguments"]
    for k in ("output", "pack", "reference_image", "diagnostics"):
        if arguments.get(k) is not None:
            arguments[k] = Path(arguments[k])
    require_isolated_fc1_worker()
    try:
        settings = _edit_backend_settings()
        mismatches = [
            name
            for name, value in settings.items()
            if value != spec["backend_settings"].get(name)
        ]
        if mismatches:
            raise ValueError(
                "Isolated edit worker differs from caller in " + ", ".join(mismatches)
            )
        if arguments.get("fc1_precision") != "tf32_first_five" or not arguments.get(
            "reference_image"
        ):
            raise ValueError("Dedicated worker requires the five-step reference edit")
        if torch.get_float32_matmul_precision() != "highest":
            raise ValueError("Expected exact FP32 at isolated worker entry")
        report = render_capped(run_request, arguments, args.cap)
        status = capped_render_status(report)
    except (ValueError, OSError, RuntimeError, MemoryError) as exc:
        from infeream.workflows.h3_image.artifacts import PUBLICATION_NOTE

        status = 2 if isinstance(exc, ValueError) else 4
        if isinstance(exc, (MemoryError, torch.OutOfMemoryError)):
            status = 3
        report = {
            **getattr(exc, "h3_edit_receipt", {}),
            "error": str(exc),
            "error_type": type(exc).__name__,
            **getattr(exc, "h3_edit_observations", {}),
        }
        if isinstance(exc, OSError):
            report["worker_os_error"] = {
                "errno": exc.errno,
                "strerror": exc.strerror,
                "filename": os.fsdecode(exc.filename)
                if exc.filename is not None
                else None,
                "filename2": os.fsdecode(exc.filename2)
                if exc.filename2 is not None
                else None,
            }
        if PUBLICATION_NOTE in getattr(exc, "__notes__", ()):
            report["publication_error"] = str(exc)
    print(json.dumps(report))
    return status


if __name__ == "__main__":
    raise SystemExit(_main())
