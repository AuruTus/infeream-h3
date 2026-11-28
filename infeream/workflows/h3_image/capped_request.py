"""Render one explicit CLI request under a process-local native CUDA allocator limit."""

import json
from pathlib import Path

import torch

from infeream.adapters.h3.request_phases import EDIT_PHASE_ORDERS, TEXT_PHASES
from infeream.planning.q4_calibration import local_pack_identity, runtime_digest
from infeream.runtime.cuda_allocator import NativeAllocatorLimit
from infeream.workflows.h3_image.session import _stage_request_files, _validate_request


def render_capped(render, arguments: dict, cap_mib: int) -> dict:
    _validate_request(arguments["prompt"], arguments["width"], arguments["height"])
    if arguments.get("reference_image") is not None:
        if (
            Path(arguments["output"]).resolve()
            == Path(arguments["reference_image"]).resolve()
        ):
            raise ValueError("Supply a separate output path for the edited image")
        limit, free = NativeAllocatorLimit.install_auto(cap_mib)
        return _render_with_limit(
            render,
            arguments,
            limit,
            auto=True,
            edit_budget={
                "user_ceiling_mib": cap_mib,
                "free_device_bytes_before_install": free,
                "enforced_mib": limit.requested_mib,
            },
        )
    else:
        limit = NativeAllocatorLimit.install(cap_mib)
    return _render_with_limit(render, arguments, limit)


def _render_with_limit(render, arguments, limit, *, auto=False, edit_budget=None):
    pack = Path(arguments["pack"]).resolve()
    identity = {
        "pack_path": str(pack),
        "pack_stat_sha256": local_pack_identity(pack, arguments.get("denoiser", "q4")),
        "runtime_sha256": runtime_digest(),
    }
    with _stage_request_files(arguments["output"], arguments["diagnostics"]) as (
        image,
        diagnostics,
        publish,
    ):
        if diagnostics is not None:
            # The ordinary renderer exclusively creates its diagnostics target.
            diagnostics.rmdir()
        try:
            report = render(
                **(
                    arguments
                    | {
                        "pack": pack,
                        "output": image,
                        "diagnostics": diagnostics,
                        "device": str(limit.device),
                    }
                )
            )
        except RuntimeError as error:
            # Some backends raise OutOfMemoryError for the first attempted allocation,
            # before PyTorch has populated any reservation counter buckets.
            return {
                "error": str(error),
                **({"edit_budget": edit_budget} if edit_budget is not None else {}),
                **({"phase": error.h3_phase} if hasattr(error, "h3_phase") else {}),
                "requested_options": {
                    k: (
                        str(v)
                        if k in ("output", "pack", "diagnostics", "reference_image")
                        and v is not None
                        else v
                    )
                    for k, v in arguments.items()
                },
                "allocator_limit": limit.assess(
                    None,
                    raised_oom=isinstance(error, torch.OutOfMemoryError),
                    **({"allow_unmapped_oom": True} if auto else {}),
                ),
            }
        orders = (
            EDIT_PHASE_ORDERS
            if arguments.get("reference_image") is not None
            else (TEXT_PHASES,)
        )
        report["allocator_limit"] = limit.assess(
            report,
            raised_oom=False,
            required_phases=orders[0],
            alternate_phase_orders=orders[1:],
        )
        report["render_identity"] = identity
        if edit_budget is not None:
            report["edit_budget"] = edit_budget
        if report["allocator_limit"]["outcome"] == "completed":
            if diagnostics is not None:
                (diagnostics / "run.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
            publish()
        return report
