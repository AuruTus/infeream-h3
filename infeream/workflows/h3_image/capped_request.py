"""Render one explicit CLI request under a process-local native CUDA allocator limit."""

import json
from pathlib import Path

import torch

from infeream.adapters.h3.request_phases import EDIT_PHASE_ORDERS, TEXT_PHASES
from infeream.planning.cost import budget_mib
from infeream.planning.q4_calibration import local_pack_identity, runtime_digest
from infeream.runtime.cuda_allocator import NativeAllocatorLimit
from infeream.workflows.h3_image.artifacts import (
    PUBLICATION_NOTE,
    _open_edit_reference,
    _validate_edit_output,
)
from infeream.workflows.h3_image.session import _stage_request_files, _validate_request


def _unobserved_edit(arguments: dict, cap_mib: int) -> dict:
    """Keep the requested identity when a worker has no completed request measurements."""
    return {
        "width": arguments["width"],
        "height": arguments["height"],
        "seed": arguments.get("seed"),
        "prompt": arguments["prompt"],
        "allocator_cap_requested_mib": cap_mib,
        "fc1_precision_requested": arguments.get("fc1_precision", "fp32_highest"),
        "fc1_precision": None,
        "fc1_dispatch": None,
        "reference_rgb_sha256": None,
        "target_rgb_sha256": None,
        "request_peak_allocated_bytes": None,
        "request_peak_reserved_bytes": None,
    }


def render_capped(render, arguments: dict, cap_mib: int) -> dict:
    _validate_request(
        arguments["prompt"],
        arguments["width"],
        arguments["height"],
        arguments["output"],
    )
    reference = arguments.get("reference_image")
    if reference is not None:
        _validate_edit_output(Path(reference), Path(arguments["output"]))
        # Header only. The session validates the reopened image it actually decodes.
        with _open_edit_reference(
            reference, target=(arguments["width"], arguments["height"])
        ):
            pass
    identity = _render_identity(arguments)
    if reference is not None:
        from infeream.workflows.h3_image.edit_conditioning import verify_edit_processor

        # The session checks this small pinned file again when consuming the edit.
        verify_edit_processor(
            Path(identity["pack_path"]) / "image/processor/preprocessor_config.json"
        )
        limit, free = NativeAllocatorLimit.install_auto(cap_mib)
        edit_budget = {
            "user_ceiling_mib": cap_mib,
            "free_device_bytes_before_install": free,
            "enforced_mib": limit.requested_mib,
        }
        policy = arguments.get("fc1_precision", "fp32_highest")
        if (
            (arguments["width"], arguments["height"]) != (512, 512)
            or arguments.get("denoiser") == "q8"
            or policy == "tf32_first_five"
        ) and limit.requested_mib != cap_mib:
            return {
                "completion_status": "refused",
                "error": "Available CUDA memory cannot admit the requested edit cap",
                **_unobserved_edit(arguments, cap_mib),
                "edit_budget": edit_budget,
                "render_identity": identity,
                "allocator_limit": None,
            }
        return _render_with_limit(
            render,
            arguments,
            limit,
            identity=identity,
            auto=True,
            edit_budget=edit_budget,
        )
    elif arguments["width"] != arguments["height"]:
        limit = NativeAllocatorLimit.install(cap_mib)
        free, total = torch.cuda.mem_get_info(limit.device)
        try:
            available = budget_mib(free, total, cap_mib)
        except ValueError:
            available = 0
        if available < cap_mib:
            return {
                "completion_status": "refused",
                "error": "Available CUDA memory cannot admit the rectangular generation cap",
                "width": arguments["width"],
                "height": arguments["height"],
                "allocator_cap_requested_mib": cap_mib,
                "free_device_bytes_at_admission": free,
                "available_after_headroom_mib": available,
                "enforced_mib": limit.requested_mib,
                "render_identity": identity,
                "allocator_limit": None,
            }
        return _render_with_limit(
            render, arguments, limit, identity=identity, auto=True
        )
    else:
        limit = NativeAllocatorLimit.install(cap_mib)
    return _render_with_limit(render, arguments, limit, identity=identity)


def _render_identity(arguments):
    pack = Path(arguments["pack"]).resolve()
    return {
        "pack_path": str(pack),
        "pack_stat_sha256": local_pack_identity(pack, arguments.get("denoiser", "q4")),
        "runtime_sha256": runtime_digest(),
    }


def capped_render_status(report: dict) -> int:
    if report.get("completion_status") == "refused":
        return 1
    if "worker_exit_status" in report:
        return report["worker_exit_status"]
    if "publication_error" in report:
        return 4
    return {"completed": 0, "cuda_oom": 3}.get(report["allocator_limit"]["outcome"], 4)


def _render_with_limit(
    render, arguments, limit, *, auto=False, edit_budget=None, identity=None
):
    # Planner workers arrive with an installed cap and compute their own identity.
    if identity is None:
        identity = _render_identity(arguments)
    pack = Path(identity["pack_path"])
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
                **(
                    {
                        "completion_status": "failed",
                        "edit_budget": edit_budget,
                        **_unobserved_edit(arguments, edit_budget["user_ceiling_mib"]),
                        **getattr(error, "h3_edit_observations", {}),
                        "render_identity": identity,
                    }
                    if edit_budget is not None
                    else {}
                ),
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
            report["completion_status"] = report["allocator_limit"]["outcome"]
        if report["allocator_limit"]["outcome"] == "completed":
            try:
                if diagnostics is not None:
                    (diagnostics / "run.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                try:
                    current_identity = _render_identity(arguments)
                except OSError as error:
                    if edit_budget is not None:
                        report["completion_status"] = "publication_failed"
                    report["publication_error"] = (
                        f"Cannot verify render identity: {error}"
                    )
                    return report
                if current_identity != identity:
                    if edit_budget is not None:
                        report["completion_status"] = "publication_failed"
                    report["publication_error"] = (
                        "Checkpoint pack or runtime changed during rendering"
                    )
                    return report
                publish()
            except OSError as exc:
                if edit_budget is not None:
                    report["completion_status"] = "publication_failed"
                    report["publication_error"] = str(exc)
                    exc.__dict__["h3_edit_receipt"] = report
                    if PUBLICATION_NOTE not in getattr(exc, "__notes__", ()):
                        exc.add_note(PUBLICATION_NOTE)
                raise
        return report
