"""Plan one H3 request without CUDA; execute through the established workflow."""

import json
import re
from dataclasses import asdict, fields, replace
from functools import wraps
from inspect import signature
from pathlib import Path
from typing import Optional, Protocol, get_args

from infeream.application.contracts import (
    ArtifactPublicationFailure,
    AssetError,
    ExecutionFailure,
    ExecutionPlan,
    ExecutionPolicy,
    FC1Precision,
    NumericalValidationFailure,
    RequestError,
    RequestSpec,
    ResourceBudget,
    ResourceExhaustedError,
    RunResult,
    StaticAdmissionError,
    UnsupportedConfiguration,
)
from infeream.workflows.h3_image import _validate_request
from infeream.workflows.h3_image.edit_policy import (
    EditBudgetError,
    validate_decoder,
    validate_edit_policy,
)
from infeream.workflows.h3_image.request import run_request
from infeream.workflows.h3_image.resource_geometry import estimate_geometry


def options(policy):
    return {
        k: v
        for k, v in asdict(policy).items()
        if k
        not in (
            "mode",
            "device",
            "decoder",
            "calibration_reports",
            "reference_rgb_sha256",
        )
        and (k != "fc1_precision" or policy.mode == "explicit")
        and v is not None
    }


def reference_dimensions(
    request: RequestSpec,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """Inspect an available source; offline planning reserves the largest reference canvas."""
    source_size = None
    reference_canvas = None
    if request.reference_image is not None:
        from infeream.adapters.h3.reference_geometry import (
            REFERENCE_LONG_EDGE,
            reference_geometry,
        )
        from infeream.workflows.h3_image.artifacts import (
            _open_edit_reference,
            _validate_edit_output,
        )

        try:
            _validate_edit_output(request.reference_image, request.output)
            # Offline manifest plans use the largest allowed reference canvas.
            # Execution replans with the actual source before worker dispatch.
            reference_canvas = (REFERENCE_LONG_EDGE, REFERENCE_LONG_EDGE)
            if request.reference_image.is_file():
                with _open_edit_reference(
                    request.reference_image, target=(request.width, request.height)
                ) as source:
                    source_size = source.size
                    canvas = reference_geometry(*source_size)
                    reference_canvas = (canvas.width, canvas.height)
        except OSError as exc:
            raise AssetError(str(exc)) from exc
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
    return source_size, reference_canvas


def plan(
    request: RequestSpec,
    policy: Optional[ExecutionPolicy] = None,
    budget: Optional[ResourceBudget] = None,
) -> ExecutionPlan:
    requested = policy if policy is not None else ExecutionPolicy()
    p = requested
    b = budget if budget is not None else ResourceBudget()
    if (
        not isinstance(request, RequestSpec)
        or not isinstance(p, ExecutionPolicy)
        or not isinstance(b, ResourceBudget)
    ):
        raise RequestError("Expected RequestSpec, ExecutionPolicy and ResourceBudget")
    if not all(isinstance(v, Path) for v in (request.pack, request.output)) or any(
        v is not None and not isinstance(v, Path)
        for v in (request.reference_image, request.diagnostics)
    ):
        raise RequestError("Request paths must be pathlib.Path objects")
    if not isinstance(request.prompt, str) or any(
        type(v) is not int for v in (request.width, request.height, request.seed)
    ):
        raise RequestError("Expected prompt text and integer dimensions and seed")
    try:
        _validate_request(request.prompt, request.width, request.height, request.output)
    except ValueError as exc:
        raise RequestError(str(exc)) from exc
    for k, v in asdict(b).items():
        if v is not None and (type(v) is not int or v < (0 if "margin" in k else 1)):
            raise RequestError(f"Invalid budget {k}")
    if p.mode not in ("explicit", "auto", "recommended") or request.denoiser not in (
        "q4",
        "q8",
    ):
        raise UnsupportedConfiguration("Unsupported execution mode or denoiser")
    if not isinstance(p.device, str) or not re.fullmatch(r"cuda(?::[0-9]+)?", p.device):
        raise UnsupportedConfiguration("Native H3 rendering requires a CUDA device")
    if p.device != "cuda" and (p.mode != "explicit" or b.allocator_cap_mib is not None):
        raise UnsupportedConfiguration(
            "Capped and selected modes bind the current visible CUDA device"
        )
    edit = request.reference_image is not None
    try:
        validate_decoder(p.decoder, edit, request.width, request.height)
    except ValueError as exc:
        raise UnsupportedConfiguration(str(exc)) from exc
    if p.fc1_precision not in get_args(FC1Precision):
        raise UnsupportedConfiguration("Unknown FC1 precision policy")
    if p.fc1_precision == "tf32_first_five" and not (edit and p.mode == "explicit"):
        raise UnsupportedConfiguration(
            "tf32_first_five requires explicit capped Q4 reference editing"
        )
    if edit and (
        p.mode != "explicit"
        or p.execution != "dag"
        or p.unpack != "cuda"
        or p.qwen_placement not in (None, "projection")
    ):
        raise UnsupportedConfiguration(
            "Editing requires explicit capped CUDA DAG with projection Qwen"
        )
    source_size, reference_canvas = reference_dimensions(request)
    if p.reference_rgb_sha256 is not None and (
        not isinstance(p.reference_rgb_sha256, str)
        or not re.fullmatch(r"[a-f0-9]{64}", p.reference_rgb_sha256)
    ):
        raise RequestError("Expected a decoded RGB SHA-256")
    if not isinstance(p.calibration_reports, tuple) or any(
        not isinstance(path, Path) or path.resolve() == request.output.resolve()
        for path in p.calibration_reports
    ):
        raise RequestError("Expected calibration paths separate from the output")
    for k in (
        "packed_cache_mib",
        "block_row_chunk",
        "attention_query_rows",
        "dit_slots",
        "host_buffers",
    ):
        value = getattr(p, k)
        if value is not None and (
            type(value) is not int
            or value < 0
            or k in ("dit_slots", "host_buffers")
            and value not in (1, 2)
        ):
            raise UnsupportedConfiguration(f"Invalid {k}")
    if p.unpack == "cpu" and (p.host_buffers == 2 or p.packed_cache_mib):
        raise RequestError(
            "A second host buffer and packed retention require CUDA unpacking"
        )
    if p.mode == "explicit":
        if (
            p.calibration_reports
            or p.reference_rgb_sha256
            or b.gpu_budget_mib
            or b.pinned_budget_mib
            or b.gpu_margin_mib
            or b.pinned_margin_mib
        ):
            raise UnsupportedConfiguration(
                "Explicit execution accepts only the allocator cap"
            )
        dit_dtype = "fp32" if p.dit_dtype is None else p.dit_dtype
        dit_slots = 1 if p.dit_slots is None else p.dit_slots
        host_buffers = 1 if p.host_buffers is None else p.host_buffers
        dit_partition = "block" if p.dit_partition is None else p.dit_partition
        block_row_chunk = 0 if p.block_row_chunk is None else p.block_row_chunk
        attention_query_rows = (
            0 if p.attention_query_rows is None else p.attention_query_rows
        )
        packed_cache_mib = 0 if p.packed_cache_mib is None else p.packed_cache_mib
        if edit:
            try:
                validate_edit_policy(
                    request.width,
                    request.height,
                    fc1_precision=p.fc1_precision,
                    denoiser=request.denoiser,
                    cap_mib=b.allocator_cap_mib,
                    dit_dtype=dit_dtype,
                    dit_slots=dit_slots,
                    dit_partition=dit_partition,
                    block_row_chunk=block_row_chunk,
                    attention_query_rows=attention_query_rows,
                    host_buffers=host_buffers,
                    chunk_mib=p.chunk_mib,
                    packed_cache_mib=packed_cache_mib,
                )
            except EditBudgetError as exc:
                raise StaticAdmissionError(str(exc)) from exc
            except ValueError as exc:
                raise UnsupportedConfiguration(str(exc)) from exc
        p = replace(
            p,
            dit_dtype=dit_dtype,
            dit_slots=dit_slots,
            host_buffers=host_buffers,
            dit_partition=dit_partition,
            block_row_chunk=block_row_chunk,
            attention_query_rows=attention_query_rows,
            packed_cache_mib=packed_cache_mib,
            qwen_placement=("projection" if edit else "layer")
            if p.qwen_placement is None
            else p.qwen_placement,
        )
    elif p.mode == "auto":
        from infeream.planning.q4_auto import FIXED_POLICY

        if (
            request.diagnostics
            or b.allocator_cap_mib
            or b.pinned_budget_mib
            or b.gpu_margin_mib
            or b.pinned_margin_mib
            or p.packed_cache_mib is not None
            or p.calibration_reports
            or any(
                k in FIXED_POLICY and FIXED_POLICY[k] != v
                for k, v in options(p).items()
            )
        ):
            raise UnsupportedConfiguration(
                "Auto execution requires its fixed BF16 policy and optional GPU budget"
            )
        p = replace(p, **FIXED_POLICY)
    else:
        if (
            request.diagnostics
            or not p.calibration_reports
            or not p.reference_rgb_sha256
            or not b.gpu_budget_mib
            or not b.pinned_budget_mib
            or b.allocator_cap_mib
            or p.unpack != "cuda"
        ):
            raise RequestError(
                "Recommended execution requires calibration reports, RGB anchor and both measured budgets"
            )
        if (
            b.gpu_margin_mib >= b.gpu_budget_mib
            or b.pinned_margin_mib >= b.pinned_budget_mib
        ):
            raise RequestError("Effective budgets must be positive")
        p = replace(p, dit_dtype="fp32" if p.dit_dtype is None else p.dit_dtype)
    for k, allowed in {
        "execution": ("dag", "direct"),
        "unpack": ("cuda", "cpu"),
        "dit_dtype": ("bf16", "fp32"),
        "dit_partition": ("block", "attention-ffn"),
        "qwen_placement": ("projection", "layer"),
    }.items():
        value = getattr(p, k)
        if value is not None and value not in allowed:
            raise UnsupportedConfiguration(f"Invalid {k}")
    if (
        p.chunk_mib != "auto"
        and (type(p.chunk_mib) is not int or p.chunk_mib <= 0)
        or p.chunk_mib == "auto"
        and p.mode != "recommended"
    ):
        raise RequestError("Invalid chunk_mib for this execution mode")
    if (
        p.attention_query_rows
        and p.dit_dtype != "bf16"
        or (p.dit_slots == 2 or p.dit_partition == "attention-ffn")
        and (
            p.execution != "dag"
            or p.unpack != "cuda"
            or p.dit_slots == 2
            and p.dit_partition == "attention-ffn"
        )
    ):
        raise UnsupportedConfiguration(
            "Incompatible query rows, dense slots or partition"
        )
    standard_buffers = (
        p.mode == "explicit"
        and p.execution == "dag"
        and p.unpack == "cuda"
        and p.dit_slots == 1
        and p.host_buffers == 1
        and p.chunk_mib == 8
        and p.packed_cache_mib == 0
        and p.qwen_placement == "projection"
    )
    standard_profile = standard_buffers and (
        (
            edit
            and p.dit_dtype == "fp32"
            and p.dit_partition == "block"
            and p.block_row_chunk == 256
            and p.attention_query_rows == 0
        )
        or (
            not edit
            and p.dit_dtype == "bf16"
            and p.dit_partition == "attention-ffn"
            and p.block_row_chunk == 512
            and p.attention_query_rows == 4096
        )
    )
    geometry = (
        estimate_geometry(
            request.width,
            request.height,
            request.prompt,
            reference_canvas=reference_canvas,
            source_size=source_size,
            denoiser=request.denoiser,
            decoder=p.decoder,
            fc1_precision=p.fc1_precision,
        )
        if standard_profile
        else None
    )
    rectangular = request.width != request.height
    if rectangular and p.mode == "explicit" and geometry is None:
        raise UnsupportedConfiguration(
            "Rectangular rendering requires its capped product profile"
        )
    if rectangular and geometry is not None and b.allocator_cap_mib is None:
        raise StaticAdmissionError(
            "Rectangular rendering requires a native allocator budget"
        )
    if (
        geometry is not None
        and b.allocator_cap_mib is not None
        and geometry.estimated_peak_bytes > b.allocator_cap_mib << 20
    ):
        raise StaticAdmissionError(
            "Image workload estimate exceeds the native allocator budget", geometry
        )
    return ExecutionPlan(
        request, requested, b, p if p.mode == "explicit" else None, geometry
    )


class LegacyRenderer(Protocol):
    """Keyword render interface shared by explicit and calibrated legacy callers."""

    def __call__(
        self,
        *,
        pack: Path,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        output: Path,
        diagnostics: Optional[Path] = ...,
        reference_image: Optional[Path] = ...,
        device: str = ...,
        denoiser: str = ...,
        unpack: str = ...,
        chunk_mib: int = ...,
        packed_cache_mib: int = ...,
        dit_dtype: str = ...,
        block_row_chunk: int = ...,
        attention_query_rows: int = ...,
        host_buffers: int = ...,
        dit_slots: int = ...,
        dit_partition: str = ...,
        qwen_placement: Optional[str] = ...,
        execution: str = ...,
        fc1_precision: FC1Precision = ...,
    ) -> dict: ...


def execute_explicit(
    render: LegacyRenderer, arguments: dict, cap: Optional[int]
) -> tuple[int, dict]:
    """Keep the original report and publication semantics for both CLI surfaces."""
    if cap is None:
        if arguments.get("fc1_precision") == "tf32_first_five":
            raise UnsupportedConfiguration("tf32_first_five requires capped execution")
        return 0, render(**arguments)
    from infeream.workflows.h3_image.capped_request import (
        capped_render_status,
        render_capped,
    )

    if arguments.get("fc1_precision") == "tf32_first_five":
        from infeream.workflows.h3_image.edit_worker import run_isolated_edit

        if render is not run_request and render is not legacy_request:
            raise UnsupportedConfiguration(
                "tf32_first_five requires the installed H3 request renderer"
            )
        report = run_isolated_edit(arguments, cap)
    else:
        report = render_capped(render, arguments, cap)
    return capped_render_status(report), report


def legacy_plan(
    arguments: dict, mode: str, budget: ResourceBudget, **controls
) -> ExecutionPlan:
    """Resolve the supplied flags, keeping unspecified measured-policy constraints absent."""

    def supplied(contract):
        return {
            f.name: arguments[f.name] for f in fields(contract) if f.name in arguments
        }

    return plan(
        RequestSpec(**supplied(RequestSpec)),
        ExecutionPolicy(**supplied(ExecutionPolicy), mode=mode, **controls),
        budget,
    )


@wraps(run_request)
def legacy_request(*args, **kwargs):
    """Retain low-level session options for already-capped workers and CPU callers."""
    values = signature(run_request).bind(*args, **kwargs)
    return execute_explicit(run_request, dict(values.arguments), None)[1]


def execute_auto(request: RequestSpec, policy: ExecutionPolicy, budget: ResourceBudget):
    from infeream.workflows.h3_image.auto_plan import run_auto

    return run_auto(
        request.pack,
        request.denoiser,
        request.prompt,
        request.width,
        request.height,
        request.seed,
        request.output,
        budget.gpu_budget_mib,
        reference_rgb_sha256=policy.reference_rgb_sha256,
    )


def execute_recommended(
    render,
    arguments,
    paths,
    anchor,
    gpu,
    pinned,
    gpu_margin,
    pinned_margin,
    *,
    child=False,
    single=False,
):
    controls = (arguments, paths, anchor, gpu, pinned, gpu_margin, pinned_margin)
    if child:
        from infeream.workflows.h3_image.single_worker import advise_and_render

        return advise_and_render(render, *controls)
    from infeream.workflows.h3_image.recommended import run_recommended

    if single:
        return run_recommended(*controls, single_worker=True)
    return run_recommended(*controls)


def execute_selected(
    render: LegacyRenderer, arguments: dict, selection: dict, anchor: str
) -> dict:
    """Run the legacy measured-selection request with its trusted RGB anchor."""
    from infeream.workflows.h3_image.admission import render_selected

    return render_selected(render, arguments, selection, anchor)


def select_measured(
    arguments, paths, anchor, gpu, pinned, gpu_margin, pinned_margin, *, recommend
):
    from infeream.planning.q4_admission import POLICY_FIELDS
    from infeream.workflows.h3_image.admission import plan_request, recommend_request

    _validate_request(
        arguments["prompt"],
        arguments["width"],
        arguments["height"],
        arguments["output"],
    )
    constraints = {k: arguments[k] for k in POLICY_FIELDS if k in arguments}
    select = recommend_request if recommend else plan_request
    return select(
        paths, arguments, constraints, anchor, gpu, pinned, gpu_margin, pinned_margin
    )


def execute(execution_plan: ExecutionPlan) -> RunResult:
    current = plan(execution_plan.request, execution_plan.policy, execution_plan.budget)
    r, p, b = current.request, current.selected_policy or current.policy, current.budget
    args = {
        k: v for k, v in asdict(r).items() if v is not None or k == "diagnostics"
    } | options(p)
    try:
        if p.mode == "auto":
            code, report = execute_auto(r, p, b)
        elif p.mode == "recommended":
            args.setdefault("dit_dtype", "fp32")
            code, report = execute_recommended(
                run_request,
                args,
                p.calibration_reports,
                p.reference_rgb_sha256,
                b.gpu_budget_mib,
                b.pinned_budget_mib,
                b.gpu_margin_mib,
                b.pinned_margin_mib,
            )
        else:
            if p.device != "cuda":
                args["device"] = p.device
            if r.reference_image is not None:
                args["edit_decoder"] = (
                    "legacy-v1" if p.decoder == "native" else p.decoder
                )
            code, report = execute_explicit(run_request, args, b.allocator_cap_mib)
            if details := report.get("worker_os_error"):
                # Re-enter the same public file-error boundary as an in-process render.
                error = (
                    OSError(
                        details["errno"],
                        details["strerror"],
                        details["filename"],
                        None,
                        details["filename2"],
                    )
                    if details["errno"] is not None
                    else OSError(report["error"])
                )
                if "publication_error" in report:
                    from infeream.workflows.h3_image.artifacts import PUBLICATION_NOTE

                    error.add_note(PUBLICATION_NOTE)
                error.__dict__["h3_edit_receipt"] = report
                raise error
    except MemoryError as exc:
        raise ResourceExhaustedError(str(exc)) from exc
    except RuntimeError as exc:
        from torch import OutOfMemoryError

        if isinstance(exc, OutOfMemoryError):
            raise ResourceExhaustedError(str(exc)) from exc
        if "nonfinite" in str(exc).lower():
            raise NumericalValidationFailure(str(exc)) from exc
        raise ExecutionFailure(str(exc)) from exc
    except OSError as exc:
        from infeream.workflows.h3_image.artifacts import PUBLICATION_NOTE

        if PUBLICATION_NOTE in getattr(exc, "__notes__", ()):
            raise ArtifactPublicationFailure(str(exc)) from exc
        paths = [
            Path(path).absolute()
            for path in (exc.filename, getattr(exc, "filename2", None))
            if path
        ]
        if any(
            path == r.output.absolute()
            or (r.diagnostics is not None and path == r.diagnostics.absolute())
            for path in paths
        ):
            raise ArtifactPublicationFailure(str(exc)) from exc
        raise AssetError(str(exc)) from exc
    except ValueError as exc:
        if "nonfinite" in str(exc).lower():
            raise NumericalValidationFailure(str(exc)) from exc
        raise RequestError(str(exc)) from exc
    return RunResult(code, json.dumps(report), current)
