"""Plan one H3 request without CUDA; execute through the established workflow."""

import json
import math
import re
from dataclasses import asdict, fields, replace
from functools import wraps
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Protocol, get_args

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
    VideoPhaseEnvelope,
    VideoPlan,
    VideoRequest,
    VideoResult,
)
from infeream.workflows.h3_image import _validate_request
from infeream.workflows.h3_image.edit_policy import (
    EditBudgetError,
    validate_decoder,
    validate_edit_policy,
)
from infeream.workflows.h3_image.request import run_request
from infeream.workflows.h3_image.resource_geometry import estimate_geometry

if TYPE_CHECKING:
    from infeream.workflows.h3_video.request import SyntheticVideo

_PRUNED_IMAGE_DENOISERS = ("pruned-bf16", "pruned-int8")
_INT8_TWO_SLOT_MIN_ALLOCATOR_CAP_MIB = 3072
_IMAGE_SPARSITY_FIELDS = (
    "attention_mode",
    "attention_keep_ratio",
    "attention_q_block",
    "attention_kv_block",
    "attention_dense_sigma",
    "attention_dense_boundary_blocks",
    "attention_kv_dtype",
    "teacache_threshold",
    "teacache_start_step",
    "teacache_max_consecutive",
    "token_merge_ratio",
    "token_merge_start_step",
    "token_merge_boundary_blocks",
    "token_merge_motion_threshold",
)


def options(policy):
    return {
        k: v
        for k, v in asdict(policy).items()
        if k not in _IMAGE_SPARSITY_FIELDS
        and k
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


def _image_policies(policy: ExecutionPolicy) -> dict[str, Any]:
    # The core wheel supports static planning without the optional Torch runtime.
    # Only non-default sparsity settings require the runtime policy validators.
    if all(
        type(value := getattr(policy, item.name)) is type(item.default)
        and value == item.default
        for item in fields(ExecutionPolicy)
        if item.name.startswith(("attention_", "teacache_", "token_merge_"))
        and item.name != "attention_query_rows"
    ):
        return {}

    from infeream.workflows.h3_video.request import AttentionPolicy, TeaCachePolicy
    from infeream.workflows.h3_video.token_merge import TokenMergePolicy

    try:
        attention = AttentionPolicy(
            mode=policy.attention_mode,
            keep_ratio=policy.attention_keep_ratio,
            q_block=policy.attention_q_block,
            kv_block=policy.attention_kv_block,
            dense_sigma=policy.attention_dense_sigma,
            dense_boundary_blocks=policy.attention_dense_boundary_blocks,
            kv_dtype=policy.attention_kv_dtype,
        )
        tea = TeaCachePolicy(
            threshold=policy.teacache_threshold,
            start_step=policy.teacache_start_step,
            max_consecutive=policy.teacache_max_consecutive,
        )
        merge = TokenMergePolicy(
            ratio=policy.token_merge_ratio,
            start_step=policy.token_merge_start_step,
            boundary_blocks=policy.token_merge_boundary_blocks,
            motion_threshold=policy.token_merge_motion_threshold,
        )
    except (TypeError, ValueError) as exc:
        raise RequestError(str(exc)) from exc
    return {
        name: value
        for name, value, active in (
            ("attention_policy", attention, attention != AttentionPolicy()),
            ("teacache_policy", tea, tea.threshold > 0),
            ("token_merge_policy", merge, merge.ratio > 0),
        )
        if active
    }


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
    if not isinstance(request.loras, tuple) or any(
        not isinstance(entry, tuple)
        or len(entry) != 2
        or not isinstance(entry[0], Path)
        or type(entry[1]) not in (float, int)
        or not math.isfinite(entry[1])
        for entry in request.loras
    ):
        raise RequestError("Expected LoRA (Path, finite strength) pairs")
    if request.loras and request.denoiser not in _PRUNED_IMAGE_DENOISERS:
        raise UnsupportedConfiguration("Image LoRA requires pruned-bf16 or pruned-int8")
    if not isinstance(request.references, tuple) or not all(
        isinstance(path, Path) for path in request.references
    ):
        raise RequestError("Expected a tuple of reference paths")
    if request.references and request.reference_image is not None:
        raise RequestError("Supply either references or reference_image")
    if (
        request.denoiser in _PRUNED_IMAGE_DENOISERS
        and request.reference_image is not None
    ):
        request = replace(
            request, references=(request.reference_image,), reference_image=None
        )
    elif request.denoiser not in _PRUNED_IMAGE_DENOISERS and request.references:
        if len(request.references) != 1:
            raise UnsupportedConfiguration("GGUF editing supports one reference")
        request = replace(request, reference_image=request.references[0], references=())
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
    if request.denoiser in _PRUNED_IMAGE_DENOISERS:
        _image_policies(p)
        return _plan_pruned_bf16(request, p, b)
    if (
        p.attention_mode != "dense"
        or p.teacache_threshold > 0
        or p.token_merge_ratio > 0
    ):
        raise UnsupportedConfiguration(
            "Image sparsity requires pruned-bf16 or pruned-int8"
        )
    if b.host_budget_mib is not None:
        raise UnsupportedConfiguration(
            "host_budget_mib requires pruned-bf16 or pruned-int8"
        )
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


def _plan_pruned_bf16(
    request: RequestSpec, policy: ExecutionPolicy, budget: ResourceBudget
) -> ExecutionPlan:
    is_int8 = request.denoiser == "pruned-int8"
    label = "Pruned INT8" if is_int8 else "Pruned BF16"
    if request.output.suffix.lower() != ".png":
        raise UnsupportedConfiguration(f"{label} requires PNG output")
    if request.loras:
        from infeream.workflows.h3_image.bf16_request import validate_bf16_loras

        try:
            validate_bf16_loras(request.pack, request.loras, denoiser=request.denoiser)
        except OSError as exc:
            raise AssetError(str(exc)) from exc
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
    if request.references:
        from infeream.workflows.h3_image.bf16_edit import inspect_references

        try:
            inspect_references(
                request.references, request.output, request.width, request.height
            )
        except OSError as exc:
            raise AssetError(str(exc)) from exc
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
    if any(
        v is None
        for v in (
            budget.allocator_cap_mib,
            budget.pinned_budget_mib,
            budget.host_budget_mib,
        )
    ):
        raise RequestError(f"{label} requires allocator, pinned and host budgets")
    if (
        budget.gpu_budget_mib is not None
        or budget.gpu_margin_mib
        or budget.pinned_margin_mib
    ):
        raise UnsupportedConfiguration(
            f"Use explicit allocator, pinned and host budgets for {label.lower()}"
        )
    chunk = policy.chunk_mib
    if type(chunk) is not int or chunk < 1:
        raise RequestError(f"Supply a positive integer {label} staging chunk")
    from infeream.planning.loop import pinned_allocation_bytes

    if policy.dit_slots is None:
        if (
            is_int8
            and policy.host_buffers in (None, 2)
            and budget.allocator_cap_mib is not None
            and budget.allocator_cap_mib >= _INT8_TWO_SLOT_MIN_ALLOCATOR_CAP_MIB
            and budget.pinned_budget_mib is not None
            and (budget.pinned_budget_mib << 20)
            >= 3 * pinned_allocation_bytes(chunk << 20)
        ):
            slots = 2
        else:
            slots = 1
    else:
        slots = policy.dit_slots
    if type(slots) is not int or slots not in (1, 2):
        raise UnsupportedConfiguration(f"{label} dit_slots must be 1 or 2")
    if budget.pinned_budget_mib is None or (budget.pinned_budget_mib << 20) < (
        1 + slots
    ) * pinned_allocation_bytes(chunk << 20):
        raise StaticAdmissionError(
            "Pinned budget must hold the boundary and block staging chunks"
        )
    required = ExecutionPolicy(
        chunk_mib=chunk,
        dit_dtype="int8" if is_int8 else "bf16",
        dit_slots=slots,
        block_row_chunk=0,
        attention_query_rows=0,
        host_buffers=slots,
        packed_cache_mib=0,
        qwen_placement="projection",
        dit_partition="block",
    )
    required = replace(
        required, **{name: getattr(policy, name) for name in _IMAGE_SPARSITY_FIELDS}
    )
    # None denotes an unspecified optional policy field. Mandatory controls
    # must match even when a caller constructs an invalid dataclass dynamically.
    optional = (
        "dit_dtype",
        "dit_slots",
        "block_row_chunk",
        "attention_query_rows",
        "host_buffers",
        "packed_cache_mib",
        "qwen_placement",
        "dit_partition",
    )
    for field in fields(policy):
        value = getattr(policy, field.name)
        if field.name in optional and value is None:
            continue
        expected = getattr(required, field.name)
        if type(value) is not type(expected) or value != expected:
            raise UnsupportedConfiguration(
                f"Unsupported {label.lower()} policy field {field.name}"
            )
    return ExecutionPlan(request, policy, budget, required)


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
        from infeream.workflows.h3_image.probing.edit_worker import run_isolated_edit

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
    from infeream.workflows.h3_image.probing.auto_plan import run_auto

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
        from infeream.workflows.h3_image.probing.single_worker import advise_and_render

        return advise_and_render(render, *controls)
    from infeream.workflows.h3_image.probing.recommended import run_recommended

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
        k: v
        for k, v in asdict(r).items()
        if k not in ("references", "loras") and (v is not None or k == "diagnostics")
    } | options(p)
    try:
        if r.denoiser in _PRUNED_IMAGE_DENOISERS:
            from infeream.workflows.h3_image.bf16_request import run_bf16_request

            assert type(b.allocator_cap_mib) is int and type(b.pinned_budget_mib) is int
            assert type(b.host_budget_mib) is int and type(p.chunk_mib) is int
            assert p.dit_slots is not None
            report = run_bf16_request(
                r.pack,
                r.prompt,
                r.output,
                width=r.width,
                height=r.height,
                seed=r.seed,
                chunk_mib=p.chunk_mib,
                dit_slots=p.dit_slots,
                allocator_cap_mib=b.allocator_cap_mib,
                pinned_budget_mib=b.pinned_budget_mib,
                host_budget_mib=b.host_budget_mib,
                diagnostics=r.diagnostics,
                references=r.references,
                loras=r.loras,
                denoiser=r.denoiser,
                **_image_policies(p),
            )
            code = 0
        elif p.mode == "auto":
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


def _video_schedule(request: VideoRequest) -> tuple[float, ...]:
    if not isinstance(request, VideoRequest) or not all(
        isinstance(path, Path) for path in (request.checkpoint, request.output_dir)
    ):
        raise RequestError("Expected VideoRequest with pathlib.Path paths")
    for paths in (request.reference_images, request.reference_videos):
        if not isinstance(paths, tuple) or not all(
            isinstance(path, Path) for path in paths
        ):
            raise RequestError(
                "Expected reference images and videos as tuples of pathlib.Path"
            )
    if not isinstance(request.loras, tuple) or any(
        not isinstance(entry, tuple)
        or len(entry) != 2
        or not isinstance(entry[0], Path)
        or type(entry[1]) not in (float, int)
        or not -math.inf < entry[1] < math.inf
        for entry in request.loras
    ):
        raise RequestError("Expected LoRA (Path, finite strength) pairs")
    for path in (request.audio_vae_checkpoint, request.output_wav, request.output_mp4):
        if path is not None and not isinstance(path, Path):
            raise RequestError("Expected pathlib.Path for audio VAE, WAV and MP4 paths")
    if request.output_wav is not None and request.audio_vae_checkpoint is None:
        raise RequestError("--output-wav requires --audio-vae-checkpoint")
    if request.preview_gif is not None and not isinstance(request.preview_gif, Path):
        raise RequestError("Expected a pathlib.Path GIF preview destination")
    if request.vae_checkpoint is not None and not isinstance(
        request.vae_checkpoint, Path
    ):
        raise RequestError("Expected a pathlib.Path video VAE checkpoint")
    if request.prompt is not None:
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise RequestError("Expected a nonempty prompt")
        if request.text_encoder_pack is None:
            raise RequestError("--prompt requires --text-encoder-pack")
    if request.text_encoder_pack is not None and not isinstance(
        request.text_encoder_pack, Path
    ):
        raise RequestError("Expected a pathlib.Path text encoder pack")
    for name, path in (
        ("keyframe", request.keyframe),
        ("last-keyframe", request.last_keyframe),
    ):
        if path is not None:
            if not isinstance(path, Path):
                raise RequestError(f"Expected a pathlib.Path {name}")
            if request.vae_checkpoint is None and not (
                request.reference_images or request.reference_videos
            ):
                raise RequestError(f"--{name} requires --vae-checkpoint")
    if (
        request.frames == 1
        and request.keyframe is not None
        and request.last_keyframe is not None
    ):
        raise RequestError("First and last keyframes require more than one frame")
    if request.vae_streaming and request.vae_checkpoint is None:
        raise RequestError("--vae-streaming requires --vae-checkpoint")
    if request.vae_device not in ("cpu", "cuda") or request.vae_dtype not in (
        "fp32",
        "fp16",
        "bf16",
    ):
        raise UnsupportedConfiguration("Invalid video VAE device or dtype")
    if request.vae_checkpoint is None and (
        request.vae_device != "cpu" or request.vae_dtype != "fp32"
    ):
        raise UnsupportedConfiguration(
            "Custom VAE device or dtype requires --vae-checkpoint"
        )
    if request.device not in ("cpu", "cuda") or request.dtype not in (
        "float32",
        "float16",
        "bfloat16",
    ):
        raise UnsupportedConfiguration("Invalid video device or dtype")
    if request.device == "cuda" and request.dtype == "float32":
        raise UnsupportedConfiguration(
            "CUDA Flash Attention requires bfloat16 or float16"
        )
    if any(type(n) is not int or n < 1 for n in (request.steps, request.max_bytes)):
        raise RequestError("Expected positive integer steps and max_bytes")
    if (
        type(request.text_tokens) is not int
        or request.text_tokens < 0
        or (request.audio_tokens is not None and type(request.audio_tokens) is not int)
    ):
        raise RequestError("Expected nonnegative integer token counts")
    if type(request.seed) is not int or not -(1 << 63) <= request.seed < 1 << 64:
        raise RequestError("Invalid video seed")
    shift = request.sigma_shift
    if type(shift) not in (float, int) or not 0 < shift < math.inf:
        raise RequestError("Expected a positive finite sigma_shift")

    from infeream.workflows.h3_video.flow import flow_sigmas

    return flow_sigmas(request.steps, shift)


def _prepare_video(request: VideoRequest) -> tuple[VideoPlan, "SyntheticVideo"]:
    from infeream.workflows.h3_video.request import (
        AttentionPolicy,
        TeaCachePolicy,
        VideoBudget,
        VideoRequestSpec,
        prepare_synthetic_video,
    )
    from infeream.workflows.h3_video.token_merge import TokenMergePolicy

    sigmas = _video_schedule(request)
    outputs = [
        p.resolve() for p in (request.output_wav, request.output_mp4) if p is not None
    ]
    if outputs:
        protected = {
            p.resolve()
            for p in (
                request.checkpoint,
                request.vae_checkpoint,
                request.audio_vae_checkpoint,
                request.preview_gif,
                request.output_dir,
                request.keyframe,
                request.last_keyframe,
                *request.reference_images,
                *request.reference_videos,
                *(path for path, _ in request.loras),
            )
            if p is not None
        }
        if (
            len(set(outputs)) != len(outputs)
            or protected.intersection(outputs)
            or any(
                p.parent == request.output_dir.resolve() and p.match("frame_*.png")
                for p in outputs
            )
        ):
            raise RequestError(
                "WAV and MP4 destinations must be distinct from other files"
            )
    try:
        merge = TokenMergePolicy(
            ratio=request.token_merge_ratio,
            start_step=request.token_merge_start_step,
            boundary_blocks=request.token_merge_boundary_blocks,
            motion_threshold=request.token_merge_motion_threshold,
        )
        tea = TeaCachePolicy(
            threshold=request.teacache_threshold,
            start_step=request.teacache_start_step,
            max_consecutive=request.teacache_max_consecutive,
        )
        policy = AttentionPolicy(
            mode=request.attention_mode,
            keep_ratio=request.attention_keep_ratio,
            q_block=request.attention_q_block,
            kv_block=request.attention_kv_block,
            dense_sigma=request.attention_dense_sigma,
            dense_boundary_blocks=request.attention_dense_boundary_blocks,
            kv_dtype=request.attention_kv_dtype,
        )
    except (TypeError, ValueError) as exc:
        raise RequestError(str(exc)) from exc
    try:
        spec = VideoRequestSpec(
            request.checkpoint,
            request.output_dir,
            request.width,
            request.height,
            request.frames,
            sigmas,
            request.device,
            vae_checkpoint=request.vae_checkpoint,
            prompt=request.prompt,
            text_encoder_pack=request.text_encoder_pack,
            keyframe=request.keyframe,
            last_keyframe=request.last_keyframe,
            reference_images=request.reference_images,
            reference_videos=request.reference_videos,
            vae_device=request.vae_device,
            vae_dtype=request.vae_dtype,
            vae_streaming=request.vae_streaming,
            preview_gif=request.preview_gif,
            audio_vae_checkpoint=request.audio_vae_checkpoint,
            output_wav=request.output_wav,
            output_mp4=request.output_mp4,
            sigma_shift=request.sigma_shift,
            loras=request.loras,
            attention_policy=policy,
            teacache_policy=tea,
            token_merge_policy=merge,
            profile_ring=request.profile_ring,
            host_weight_slots=request.host_weight_slots,
        )
        prepared = prepare_synthetic_video(
            spec,
            VideoBudget(
                request.max_bytes,
                device_bytes=request.device_bytes,
                pinned_bytes=request.pinned_bytes,
                host_bytes=request.host_bytes,
            ),
            dtype=request.dtype,
            precision=request.precision,
            text_tokens=request.text_tokens,
            audio_tokens=request.audio_tokens,
        )
    except MemoryError as exc:
        raise StaticAdmissionError(str(exc)) from exc
    except OSError as exc:
        raise AssetError(str(exc)) from exc
    except ValueError as exc:
        raise RequestError(str(exc)) from exc
    estimate = prepared.estimate
    plan = VideoPlan(
        request,
        sigmas,
        2 * prepared.shapes.latents.audio.size(-1),
        estimate.tokens,
        estimate.sampling_bytes,
        estimate.decode_bytes,
        estimate.conditioning_bytes,
        envelopes=tuple(
            VideoPhaseEnvelope(
                phase=row.phase,
                device_bytes=row.device_bytes,
                pinned_bytes=row.pinned_bytes,
                host_bytes=row.host_bytes,
            )
            for row in estimate.admission.envelopes
        )
        if estimate.admission is not None
        else (),
        resident_vram_blocks=estimate.resident_vram_blocks,
        resident_host_blocks=estimate.resident_host_blocks,
        resident_pinned_host_blocks=estimate.resident_pinned_host_blocks,
        resident_pageable_host_blocks=estimate.resident_pageable_host_blocks,
        resident_attention_bytes=estimate.resident_attention_bytes,
        persistent_weight_reader=estimate.persistent_weight_reader,
        resident_max_heads=estimate.resident_max_heads,
        scheduling_policy=estimate.scheduling_policy,
        schedule_model_version=estimate.schedule_model_version,
        peak_phase=estimate.admission.peak_phase
        if estimate.admission is not None
        else None,
    )
    return plan, prepared


def plan_video(request: VideoRequest) -> VideoPlan:
    """Validate checkpoint headers and exact audiovisual grid on CPU."""
    from infeream.workflows.stage_metrics import StageRecorder

    recorder = StageRecorder()
    plan, _ = _prepare_video(request)
    recorder.finish("planning")
    return replace(plan, planning_metrics=recorder.phases["planning"])


def execute_video(plan: VideoPlan) -> VideoResult:
    """Revalidate and publish RGB PNGs and optional GIF, WAV and MP4 files.

    CUDA resets process peak stats on the current device.
    """
    import torch

    from infeream.workflows.stage_metrics import StageRecorder

    if not isinstance(plan, VideoPlan):
        raise RequestError("Expected a VideoPlan")
    r = plan.request
    recorder = StageRecorder()
    current, prepared = _prepare_video(r)
    if current != plan:
        raise RequestError("Video plan changed since admission")
    uses_cuda = "cuda" in (r.device, r.vae_device)
    if uses_cuda and not torch.cuda.is_available():
        raise UnsupportedConfiguration("CUDA unavailable")
    before = peak = after = None
    try:
        if uses_cuda:
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        recorder.cuda = uses_cuda
        recorder.finish("revalidation_and_setup")
        result = prepared.run(r.seed)
        teardown = StageRecorder(uses_cuda)
        del prepared
        if uses_cuda:
            torch.cuda.synchronize()
            after = torch.cuda.memory_allocated()
        teardown.finish("teardown")
    except (MemoryError, torch.OutOfMemoryError) as exc:
        raise ResourceExhaustedError(str(exc)) from exc
    except OSError as exc:
        raise AssetError(str(exc)) from exc
    except RuntimeError as exc:
        raise ExecutionFailure(str(exc)) from exc
    except ValueError as exc:
        if "finite" in str(exc).lower():
            raise NumericalValidationFailure(str(exc)) from exc
        raise RequestError(str(exc)) from exc
    stages = {
        "planning": plan.planning_metrics,
        **recorder.phases,
        **result.stages,
        **teardown.phases,
    }

    def total(key: str) -> int | None:
        if any(key not in row for row in stages.values()):
            return None
        return sum(int(row[key]) for row in stages.values())

    def maximum(key: str) -> int | None:
        return max(
            (int(row[key]) for row in stages.values() if key in row), default=None
        )

    peak = maximum("peak_allocated_bytes")
    return VideoResult(
        plan,
        result.phase_seconds,
        result.block_visits,
        result.frame_sha256s,
        before,
        peak,
        after,
        audio_latent_shape=result.audio_latent_shape,
        audio_latent_rms=result.audio_latent_rms,
        audio_wav_sha256=result.audio_wav_sha256,
        stages=stages,
        sampler_stats=result.sampler_stats,
        cuda_peak_reserved_bytes=maximum("peak_reserved_bytes"),
        process_rss_high_water_bytes=maximum("process_rss_high_water_bytes"),
        process_storage_read_bytes=total("read_bytes"),
        process_rchar=total("rchar"),
    )
