"""Product profiles and CPU capability assessment through the Application planner."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from infeream.adapters.h3.geometry import validate_target_dimensions
from infeream.application.contracts import (
    AssetError,
    ExecutionPlan,
    ExecutionPolicy,
    RequestSpec,
    ResourceBudget,
    StaticAdmissionError,
)
from infeream.application.qualification import qualification_gaps
from infeream.application.service import plan, reference_dimensions
from infeream.workflows.h3_image.edit_policy import FC1Precision
from infeream.workflows.h3_image.resource_geometry import (
    GeometryEstimate,
    estimate_geometry,
)


def product_profile(
    request: RequestSpec,
    *,
    fc1_precision: FC1Precision = "fp32_highest",
    decoder: str = "native",
    device: str = "cuda",
) -> tuple[ExecutionPolicy, ResourceBudget]:
    """Select the standard CLI profile for an exact or megapixel-resolved request."""
    validate_target_dimensions(request.width, request.height)
    if request.denoiser in ("pruned-bf16", "pruned-int8"):
        return ExecutionPolicy(
            device=device,
            decoder=decoder,
            fc1_precision=fc1_precision,
            dit_dtype="int8" if request.denoiser == "pruned-int8" else None,
        ), ResourceBudget(
            allocator_cap_mib=3584, pinned_budget_mib=24, host_budget_mib=7168
        )
    if len(request.references) == 1 and request.reference_image is None:
        request = replace(request, reference_image=request.references[0], references=())
    small = (request.width, request.height) == (512, 512)
    edit = request.reference_image is not None
    policy = ExecutionPolicy(
        device=device,
        decoder=decoder,
        fc1_precision=fc1_precision,
        dit_dtype="fp32" if edit else "bf16",
        block_row_chunk=256 if edit else 512,
        attention_query_rows=0 if edit else 4096,
        dit_partition="block" if edit else "attention-ffn",
        qwen_placement="projection",
    )
    if edit and request.denoiser == "q8":
        source, canvas = reference_dimensions(request)
        cap = estimate_geometry(
            request.width,
            request.height,
            request.prompt,
            reference_canvas=canvas,
            source_size=source,
            denoiser=request.denoiser,
            decoder=decoder,
        ).recommended_cap_mib
    elif edit:
        cap = 5120 if small and fc1_precision == "tf32_first_five" else 6144
    else:
        cap = 2048 if small else 4096
    return policy, ResourceBudget(allocator_cap_mib=cap)


@dataclass(frozen=True)
class CapabilityAssessment:
    supported: bool
    qualified: bool
    admission: Literal["eligible", "rejected", "not_evaluated"]
    device_availability: Literal["not_evaluated"]
    native_allocator: Literal["not_evaluated"]
    reasons: tuple[str, ...]
    missing_qualification: tuple[str, ...]
    qualification_receipt: str | None
    selected_profile: ExecutionPolicy | None
    budget: ResourceBudget
    geometry: GeometryEstimate | None


def assess_plan(
    selected: ExecutionPlan,
    *,
    device_profile: str | None = None,
    qualification_receipt: Path | None = None,
) -> CapabilityAssessment:
    """Match trusted qualification receipts exactly. Device availability is checked at execution."""
    policy = selected.selected_policy
    receipt = None
    missing = ("No reviewed numerical qualification receipt supplied.",)
    if qualification_receipt is not None:
        if not device_profile:
            raise ValueError("A reviewed receipt requires a device profile")
        missing = qualification_gaps(qualification_receipt, selected, device_profile)
        if not missing:
            receipt = str(qualification_receipt)
    return CapabilityAssessment(
        True,
        bool(receipt),
        "eligible"
        if selected.geometry_estimate and selected.budget.allocator_cap_mib
        else "not_evaluated",
        "not_evaluated",
        "not_evaluated",
        (),
        missing,
        receipt,
        policy,
        selected.budget,
        selected.geometry_estimate,
    )


def resolve_capability(
    request: RequestSpec,
    policy: ExecutionPolicy | None = None,
    budget: ResourceBudget | None = None,
    *,
    precision: str | None = None,
    decoder: str | None = None,
    device: str | None = None,
    device_profile: str | None = None,
    qualification_receipt: Path | None = None,
) -> CapabilityAssessment:
    """Assess an exact request. With no policy, select the product profile used by the CLI."""
    try:
        if policy is not None and any((precision, decoder, device)):
            raise ValueError("Choose an explicit policy or product profile dimensions")
        if policy is None:
            edit = request.denoiser not in ("pruned-bf16", "pruned-int8") and (
                request.reference_image is not None or bool(request.references)
            )
            allowed_precisions = (
                ("fp32_highest", "tf32_first_five")
                if edit
                else (("int8",) if request.denoiser == "pruned-int8" else ("bf16",))
            )
            if precision is not None and precision not in allowed_precisions:
                raise ValueError(
                    "Precision is unavailable in this task's product profile"
                )
            policy, default_budget = product_profile(
                request,
                fc1_precision="tf32_first_five"
                if precision == "tf32_first_five"
                else "fp32_highest",
                decoder=decoder or "native",
                device=device or "cuda",
            )
            budget = default_budget if budget is None else budget
        selected = plan(request, policy, budget)
    except (ValueError, AssetError) as exc:
        resource = isinstance(exc, StaticAdmissionError)
        return CapabilityAssessment(
            resource,
            False,
            "rejected" if resource else "not_evaluated",
            "not_evaluated",
            "not_evaluated",
            (str(exc),),
            ("No matching qualification assessed.",),
            None,
            policy,
            budget or ResourceBudget(),
            exc.geometry if isinstance(exc, StaticAdmissionError) else None,
        )
    return assess_plan(
        selected,
        device_profile=device_profile,
        qualification_receipt=qualification_receipt,
    )
