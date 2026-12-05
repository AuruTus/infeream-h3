"""Public API for validating, planning and executing H3 requests."""

from typing import TYPE_CHECKING

from infeream.application.config import load_config
from infeream.application.contracts import (
    AdmissionRejected,
    ArtifactPublicationFailure,
    AssetError,
    ExecutionError,
    ExecutionFailure,
    ExecutionPlan,
    ExecutionPolicy,
    InvalidRequest,
    NumericalValidationFailure,
    PhaseMeasurement,
    PlanAssessment,
    RequestError,
    RequestSpec,
    ResourceBudget,
    ResourceExhausted,
    ResourceExhaustedError,
    RunEvidence,
    RunMeasurements,
    RunResult,
    UnsupportedConfiguration,
)
from infeream.application.service import execute, plan
from infeream.application.service import legacy_request as run_request

if TYPE_CHECKING:
    from infeream.workflows.h3_image.session import Q4ImageSession


def __getattr__(name: str) -> type["Q4ImageSession"]:
    if name == "Q4ImageSession":
        from infeream.workflows.h3_image.session import Q4ImageSession

        return Q4ImageSession
    raise AttributeError(name)


__all__ = [
    "AdmissionRejected",
    "ArtifactPublicationFailure",
    "AssetError",
    "ExecutionError",
    "ExecutionFailure",
    "ExecutionPlan",
    "ExecutionPolicy",
    "InvalidRequest",
    "NumericalValidationFailure",
    "PhaseMeasurement",
    "PlanAssessment",
    "Q4ImageSession",
    "RequestError",
    "RequestSpec",
    "ResourceBudget",
    "ResourceExhausted",
    "ResourceExhaustedError",
    "RunEvidence",
    "RunMeasurements",
    "RunResult",
    "UnsupportedConfiguration",
    "execute",
    "load_config",
    "plan",
    "run_request",
]
