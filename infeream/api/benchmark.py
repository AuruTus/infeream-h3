"""Measure one complete product request from the same manifest used by the CLI."""

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Optional, TypedDict, Union

from infeream.api import ExecutionPlan, RunResult, execute, load_config, plan

PolicyMapping = dict[str, Union[str, int, None, list[str]]]


class PolicyEvidence(TypedDict):
    resolved_policy: Optional[PolicyMapping]
    executed_policy: Optional[PolicyMapping]


def policy_evidence(
    execution_plan: ExecutionPlan, result: Optional[RunResult]
) -> PolicyEvidence:
    """Preserve selection at its own boundary and only observed worker controls on dispatch."""
    resolved = (
        asdict(execution_plan.selected_policy)
        if execution_plan.selected_policy
        else None
    )
    if resolved is not None:
        resolved["calibration_reports"] = [
            str(path) for path in resolved["calibration_reports"]
        ]
    if result and resolved is None:
        report = result.report
        if execution_plan.policy.mode == "recommended":
            resolved = (report.get("recommendation") or {}).get("recommended_policy")
        elif execution_plan.policy.mode == "auto" and report.get("selection"):
            # Auto selects retained bytes at runtime and can reduce them on fallback.
            resolved = {"packed_cache_mib": report["selection"]["packed_cache_mib"]}
    return {
        "resolved_policy": resolved,
        "executed_policy": result.observed_policy or None if result else None,
    }


@dataclass(frozen=True)
class BenchmarkReceipt:
    planning_seconds: float
    execution_seconds: Optional[float]
    total_seconds: float
    result: Optional[RunResult]
    policies: PolicyEvidence


def run_benchmark(config: Path, *, dry_run: bool = False) -> BenchmarkReceipt:
    """Measure load/plan and execution separately. Dry runs only measure planning."""
    start = perf_counter()
    request = plan(*load_config(config))
    planned = perf_counter()
    if dry_run:
        return BenchmarkReceipt(
            planned - start, None, planned - start, None, policy_evidence(request, None)
        )
    result = execute(request)
    end = perf_counter()
    return BenchmarkReceipt(
        planned - start,
        end - planned,
        end - start,
        result,
        policy_evidence(request, result),
    )
