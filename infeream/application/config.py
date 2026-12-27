"""Version 1 TOML request loader. Paths are relative to the configuration."""

import tomllib
from dataclasses import fields
from pathlib import Path

from infeream.application.contracts import (
    ExecutionPolicy,
    RequestError,
    RequestSpec,
    ResourceBudget,
)


def load_config(path: Path) -> tuple[RequestSpec, ExecutionPolicy, ResourceBudget]:
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        if type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError("Expected version = 1")
        if set(data) - {"version", "request", "policy", "budget"}:
            raise ValueError("Unknown configuration section")

        def table(key, cls):
            values = data.get(key, {})
            if not isinstance(values, dict):
                raise TypeError(f"{key} must be a table")
            unknown = set(values) - {f.name for f in fields(cls)}
            if unknown:
                raise ValueError(f"Unknown {key} fields: {', '.join(sorted(unknown))}")
            return dict(values)

        request = table("request", RequestSpec)
        for k in ("pack", "output", "reference_image", "diagnostics"):
            if k in request:
                request[k] = path.absolute().parent / request[k]
        if "references" in request:
            if not isinstance(request["references"], list):
                raise ValueError("Expected an array of reference paths")
            request["references"] = tuple(
                path.absolute().parent / item for item in request["references"]
            )
        policy = table("policy", ExecutionPolicy)
        if "calibration_reports" in policy:
            reports = policy["calibration_reports"]
            if not isinstance(reports, list):
                raise ValueError("Expected an array of calibration reports")
            policy["calibration_reports"] = tuple(
                path.absolute().parent / item for item in reports
            )
        return (
            RequestSpec(**request),
            ExecutionPolicy(**policy),
            ResourceBudget(**table("budget", ResourceBudget)),
        )
    except (OSError, ValueError, TypeError) as exc:
        raise RequestError(f"{path}: {exc}") from exc
