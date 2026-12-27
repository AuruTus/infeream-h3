"""Run a same-shape recommendation and a capped render in separate CUDA processes."""

import json
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from time import monotonic
from typing import Union

from infeream.planning.allocator_evidence import unused_native_counters
from infeream.planning.q4_admission import POLICY_FIELDS, measured_policy_fields
from infeream.planning.q4_calibration import (
    MIB,
    local_pack_identity,
    pinned_peaks,
    runtime_digest,
)
from infeream.workflows.h3_image.artifacts import (
    _stage_request_files,
    decoded_rgb,
    validate_output_format,
)


def _worker(options: dict, reports=(), *, module=None, expandable=False):
    # Keep a source checkout or --target wheel ahead of any other installation
    # and suppress Python's implicit import from the caller's working directory.
    package_root = Path(__file__).resolve().parents[4]
    entries = [
        str(package_root),
        *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep)),
    ]
    entry = (
        ["-m", module]
        if module
        else ["-c", "from infeream.cli.commands.q4 import main; main()"]
    )
    argv = [sys.executable, "-P", *entry]
    for key, value in options.items():
        if value is not None:
            flag = "--" + key.replace("_", "-")
            argv.append(flag if value is True else f"{flag}={value}")
    argv.extend(f"--calibration-report={path}" for path in reports)
    env = os.environ | {"PYTHONPATH": os.pathsep.join(entries)}
    if expandable:
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        env.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    proc = subprocess.run(
        argv,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    status = proc.returncode if proc.returncode in (0, 1, 2, 3, 4) else 4
    try:
        data = json.loads(proc.stdout)
        if not isinstance(data, dict):
            raise TypeError("Expected a report object")
    except (TypeError, ValueError):
        return status or 4, {
            "worker_returncode": proc.returncode,
            "error": "Worker returned no JSON report",
            "stderr": proc.stderr,
        }
    if status:
        data["worker_returncode"] = proc.returncode
        if proc.stderr:
            data["worker_stderr"] = proc.stderr
    return status, data


def _check_render(row, policy, target, cap, pin_limit):
    for key in (
        "prompt",
        "seed",
        "width",
        "height",
        "execution",
        "unpack",
        "dit_dtype",
        "token_ids",
        "gpu",
        "torch",
        "gguf",
    ):
        if key not in row or row[key] != target[key]:
            raise ValueError(f"Render differs from recommended target in {key}")
    if row.get("denoiser", "q4") != target.get("denoiser", "q4"):
        raise ValueError("Render differs from recommended denoiser")
    expected_chunk = (
        policy["chunk_mib"] if target["chunk_mib"] == "auto" else target["chunk_mib"]
    )
    if type(row.get("chunk_mib")) is not int or row["chunk_mib"] != expected_chunk:
        raise ValueError("Render differs from recommended staging chunk")
    for key in POLICY_FIELDS:
        actual = (
            row["packed_cache"]["max_bytes"] if key == "packed_cache_mib" else row[key]
        )
        expected = policy[key] * MIB if key == "packed_cache_mib" else policy[key]
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"Render differs from recommended policy in {key}")
    if row["render_identity"] != _identity(target):
        raise ValueError("Capped worker used a different pack or runtime")
    limit = row["allocator_limit"]
    peak = row["request_peak_reserved_bytes"]
    if (
        limit["outcome"] != "completed"
        or limit["backend"] != "native"
        or limit["startup_configuration"] != ""
        or limit["device_uuid"] != target["calibration_environment"]["device_uuid"]
        or limit["device_total_bytes"]
        != target["calibration_environment"]["device_total_bytes"]
        or limit["requested_mib"] != cap
        or limit["request_peak_reserved_bytes"] != peak
        or not 0 < peak <= cap * MIB
    ):
        raise ValueError("Unverified ordinary native allocator cap")
    _, pool = pinned_peaks(row)
    if pool > pin_limit * MIB:
        raise ValueError("Observed pinned-pool reservation plus margin exceeds budget")


def _identity(target):
    return {
        "pack_path": target["pack_path"],
        "pack_stat_sha256": target["calibration_environment"]["pack_stat_sha256"],
        "runtime_sha256": target["runtime_sha256"],
    }


def _verify_local_identity(pack, target):
    observed = {
        "pack_path": str(pack),
        "pack_stat_sha256": local_pack_identity(pack, target.get("denoiser", "q4")),
        "runtime_sha256": runtime_digest(),
    }
    if observed != _identity(target):
        raise ValueError("Pack or runtime changed since recommendation")


def _check_advice(common, advice, entry=None):
    policy = advice["recommended_policy"]
    if (
        advice["mode"] != "same_shape_recommendation"
        or not isinstance(policy, dict)
        or set(policy) != set(measured_policy_fields(common["chunk_mib"]))
        or (
            "chunk_mib" in policy
            and (type(policy["chunk_mib"]) is not int or policy["chunk_mib"] <= 0)
        )
        or advice["source_calibration"]["selected"] != policy
    ):
        raise ValueError("Advisory worker returned no complete selected policy")
    target = advice["target_request"]
    _verify_local_identity(common["pack"], target)
    if entry is not None:
        env = target["calibration_environment"]
        if (
            entry["backend"] != "native"
            or entry["startup_configuration"]
            or entry["native_allocator_fraction"] != 1.0
            or entry["device_name"] != target["gpu"]
            or any(
                entry[k] != env[k]
                for k in (
                    "device_uuid",
                    "device_total_bytes",
                    "native_allocator_fraction",
                )
            )
        ):
            raise ValueError(
                "Allocator entry witness differs from source-matching environment"
            )
    if common.get("denoiser", "q4") != target.get("denoiser", "q4") or any(
        target[k] != v
        for k, v in common.items()
        if k not in (*POLICY_FIELDS, "pack", "denoiser")
    ):
        raise ValueError("Advisory worker returned a different target")
    if any(policy[k] != common[k] for k in POLICY_FIELDS if k in common):
        raise ValueError("Advisory worker ignored an explicit policy constraint")
    return policy, target


def run_recommended(
    arguments: dict,
    paths: Iterable[Union[str, Path]],
    anchor: str,
    gpu: int,
    pinned: int,
    gpu_margin: int,
    pinned_margin: int,
    *,
    single_worker: bool = False,
) -> tuple[int, dict]:
    started = monotonic()
    cap = gpu - gpu_margin
    pin_limit = pinned - pinned_margin
    if min(cap, pin_limit) <= 0 or min(gpu_margin, pinned_margin) < 0:
        raise ValueError("Require positive effective budgets and nonnegative margins")
    validate_output_format(arguments["output"])
    common = {k: v for k, v in arguments.items() if k not in ("output", "diagnostics")}
    common["pack"] = Path(common["pack"]).resolve()
    advice_start = monotonic()
    budget_options = {
        "reference_rgb_sha256": anchor,
        "gpu_budget_mib": gpu,
        "pinned_budget_mib": pinned,
        "gpu_margin_mib": gpu_margin,
        "pinned_margin_mib": pinned_margin,
    }
    if single_worker:
        with _stage_request_files(arguments["output"], None) as (image, _, publish):
            status, result = _worker(
                common
                | budget_options
                | {"run_recommended_single_worker": True, "output": image},
                paths,
                module="infeream.workflows.h3_image.single_worker",
            )
            result["combined_process_wall_seconds"] = monotonic() - started
            if status:
                return status, result
            try:
                entry = result["allocator_entry"]
                policy, target = _check_advice(common, result["recommendation"], entry)
                unused_native_counters(entry["native_counters"], exact=True)
                unused_native_counters(result["pre_render_native_counters"], exact=True)
                _check_render(result["render"], policy, target, cap, pin_limit)
                digest = decoded_rgb(image, (arguments["width"], arguments["height"]))
                _verify_local_identity(common["pack"], target)
                publish()
            except (KeyError, TypeError, OSError, ValueError) as exc:
                return 4, result | {"outcome": "render_failed", "error": str(exc)}
            return 0, result | {
                "outcome": "published",
                "target_rgb_sha256": digest,
                "total_wall_seconds": monotonic() - started,
            }
    status, advice = _worker(common | budget_options | {"recommend_only": True}, paths)
    result = {
        "outcome": "recommendation_failed",
        "recommendation": advice,
        "advice_process_wall_seconds": monotonic() - advice_start,
    }
    if status:
        return status, result
    try:
        policy, target = _check_advice(common, advice)
        result["outcome"] = "render_failed"
        with _stage_request_files(arguments["output"], None) as (image, _, publish):
            render_start = monotonic()
            status, row = _worker(
                common | policy | {"output": image, "allocator_cap_mib": cap}
            )
            result["render_process_wall_seconds"] = monotonic() - render_start
            result["render"] = row
            if status:
                return status, result
            _check_render(row, policy, target, cap, pin_limit)
            digest = decoded_rgb(image, (arguments["width"], arguments["height"]))
            _verify_local_identity(common["pack"], target)
            publish()
            result.update(outcome="published", target_rgb_sha256=digest)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        result["error"] = str(exc)
        return 4, result
    result["total_wall_seconds"] = monotonic() - started
    return 0, result
