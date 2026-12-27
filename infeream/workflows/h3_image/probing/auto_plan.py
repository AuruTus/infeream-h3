"""Select a packed-residency policy and supervise fresh, capped H3 image workers."""

import json
import os
import re
from pathlib import Path
from time import monotonic
from typing import Optional

from infeream.planning.allocator_evidence import check_limit
from infeream.planning.q4_auto import (
    FIXED_POLICY,
    budget_mib,
    failed_cache_policies,
    lookup_observation,
    observed_base_bytes,
    record_oom,
    save_observation,
)
from infeream.planning.q4_calibration import MIB, local_pack_identity, runtime_digest
from infeream.workflows.h3_image import _validate_request
from infeream.workflows.h3_image.artifacts import (
    _stage_request_files,
    decoded_rgb,
    validate_output_format,
)
from infeream.workflows.h3_image.probing.recommended import _worker


def _snapshot(snapshot, ceiling):
    key = snapshot["identity"]
    cap = budget_mib(snapshot["free_bytes"], snapshot["total_bytes"], ceiling)
    if not (
        cap > 0
        and cap == snapshot["cap_mib"]
        and snapshot["total_bytes"] == key["device_total_bytes"]
        and snapshot["token_count"] == key["token_count"]
    ):
        raise ValueError("Probe capacity or token geometry differs from its identity")
    return key, cap


def _local_identity(request, key):
    pack = Path(request["pack"])
    if any(key[k] != request[k] for k in ("width", "height", "denoiser")) or (
        key["runtime_sha256"] != runtime_digest()
        or key["pack_path"] != str(pack)
        or key["pack_stat_sha256"] != local_pack_identity(pack, request["denoiser"])
    ):
        raise ValueError("Pack, runtime or shape differs from planning")


def _check_attempt(attempt, plan, status):
    key = plan["identity"]
    if attempt.get("identity") != key or attempt["stage"] != "render":
        raise ValueError("Render worker could not verify its planning identity")
    cap = budget_mib(attempt["free_bytes"], key["device_total_bytes"], plan["cap_mib"])
    if cap != attempt["cap_mib"] or not 0 < cap <= plan["cap_mib"]:
        raise ValueError("Unexpected render cap")
    cache = attempt["packed_cache_mib"]
    reduced = (
        plan["packed_cache_mib"] > 0
        and cap < plan["cap_mib"]
        and (plan["peak_bytes"] is None or plan["peak_bytes"] > cap * MIB)
    )
    if (
        attempt["headroom_fallback"] is not reduced
        or type(cache) is not int
        or cache != (0 if reduced else plan["packed_cache_mib"])
    ):
        raise ValueError("Render cache differs from the selected policy")
    row = attempt["render"]
    limit = row["allocator_limit"]
    total = key["device_total_bytes"]
    if (
        limit["requested_mib"] != cap
        or limit["backend"] != "native"
        or limit["device_total_bytes"] != total
        or limit["device_uuid"] != key["device_uuid"]
        or limit["startup_configuration"] != "expandable_segments:True"
        or any(
            not abs(limit[k] * total - cap * MIB) < 1
            for k in ("installed_fraction", "observed_fraction")
        )
        or limit["reasons"] != []
    ):
        raise ValueError(
            "Render allocator receipt did not verify its native expandable cap"
        )
    request = plan["request"]
    if status == 3 and limit["outcome"] == "cuda_oom":
        seg = limit["segment_evidence"]
        if not (
            seg["expandable_active_segments"] > 0
            or (
                seg["segments"] == 0
                and seg["mapped_bytes"] == 0
                and limit["reserved_bytes_at_return_or_after_error"] == 0
            )
        ):
            raise ValueError("Unverified native OOM mapping evidence")
        options = (
            request
            | FIXED_POLICY
            | {"output": plan["output"], "diagnostics": None, "packed_cache_mib": cache}
        )
        if (
            not row.get("error")
            or type(limit["ooms"]) is not int
            or limit["ooms"] < 1
            or row.get("requested_options") != options
        ):
            raise ValueError("OOM receipt does not match the attempted policy")
        return
    if status or limit["outcome"] != "completed" or limit["ooms"] != 0:
        raise ValueError(row.get("error") or "Capped render did not complete")
    check_limit(row, cap, "expandable", key)
    expected = {k: v for k, v in request.items() if k != "pack"} | FIXED_POLICY
    if any(type(row.get(k)) is not type(v) or row[k] != v for k, v in expected.items()):
        raise ValueError("Render report differs from the requested policy or target")
    if (
        row.get("packed_cache", {}).get("max_bytes") != cache * MIB
        or row["render_identity"]
        != {k: key[k] for k in ("runtime_sha256", "pack_stat_sha256", "pack_path")}
        or not 0
        < row["request_peak_reserved_bytes"]
        == limit["request_peak_reserved_bytes"]
        <= cap * MIB
    ):
        raise ValueError("Render identity, cache or reservation differs from the plan")


def run_auto(
    pack: Path,
    denoiser: str,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    output: Path,
    gpu_budget_mib: Optional[int],
    *,
    reference_rgb_sha256: Optional[str] = None,
) -> tuple[int, dict]:
    started = monotonic()
    _validate_request(prompt, width, height)
    validate_output_format(output)
    if reference_rgb_sha256 is not None and not re.fullmatch(
        "[0-9a-f]{64}", reference_rgb_sha256
    ):
        raise ValueError("Supply the trusted decoded RGB8 SHA-256 for this request")
    if gpu_budget_mib is not None and (
        type(gpu_budget_mib) is not int or gpu_budget_mib <= 0
    ):
        raise ValueError("Supply a positive whole MiB GPU budget")
    pack = pack.resolve()
    request = {
        "pack": str(pack),
        "denoiser": denoiser,
        "prompt": prompt,
        "width": width,
        "height": height,
        "seed": seed,
    }
    probe_args = {k: v for k, v in request.items() if k != "seed"} | {
        "gpu_budget_mib": gpu_budget_mib
    }
    directory = (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "infeream"
        / "auto-plan"
    )
    result = {
        "mode": "auto_plan",
        "outcome": "failed",
        "stage": "snapshot",
        "attempts": [],
    }
    try:
        status, snapshot = _worker(
            probe_args, module="infeream.workflows.h3_image.auto_probe", expandable=True
        )
        result["snapshot"] = snapshot
        if status:
            return status, result
        key, cap = _snapshot(snapshot, gpu_budget_mib)
        _local_identity(request, key)
        result["stage"] = "selection"
        try:
            candidate = lookup_observation(directory, key, cap)
            prior = observed_base_bytes(directory, key) if candidate is None else None
        except OSError as exc:
            result["observation_error"] = str(exc)
            candidate = prior = None
        if candidate is None:
            status, measured = _worker(
                probe_args | {"measure": True, "observed_base_bytes": prior},
                module="infeream.workflows.h3_image.auto_probe",
                expandable=True,
            )
            result["probe"] = measured
            if status:
                return status, result
            measured_key, cap = _snapshot(measured, gpu_budget_mib)
            if measured_key != key:
                raise ValueError("Device, runtime or pack changed during the probe")
            candidate = measured["candidate"]
            if candidate["packed_cache_mib"]:
                try:
                    failed = failed_cache_policies(directory, key, cap)
                except OSError as exc:
                    result["observation_error"] = str(exc)
                    failed = set()
                if candidate["packed_cache_mib"] in failed:
                    zero = next(
                        row
                        for row in candidate["candidates"]
                        if row["packed_cache_mib"] == 0
                    )
                    candidate = {
                        **zero,
                        "source": "estimated",
                        "reason": "previous_cached_cuda_oom",
                        "rejected_packed_cache_mib": candidate["packed_cache_mib"],
                    }
        cache = candidate["packed_cache_mib"]
        if type(cache) is not int or cache < 0:
            raise ValueError("Invalid selected cache budget")
        peak = candidate.get(
            "observed_peak_reserved_bytes",
            candidate.get("estimated_peak_reserved_bytes"),
        )
        result.update(
            selection=candidate,
            planned_cap_mib=cap,
            planning_seconds=monotonic() - started,
            stage="render",
        )
        for attempt_number in range(2):
            with _stage_request_files(output, None) as (image, _, publish):
                plan = {
                    "request": request,
                    "output": str(image),
                    "identity": key,
                    "cap_mib": cap,
                    "packed_cache_mib": cache,
                    "peak_bytes": peak,
                }
                worker_start = monotonic()
                status, attempt = _worker(
                    {"plan": json.dumps(plan)},
                    module="infeream.workflows.h3_image.auto_worker",
                    expandable=True,
                )
                attempt["wall_seconds"] = monotonic() - worker_start
                result["attempts"].append(attempt)
                if status not in (0, 3):
                    result.update(
                        stage=attempt.get("render", {}).get(
                            "phase", attempt.get("stage", "render")
                        ),
                        error=attempt.get("error")
                        or attempt.get("render", {}).get("error")
                        or "Render worker failed",
                    )
                    return status, result
                _check_attempt(attempt, plan, status)
                if status:
                    result["failed_phase"] = attempt["render"].get("phase", "render")
                    try:
                        record_oom(
                            directory,
                            key,
                            attempt["cap_mib"],
                            attempt["packed_cache_mib"],
                        )
                    except OSError as exc:
                        result["observation_error"] = str(exc)
                    if not attempt_number and attempt["packed_cache_mib"] > 0:
                        result["fallback"] = "cached_render_cuda_oom"
                        cap, cache, peak = attempt["cap_mib"], 0, None
                        continue
                    result["error"] = "CUDA OOM rendering without cached weights"
                    return status, result
                if attempt["headroom_fallback"]:
                    result["fallback"] = "reduced_device_headroom"
                digest = decoded_rgb(image, (width, height))
                if reference_rgb_sha256 is not None:
                    result.update(
                        stage="verification",
                        reference_rgb_sha256=reference_rgb_sha256,
                        target_rgb_sha256=digest,
                    )
                    if digest != reference_rgb_sha256:
                        raise ValueError("Decoded RGB8 differs from the trusted target")
                _local_identity(request, key)
                publish()
                result.update(
                    stage="published",
                    outcome="published",
                    target_rgb_sha256=digest,
                    cap_mib=attempt["cap_mib"],
                    packed_cache_mib=attempt["packed_cache_mib"],
                )
                # Failure to write optional observations cannot invalidate a published image.
                try:
                    result["observation_path"] = str(
                        save_observation(directory, key, attempt["render"])
                    )
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    result["observation_error"] = str(exc)
                return 0, result
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        result.update(error=str(exc), outcome="failed")
        return 4, result
    finally:
        # Include failed workers, bounded recovery and observation writes in every receipt.
        result["total_wall_seconds"] = monotonic() - started
    raise AssertionError("Auto render attempts exhausted")
