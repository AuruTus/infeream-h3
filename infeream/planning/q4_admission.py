"""Select a measured first-request Q4 policy under two reservation budgets."""

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

from infeream.planning.q4_calibration import MIB, pinned_peaks, validate

POLICY_FIELDS = (
    "host_buffers",
    "dit_slots",
    "dit_partition",
    "qwen_placement",
    "block_row_chunk",
    "attention_query_rows",
    "packed_cache_mib",
)


def measured_policy_fields(chunk_mib):
    """Numeric chunk settings remain a request constraint in historical receipts."""
    return (*POLICY_FIELDS, "chunk_mib") if chunk_mib == "auto" else POLICY_FIELDS


TRIAL_METRICS = (
    "phases",
    "seconds_to_device_rgb",
    "seconds_to_return",
    "seconds_to_png",
    "session_setup_seconds",
    "process_rss_high_water_bytes",
    "request_peak_allocated_bytes",
    "request_peak_reserved_bytes",
    "request_pinned_active_peak_bytes",
    "request_pinned_reserved_peak_bytes",
)


def select_measured_policy(
    paths,
    identity,
    constraints,
    rgb,
    gpu_mib,
    pinned_mib,
    gpu_margin_mib,
    pinned_margin_mib,
    groups,
):
    """Use worst observed reservation and median observed device-RGB time per policy."""
    if not isinstance(rgb, str) or not re.fullmatch("[a-f0-9]{64}", rgb):
        raise ValueError(
            "Supply the trusted decoded RGB8 SHA-256 for this exact request"
        )
    if any(type(x) is not int or x <= 0 for x in (gpu_mib, pinned_mib)) or any(
        type(x) is not int or x < 0 for x in (gpu_margin_mib, pinned_margin_mib)
    ):
        raise ValueError(
            "Require positive GPU and pinned budgets and nonnegative margins"
        )
    fields = measured_policy_fields(identity["chunk_mib"])
    observed = {}
    excluded = []
    seen = set()
    for path in paths:
        path = Path(path)
        provenance = {"path": str(path.resolve())}
        try:
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            provenance["sha256"] = digest
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise TypeError("expected a complete request report")
            if any(
                k in row
                for k in (
                    "allocator_limit",
                    "expandable_segments",
                    "error",
                    "outcome",
                    "status",
                    "assessment",
                )
            ):
                raise ValueError("require unrestricted successful request")
            if row.get("denoiser", "q4") != identity.get("denoiser", "q4"):
                raise ValueError("request calibration differs in denoiser")
            for k, v in identity.items():
                if k == "denoiser":
                    continue
                if k == "chunk_mib" and v == "auto":
                    continue
                if type(row.get(k)) is not type(v) or row[k] != v:
                    raise ValueError(f"request calibration differs in {k}")
            if any(type(t) is not int for t in row["token_ids"]):
                raise ValueError("invalid reported token IDs")
            if (
                row.get("rgb_exact") is not True
                or row.get("eviction_advised") is not True
                or row.get("rgb_sha256") != rgb
                or row.get("reference_rgb_sha256") != rgb
            ):
                raise ValueError("require exact reference RGB8 and eviction control")
            validate(row, cache_groups=groups)
            _, pinned = pinned_peaks(row)
            q = row["attention_query_rows"]
            if type(q) is not int or q < 0 or (q and row["dit_dtype"] != "bf16"):
                raise ValueError("invalid attention_query_rows")
            if row["qwen_placement"] not in ("layer", "projection"):
                raise ValueError("invalid qwen_placement")
            policy = {k: row[k] for k in fields if k != "packed_cache_mib"}
            policy["packed_cache_mib"] = row["packed_cache"]["max_bytes"] // MIB
            for k, v in constraints.items():
                if policy[k] != v:
                    raise ValueError(f"explicit option differs in {k}")
            seconds = row["seconds_to_device_rgb"]
            if type(seconds) not in (int, float) or not math.isfinite(seconds):
                raise ValueError("invalid device-RGB timing")
            # Input identity and reference pixels already match. Group duplicate
            # measurements independently of file formatting or user annotations.
            metrics = {k: row[k] for k in TRIAL_METRICS if k in row}
            measurement = json.dumps(
                [policy, metrics], sort_keys=True, separators=(",", ":")
            )
            if measurement in seen:
                raise ValueError("duplicate report")
            seen.add(measurement)
            observed.setdefault(tuple(policy[k] for k in fields), []).append(
                {
                    **provenance,
                    "seconds": seconds,
                    "gpu_bytes": row["request_peak_reserved_bytes"],
                    "pinned_bytes": pinned,
                }
            )
        except (
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            OverflowError,
            OSError,
        ) as exc:
            excluded.append({**provenance, "reason": str(exc)})
    candidates = []
    for key, trials in observed.items():
        gpu = max(t["gpu_bytes"] for t in trials)
        pinned = max(t["pinned_bytes"] for t in trials)
        candidates.append(
            {
                "policy": dict(zip(fields, key, strict=True)),
                "median_seconds_to_device_rgb": median(t["seconds"] for t in trials),
                "max_gpu_reserved_bytes": gpu,
                "max_pinned_reserved_bytes": pinned,
                "feasible": gpu + gpu_margin_mib * MIB <= gpu_mib * MIB
                and pinned + pinned_margin_mib * MIB <= pinned_mib * MIB,
                "reports": trials,
            }
        )
    candidates.sort(
        key=lambda c: (
            not c["feasible"],
            c["median_seconds_to_device_rgb"],
            c["max_gpu_reserved_bytes"],
            c["max_pinned_reserved_bytes"],
            tuple(c["policy"].values()),
        )
    )
    return {
        "mode": "measured_reservations",
        "request": identity,
        "reference_rgb_sha256": rgb,
        "gpu_budget_mib": gpu_mib,
        "pinned_budget_mib": pinned_mib,
        "gpu_margin_mib": gpu_margin_mib,
        "pinned_margin_mib": pinned_margin_mib,
        "constraints": constraints,
        "candidates": candidates,
        "excluded_reports": excluded,
        "selected": candidates[0]["policy"]
        if candidates and candidates[0]["feasible"]
        else None,
    }
