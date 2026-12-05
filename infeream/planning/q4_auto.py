"""Budget and rank packed DiT retention for a fixed H3 Image execution policy."""

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Optional

from infeream.planning import cost as _cost
from infeream.planning.allocator_evidence import check_limit
from infeream.planning.q4_calibration import MIB, layer_sizes, pinned_peaks, validate
from infeream.planning.q4_residency import packed_budget_options

# Historical planning API. Runtime allocator setup uses the shared budget function directly.
budget_mib = _cost.budget_mib

FIXED_POLICY = {
    "execution": "dag",
    "unpack": "cuda",
    "dit_dtype": "bf16",
    "dit_partition": "attention-ffn",
    "dit_slots": 1,
    "qwen_placement": "projection",
    "chunk_mib": 8,
    "host_buffers": 1,
    "block_row_chunk": 512,
    "attention_query_rows": 4096,
}


def _integer(value, minimum=1):
    return type(value) is int and value >= minimum


def _seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def choose_candidate(groups, cap_mib, base_reserved_bytes, probe_samples):
    """Estimate six-pass transfer savings; the actual native cap governs execution."""
    if not _integer(cap_mib) or not _integer(base_reserved_bytes) or not groups:
        raise ValueError("Expected a positive cap, baseline and nonempty block sizes")
    if set(groups) != set(probe_samples):
        raise ValueError("Require one probe measurement per distinct block size")
    deltas = {}
    for group, sample in probe_samples.items():
        if len(sample) != 3 or not all(_seconds(v) for v in sample):
            raise ValueError("Invalid uncached, fill or resident timing")
        uncached, fill, hit = sample
        deltas[group] = 6 * uncached - fill - 5 * hit

    candidates: list[dict] = []
    available = max(0, cap_mib - (base_reserved_bytes + MIB - 1) // MIB)
    for limit, indices in packed_budget_options(groups, available):
        payload = sum(groups[i][0] for i in indices)
        charge = sum(groups[i][1] for i in indices)
        peak = base_reserved_bytes + charge
        candidates.append(
            {
                "packed_cache_mib": limit,
                "selected_blocks": list(indices),
                "charged_bytes": charge,
                "payload_bytes": payload,
                "avoided_transfer_bytes": 5 * payload,
                "estimated_seconds_saved": sum(deltas[groups[i]] for i in indices),
                "estimated_peak_reserved_bytes": peak,
                "estimated_fit": peak <= cap_mib * MIB,
            }
        )
    best = max(
        candidates, key=lambda c: (c["estimated_seconds_saved"], -c["charged_bytes"])
    )
    return {**best, "source": "estimated", "candidates": candidates}


def observation_key(
    *,
    runtime_sha256,
    pack_stat_sha256,
    pack_path,
    denoiser,
    device_uuid,
    device_total_bytes,
    torch_version,
    cuda_version,
    gguf_version,
    width,
    height,
    token_count,
    allocator_config,
):
    """Token count and geometry may match across different seeds and prompt words."""
    if not all(
        isinstance(h, str) and re.fullmatch(r"[a-f0-9]{64}", h)
        for h in (runtime_sha256, pack_stat_sha256)
    ):
        raise ValueError("Missing runtime or checkpoint fingerprint")
    if not all(
        isinstance(v, str) and v.strip()
        for v in (device_uuid, torch_version, cuda_version, gguf_version)
    ):
        raise ValueError("Missing device or software identity")
    if denoiser not in ("q4", "q8") or allocator_config not in (
        "",
        "expandable_segments:True",
    ):
        raise ValueError("Unsupported auto-plan model or allocator configuration")
    if (
        not _integer(device_total_bytes)
        or not _integer(token_count)
        or token_count > 4096
        or not all(_integer(v, 32) and v % 32 == 0 for v in (width, height))
    ):
        raise ValueError("Invalid device or request geometry")
    return {
        "schema": 1,
        "fixed_policy": dict(FIXED_POLICY),
        "runtime_sha256": runtime_sha256,
        "pack_stat_sha256": pack_stat_sha256,
        "pack_path": str(Path(pack_path).resolve()),
        "denoiser": denoiser,
        "device_uuid": device_uuid,
        "device_total_bytes": device_total_bytes,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "gguf_version": gguf_version,
        "width": width,
        "height": height,
        "token_count": token_count,
        "allocator_config": allocator_config,
    }


def _serialize(record):
    return json.dumps(
        record, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _bucket(directory, key):
    return Path(directory) / hashlib.sha256(_serialize(key)).hexdigest()


def save_observation(directory: Path, key: dict, report: dict) -> Path:
    """Persist only verified complete request measurements. The caller verifies publication."""
    canonical = observation_key(
        **{k: v for k, v in key.items() if k not in ("schema", "fixed_policy")}
    )
    if _serialize(key) != _serialize(canonical):
        raise ValueError("Unexpected observation identity or policy version")
    for k, v in (
        FIXED_POLICY
        | {k: key[k] for k in ("denoiser", "width", "height")}
        | {"torch": key["torch_version"], "gguf": key["gguf_version"]}
    ).items():
        if type(report.get(k)) is not type(v) or report[k] != v:
            raise ValueError(f"Observation conflicts with {k}")
    if len(report["token_ids"]) != key["token_count"] or report["render_identity"] != {
        k: key[k] for k in ("pack_path", "pack_stat_sha256", "runtime_sha256")
    }:
        raise ValueError("Observation conflicts with the runtime, pack or token count")
    groups = layer_sizes(Path(key["pack_path"]), key["denoiser"])
    validate(report, cache_groups=groups, require_rgb_digest=False)
    _, pinned = pinned_peaks(report)
    cap = report["allocator_limit"]["requested_mib"]
    check_limit(
        report, cap, "expandable" if key["allocator_config"] else "ordinary", key
    )
    peak = report["request_peak_reserved_bytes"]
    phases = report["phases"]
    charge = report["packed_cache"]["charged_bytes"]
    base = max(
        phases["encode"]["peak_reserved_bytes"],
        phases["decode"]["peak_reserved_bytes"],
        phases["sample"]["peak_reserved_bytes"] - charge,
    )
    selected = set(report["packed_cache"]["selected_blocks"])
    smallest_remaining = min(
        (charge for i, (_, charge) in enumerate(groups) if i not in selected), default=0
    )
    measurement = {
        "smallest_unretained_charge_bytes": smallest_remaining,
        "packed_cache_mib": report["packed_cache"]["max_bytes"] // MIB,
        "observed_peak_reserved_bytes": peak,
        "observed_peak_allocated_bytes": report["request_peak_allocated_bytes"],
        "observed_pinned_reserved_bytes": pinned,
        "observed_cap_mib": cap,
        "observed_seconds_to_device_rgb": report["seconds_to_device_rgb"],
        "estimated_zero_cache_base_bytes": base,
    }
    return _write_record(directory, key, measurement, "completed")


def record_oom(directory: Path, key: dict, cap_mib: int, packed_cache_mib: int) -> Path:
    """Remember a native render worker’s verified OOM separately from timing evidence."""
    if (
        not _integer(cap_mib)
        or cap_mib * MIB > key["device_total_bytes"]
        or not _integer(packed_cache_mib, 0)
    ):
        raise ValueError("Invalid failed auto-plan policy or cap")
    return _write_record(
        directory,
        key,
        {"observed_cap_mib": cap_mib, "packed_cache_mib": packed_cache_mib},
        "cuda_oom",
    )


def _write_record(directory, key, measurement, outcome):
    data = _serialize({"identity": key, "measurement": measurement, "outcome": outcome})
    folder = _bucket(directory, key)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (hashlib.sha256(data).hexdigest() + ".json")
    with TemporaryDirectory(dir=folder) as scratch:
        path = Path(scratch) / "observation.json"
        path.write_bytes(data)
        path.replace(dest)
    return dest


def _observations(directory, key, *, failed=False):
    for path in _bucket(directory, key).glob("*.json"):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != path.stem:
            continue
        try:
            record = json.loads(data)
            m = record["measurement"]
            if record["identity"] != key:
                continue
            if failed:
                if (
                    record.get("outcome") == "cuda_oom"
                    and _integer(m["packed_cache_mib"], 0)
                    and _integer(m["observed_cap_mib"])
                    and m["observed_cap_mib"] * MIB <= key["device_total_bytes"]
                ):
                    yield m
                continue
            if record.get("outcome") != "completed" or not all(
                _integer(m[k])
                for k in (
                    "observed_cap_mib",
                    "observed_peak_allocated_bytes",
                    "observed_peak_reserved_bytes",
                    "estimated_zero_cache_base_bytes",
                    "observed_pinned_reserved_bytes",
                )
            ):
                continue
            peak = m["observed_peak_reserved_bytes"]
            if not (
                max(
                    m["observed_peak_allocated_bytes"],
                    m["estimated_zero_cache_base_bytes"],
                )
                <= peak
                <= m["observed_cap_mib"] * MIB
                <= key["device_total_bytes"]
                and _integer(m["packed_cache_mib"], 0)
                and _integer(m["smallest_unretained_charge_bytes"], 0)
                and _seconds(m["observed_seconds_to_device_rgb"])
            ):
                continue
        except (ValueError, KeyError, TypeError):
            continue
        yield m


def observed_base_bytes(directory: Path, key: dict) -> Optional[int]:
    """Heuristic full-request floor for another cold probe at the same geometry."""
    return max(
        (m["estimated_zero_cache_base_bytes"] for m in _observations(directory, key)),
        default=None,
    )


def failed_cache_policies(directory: Path, key: dict, cap_mib: int) -> set[int]:
    """Cache budgets with a qualified OOM at this or a more generous cap."""
    return {
        r["packed_cache_mib"]
        for r in _observations(directory, key, failed=True)
        if r["observed_cap_mib"] >= cap_mib
    }


def lookup_observation(directory: Path, key: dict, cap_mib: int) -> Optional[dict]:
    """Use the fastest median policy whose observed high-water fits the current budget."""
    if not _integer(cap_mib):
        raise ValueError("Invalid allocator budget")
    completed = list(_observations(directory, key))
    previous_limit = max((m["observed_cap_mib"] for m in completed), default=0)
    # Full-request peaks determine admission. The increase in the configured ceiling
    # determines when it is worthwhile to probe larger residency for the same request.
    if previous_limit and cap_mib > previous_limit:
        widest = [m for m in completed if m["observed_cap_mib"] == previous_limit]
        growth = (cap_mib - previous_limit) * MIB
        if all(0 < m["smallest_unretained_charge_bytes"] <= growth for m in widest):
            return None
    grouped = defaultdict(list)
    for m in completed:
        grouped[m["packed_cache_mib"]].append(m)
    failed = failed_cache_policies(directory, key, cap_mib)
    candidates: list[dict] = []
    for cache, rows in grouped.items():
        if cache in failed:
            continue
        largest = max(rows, key=lambda m: m["observed_peak_reserved_bytes"])
        if largest["observed_peak_reserved_bytes"] <= cap_mib * MIB:
            candidates.append(
                {
                    **largest,
                    "packed_cache_mib": cache,
                    "source": "observed",
                    "observations": len(rows),
                    "observed_seconds_to_device_rgb": median(
                        r["observed_seconds_to_device_rgb"] for r in rows
                    ),
                }
            )
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda r: (r["observed_seconds_to_device_rgb"], r["packed_cache_mib"]),
    )
