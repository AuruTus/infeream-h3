"""Native allocator entry evidence shared by CUDA workers and CPU supervisors."""

NATIVE_ENTRY_COUNTERS = (
    "allocated_bytes.all.current",
    "allocated_bytes.all.peak",
    "reserved_bytes.all.current",
    "reserved_bytes.all.peak",
    "allocated_bytes.all.allocated",
    "reserved_bytes.all.allocated",
    "num_device_alloc",
    "num_alloc_retries",
    "num_ooms",
)


def unused_native_counters(stats: object, *, exact: bool = False) -> dict[str, int]:
    """Extract virgin native counters from raw PyTorch stats or verify an exact receipt."""
    if not isinstance(stats, dict) or (
        exact and set(stats) != set(NATIVE_ENTRY_COUNTERS)
    ):
        raise ValueError("Incomplete or unexpected native allocator counters")
    if any(
        type(stats.get(k)) is not int or stats[k] != 0 for k in NATIVE_ENTRY_COUNTERS
    ):
        raise ValueError("Native allocator used or cumulative evidence unavailable")
    return {k: stats[k] for k in NATIVE_ENTRY_COUNTERS}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_limit(row: dict, cap: int, mode: str, identity: dict) -> None:
    """Validate a complete native allocator limit receipt and active mappings."""
    limit = row["allocator_limit"]
    n = cap * (1 << 20)
    cfg = "" if mode == "ordinary" else "expandable_segments:True"
    _require(
        limit["outcome"] == "completed"
        and limit["reasons"] == []
        and limit["backend"] == "native"
        and limit["device"] == "cuda:0"
        and type(limit["requested_mib"]) is int
        and limit["requested_mib"] == cap
        and limit["startup_configuration"] == cfg
        and limit["device_uuid"] == identity["device_uuid"]
        and type(limit["device_total_bytes"]) is int
        and limit["device_total_bytes"] == identity["device_total_bytes"],
        "cap, device, configuration or outcome mismatch",
    )
    _require(
        all(
            type(limit[k]) is float
            and abs(limit[k] * limit["device_total_bytes"] - n) < 1
            for k in ("installed_fraction", "observed_fraction")
        ),
        "fraction readback differs from exact byte limit",
    )
    counters = (
        "allocation_retries",
        "ooms",
        "reserved_bytes_at_return_or_after_error",
        "reserved_peak_since_last_phase_reset_bytes",
        "request_peak_reserved_bytes",
    )
    _require(
        all(type(limit[k]) is int and limit[k] >= 0 for k in counters)
        and limit["ooms"] == 0,
        "invalid allocator counters",
    )
    cur, end, peak = [limit[k] for k in counters[-3:]]
    _require(
        0 < cur <= end <= peak == row["request_peak_reserved_bytes"] <= n
        and row["phases"]["decode"]["peak_reserved_bytes"] <= end,
        "inconsistent phase or request reservation",
    )
    s = limit["segment_evidence"]
    fields = (
        "segments",
        "with_expandability_field",
        "expandable_mapped_segments",
        "expandable_mapped_bytes",
        "expandable_active_segments",
        "expandable_active_bytes",
        "mapped_bytes",
    )
    _require(
        all(type(s[k]) is int and s[k] >= 0 for k in fields), "invalid segment evidence"
    )
    count, fields_seen, mapped, mb, active, ab, total = [s[k] for k in fields]
    _require(
        s["settings_string"] == cfg
        and s["configured"] is (mode == "expandable")
        and count == fields_seen
        and count > 0
        and 0 <= active <= mapped <= count
        and 0 <= ab <= mb <= total == cur
        and bool(active) == bool(ab)
        and bool(mapped) == bool(mb),
        "contradictory segment evidence",
    )
    _require(
        active > 0 if mode == "expandable" else mapped == 0,
        "missing evidence for requested mapping mode",
    )
