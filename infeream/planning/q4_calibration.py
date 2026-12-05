"""Validate complete measured Q4 request reports and their packed DiT accounting."""

import hashlib
import math
import re
from pathlib import Path
from typing import Optional

from infeream.adapters.h3.assets import denoiser_filename
from infeream.adapters.h3.request_phases import TEXT_PHASES
from infeream.planning.q4_residency import select_packed_blocks

DIT_ASSET = denoiser_filename("q4")
DIT_TOTAL_BYTES = 12_721_119_968
DIT_HEADER_BYTES = 33_664
DIT_HEADER_SHA256 = "2f3d4facc8274fa4f97e27dbad631411915777d4169cf41fd987380c1d6b328e"

# The variants have the same tensor names and header length, but distinct
# quantization types, offsets, file sizes, and tensor directory digests.
_DIT_RELEASES = {
    "q4": (DIT_TOTAL_BYTES, DIT_HEADER_SHA256),
    "q8": (
        22_026_760_928,
        "2bbeb50d5f296c1dcce2ceb5762da42fdcd03aacacf1682a2144c7d2856bb33b",
    ),
}

MIB = 1 << 20
MATCH = (
    "prompt",
    "token_ids",
    "seed",
    "width",
    "height",
    "execution",
    "dit_dtype",
    "unpack",
    "chunk_mib",
    "host_buffers",
    "gpu",
    "torch",
    "gguf",
)
PHASES = TEXT_PHASES


def layer_sizes(pack: Path, denoiser: str = "q4") -> list[tuple[int, int]]:
    from infeream.quant.gguf.metadata import GGUFDirectory

    path = pack / "dit" / denoiser_filename(denoiser)
    total_bytes, expected_header = _DIT_RELEASES[denoiser]
    with path.open("rb") as stream:
        header_hash = hashlib.sha256(stream.read(DIT_HEADER_BYTES)).hexdigest()
    if path.stat().st_size != total_bytes or header_hash != expected_header:
        raise ValueError(
            f"DiT size or tensor directory differs from the pinned {denoiser} release"
        )
    weights = GGUFDirectory(path)
    names = weights.names
    return [
        weights.group_storage([n for n in names if n.startswith(f"blocks.{i}.")])
        for i in range(50)
    ]


def report_qwen_placement(report: dict) -> str:
    """Older schema predates projection placement and always used a full layer."""
    placement = report.get("qwen_placement", "layer")
    if placement not in ("layer", "projection"):
        raise ValueError("qwen_placement must be layer or projection")
    return placement


def expected_cache(groups, cap):
    indices = select_packed_blocks(groups, cap * MIB)
    payload = sum(groups[i][0] for i in indices)
    # Each block has eight direct ranges, three Q/K/V slices and two FFN slices.
    return {
        "max_bytes": cap * MIB,
        "selected_blocks": list(indices),
        "charged_bytes": sum(groups[i][1] for i in indices),
        "payload_bytes": payload,
        "avoided_transfer_bytes": 5 * payload,
        "cache_hits": 5 * 13 * len(indices),
    }


def validate_recorded_cache(report: dict, groups: list[tuple[int, int]]) -> None:
    cache = report["packed_cache"]
    cap = cache["max_bytes"]
    if type(cap) is not int or cap < 0 or cap % MIB:
        raise ValueError("Measured packed cap must be a nonnegative whole MiB")
    if cap and not groups:
        raise ValueError("Nonzero packed caps require verified DiT group sizes")
    expected = expected_cache(groups, cap // MIB)
    for name, value in expected.items():
        observed = cache[name]
        if type(observed) is not type(value) or observed != value:
            raise ValueError(f"Measured packed accounting differs in {name}")
    if any(type(i) is not int for i in cache["selected_blocks"]):
        raise ValueError("Measured packed block IDs must be integers")
    if cache["charged_bytes"] > report["phases"]["sample"]["peak_allocated_bytes"]:
        raise ValueError("Measured packed charge exceeds live sampler allocation")


def validate(
    report: dict,
    *,
    cache_groups: Optional[list[tuple[int, int]]] = None,
    require_rgb_digest: bool = True,
) -> None:
    """Validate shared request measurements. Policy-selection restrictions belong in plan()."""
    slots = report.get("dit_slots", 1)
    if type(slots) is not int or slots not in (1, 2):
        raise ValueError("dit_slots must be an integer equal to 1 or 2")
    if slots == 2 and (report["execution"] != "dag" or report["unpack"] != "cuda"):
        raise ValueError("Two DiT slots require DAG execution and CUDA unpacking")
    partition = report.get("dit_partition", "block")
    if partition not in ("block", "attention-ffn"):
        raise ValueError("dit_partition must be block or attention-ffn")
    if partition == "attention-ffn" and (
        slots != 1 or report["execution"] != "dag" or report["unpack"] != "cuda"
    ):
        raise ValueError(
            "attention-ffn requires one DiT slot, DAG execution and CUDA unpacking"
        )
    for key in MATCH:
        if report[key] is None:
            raise ValueError(f"Missing baseline setting {key}")
    if (
        any(
            type(report[k]) is not int
            for k in (
                "seed",
                "width",
                "height",
                "chunk_mib",
                "host_buffers",
                "block_row_chunk",
            )
        )
        or report["execution"] not in ("direct", "dag")
        or report["dit_dtype"] not in ("fp32", "bf16")
        or report["unpack"] != "cuda"
        or report["host_buffers"] not in (1, 2)
        or report["block_row_chunk"] < 0
        or report["chunk_mib"] < 1
        or any(report[k] < 32 or report[k] % 32 for k in ("width", "height"))
        or not report["prompt"].strip()
        or not report["token_ids"]
    ):
        raise ValueError("Unsupported Q4 request settings")
    if (
        report["diagnostics_enabled"] is not False
        or report["diagnostic_step_seconds"] != []
        or report["session_first_request"] is not True
        or report["request_stage_order"] != list(PHASES)
    ):
        raise ValueError(
            "Require a complete fresh-process request with diagnostics disabled"
        )
    cache = report["packed_cache"]
    conditioning = report["conditioning_cache"]
    if cache_groups is not None:
        validate_recorded_cache(report, cache_groups)
    elif (
        any(
            cache[k] != 0
            for k in (
                "max_bytes",
                "charged_bytes",
                "payload_bytes",
                "avoided_transfer_bytes",
                "cache_hits",
            )
        )
        or cache["selected_blocks"] != []
    ):
        raise ValueError("Require zero packed cache for extrapolated planning")
    if (
        conditioning["hit"] is not False
        or any(
            conditioning[k] != 0
            for k in (
                "max_bytes",
                "charged_bytes",
                "hits",
                "admission_host_payload_peak_bytes",
            )
        )
        or conditioning["misses"] != 1
    ):
        raise ValueError("Require zero conditioning cache")
    if require_rgb_digest and not re.fullmatch("[0-9a-f]{64}", report["rgb_sha256"]):
        raise ValueError("Missing decoded RGB8 SHA-256")
    phases = report["phases"]
    allocated, reserved = (
        report["request_peak_allocated_bytes"],
        report["request_peak_reserved_bytes"],
    )
    if not (
        type(allocated) is int
        and type(reserved) is int
        and set(phases) == set(PHASES)
        and 0 < allocated <= reserved
        and math.isfinite(report["seconds_to_device_rgb"])
        and report["seconds_to_device_rgb"] > 0
    ):
        raise ValueError("Invalid whole-request measurements")
    for stage in phases.values():
        if not (
            0 < stage["peak_allocated_bytes"] <= allocated
            and stage["peak_allocated_bytes"]
            <= stage["peak_reserved_bytes"]
            <= reserved
            and math.isfinite(stage["seconds"])
            and 0 < stage["seconds"] <= report["seconds_to_device_rgb"]
        ):
            raise ValueError(
                "Invalid phase measurements or incomplete request-wide peaks"
            )


def pinned_peaks(row: dict) -> tuple[int, int]:
    """Check allocator counters collected across request execution, including phase gaps."""
    active = row.get("request_pinned_active_peak_bytes")
    pool = row.get("request_pinned_reserved_peak_bytes")
    if type(active) is not int or type(pool) is not int or not 0 < active <= pool:
        raise ValueError("Invalid or missing request-wide pinned peak counters")
    for phase in row["phases"].values():
        live = phase.get("pinned_active_peak_bytes")
        reserved = phase.get("pinned_reserved_peak_bytes")
        if (
            type(live) is not int
            or type(reserved) is not int
            or not 0 < live <= reserved <= pool
            or live > active
        ):
            raise ValueError(
                "Invalid phase pinned counters or incomplete request peaks"
            )
    return active, pool


def runtime_digest() -> str:
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted((root / "infeream").rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def local_pack_identity(pack: Path, denoiser: str = "q4") -> str:
    """Bind a trusted installed pack to local file identities, sizes and change times."""
    files = (
        "dit/" + denoiser_filename(denoiser),
        "text/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "image/vae/diffusion_pytorch_model.safetensors",
        "image/tokenizer/tokenizer.json",
        "image/text_encoder/config.json",
        "image/vae_diffusers/config.json",
    )
    digest = hashlib.sha256()
    for name in files:
        stat = (pack / name).stat()
        digest.update(
            f"{name}:{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_ctime_ns}\n".encode()
        )
    return digest.hexdigest()
