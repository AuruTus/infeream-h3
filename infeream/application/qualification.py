"""Match a reviewed numerical receipt to one installed H3 deployment and fixture."""

import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path

from infeream.adapters.h3.assets import denoiser_filename
from infeream.application.contracts import ExecutionPlan, RequestSpec
from infeream.planning.q4_calibration import runtime_digest


def pack_content_sha256(request: RequestSpec) -> str:
    """Hash the selected model files as an ordered sha256sum manifest."""
    files = [
        "dit/" + denoiser_filename(request.denoiser),
        "text/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "image/vae/diffusion_pytorch_model.safetensors",
        "image/vae_diffusers/config.json",
        "image/text_encoder/config.json",
        "image/tokenizer/tokenizer.json",
    ]
    if request.reference_image is not None:
        files.append("image/processor/preprocessor_config.json")
    digest = hashlib.sha256()
    for name in files:
        with (request.pack / name).open("rb") as asset:
            sha = hashlib.file_digest(asset, "sha256").hexdigest()
        digest.update(f"{sha}  {name}\n".encode())
    return digest.hexdigest()


def _digest(value: object, length: int) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None
    )


def qualification_gaps(
    path: Path, selected: ExecutionPlan, device_profile: str
) -> tuple[str, ...]:
    """Check an explicitly supplied reviewed receipt. Never query CUDA.

    The device profile identifies the GPU and software environment supplied by
    the caller. Hash all model bytes only after cheap identity fields match.
    """
    if selected.request.references:
        return (
            "Version 1 qualification receipts cannot bind ordered BF16 references.",
        )
    if selected.selected_policy is None or selected.selected_policy.mode != "explicit":
        return ("Qualification requires a fully selected execution profile.",)
    row = json.loads(path.read_text())
    if (
        not isinstance(row, dict)
        or row.get("schema") != "infeream.h3.numerical-qualification.v1"
        or not _digest(row.get("core_revision"), 40)
        or not _digest(row.get("h3_revision"), 40)
        or not _digest(row.get("output_rgb_sha256"), 64)
        or not isinstance(row.get("identity"), dict)
    ):
        raise ValueError("Invalid reviewed H3 numerical qualification receipt")
    metrics = row.get("numerical_comparison")
    if (
        not isinstance(metrics, dict)
        or not _digest(metrics.get("baseline_rgb_sha256"), 64)
        or not isinstance(metrics.get("errors"), dict)
        or "output_relative_l2" not in metrics["errors"]
    ):
        raise ValueError(
            "Qualification requires a baseline and reviewed numerical error limits"
        )
    for metric, limit in metrics["errors"].items():
        if (
            not metric
            or not isinstance(limit, dict)
            or set(limit) != {"value", "maximum"}
            or not all(
                type(v) in (int, float) and math.isfinite(v) and v >= 0
                for v in limit.values()
            )
        ):
            raise ValueError("Invalid numerical comparison in qualification receipt")
        if limit["value"] > limit["maximum"]:
            return (f"Numerical error {metric} exceeds the reviewed maximum.",)
    if not device_profile.strip():
        raise ValueError("A reviewed receipt requires a device profile")
    r = selected.request
    edit = r.reference_image is not None
    expected = {
        "runtime_sha256": runtime_digest(),
        "task": "reference_edit" if edit else "text_to_image",
        "device_profile": device_profile,
        "denoiser": r.denoiser,
        "width": r.width,
        "height": r.height,
        "seed": r.seed,
        "prompt": r.prompt,
        "policy": asdict(selected.selected_policy or selected.policy),
        "budget": asdict(selected.budget),
        "diagnostics": r.diagnostics is not None,
    }
    identity = row["identity"]
    if set(identity) != set(expected) | {
        "pack_sha256",
        "reference_rgb_sha256",
        "reference_size",
    } or not _digest(identity.get("pack_sha256"), 64):
        raise ValueError("Incomplete qualification identity")
    if not _digest(identity["runtime_sha256"], 64):
        raise ValueError("Invalid qualification runtime digest")
    # Compare JSON representations so True cannot match an integer dimension or seed.
    mismatches = tuple(
        f"Qualification identity differs in {key}."
        for key, value in expected.items()
        if json.dumps(value, sort_keys=True, default=str)
        != json.dumps(identity[key], sort_keys=True)
    )
    if mismatches:
        return mismatches
    ref_hash = ref_size = None
    if r.reference_image is not None:
        from infeream.workflows.h3_image.artifacts import (
            _open_edit_reference,
            _rgb_digest,
        )

        with _open_edit_reference(
            r.reference_image, target=(r.width, r.height)
        ) as reference:
            ref_size = list(reference.size)
            ref_hash = _rgb_digest(reference)
    if (
        identity["reference_rgb_sha256"] != ref_hash
        or identity["reference_size"] != ref_size
    ):
        return ("Qualification reference pixels or source geometry differ.",)
    if identity["pack_sha256"] != pack_content_sha256(r):
        return ("Qualification pack content digest differs.",)
    return ()
