"""Gather live calibration identity and execute an admitted Q4 CLI request."""

import json
import os
from importlib.metadata import version
from pathlib import Path

import torch
from tokenizers import Tokenizer

from infeream.planning.q4_admission import select_measured_policy
from infeream.planning.q4_calibration import (
    layer_sizes,
    local_pack_identity,
    runtime_digest,
)
from infeream.workflows.h3_image.artifacts import _stage_request_files, decoded_rgb


def unrestricted_environment(pack: Path, denoiser: str = "q4") -> dict:
    """Fingerprint the local pack and a default, unrestricted native CUDA worker."""
    if any(
        os.environ.get(k)
        for k in (
            "PYTORCH_ALLOC_CONF",
            "PYTORCH_CUDA_ALLOC_CONF",
            "PYTORCH_NO_CUDA_MEMORY_CACHING",
        )
    ):
        raise ValueError(
            "Measured admission requires the default unrestricted allocator"
        )
    if (
        torch.cuda.get_allocator_backend() != "native"
        or torch.cuda.get_per_process_memory_fraction() != 1.0
    ):
        raise ValueError(
            "Measured admission requires unrestricted native CUDA allocation"
        )
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "pack_stat_sha256": local_pack_identity(pack, denoiser),
        "device_uuid": str(gpu.uuid),
        "device_total_bytes": gpu.total_memory,
        "cuda_build": torch.version.cuda,
        "tokenizers": version("tokenizers"),
        "native_allocator_fraction": 1.0,
    }


def _request_identity(arguments, tokenizer, entry=None):
    pack = arguments["pack"].resolve()
    denoiser = arguments.get("denoiser", "q4")
    identity = {
        k: arguments[k]
        for k in (
            "prompt",
            "width",
            "height",
            "seed",
            "dit_dtype",
            "execution",
            "unpack",
            "chunk_mib",
        )
    }
    identity.update(
        denoiser=denoiser,
        gpu=torch.cuda.get_device_name() if entry is None else entry["device_name"],
        torch=str(torch.__version__),
        gguf=version("gguf"),
        pack_path=str(pack),
        runtime_sha256=runtime_digest(),
        token_ids=tokenizer.encode(arguments["prompt"], add_special_tokens=False).ids[
            :4096
        ],
        calibration_environment=unrestricted_environment(pack, denoiser)
        if entry is None
        else {
            "pack_stat_sha256": local_pack_identity(pack, denoiser),
            "device_uuid": entry["device_uuid"],
            "device_total_bytes": entry["device_total_bytes"],
            "native_allocator_fraction": entry["native_allocator_fraction"],
            "cuda_build": torch.version.cuda,
            "tokenizers": version("tokenizers"),
        },
    )
    return identity


def plan_request(
    paths,
    arguments,
    constraints,
    rgb,
    gpu_mib,
    pinned_mib,
    gpu_margin_mib,
    pinned_margin_mib,
):
    pack = arguments["pack"].resolve()
    tokenizer = Tokenizer.from_file(str(pack / "image/tokenizer/tokenizer.json"))
    identity = _request_identity(arguments, tokenizer)
    return select_measured_policy(
        paths,
        identity,
        constraints,
        rgb,
        gpu_mib,
        pinned_mib,
        gpu_margin_mib,
        pinned_margin_mib,
        layer_sizes(pack, arguments.get("denoiser", "q4")),
    )


def recommend_request(
    paths,
    arguments,
    constraints,
    rgb,
    gpu_mib,
    pinned_mib,
    gpu_margin_mib,
    pinned_margin_mib,
):
    """Transfer source reservations measured on the current unrestricted environment."""
    return _recommend_request(
        paths,
        arguments,
        constraints,
        rgb,
        gpu_mib,
        pinned_mib,
        gpu_margin_mib,
        pinned_margin_mib,
        _allocator_entry=None,
    )


def _recommend_request(
    paths,
    arguments,
    constraints,
    rgb,
    gpu_mib,
    pinned_mib,
    gpu_margin_mib,
    pinned_margin_mib,
    *,
    _allocator_entry=None,
):
    """Transfer observed source reservations to a target of the same geometry."""
    pack = arguments["pack"].resolve()
    tokenizer = Tokenizer.from_file(str(pack / "image/tokenizer/tokenizer.json"))
    target = _request_identity(arguments, tokenizer, _allocator_entry)
    source = None
    for path in sorted(map(Path, paths)):
        row = json.loads(path.read_bytes())
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("prompt"), str)
            or type(row.get("seed")) is not int
        ):
            raise ValueError(f"Missing source prompt or seed in {path}")
        if not row["prompt"].strip():
            raise ValueError(f"Empty source prompt in {path}")
        if (row.get("width"), row.get("height")) != (target["width"], target["height"]):
            raise ValueError(f"Source canvas differs from target in {path}")
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids[:4096]
        if row.get("token_ids") != ids or any(
            type(i) is not int for i in row["token_ids"]
        ):
            raise ValueError(
                f"Source token IDs differ from the installed tokenizer in {path}"
            )
        request = {"prompt": row["prompt"], "seed": row["seed"], "token_ids": ids}
        if source is not None and source != request:
            raise ValueError("Recommendation requires reports for one source request")
        source = request
    if source is None:
        raise ValueError("Recommendation requires source calibration reports")
    if len(source["token_ids"]) != len(target["token_ids"]):
        raise ValueError("Source and target token counts differ")
    measured = select_measured_policy(
        paths,
        target | source,
        constraints,
        rgb,
        gpu_mib,
        pinned_mib,
        gpu_margin_mib,
        pinned_margin_mib,
        layer_sizes(pack, arguments.get("denoiser", "q4")),
    )
    return {
        "mode": "same_shape_recommendation",
        "target_request": target,
        "source_calibration": measured,
        "predictions": [
            {
                "policy": c["policy"],
                "gpu_reserved_bytes": c["max_gpu_reserved_bytes"],
                "pinned_reserved_bytes": c["max_pinned_reserved_bytes"],
                "fits_budgets": c["feasible"],
            }
            for c in measured["candidates"]
        ],
        "recommended_policy": measured["selected"],
    }


def render_selected(render, arguments, selection, anchor):
    """Publish the caller's destination only after a successful decoded-pixel comparison."""
    with _stage_request_files(arguments["output"], None) as (image, _, publish):
        report = render(**(arguments | selection["selected"] | {"output": image}))
        if "chunk_mib" in selection["selected"] and any(
            type(report.get(k)) is not int or report[k] != selection["selected"][k]
            for k in ("chunk_mib", "host_buffers")
        ):
            raise ValueError("Renderer used a different staging policy")
        digest = decoded_rgb(image, (arguments["width"], arguments["height"]))
        selection["realized_reservations_within_margins"] = report[
            "request_peak_reserved_bytes"
        ] <= (selection["gpu_budget_mib"] - selection["gpu_margin_mib"]) * (
            1 << 20
        ) and report["request_pinned_reserved_peak_bytes"] <= (
            selection["pinned_budget_mib"] - selection["pinned_margin_mib"]
        ) * (1 << 20)
        report.update(
            measured_admission=selection, rgb_sha256=digest, rgb_exact=digest == anchor
        )
        if report["rgb_exact"]:
            publish()
        return report
