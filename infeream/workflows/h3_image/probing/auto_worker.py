"""Recheck device headroom and run one automatically selected policy in a fresh worker."""

import argparse
import json
from pathlib import Path

from infeream.planning.q4_auto import FIXED_POLICY
from infeream.planning.q4_calibration import MIB
from infeream.runtime.cuda_allocator import NativeAllocatorLimit
from infeream.workflows.h3_image.capped_request import (
    _render_with_limit,
    capped_render_status,
)
from infeream.workflows.h3_image.request import run_request


def render(plan: dict) -> tuple[int, dict]:
    result = {"stage": "cap_recheck"}
    try:
        request = plan["request"]
        pack = Path(request["pack"])
        limit, free = NativeAllocatorLimit.install_auto(plan["cap_mib"])
        from infeream.workflows.h3_image.probing.auto_probe import request_identity

        identity, token_ids = request_identity(
            pack,
            request["denoiser"],
            request["prompt"],
            request["width"],
            request["height"],
            limit.device_uuid,
            limit.device_total_bytes,
            limit.config,
        )
        if identity != plan["identity"]:
            raise ValueError(
                "Render device, request geometry, pack or runtime differs from planning"
            )
        cache = plan["packed_cache_mib"]
        peak = plan["peak_bytes"]
        reduced = (
            cache > 0
            and limit.requested_mib < plan["cap_mib"]
            and (peak is None or peak > limit.requested_mib * MIB)
        )
        if reduced:
            cache = 0
        result.update(
            identity=identity,
            free_bytes=free,
            cap_mib=limit.requested_mib,
            packed_cache_mib=cache,
            headroom_fallback=reduced,
            stage="render",
        )
        options = (
            request
            | FIXED_POLICY
            | {
                "pack": pack,
                "output": Path(plan["output"]),
                "packed_cache_mib": cache,
                "diagnostics": None,
            }
        )
        row = _render_with_limit(run_request, options, limit, auto=True)
        result["render"] = row
        status = capped_render_status(row)
        if status == 0 and row["token_ids"] != token_ids:
            raise ValueError("Rendered token IDs differ from the local tokenizer")
        return status, result
    except (KeyError, TypeError, OSError, ValueError, RuntimeError) as exc:
        return 4, result | {"error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=json.loads, required=True)
    status, report = render(parser.parse_args().plan)
    print(json.dumps(report))
    if status:
        raise SystemExit(status)


if __name__ == "__main__":
    main()
