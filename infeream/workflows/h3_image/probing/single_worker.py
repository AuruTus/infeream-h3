"""Experimental cap-first advice in a sacrificial worker supervised by the CLI."""

from collections.abc import Callable, Iterable
from pathlib import Path
from time import monotonic
from typing import Union

from infeream.planning.q4_admission import POLICY_FIELDS
from infeream.runtime.cuda_allocator import NativeAllocatorLimit
from infeream.workflows.h3_image import _validate_request
from infeream.workflows.h3_image.admission import _recommend_request
from infeream.workflows.h3_image.capped_request import (
    _render_with_limit,
    capped_render_status,
)
from infeream.workflows.h3_image.probing.recommended import _check_advice


def advise_and_render[**P](
    render: Callable[P, dict],
    arguments: dict,
    paths: Iterable[Union[str, Path]],
    anchor: str,
    gpu: int,
    pinned: int,
    gpu_margin: int,
    pinned_margin: int,
) -> tuple[int, dict]:
    _validate_request(arguments["prompt"], arguments["width"], arguments["height"])
    cap = gpu - gpu_margin
    if min(cap, pinned - pinned_margin) <= 0 or min(gpu_margin, pinned_margin) < 0:
        raise ValueError("Require positive effective budgets and nonnegative margins")
    limit, entry = NativeAllocatorLimit.install_for_advice(cap)
    constraints = {k: arguments[k] for k in POLICY_FIELDS if k in arguments}
    started = monotonic()
    advice = _recommend_request(
        paths,
        arguments,
        constraints,
        anchor,
        gpu,
        pinned,
        gpu_margin,
        pinned_margin,
        _allocator_entry=entry,
    )
    unused = limit.verify_unused_cap()
    result = {
        "recommendation": advice,
        "allocator_entry": entry,
        "pre_render_native_counters": unused,
        "advice_in_worker_seconds": monotonic() - started,
        "outcome": "recommendation_failed",
    }
    if advice["recommended_policy"] is None:
        return 1, result
    common = {k: v for k, v in arguments.items() if k not in ("output", "diagnostics")}
    policy, _ = _check_advice(common, advice, entry)
    row = _render_with_limit(render, arguments | policy, limit)
    result["render"] = row
    status = capped_render_status(row)
    result["outcome"] = "rendered" if status == 0 else "render_failed"
    return status, result


def _main() -> None:
    from infeream.application.service import legacy_request
    from infeream.cli.commands.q4 import main

    main(legacy_request, _single_child=True)


if __name__ == "__main__":
    _main()
