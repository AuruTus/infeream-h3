"""Generate an H3 image from text, or edit one RGB image with --reference-image."""

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Union

from infeream.application.contracts import ExecutionPolicy, ResourceBudget
from infeream.application.inspection import available_denoisers
from infeream.application.service import legacy_request as run_request

from .request import add_fc1_option

if TYPE_CHECKING:
    from infeream.application.service import LegacyRenderer


DEFAULT_EXECUTION = ExecutionPolicy().execution


def _chunk_mib(value: str) -> Union[int, Literal["auto"]]:
    return "auto" if value == "auto" else int(value)


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.description = __doc__
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument(
        "--denoiser",
        choices=available_denoisers(),
        default="q4",
        help="GGUF diffusion transformer weights (default: q4)",
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--reference-image",
        type=Path,
        action="append",
        default=argparse.SUPPRESS,
        help="single 512-square RGB source for a 512, 1024 or 2048 square Q4 edit (requires PYTORCH_ALLOC_CONF=expandable_segments:True)",
    )
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    add_fc1_option(parser)
    parser.add_argument("--unpack", choices=["cuda", "cpu"], default=argparse.SUPPRESS)
    parser.add_argument(
        "--dit-dtype",
        choices=["fp32", "bf16"],
        default=argparse.SUPPRESS,
        help="dense compute precision for DiT blocks and text refinement",
    )
    parser.add_argument(
        "--chunk-mib",
        type=_chunk_mib,
        metavar="N|auto",
        default=argparse.SUPPRESS,
        help="staging chunk MiB (default 8); auto compares observed chunks with calibration reports",
    )
    parser.add_argument(
        "--packed-cache-mib",
        type=int,
        default=argparse.SUPPRESS,
        help="additional reusable packed DiT weights on GPU",
    )
    parser.add_argument(
        "--attention-query-rows",
        type=int,
        default=argparse.SUPPRESS,
        help="maximum BF16 DiT queries per full-context attention call (0 disables)",
    )
    parser.add_argument(
        "--block-row-chunk",
        type=int,
        default=argparse.SUPPRESS,
        help="maximum rows for chunked DiT modulation and feed-forward computation (0 disables)",
    )
    parser.add_argument(
        "--host-buffers",
        type=int,
        choices=(1, 2),
        default=argparse.SUPPRESS,
        help="pinned staging slots used for CUDA unpacking",
    )
    parser.add_argument(
        "--execution", choices=("direct", "dag"), default=DEFAULT_EXECUTION
    )
    parser.add_argument(
        "--dit-slots",
        type=int,
        choices=(1, 2),
        default=argparse.SUPPRESS,
        help="DAG dense block slots (two overlaps CUDA weight reload with compute)",
    )
    parser.add_argument(
        "--dit-partition",
        choices=("block", "attention-ffn"),
        default=argparse.SUPPRESS,
        help="schedule complete DiT blocks or separate attention and FFN loads",
    )
    parser.add_argument(
        "--qwen-placement",
        choices=("layer", "projection"),
        default=argparse.SUPPRESS,
        help="dense Qwen weight storage reused for a layer or its projection groups",
    )
    parser.add_argument(
        "--allocator-cap-mib",
        type=int,
        help="enforce a process-local native CUDA allocator limit for an explicit policy",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output", type=Path, help="required destination for rendering"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--auto-plan",
        action="store_true",
        help="use a trained-block probe or a compatible prior observation to select BF16 DAG packed residency",
    )
    modes.add_argument(
        "--run-recommended",
        action="store_true",
        help="render a recommended policy in a fresh native-capped worker",
    )
    modes.add_argument(
        "--run-recommended-single-worker",
        action="store_true",
        help="experimental same-worker advice and capped rendering",
    )
    modes.add_argument(
        "--recommend-only",
        action="store_true",
        help="predict policies for a target with the same canvas and token count as the source reports",
    )
    parser.add_argument(
        "--diagnostics",
        type=Path,
        help="new directory for reference comparison tensors",
    )
    parser.add_argument(
        "--calibration-report",
        type=Path,
        action="append",
        help="trusted unrestricted exact-RGB calibration; repeat for each report",
    )
    parser.add_argument(
        "--reference-rgb-sha256",
        help="trusted decoded RGB8 digest (target image for --auto-plan, source request for recommendations)",
    )
    parser.add_argument(
        "--gpu-budget-mib", type=int, help="measured CUDA reservation budget"
    )
    parser.add_argument(
        "--pinned-budget-mib", type=int, help="measured pinned allocator pool budget"
    )
    parser.add_argument("--gpu-margin-mib", type=int)
    parser.add_argument("--pinned-margin-mib", type=int)


def main(
    renderer: "LegacyRenderer | None" = None, *, _single_child: bool = False
) -> None:
    """Parse flag arguments for the isolated single-worker entry."""
    parser = argparse.ArgumentParser(prog="infeream q4")
    arguments(parser)
    _execute(
        parser.parse_args(),
        parser,
        run_request if renderer is None else renderer,
        _single_child,
    )


def command(namespace: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    _execute(namespace, parser, run_request, False)


def _execute(
    namespace: argparse.Namespace,
    parser: argparse.ArgumentParser,
    run_request: "LegacyRenderer",
    _single_child: bool,
) -> None:
    from infeream.application.service import (
        execute_auto,
        execute_explicit,
        execute_recommended,
        execute_selected,
        legacy_plan,
        select_measured,
    )

    args = vars(namespace)
    if (
        "reference_image" not in args
        and args.pop("fc1_precision", None) == "tf32_first_five"
    ):
        parser.error("tf32_first_five requires explicit capped Q4 reference editing")
    if "reference_image" in args and (
        args["allocator_cap_mib"] is None
        or args["auto_plan"]
        or args["recommend_only"]
        or args["run_recommended"]
        or args["run_recommended_single_worker"]
        or args["calibration_report"]
        or args["denoiser"] != "q4"
    ):
        parser.error(
            "--reference-image requires explicit Q4 rendering with --allocator-cap-mib"
        )
    if "reference_image" in args:
        if len(args["reference_image"]) != 1:
            parser.error("Supply exactly one --reference-image per edit")
        args["reference_image"] = args["reference_image"][0]
        if (
            args["execution"] != "dag"
            or args.get("qwen_placement", "projection") != "projection"
            or args.get("unpack", "cuda") != "cuda"
        ):
            parser.error(
                "Reference editing uses --execution dag, --qwen-placement projection and --unpack cuda"
            )
        if not args["reference_image"].is_file():
            parser.error(f"Reference image file is missing: {args['reference_image']}")
        args.setdefault("qwen_placement", "projection")
    auto = args.pop("auto_plan")
    if auto:
        if _single_child or any(
            args.get(k) is not None
            for k in (
                "allocator_cap_mib",
                "diagnostics",
                "calibration_report",
                "gpu_margin_mib",
                "pinned_margin_mib",
                "pinned_budget_mib",
                "packed_cache_mib",
            )
        ):
            parser.error(
                "--auto-plan accepts an optional GPU budget and chooses packed residency"
            )
        if args["output"] is None:
            parser.error("--auto-plan requires --output")
        try:
            resolved = legacy_plan(
                args, "auto", ResourceBudget(gpu_budget_mib=args["gpu_budget_mib"])
            )
            status, result = execute_auto(
                resolved.request, resolved.policy, resolved.budget
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        if status:
            parser.exit(status)
        return
    for key, default in (
        ("unpack", "cuda"),
        ("dit_dtype", "fp32"),
        ("chunk_mib", 8),
        ("execution", DEFAULT_EXECUTION),
    ):
        args.setdefault(key, default)
    recommend = args.pop("recommend_only")
    single = args.pop("run_recommended_single_worker")
    run_recommended = args.pop("run_recommended") or single
    if _single_child and not single:
        parser.error("Combined worker requires single-worker mode")
    if recommend and args["output"] is not None:
        parser.error("--recommend-only does not take an output path")
    if not recommend and args["output"] is None:
        parser.error("rendering requires --output")
    paths = args.pop("calibration_report")
    if paths and args["output"] is not None:
        output = args["output"].resolve()
        if any(report.resolve() == output for report in paths):
            parser.error("Supply an output path separate from the calibration reports")
    if args["chunk_mib"] == "auto" and not paths:
        parser.error("--chunk-mib auto requires calibration reports")
    if (recommend or run_recommended) and not paths:
        parser.error("Recommendations require --calibration-report")
    anchor = args.pop("reference_rgb_sha256")
    gpu, pinned = args.pop("gpu_budget_mib"), args.pop("pinned_budget_mib")
    gpu_margin, pinned_margin = (
        args.pop("gpu_margin_mib"),
        args.pop("pinned_margin_mib"),
    )
    cap = args.pop("allocator_cap_mib")
    if cap is not None:
        if (
            paths
            or recommend
            or any(
                v is not None for v in (anchor, gpu, pinned, gpu_margin, pinned_margin)
            )
        ):
            parser.error(
                "--allocator-cap-mib requires explicit-policy rendering without measured admission or recommendations"
            )
        try:
            legacy_plan(args, "explicit", ResourceBudget(allocator_cap_mib=cap))
            status, report = execute_explicit(run_request, args, cap)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))
        if status:
            parser.exit(status)
        return
    if not paths:
        if any(v is not None for v in (anchor, gpu, pinned, gpu_margin, pinned_margin)):
            parser.error(
                "Measured budgets, margins and RGB anchor require --calibration-report"
            )
        try:
            legacy_plan(args, "explicit", ResourceBudget())
            _, report = execute_explicit(run_request, args, None)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))
        return
    if args["diagnostics"] is not None or args["unpack"] != "cuda":
        parser.error("Measured admission requires CUDA unpack and diagnostics disabled")
    if anchor is None or gpu is None or pinned is None:
        parser.error(
            "Supply --reference-rgb-sha256, --gpu-budget-mib and --pinned-budget-mib"
        )
    if run_recommended:
        try:
            code, result = execute_recommended(
                run_request,
                args,
                paths,
                anchor,
                gpu,
                pinned,
                gpu_margin or 0,
                pinned_margin or 0,
                child=_single_child,
                single=single,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        if code:
            parser.exit(code)
        return
    try:
        selection = select_measured(
            args,
            paths,
            anchor,
            gpu,
            pinned,
            gpu_margin or 0,
            pinned_margin or 0,
            recommend=recommend,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if recommend:
        print(json.dumps(selection, indent=2))
        if selection["recommended_policy"] is None:
            parser.exit(1, "No source policy fits both measured reservation budgets.\n")
        return
    if selection["selected"] is None:
        print(json.dumps({"measured_admission": selection}, indent=2), file=sys.stderr)
        parser.exit(1, "No matching policy fits both measured reservation budgets.\n")
    try:
        report = execute_selected(run_request, args, selection, anchor)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if not report["rgb_exact"]:
        parser.exit(1, "Generated output differs from the trusted RGB8 reference.\n")
