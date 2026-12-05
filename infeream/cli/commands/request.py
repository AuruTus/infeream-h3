"""Versioned inference request options and presentation."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import get_args

from infeream.application.contracts import (
    ExecutionPlan,
    ExecutionPolicy,
    FC1Precision,
    RequestSpec,
    ResourceBudget,
)
from infeream.application.resolution import ResolvedResolution, select_resolution


def add_fc1_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--fc1-precision",
        choices=get_args(FC1Precision),
        default=argparse.SUPPRESS,
        help=(
            "FP32 FC1 defaults to fp32_highest. Experimental tf32_first_five uses "
            "TF32 on solver steps 1–5 of an explicit capped Q4 reference edit "
            "with a 512, 1024 or 2048 square target."
        ),
    )


def arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Read a versioned TOML request")
    source.add_argument(
        "--pack", type=Path, help="Local model pack for a direct request"
    )
    parser.add_argument("--prompt")
    parser.add_argument("--output", type=Path, help="Destination PNG")
    parser.add_argument("--reference-image", type=Path, help="One RGB edit reference")
    parser.add_argument(
        "--size",
        type=int,
        help="Square target size (default 512)",
    )
    parser.add_argument(
        "--width", type=int, help="Exact output width in pixels (requires --height)"
    )
    parser.add_argument(
        "--height", type=int, help="Exact output height in pixels (requires --width)"
    )
    parser.add_argument(
        "--megapixels", type=float, help="Decimal megapixels before model alignment"
    )
    parser.add_argument(
        "--aspect-ratio",
        type=float,
        help="Width divided by height for megapixel generation (default 1)",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--denoiser", choices=("q4", "q8"))
    parser.add_argument("--decoder", choices=("native", "legacy-v1", "quintic-v1"))
    add_fc1_option(parser)
    parser.add_argument(
        "--json", action="store_true", help="Emit the machine-readable report"
    )


def _resolve(
    args: argparse.Namespace,
) -> tuple[ExecutionPlan, ResolvedResolution | None]:
    from infeream.api import load_config, plan

    resolution = None
    direct = (
        "prompt",
        "output",
        "reference_image",
        "size",
        "width",
        "height",
        "megapixels",
        "aspect_ratio",
        "seed",
        "denoiser",
        "decoder",
    )
    if args.config is not None:
        if any(getattr(args, name) is not None for name in direct):
            raise ValueError(
                "Use direct request flags with --pack or specify the fields in --config"
            )
        request, policy, budget = load_config(args.config)
    else:
        if args.prompt is None or args.output is None:
            raise ValueError("--pack requires --prompt and --output")
        resolution = select_resolution(
            size=args.size,
            width=args.width,
            height=args.height,
            megapixels=args.megapixels,
            aspect_ratio=args.aspect_ratio,
            reference_image=args.reference_image,
        )
        request = RequestSpec(
            pack=args.pack,
            prompt=args.prompt,
            output=args.output,
            width=resolution.width,
            height=resolution.height,
            seed=2026 if args.seed is None else args.seed,
            denoiser=args.denoiser or "q4",
            reference_image=args.reference_image,
        )
        small_square = (request.width, request.height) == (512, 512)
        if args.reference_image is None:
            policy = ExecutionPolicy(
                dit_dtype="bf16",
                block_row_chunk=512,
                attention_query_rows=4096,
                dit_partition="attention-ffn",
                qwen_placement="projection",
            )
            cap = 2048 if small_square else 4096
        else:
            policy = ExecutionPolicy(
                dit_dtype="fp32", block_row_chunk=256, qwen_placement="projection"
            )
            cap = (
                5120
                if small_square
                and getattr(args, "fc1_precision", None) == "tf32_first_five"
                else 6144
            )
        budget = ResourceBudget(allocator_cap_mib=cap)
        if args.decoder is not None:
            policy = replace(policy, decoder=args.decoder)
    if hasattr(args, "fc1_precision"):
        policy = replace(policy, fc1_precision=args.fc1_precision)
    return plan(request, policy, budget), resolution


def plan(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    selected, resolution = _resolve(args)
    if args.json:
        print(
            json.dumps(
                {
                    **asdict(selected),
                    "assessment": asdict(selected.assessment),
                    **(
                        {"resolution_selection": asdict(resolution)}
                        if resolution
                        else {}
                    ),
                },
                indent=2,
                default=str,
            )
        )
        return
    print(
        f"{selected.request.denoiser.upper()} {selected.request.width}×{selected.request.height} · {selected.policy.mode} · {selected.request.output}"
    )
    if selected.selected_policy:
        print(
            f"{selected.selected_policy.execution}, {selected.selected_policy.dit_dtype}, {selected.selected_policy.dit_slots} dense slot(s)"
        )
        if (
            selected.request.reference_image
            and selected.selected_policy.dit_dtype == "fp32"
        ):
            print("FC1 precision", selected.selected_policy.fc1_precision)


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from infeream.api import execute

    selected, resolution = _resolve(args)
    result = execute(selected)
    if args.json:
        report = result.report
        if resolution is not None:
            report["resolution_selection"] = asdict(resolution)
        print(json.dumps(report, indent=2, default=str))
    else:
        print(f"{result.outcome}: {selected.request.output}")
        if result.observed_policy:
            print("Observed policy", json.dumps(result.observed_policy, sort_keys=True))
        if result.failure:
            print(str(result.failure), file=sys.stderr)
    return result.exit_code
