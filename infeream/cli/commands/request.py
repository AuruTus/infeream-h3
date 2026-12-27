"""Versioned inference request options and presentation."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import get_args

from infeream.api import RequestError, assess_plan, product_profile
from infeream.application.contracts import (
    DECODERS,
    ExecutionPlan,
    FC1Precision,
    RequestSpec,
)
from infeream.application.resolution import ResolvedResolution, select_resolution


def parse_lora(value: str) -> tuple[Path, float]:
    path, separator, strength = value.rpartition(":")
    if not separator:
        path = value
    if not path.strip():
        raise RequestError("Expected a LoRA path")
    try:
        return Path(path), float(strength) if separator else 1.0
    except ValueError as exc:
        raise RequestError(f"Invalid LoRA strength: {strength}") from exc


def add_fc1_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--fc1-precision",
        choices=get_args(FC1Precision),
        default=argparse.SUPPRESS,
        help=(
            "FP32 FC1 defaults to fp32_highest. Experimental tf32_first_five uses "
            "TF32 on solver steps 1–5 of an explicit capped Q4 reference edit "
            "with an admitted aligned target."
        ),
    )


def arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Read a versioned TOML request")
    source.add_argument(
        "--pack", type=Path, help="Local model pack for a direct request"
    )
    parser.add_argument("--prompt")
    parser.add_argument(
        "--lora",
        action="append",
        metavar="PATH[:STRENGTH]",
        help="Stack a pruned image LoRA (repeatable, default strength 1.0)",
    )
    parser.add_argument("--dit-slots", type=int)
    parser.add_argument("--allocator-cap-mib", type=int)
    parser.add_argument("--pinned-budget-mib", type=int)
    parser.add_argument("--host-budget-mib", type=int)
    parser.add_argument("--output", type=Path, help="Destination PNG")
    parser.add_argument(
        "--reference-image",
        type=Path,
        action="append",
        help="RGB edit reference, repeat in order for pruned BF16/INT8",
    )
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
    parser.add_argument(
        "--denoiser", choices=("q4", "q8", "pruned-bf16", "pruned-int8")
    )
    parser.add_argument("--decoder", choices=DECODERS)
    add_fc1_option(parser)
    parser.add_argument(
        "--attention-mode",
        choices=("dense", "stream_kv", "sparse_3d", "sparse_stream_kv"),
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--attention-keep-ratio", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--attention-q-block", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--attention-kv-block", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--attention-dense-sigma", type=float, default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--attention-dense-boundary-blocks", type=int, default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--attention-kv-dtype", choices=("bf16", "fp8"), default=argparse.SUPPRESS
    )
    parser.add_argument("--teacache-threshold", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--teacache-start-step", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--teacache-max-consecutive", type=int, default=argparse.SUPPRESS
    )
    parser.add_argument("--token-merge-ratio", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--token-merge-start-step", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--token-merge-boundary-blocks", type=int, default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--token-merge-motion-threshold", type=float, default=argparse.SUPPRESS
    )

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
        "lora",
        "dit_slots",
        "allocator_cap_mib",
        "pinned_budget_mib",
        "host_budget_mib",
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
    sparsity = {
        name: value
        for name, value in vars(args).items()
        if name.startswith(("attention_", "teacache_", "token_merge_"))
    }
    if args.config is not None:
        if sparsity or any(getattr(args, name) is not None for name in direct):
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
            reference_image=args.reference_image[0] if args.reference_image else None,
        )
        request = RequestSpec(
            pack=args.pack,
            prompt=args.prompt,
            output=args.output,
            width=resolution.width,
            height=resolution.height,
            seed=2026 if args.seed is None else args.seed,
            denoiser=args.denoiser or "q4",
            references=tuple(args.reference_image or ()),
            loras=tuple(parse_lora(value) for value in args.lora or ()),
        )
        policy, budget = product_profile(
            request,
            fc1_precision=getattr(args, "fc1_precision", "fp32_highest"),
            decoder=args.decoder or "native",
        )
        if args.dit_slots is not None:
            policy = replace(policy, dit_slots=args.dit_slots)
        budget = replace(
            budget,
            **{
                key: getattr(args, key)
                for key in ("allocator_cap_mib", "pinned_budget_mib", "host_budget_mib")
                if getattr(args, key) is not None
            },
        )
    if sparsity:
        policy = replace(policy, **sparsity)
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
                    "capability": asdict(assess_plan(selected)),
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
