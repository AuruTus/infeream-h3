"""Unified application entry point."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional, get_args

from infeream.application.contracts import (
    ExecutionPlan,
    ExecutionPolicy,
    FC1Precision,
    RequestSpec,
    ResourceBudget,
)


def _add_fc1_option(parser: argparse.ArgumentParser) -> None:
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


def _add_request_options(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Read a versioned TOML request")
    source.add_argument(
        "--pack", type=Path, help="Local model pack for a direct request"
    )
    parser.add_argument("--prompt")
    parser.add_argument("--output", type=Path, help="Destination PNG")
    parser.add_argument(
        "--reference-image", type=Path, help="One 512-square RGB edit reference"
    )
    parser.add_argument(
        "--size",
        type=int,
        choices=(512, 1024, 2048),
        help="Square target size (default 512)",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--denoiser", choices=("q4", "q8"))
    parser.add_argument("--decoder", choices=("native", "legacy-v1", "quintic-v1"))
    _add_fc1_option(parser)


def _request_plan(args: argparse.Namespace) -> ExecutionPlan:
    from infeream.api import load_config, plan

    direct = (
        "prompt",
        "output",
        "reference_image",
        "size",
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
        size = args.size or 512
        request = RequestSpec(
            pack=args.pack,
            prompt=args.prompt,
            output=args.output,
            width=size,
            height=size,
            seed=2026 if args.seed is None else args.seed,
            denoiser=args.denoiser or "q4",
            reference_image=args.reference_image,
        )
        if args.reference_image is None:
            if size != 512:
                raise ValueError("The direct generation profile requires --size 512")
            policy = ExecutionPolicy(
                dit_dtype="bf16",
                block_row_chunk=512,
                attention_query_rows=4096,
                dit_partition="attention-ffn",
                qwen_placement="projection",
            )
            cap = 2048
        else:
            policy = ExecutionPolicy(
                dit_dtype="fp32", block_row_chunk=256, qwen_placement="projection"
            )
            cap = (
                5120
                if size == 512
                and getattr(args, "fc1_precision", None) == "tf32_first_five"
                else 6144
            )
        budget = ResourceBudget(allocator_cap_mib=cap)
        if args.decoder is not None:
            policy = replace(policy, decoder=args.decoder)
    if hasattr(args, "fc1_precision"):
        policy = replace(policy, fc1_precision=args.fc1_precision)
    return plan(request, policy, budget)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="infeream", description="Plan, run and inspect streamed H3 image requests."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("run", "Execute a versioned request"),
        ("plan", "Validate request settings on CPU"),
    ):
        sub = commands.add_parser(name, help=description)
        _add_request_options(sub)
        sub.add_argument(
            "--json", action="store_true", help="Emit the machine-readable report"
        )
    inspect = commands.add_parser(
        "inspect", help="Inspect the local checkpoint pack identity on CPU"
    )
    inspect.add_argument(
        "--json", action="store_true", help="Emit the machine-readable report"
    )
    inspect.add_argument("--pack", type=Path, required=True)
    inspect.add_argument("--denoiser", choices=("q4", "q8"), default="q4")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            from infeream.application.inspection import inspect_pack

            report = {
                "pack": str(args.pack.resolve()),
                "denoiser": args.denoiser,
                "local_pack_stat_sha256": inspect_pack(args.pack, args.denoiser),
            }
            code = 0
        else:
            from infeream.api import execute

            selected = _request_plan(args)
            if args.command == "plan":
                code, report = (
                    0,
                    {**asdict(selected), "assessment": asdict(selected.assessment)},
                )
            else:
                result = execute(selected)
                code, report = result.exit_code, result.report
        if args.json:
            print(json.dumps(report, indent=2, default=str))
        elif args.command == "plan":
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
        elif args.command == "inspect":
            print(
                f"{args.denoiser.upper()} pack {report['pack']}\nLocal identity {report['local_pack_stat_sha256']}"
            )
        else:
            print(f"{result.outcome}: {selected.request.output}")
            if result.observed_policy:
                print(
                    "Observed policy",
                    json.dumps(result.observed_policy, sort_keys=True),
                )
            if result.failure:
                print(str(result.failure), file=sys.stderr)
        if code:
            parser.exit(code)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(getattr(exc, "exit_code", 2), f"{parser.prog}: {exc}\n")
