"""Unified application entry point."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional, get_args

from infeream.application.contracts import FC1Precision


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
        sub.add_argument("--config", type=Path, required=True)
        _add_fc1_option(sub)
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
            from infeream.api import execute, load_config, plan

            request, policy, budget = load_config(args.config)
            if hasattr(args, "fc1_precision"):
                policy = replace(policy, fc1_precision=args.fc1_precision)
            selected = plan(request, policy, budget)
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
