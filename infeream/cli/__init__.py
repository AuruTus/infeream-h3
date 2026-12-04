"""Unified application entry point."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional, get_args

from infeream.application.contracts import FC1Precision
from infeream_h3.cli import q4_main as q4_main
from infeream_h3.cli import render as render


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
    args_in = sys.argv[1:] if argv is None else argv
    if args_in[:1] == ["image"]:
        from infeream_h3.cli import main as community_main

        return community_main(args_in)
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
    bench = commands.add_parser("bench", help="Run benchmark suites")
    runner = bench.add_subparsers(dest="operation", required=True).add_parser("run")
    runner.add_argument("--config", type=Path, required=True)
    runner.add_argument(
        "--suite",
        choices=("h3-image-baseline",),
        default="h3-image-baseline",
    )
    runner.add_argument("--dry-run", action="store_true")
    research = commands.add_parser(
        "research", help="Delegate to the research tools in a checkout"
    )
    research.add_argument(
        "--checkout",
        type=Path,
        default=Path(os.environ.get("INFEREAM_RESEARCH_ROOT", ".")),
    )
    research.add_argument("operation", choices=("status", "trace"))
    research.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.command == "research":
            root = args.checkout.resolve()
            script = root / "scripts" / "research" / f"{args.operation}.py"
            if not script.is_file():
                parser.error(
                    "Supply a research checkout via --checkout or INFEREAM_RESEARCH_ROOT"
                )
            code = subprocess.run(
                [sys.executable, str(script), *args.arguments], cwd=root, check=False
            ).returncode
            if code:
                parser.exit(code)
            return
        if args.command == "bench":
            from infeream.cli.benchmark import command

            code = command(args)
            if code:
                parser.exit(code)
            return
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
