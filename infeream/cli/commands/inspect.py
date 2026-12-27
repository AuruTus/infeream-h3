"""Inspect the requested local pack without starting an inference worker."""

import argparse
import json
from pathlib import Path

from infeream.application.inspection import available_denoisers, inspect_pack


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json", action="store_true", help="Emit the machine-readable report"
    )
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument(
        "--denoiser", choices=available_denoisers(include_pruned=True), default="q4"
    )


def command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    report = {
        "pack": str(args.pack.resolve()),
        "denoiser": args.denoiser,
        "local_pack_stat_sha256": inspect_pack(args.pack, args.denoiser),
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"{args.denoiser.upper()} pack {report['pack']}\nLocal identity {report['local_pack_stat_sha256']}"
        )
