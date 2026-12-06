"""Inspect the installed product profiles without CUDA or model weight loading."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import get_args

from infeream.api import (
    RequestSpec,
    ResourceBudget,
    resolve_capability,
)
from infeream.application.contracts import DECODERS, FC1Precision


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", choices=("text_to_image", "reference_edit"))
    parser.add_argument("--pack", type=Path, default=Path("."))
    parser.add_argument("--denoiser", default="q4")
    parser.add_argument("--precision", choices=("bf16", *get_args(FC1Precision)))
    parser.add_argument(
        "--decoder",
        default="native",
        help="native (standard), legacy-v1, quintic-v1 or quintic-v2",
    )
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--qualification-receipt",
        type=Path,
        help="Verify a reviewed numerical receipt against the installed model files",
    )
    parser.add_argument(
        "--device-profile",
        help="Exact GPU and software profile of the intended execution environment",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Match a qualification produced with diagnostics enabled",
    )
    parser.add_argument("--prompt", default="Inspect H3 capability")
    parser.add_argument("--reference-image", type=Path)
    parser.add_argument("--allocator-cap-mib", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json", action="store_true")


def _catalog(directory: Path) -> dict:
    tasks = {}
    for task in ("text_to_image", "reference_edit"):
        edit = task == "reference_edit"
        request = RequestSpec(
            directory,
            "catalog",
            directory / "output.png",
            reference_image=directory / "offline.png" if edit else None,
        )
        tasks[task] = {
            "denoisers": [
                d
                for d in ("q4", "q8")
                if resolve_capability(replace(request, denoiser=d)).supported
            ],
            "decoders": [
                d for d in DECODERS if resolve_capability(request, decoder=d).supported
            ],
            "precisions": [
                p
                for p in ("bf16", *get_args(FC1Precision))
                if resolve_capability(request, precision=p).supported
            ],
        }
    return {
        "tasks": tasks,
        "qualification": "Exact deployment and fixture evidence required.",
    }


def command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.qualification_receipt and (
        not args.task
        or not args.device_profile
        or (args.task == "reference_edit" and not args.reference_image)
    ):
        parser.error(
            "--qualification-receipt requires an exact task, --device-profile and the edit reference when applicable"
        )
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if args.task is None:
            result = _catalog(directory)
        else:
            edit = args.task == "reference_edit"
            if args.reference_image and not edit:
                parser.error("--reference-image requires --task reference_edit")
            request = RequestSpec(
                args.pack,
                args.prompt,
                directory / "output.png",
                args.width,
                args.height,
                seed=args.seed,
                diagnostics=directory / "diagnostics" if args.diagnostics else None,
                denoiser=args.denoiser,
                reference_image=(args.reference_image or directory / "offline.png")
                if edit
                else None,
            )
            budget = (
                ResourceBudget(allocator_cap_mib=args.allocator_cap_mib)
                if args.allocator_cap_mib is not None
                else None
            )
            result = asdict(
                resolve_capability(
                    request,
                    budget=budget,
                    precision=args.precision,
                    decoder=args.decoder,
                    device=args.device,
                    qualification_receipt=args.qualification_receipt,
                    device_profile=args.device_profile,
                )
            )
    if args.json or args.task is None:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(
            f"Supported {result['supported']}, qualified {result['qualified']}, static admission {result['admission']}."
        )
        for reason in (*result["reasons"], *result["missing_qualification"]):
            print(reason)
    return 0
