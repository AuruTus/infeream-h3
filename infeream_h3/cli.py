"""Generate or edit an image with the MiniMax H3 family."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Optional, get_args

from infeream.api import (
    AssetError,
    ExecutionError,
    ExecutionPlan,
    ExecutionPolicy,
    RequestError,
    RequestSpec,
    ResourceBudget,
    execute,
    load_config,
    plan,
)
from infeream.workflows.h3_image.edit_policy import EDIT_TARGET_SIZES, FC1Precision


def _image_plan(
    pack: Path,
    prompt: str,
    output: Path,
    *,
    seed: int = 2026,
    denoiser: str = "q4",
    reference_image: Optional[Path] = None,
    edit_decoder: Optional[str] = None,
    size: int = 512,
    fc1_precision: FC1Precision = "fp32_highest",
) -> ExecutionPlan:
    # The community image command publishes PNGs and has one text-generation profile.
    if output.suffix.lower() != ".png":
        raise RequestError("The output must be a PNG")
    edit = reference_image is not None
    if not edit and size != 512:
        raise RequestError("The text-to-image profile requires a 512-square target")
    request = RequestSpec(
        pack=pack,
        prompt=prompt,
        output=output,
        seed=seed,
        denoiser=denoiser,
        width=size,
        height=size,
        reference_image=reference_image,
    )
    policy = ExecutionPolicy(
        dit_dtype="fp32" if edit else "bf16",
        block_row_chunk=256 if edit else 512,
        attention_query_rows=0 if edit else 4096,
        dit_partition="block" if edit else "attention-ffn",
        qwen_placement="projection",
        decoder=edit_decoder if edit_decoder is not None else "native",
        fc1_precision=fc1_precision,
    )
    cap = 6144 if edit else 2048
    if size == 512 and fc1_precision == "tf32_first_five":
        cap = 5120
    return plan(request, policy, ResourceBudget(allocator_cap_mib=cap))


def render(
    pack: Path,
    prompt: str,
    output: Path,
    *,
    seed: int = 2026,
    denoiser: str = "q4",
    reference_image: Optional[Path] = None,
    edit_decoder: Optional[str] = None,
    size: int = 512,
    fc1_precision: FC1Precision = "fp32_highest",
) -> dict:
    """Run the community image profile and return its native JSON receipt."""
    selected = _image_plan(
        pack,
        prompt,
        output,
        seed=seed,
        denoiser=denoiser,
        reference_image=reference_image,
        edit_decoder=edit_decoder,
        size=size,
        fc1_precision=fc1_precision,
    )
    return execute(selected).report


def _image_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--reference-image",
        type=Path,
        action="append",
        help="One 512×512 RGB reference image",
    )
    parser.add_argument(
        "--edit-decoder",
        choices=("legacy-v1", "quintic-v1"),
        help="Q4 reference edits only (default: legacy-v1)",
    )
    parser.add_argument(
        "--size",
        type=int,
        choices=EDIT_TARGET_SIZES,
        default=512,
        help="Square target size; text-to-image uses 512",
    )
    parser.add_argument(
        "--fc1-precision",
        choices=get_args(FC1Precision),
        default="fp32_highest",
        help="Experimental five-step TF32 for Q4 editing, or exact FP32 (default)",
    )


def _run(parser: argparse.ArgumentParser, argv: Optional[list[str]]) -> None:
    args = vars(parser.parse_args(argv))
    try:
        if "config" in args:
            selected = plan(*load_config(args["config"]))
            print(json.dumps(asdict(selected), indent=2, default=str))
            return
        references = args["reference_image"]
        if references:
            if len(references) != 1:
                parser.error("Supply exactly one --reference-image per edit")
            args["reference_image"] = references[0]
        if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
            os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        result = execute(_image_plan(**args))
        print(result.report_json)
        if result.exit_code:
            parser.exit(result.exit_code)
    except (RequestError, ExecutionError) as exc:
        receipt = getattr(exc.__cause__, "h3_edit_receipt", None)
        if receipt is not None:
            print(json.dumps(receipt))
        # The community commands historically classify inaccessible input assets as usage errors.
        parser.exit(
            2 if isinstance(exc, AssetError) else exc.exit_code,
            f"{parser.prog}: {exc}\n",
        )


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    image = commands.add_parser("image", help="Generate or edit with MiniMax H3 Image")
    _image_arguments(image)
    image.add_argument(
        "--denoiser",
        choices=("q4", "q8"),
        default="q4",
        help="Image denoiser quantization; reference editing requires Q4",
    )
    preview = commands.add_parser(
        "plan", help="Validate a TOML request without initializing CUDA"
    )
    preview.add_argument("--config", type=Path, required=True)
    _run(parser, argv)


def q4_main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate or edit with MiniMax H3 Image Q4"
    )
    _image_arguments(parser)
    _run(parser, argv)
