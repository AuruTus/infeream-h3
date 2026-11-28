"""Stream inference for the MiniMax H3 family."""

import argparse
import json
import os
from pathlib import Path
from typing import Optional

from infeream.workflows.h3_image import EDIT_DECODERS, _validate_edit_decoder


def render(
    pack: Path,
    prompt: str,
    output: Path,
    *,
    seed: int = 2026,
    denoiser: str = "q4",
    reference_image: Optional[Path] = None,
    edit_decoder: Optional[str] = None,
) -> dict:
    """Run one qualified request and publish a PNG after allocator verification."""
    _validate_edit_decoder(edit_decoder, reference_image)
    if denoiser not in ("q4", "q8"):
        raise ValueError("Choose the q4 or q8 H3 Image denoiser")
    if reference_image is not None and denoiser != "q4":
        raise ValueError("Reference editing requires the q4 denoiser")
    if not prompt.strip():
        raise ValueError("Supply a nonempty prompt")
    if output.suffix.lower() != ".png":
        raise ValueError("The output must be a PNG")
    if reference_image is not None:
        from PIL import Image

        if output.resolve() == reference_image.resolve():
            raise ValueError("Supply a separate output path for the edited image")
        with Image.open(reference_image) as ref:
            if ref.mode != "RGB" or ref.size != (512, 512):
                raise ValueError("Supply a 512-square RGB reference")

    from infeream.workflows.h3_image.capped_request import render_capped
    from infeream.workflows.h3_image.session import Q4ImageSession

    edit = reference_image is not None

    def generate(
        pack,
        prompt,
        output,
        reference_image,
        diagnostics,
        width,
        height,
        seed,
        device,
        denoiser,
        edit_decoder=None,
    ):
        with Q4ImageSession(
            pack,
            device=device,
            denoiser=denoiser,
            unpack="cuda",
            chunk_mib=8,
            packed_cache_mib=0,
            dit_dtype="fp32" if edit else "bf16",
            block_row_chunk=256 if edit else 512,
            attention_query_rows=0 if edit else 4096,
            host_buffers=1,
            dit_slots=1,
            dit_partition="block" if edit else "attention-ffn",
            qwen_placement="projection",
            execution="dag",
        ) as session:
            return session.run_request(
                prompt,
                width,
                height,
                seed,
                output,
                reference_image=reference_image,
                diagnostics=diagnostics,
                edit_decoder=edit_decoder,
            )

    return render_capped(
        generate,
        dict(
            pack=pack,
            denoiser=denoiser,
            prompt=prompt,
            output=output,
            reference_image=reference_image,
            width=512,
            height=512,
            seed=seed,
            diagnostics=None,
            **({"edit_decoder": edit_decoder or "legacy-v1"} if edit else {}),
        ),
        6144 if edit else 2048,
    )


def _image_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--edit-decoder",
        choices=EDIT_DECODERS,
        help="Q4 reference edits only (default: legacy-v1)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--reference-image",
        type=Path,
        action="append",
        help="One 512×512 RGB image to edit",
    )


def _run(parser: argparse.ArgumentParser) -> None:
    options = parser.parse_args()
    if options.reference_image is not None:
        if len(options.reference_image) != 1:
            parser.error("Supply exactly one --reference-image per edit")
        options.reference_image = options.reference_image[0]
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    try:
        report = render(**vars(options))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(report, indent=2))
    outcome = report["allocator_limit"]["outcome"]
    if outcome != "completed":
        parser.exit(3 if outcome == "cuda_oom" else 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_subparsers(required=True, metavar="MODEL")
    image = models.add_parser("image", help="Generate or edit with MiniMax H3 Image")
    _image_arguments(image)
    image.add_argument(
        "--denoiser",
        choices=("q4", "q8"),
        default="q4",
        help="Image denoiser quantization (default: q4). Reference editing requires q4.",
    )
    _run(parser)


def q4_main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate or edit with MiniMax H3 Image Q4"
    )
    _image_arguments(parser)
    _run(parser)


if __name__ == "__main__":
    main()
