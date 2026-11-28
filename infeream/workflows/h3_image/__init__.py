"""H3 image generation workflows."""

from pathlib import Path
from typing import Optional

DEFAULT_EXECUTION = "dag"
EDIT_DECODERS = ("legacy-v1", "quintic-v1")


def _validate_edit_decoder(
    edit_decoder: Optional[str], reference_image: Optional[Path]
) -> None:
    if edit_decoder is None:
        return
    if reference_image is None:
        raise ValueError("An edit decoder requires a reference image")
    if edit_decoder not in EDIT_DECODERS:
        raise ValueError(
            f"Unknown edit decoder {edit_decoder!r}; choose from {EDIT_DECODERS}"
        )


def _validate_request(prompt: str, width: int, height: int) -> None:
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("Pixel dimensions must be positive multiples of 32")
    if not prompt.strip():
        raise ValueError("Supply a text prompt")
