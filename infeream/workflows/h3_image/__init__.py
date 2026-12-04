"""H3 image generation workflows."""

from pathlib import Path
from typing import Optional

DEFAULT_EXECUTION = "dag"


def _validate_request(
    prompt: str, width: int, height: int, output: Optional[Path] = None
) -> None:
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("Pixel dimensions must be positive multiples of 32")
    if not prompt.strip():
        raise ValueError("Supply a text prompt")
    if output is not None:
        from infeream.workflows.h3_image.artifacts import validate_output_format

        validate_output_format(output)
