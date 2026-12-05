"""H3 image generation workflows."""

from pathlib import Path
from typing import Optional

DEFAULT_EXECUTION = "dag"


def _validate_request(
    prompt: str, width: int, height: int, output: Optional[Path] = None
) -> None:
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("Pixel dimensions must be positive multiples of 32")
    if max(width, height) > 4096 or (width != height and width * height > 2048**2):
        raise ValueError(
            "Target exceeds the H3 limit of 4096 per axis or 4194304 rectangular pixels"
        )
    if not prompt.strip():
        raise ValueError("Supply a text prompt")
    if output is not None:
        from infeream.workflows.h3_image.artifacts import validate_output_format

        validate_output_format(output)
