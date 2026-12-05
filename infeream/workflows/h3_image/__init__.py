"""H3 image generation workflows."""

from pathlib import Path
from typing import Optional

from infeream.adapters.h3.geometry import validate_target_dimensions

DEFAULT_EXECUTION = "dag"


def _validate_request(
    prompt: str, width: int, height: int, output: Optional[Path] = None
) -> None:
    validate_target_dimensions(width, height)
    if not prompt.strip():
        raise ValueError("Supply a text prompt")
    if output is not None:
        from infeream.workflows.h3_image.artifacts import validate_output_format

        validate_output_format(output)
