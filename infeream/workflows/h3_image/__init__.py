"""H3 image generation workflows."""

DEFAULT_EXECUTION = "dag"


def _validate_request(prompt: str, width: int, height: int) -> None:
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("Pixel dimensions must be positive multiples of 32")
    if not prompt.strip():
        raise ValueError("Supply a text prompt")
