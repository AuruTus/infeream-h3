"""Released pruned H3 image denoisers in a local pack."""

DENOISER_FILES = {
    "q4": "minimax_h3_image_pruned-Q4_K_M.gguf",
    "q8": "minimax_h3_image_pruned-Q8_0.gguf",
}


class InvalidImageCheckpoint(ValueError):
    """A pruned image container or its model metadata could not be parsed."""


def denoiser_filename(denoiser: str) -> str:
    try:
        return DENOISER_FILES[denoiser]
    except KeyError as error:
        raise ValueError(
            f"Unknown H3 denoiser {denoiser!r}; choose q4 or q8"
        ) from error
