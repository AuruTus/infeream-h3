"""CPU-only resolution selection for the released H3 image model."""

from dataclasses import dataclass
from math import floor, isfinite, sqrt

# The released VAE compresses by 16 and the DiT projects 2-by-2 latent patches.
H3_ALIGNMENT = 32
H3_MAX_DIMENSION = 4096
H3_MAX_PIXELS = 2048**2


@dataclass(frozen=True)
class ResolvedResolution:
    width: int
    height: int
    actual_megapixels: float
    aspect_ratio_deviation: float


def _positive_integer(value: int) -> bool:
    return type(value) is int and value > 0


def _validate_dimensions(
    width: int,
    height: int,
    alignment: int,
    min_dimension: int,
    max_dimension: int,
    max_pixels: int,
) -> None:
    if not _positive_integer(width) or not _positive_integer(height):
        raise ValueError("Supply a positive integer width and height")
    if width % alignment or height % alignment:
        raise ValueError(f"Pixel dimensions must be multiples of {alignment}")
    if min(width, height) < min_dimension or max(width, height) > max_dimension:
        raise ValueError(
            f"Resolved dimensions exceed the dimension limits ({min_dimension} to {max_dimension})"
        )
    if width * height > max_pixels:
        raise ValueError(f"Aligned resolution exceeds the {max_pixels}-pixel budget")


def validate_target_dimensions(width: int, height: int) -> None:
    """Validate an exact H3 product target independently of resolution selection or GPU policy."""
    _validate_dimensions(
        width, height, H3_ALIGNMENT, H3_ALIGNMENT, H3_MAX_DIMENSION, H3_MAX_PIXELS
    )


def resolve_resolution(
    *,
    width: int | None = None,
    height: int | None = None,
    megapixels: float | None = None,
    aspect_ratio: float | None = None,
    source_width: int | None = None,
    source_height: int | None = None,
    alignment: int = H3_ALIGNMENT,
    min_dimension: int = H3_ALIGNMENT,
    max_dimension: int = H3_MAX_DIMENSION,
    max_pixels: int = H3_MAX_PIXELS,
) -> ResolvedResolution:
    """Resolve exact pixels or decimal megapixels. All budgets apply to the result.

    Megapixel mode rounds each scaled edge to its nearest aligned size, with
    ties rounded up. The reported deviation is the absolute relative change
    in width/height from the requested (or source) aspect ratio.
    """
    if not all(
        _positive_integer(n)
        for n in (alignment, min_dimension, max_dimension, max_pixels)
    ):
        raise ValueError("Resolution limits and alignment must be positive integers")
    if min_dimension > max_dimension:
        raise ValueError("Resolution minimum exceeds maximum")
    if (source_width is None) != (source_height is None):
        raise ValueError("Supply both source dimensions")
    ratio = aspect_ratio
    if source_width is not None and source_height is not None:
        if not _positive_integer(source_width) or not _positive_integer(source_height):
            raise ValueError("Source dimensions must be positive integers")
        if aspect_ratio is not None:
            raise ValueError("Choose either source dimensions or an aspect ratio")
        ratio = source_width / source_height

    if megapixels is None:
        if aspect_ratio is not None:
            raise ValueError("An aspect ratio requires megapixels")
        if width is None or height is None:
            raise ValueError("Supply a positive integer width and height")
    else:
        if width is not None or height is not None:
            raise ValueError("Choose either width and height or megapixels")
        if ratio is None:
            ratio = 1.0
        if not isfinite(ratio) or ratio <= 0:
            raise ValueError("Aspect ratio must be positive and finite")
        pixels = megapixels * 1_000_000
        if not isfinite(pixels) or not min_dimension**2 <= pixels <= max_pixels:
            raise ValueError(
                "Requested megapixels exceed the configured resolution limits"
            )
        ideal_width, ideal_height = sqrt(pixels * ratio), sqrt(pixels / ratio)
        if max(ideal_width, ideal_height) > max_dimension + alignment / 2:
            raise ValueError("Requested aspect ratio exceeds the dimension limit")
        width = floor(ideal_width / alignment + 0.5) * alignment
        height = floor(ideal_height / alignment + 0.5) * alignment

    _validate_dimensions(
        width, height, alignment, min_dimension, max_dimension, max_pixels
    )
    deviation = abs((width / height) / ratio - 1.0) if ratio is not None else 0.0
    return ResolvedResolution(width, height, width * height / 1_000_000, deviation)
