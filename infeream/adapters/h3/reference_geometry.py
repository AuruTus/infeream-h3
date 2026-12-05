"""Geometry of the bounded single-reference H3 product profile."""

from dataclasses import dataclass

from infeream.adapters.h3.geometry import H3_ALIGNMENT

REFERENCE_LONG_EDGE = 1024
# Bound the host RGB8 decode and FP32 source tensor before allocating either.
MAX_SOURCE_PIXELS = 16_777_216


@dataclass(frozen=True)
class ReferenceGeometry:
    source_width: int
    source_height: int
    content_width: int
    content_height: int
    width: int
    height: int


def reference_geometry(
    source_width: int, source_height: int, *, alignment: int = H3_ALIGNMENT
) -> ReferenceGeometry:
    """Fit to a 1024-pixel long edge, then edge-pad to the model grid."""
    if min(source_width, source_height) <= 0:
        raise ValueError("Reference dimensions must be positive")
    if source_width * source_height > MAX_SOURCE_PIXELS:
        raise ValueError(
            f"Reference exceeds the {MAX_SOURCE_PIXELS}-pixel source limit"
        )
    if alignment <= 0 or REFERENCE_LONG_EDGE % alignment:
        raise ValueError("Reference alignment must divide the profile's long edge")
    longest = max(source_width, source_height)

    def fit(length: int) -> int:
        # Round the uniformly scaled content to the nearest pixel, ties up.
        return max(1, (2 * length * REFERENCE_LONG_EDGE + longest) // (2 * longest))

    def align(length: int) -> int:
        return ((length + alignment - 1) // alignment) * alignment

    w, h = fit(source_width), fit(source_height)
    return ReferenceGeometry(source_width, source_height, w, h, align(w), align(h))


def validate_reference_target(
    source_width: int,
    source_height: int,
    width: int,
    height: int,
    *,
    alignment: int = H3_ALIGNMENT,
) -> None:
    """Accept targets obtained by nearest-cell rounding of a uniform source scale."""
    if min(width, height, source_width, source_height, alignment) <= 0:
        raise ValueError(
            "Reference and target dimensions and alignment must be positive"
        )
    if width % alignment or height % alignment:
        raise ValueError(f"Target dimensions must be multiples of {alignment}")
    # The allowed scales for each rounded side must overlap. Integer products
    # avoid floating-point tolerance and make portrait/landscape symmetric.
    if 2 * abs(width * source_height - height * source_width) > alignment * (
        source_width + source_height
    ):
        raise ValueError(
            "Target aspect ratio differs from the reference beyond alignment rounding"
        )
