"""Resolve user-facing H3 geometry before constructing an exact request."""

from pathlib import Path

from infeream.adapters.h3.geometry import ResolvedResolution, resolve_resolution


def select_resolution(
    *,
    size: int | None,
    width: int | None,
    height: int | None,
    megapixels: float | None,
    aspect_ratio: float | None,
    reference_image: Path | None,
) -> ResolvedResolution:
    """Select a direct request's dimensions, using the edit source ratio in MP mode."""
    if size is not None:
        if width is not None or height is not None or megapixels is not None:
            raise ValueError("--size conflicts with --width, --height and --megapixels")
        width = height = size
    elif width is None and height is None and megapixels is None:
        width = height = 512
    source_width = source_height = None
    if reference_image is not None and megapixels is not None:
        if aspect_ratio is not None:
            raise ValueError("Megapixel editing uses the reference aspect ratio")
        from infeream.workflows.h3_image.artifacts import _open_edit_reference

        with _open_edit_reference(reference_image) as image:
            source_width, source_height = image.size
    return resolve_resolution(
        width=width,
        height=height,
        megapixels=megapixels,
        aspect_ratio=aspect_ratio,
        source_width=source_width,
        source_height=source_height,
    )
