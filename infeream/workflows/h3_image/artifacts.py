"""Stage H3 output files and verify decoded RGB on the host."""

import hashlib
import os
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from PIL import Image, UnidentifiedImageError

from infeream.adapters.h3.reference_geometry import (
    reference_geometry,
    validate_reference_target,
)


@contextmanager
def _staged_files(
    output: Path, diagnostics: Optional[Path]
) -> Generator[tuple[Path, Optional[Path], Callable[[], None]]]:
    """Stage on each destination filesystem, keeping an existing image until commit."""
    output = Path(output)
    image_name = output.name
    # Publish to the requested directory entry. Following the last link can overwrite
    # its source or misclassify an external link as an image bundled with diagnostics.
    output = output.parent.resolve() / image_name
    with ExitStack() as cleanup:
        staged_diagnostics = None
        if diagnostics is not None:
            diagnostics = Path(diagnostics).absolute()
            if diagnostics.exists() or diagnostics.is_symlink():
                raise FileExistsError(f"Diagnostics destination exists: {diagnostics}")
            if (
                output == diagnostics.resolve()
                or output in diagnostics.resolve().parents
            ):
                raise ValueError(
                    "Image output cannot be a diagnostics directory or its parent"
                )
            diagnostics.parent.mkdir(parents=True, exist_ok=True)
            scratch = cleanup.enter_context(TemporaryDirectory(dir=diagnostics.parent))
            staged_diagnostics = Path(scratch) / "diagnostics"
            staged_diagnostics.mkdir()

        # The image can also be an immediate child of the new diagnostics directory.
        bundled = diagnostics is not None and output.parent == diagnostics.resolve()
        if bundled:
            assert staged_diagnostics is not None
            image = staged_diagnostics / image_name
        else:
            scratch = cleanup.enter_context(TemporaryDirectory(dir=output.parent))
            image = Path(scratch) / image_name

        def publish() -> None:
            if diagnostics is None or staged_diagnostics is None:
                image.replace(output)
                return
            # Claim exclusively even if another request published during inference.
            diagnostics.mkdir()
            try:
                staged_diagnostics.replace(diagnostics)
            except BaseException:
                diagnostics.rmdir()
                raise
            if not bundled:
                try:
                    image.replace(output)
                except BaseException:
                    # Return our bundle to the temporary directory for cleanup.
                    diagnostics.rename(staged_diagnostics)
                    raise

        yield image, staged_diagnostics, publish


PUBLICATION_NOTE = "H3 artifact staging or publication failed."


@contextmanager
def _stage_request_files(output: Path, diagnostics: Optional[Path]):
    with ExitStack() as stack:
        try:
            image, bundle, commit = stack.enter_context(
                _staged_files(output, diagnostics)
            )
        except OSError as exc:
            exc.add_note(PUBLICATION_NOTE)
            raise

        def publish():
            try:
                commit()
            except OSError as exc:
                exc.add_note(PUBLICATION_NOTE)
                raise

        yield image, bundle, publish


def validate_output_format(path: Path) -> None:
    """Check whether Pillow has a save handler for this output suffix."""
    suffix = os.path.splitext(path)[1].lower()
    if Image.registered_extensions().get(suffix) not in Image.SAVE:
        raise ValueError(f"No installed Pillow writer for output extension {suffix!r}")


def _validate_edit_output(reference: Path, output: Path) -> None:
    if output.resolve() == reference.resolve():
        raise ValueError("Supply a separate output path for the edited image")
    if output.suffix.lower() != ".png":
        raise ValueError("Supply a separate PNG output for the edited image")


@contextmanager
def _open_edit_reference(
    path: Path, *, target: Optional[tuple[int, int]] = None
) -> Generator[Image.Image]:
    try:
        image = Image.open(path)
    except (Image.DecompressionBombError, UnidentifiedImageError, SyntaxError) as error:
        raise ValueError(f"Cannot read reference image {path}: {error}") from error
    with image:
        if image.mode != "RGB" or getattr(image, "is_animated", False):
            raise ValueError("Editing requires a single-frame RGB reference")
        reference_geometry(*image.size)
        if target is not None:
            validate_reference_target(*image.size, *target)
        yield image


def decoded_rgb(path, size):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != size:
            raise ValueError("Output does not match the requested RGB8 dimensions")
        return _rgb_digest(image)


def _rgb_digest(image):
    # Pillow decodes the image once. Bound each additional packed RGB buffer
    # to 1 MiB, or a single row for images wider than that.
    rows = max(1, (1 << 20) // (3 * image.width))
    if image.height <= rows:
        return hashlib.sha256(image.tobytes()).hexdigest()
    digest = hashlib.sha256()
    for top in range(0, image.height, rows):
        bottom = min(top + rows, image.height)
        with image.crop((0, top, image.width, bottom)) as strip:
            digest.update(strip.tobytes())
    return digest.hexdigest()


def save_verified_png(raw, path, size):
    """Write a static PNG and verify its container and decoded RGB before publication."""
    # Bind the receipt to the generated HWC bytes before Pillow interprets the array.
    # The CPU tensor view can be strided; pack at most 1 MiB or one wide row at a time.
    rows = max(1, (1 << 20) // (3 * size[0]))
    digest = hashlib.sha256()
    for top in range(0, raw.shape[0], rows):
        digest.update(raw[top : top + rows].tobytes(order="C"))
    expected = digest.hexdigest()
    with Image.fromarray(raw) as image:
        image.save(path)
    try:
        with path.open("rb") as stream:
            with Image.open(stream, formats=["PNG"]) as staged:
                if (
                    staged.mode != "RGB"
                    or staged.size != size
                    or getattr(staged, "is_animated", False)
                ):
                    raise ValueError(
                        "Expected a single RGB frame of the requested size"
                    )
                staged.verify()
            # Pillow stops after the first IEND header, before its CRC. Verify
            # that exact chunk and EOF; a second footer could mask corruption.
            stream.seek(-8, os.SEEK_CUR)
            if stream.read(13) != bytes.fromhex("0000000049454e44ae426082"):
                raise ValueError("Missing or corrupt PNG end chunk")
            stream.seek(0)
            if decoded_rgb(stream, size) != expected:
                raise ValueError("Decoded raster differs from the generated image")
    except (OSError, ValueError, SyntaxError) as cause:
        error = RuntimeError(f"Staged PNG failed verification: {cause}")
        error.__dict__["h3_phase"] = "output"
        raise error from cause
    return expected
