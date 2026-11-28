"""Stage H3 output files and verify decoded RGB on the host."""

import hashlib
import os
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from PIL import Image


@contextmanager
def _stage_request_files(
    output: Path, diagnostics: Optional[Path]
) -> Generator[tuple[Path, Optional[Path], Callable[[], None]]]:
    """Stage on each destination filesystem, keeping an existing image until commit."""
    image_name = Path(output).name
    output = Path(output).resolve()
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


def validate_output_format(path: Path) -> None:
    """Check whether Pillow has a save handler for this output suffix."""
    suffix = os.path.splitext(path)[1].lower()
    if Image.registered_extensions().get(suffix) not in Image.SAVE:
        raise ValueError(f"No installed Pillow writer for output extension {suffix!r}")


def decoded_rgb(path, size):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != size:
            raise ValueError("Output does not match the requested RGB8 dimensions")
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
