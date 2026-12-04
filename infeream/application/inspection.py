"""Host-only queries used by the image request commands."""

from pathlib import Path

from infeream.adapters.h3.assets import DENOISER_FILES
from infeream.planning.q4_calibration import local_pack_identity


def available_denoisers() -> tuple[str, ...]:
    return tuple(DENOISER_FILES)


def inspect_pack(pack: Path, denoiser: str) -> str:
    """Identify the requested local weight files without starting a renderer."""
    return local_pack_identity(pack, denoiser)
