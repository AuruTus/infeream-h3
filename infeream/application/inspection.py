"""Host-only queries used by the image request commands."""

import hashlib
import json
from pathlib import Path

from infeream.adapters.h3.assets import DENOISER_FILES
from infeream.planning.q4_calibration import local_pack_identity

PRUNED_DENOISERS = ("pruned-int8", "pruned-bf16")


def available_denoisers(*, include_pruned: bool = False) -> tuple[str, ...]:
    """The private GGUF worker uses only the original choices."""
    return (
        (*DENOISER_FILES, *PRUNED_DENOISERS)
        if include_pruned
        else tuple(DENOISER_FILES)
    )


def inspect_pack(pack: Path, denoiser: str) -> str:
    """Identify the requested local weight files without starting a renderer."""
    if denoiser in PRUNED_DENOISERS:
        # Use the same files and ConvRot fallback as the renderer. Stat only.
        from infeream.workflows.h3_image.bf16_request import (
            _pack_state,
            resolve_image_dit_path,
        )

        dit = resolve_image_dit_path(pack, denoiser=denoiser)
        state = _pack_state(pack, dit_path=dit)
        identity = json.dumps([dit.name, state], sort_keys=True).encode()
        return hashlib.sha256(identity).hexdigest()
    return local_pack_identity(pack, denoiser)
