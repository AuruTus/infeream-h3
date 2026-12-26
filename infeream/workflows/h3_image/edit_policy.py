"""Static admission for H3 reference-edit geometry and precision profiles."""

import sys
from threading import current_thread, main_thread
from typing import Literal, Optional, Union

from infeream.adapters.h3.geometry import validate_target_dimensions

FC1Precision = Literal["fp32_highest", "tf32_first_five"]
DECODERS = ("native", "legacy-v1", "quintic-v1", "quintic-v2")


class EditBudgetError(ValueError):
    """The requested allocator ceiling cannot admit the selected edit profile."""


def validate_decoder(decoder: str, edit: bool, width: int, height: int) -> None:
    """Check task and geometry for VAE tile assembly on a resolved H3 target."""
    if decoder not in DECODERS:
        raise ValueError(f"Unknown H3 decoder assembly: {decoder}")
    if not edit and decoder != "native":
        raise ValueError(f"{decoder} requires a reference edit")
    if decoder == "quintic-v1" and (width, height) != (512, 512):
        raise ValueError("quintic-v1 requires a 512x512 reference edit")


def validate_edit_policy(
    width: int,
    height: int,
    *,
    fc1_precision: str,
    cap_mib: Optional[int],
    dit_dtype: str,
    dit_slots: int,
    dit_partition: str,
    block_row_chunk: int,
    attention_query_rows: int,
    host_buffers: int,
    chunk_mib: Union[int, str],
    packed_cache_mib: int,
    denoiser: str = "q4",
) -> None:
    """Validate resolved settings; dynamic allocator admission stays with the renderer."""
    validate_target_dimensions(width, height)
    if denoiser not in ("q4", "q8"):
        raise ValueError("Reference editing requires a Q4 or Q8 denoiser")
    if fc1_precision not in ("fp32_highest", "tf32_first_five"):
        raise ValueError("Unknown FC1 precision policy")
    if denoiser == "q8" and fc1_precision != "fp32_highest":
        raise ValueError("Q8 editing requires fp32_highest FC1 precision")
    legacy_exact = (
        denoiser == "q4"
        and (width, height) == (512, 512)
        and fc1_precision == "fp32_highest"
    )
    if not legacy_exact and (
        dit_dtype != "fp32"
        or dit_slots != 1
        or dit_partition != "block"
        or block_row_chunk != 256
        or attention_query_rows != 0
        or host_buffers != 1
        or chunk_mib != 8
        or packed_cache_mib != 0
    ):
        raise ValueError(
            "The capped edit profile requires FP32, one whole-block dense slot, "
            "256-row FFN, unchunked attention, one 8 MiB host buffer and zero packed cache"
        )
    if type(cap_mib) is not int or cap_mib <= 0:
        raise EditBudgetError(
            "Reference editing requires an explicit native allocator cap"
        )
    expected_cap = 5120 if (width, height) == (512, 512) else 6144
    if denoiser == "q4" and not legacy_exact and cap_mib != expected_cap:
        raise EditBudgetError(
            f"This {width}x{height} edit requires a {expected_cap} MiB cap"
        )


def require_isolated_fc1_worker() -> None:
    """Only the single synchronous renderer in the dedicated interpreter may enable TF32."""
    spec = getattr(sys.modules["__main__"], "__spec__", None)
    if (
        getattr(spec, "name", None)
        not in (
            "infeream.workflows.h3_image.edit_worker",
            "infeream.workflows.h3_image.probing.edit_worker",
        )
        or current_thread() is not main_thread()
    ):
        raise ValueError("tf32_first_five requires the isolated capped edit worker")
