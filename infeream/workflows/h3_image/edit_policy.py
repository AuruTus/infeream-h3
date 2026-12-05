"""Static admission for H3 reference-edit geometry and precision profiles."""

import sys
from threading import current_thread, main_thread
from typing import Literal, Optional, Union

from infeream.adapters.h3.geometry import validate_target_dimensions

FC1Precision = Literal["fp32_highest", "tf32_first_five"]
EDIT_TARGET_SIZES = (512, 1024, 2048)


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
) -> None:
    """Validate resolved settings; dynamic allocator admission stays with the renderer."""
    validate_target_dimensions(width, height)
    if fc1_precision == "tf32_first_five" and (
        width != height or width not in EDIT_TARGET_SIZES
    ):
        raise ValueError(
            "Five-step FC1 edit targets must be 512, 1024 or 2048 pixels square"
        )
    if not cap_mib or cap_mib < 0:
        raise ValueError("Reference editing requires an explicit native allocator cap")
    if fc1_precision not in ("fp32_highest", "tf32_first_five"):
        raise ValueError("Unknown FC1 precision policy")
    if (width, height) == (512, 512) and fc1_precision == "fp32_highest":
        return  # Preserve all previously supported 512-square edit configurations.
    expected_cap = 5120 if (width, height) == (512, 512) else 6144
    if cap_mib != expected_cap:
        raise ValueError(
            f"This {width}x{height} edit requires a {expected_cap} MiB cap"
        )
    if (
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


def require_isolated_fc1_worker() -> None:
    """Only the single synchronous renderer in the dedicated interpreter may enable TF32."""
    spec = getattr(sys.modules["__main__"], "__spec__", None)
    if (
        getattr(spec, "name", None) != "infeream.workflows.h3_image.edit_worker"
        or current_thread() is not main_thread()
    ):
        raise ValueError("tf32_first_five requires the isolated capped edit worker")
