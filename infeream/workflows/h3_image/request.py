"""Execute an explicit image request in one owned H3 session."""

from pathlib import Path
from typing import Optional

from infeream.workflows.h3_image import (
    DEFAULT_EXECUTION,
    _validate_request,
)
from infeream.workflows.h3_image.edit_policy import (
    FC1Precision,
    require_isolated_fc1_worker,
)


def run_request(
    pack: Path,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    output: Path,
    *,
    diagnostics: Optional[Path] = None,
    reference_image: Optional[Path] = None,
    device: str = "cuda",
    denoiser: str = "q4",
    unpack: str = "cuda",
    chunk_mib: int = 8,
    packed_cache_mib: int = 0,
    dit_dtype: str = "fp32",
    block_row_chunk: int = 0,
    attention_query_rows: int = 0,
    host_buffers: int = 1,
    dit_slots: int = 1,
    dit_partition: str = "block",
    qwen_placement: Optional[str] = None,
    execution: str = DEFAULT_EXECUTION,
    fc1_precision: FC1Precision = "fp32_highest",
    edit_decoder: Optional[str] = None,
) -> dict:
    _validate_request(prompt, width, height, output)
    from infeream.workflows.h3_image.session import Q4ImageSession

    if reference_image is None and fc1_precision != "fp32_highest":
        raise ValueError("FC1 precision opt-in requires a Q4 reference edit")
    if fc1_precision == "tf32_first_five":
        require_isolated_fc1_worker()
    if qwen_placement is None:
        qwen_placement = "projection" if reference_image is not None else "layer"
    with Q4ImageSession(
        pack,
        device=device,
        denoiser=denoiser,
        unpack=unpack,
        chunk_mib=chunk_mib,
        packed_cache_mib=packed_cache_mib,
        dit_dtype=dit_dtype,
        block_row_chunk=block_row_chunk,
        attention_query_rows=attention_query_rows,
        host_buffers=host_buffers,
        dit_slots=dit_slots,
        dit_partition=dit_partition,
        qwen_placement=qwen_placement,
        execution=execution,
    ) as session:
        return session.run_request(
            prompt,
            width,
            height,
            seed,
            output,
            diagnostics=diagnostics,
            reference_image=reference_image,
            fc1_precision=fc1_precision,
            edit_decoder=edit_decoder,
        )
