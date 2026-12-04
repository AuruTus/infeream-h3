"""Execute the local H3-Image transformer with bounded CUDA block storage."""

from collections.abc import Mapping
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Union

import torch

from infeream.module.denoisers.image import ImageConfig, ImageDenoiser
from infeream.module.denoisers.image_block import BlockConfig, ImageTransformerBlock
from infeream.graph import GraphNode, ModelDAG
from infeream.planning import (
    BlockEstimate,
    ByteUnit,
    ResourceBudget,
    estimate_partition,
)
from infeream.runtime import (
    ExecutionScheduler,
    ShardReadPlan,
    StreamingResult,
    StreamingSession,
)


_LOCAL_STREAMING_BUDGET = ResourceBudget(
    vram_bytes=8 * ByteUnit.GiB,
    ram_bytes=16 * ByteUnit.GiB,
    h2d_bytes_per_second=12 * ByteUnit.GiB,
    reserved_vram_bytes=1 * ByteUnit.GiB,
    reserved_ram_bytes=3 * ByteUnit.GiB,
)


def open_block_session(
    config: BlockConfig,
    index: Path,
    prefixes: Mapping[str, str],
    *,
    dtype: torch.dtype,
    pinned_cap_bytes: int,
    group_size: int = 1,
    slots: int = 2,
    chunk_count: int = 2,
    reader_method: str = "pread",
    device: Union[str, torch.device] = "cuda",
) -> StreamingSession:
    """Open an indexed H3 image block stack in the insertion order of prefixes."""
    if group_size < 1:
        raise ValueError("group-size must be positive")
    with torch.device("meta"):
        template = ImageTransformerBlock(config).to(dtype)
    ids = tuple(prefixes)
    stages = [ids[i : i + group_size] for i in range(0, len(ids), group_size)]
    reader = ShardReadPlan(template, index, prefixes).open_reader(reader_method)
    try:
        return StreamingSession(
            template,
            reader,
            stages,
            pinned_cap_bytes=pinned_cap_bytes,
            slots=slots,
            chunk_count=chunk_count,
            device=device,
        )
    except BaseException:
        reader.close()
        raise


def stream_blocks(
    config: BlockConfig,
    checkpoints: dict[str, Path],
    hidden: torch.Tensor,
    context: tuple[torch.Tensor, ...],
    group_size: int,
    prefetch_depth: int,
) -> StreamingResult:
    names = tuple(checkpoints)
    if group_size < 1:
        raise ValueError("group-size must be positive")
    with torch.device("meta"):
        template = ImageTransformerBlock(config).to(hidden.dtype)
    runtime = ExecutionScheduler(template, checkpoints)
    batch, rows, _ = hidden.shape
    # Conservative scratch estimate includes FP32 attention scratch even for lower-precision inputs.
    activation = 2 * hidden.numel() * hidden.element_size()
    workspace = (
        torch.float32.itemsize
        * batch
        * rows
        * (
            config.num_attention_heads * rows
            + 12 * config.hidden_size
            + 3 * config.ffn_dim
        )
    )
    estimates = tuple(
        BlockEstimate(n, runtime.loader.block_bytes, 0.001, activation, workspace)
        for n in names
    )
    budget = _LOCAL_STREAMING_BUDGET
    groups = [estimates[i : i + group_size] for i in range(0, len(names), group_size)]
    plan = estimate_partition(groups, budget, prefetch_depth)
    graph = ModelDAG(tuple(map(GraphNode, names)), tuple(pairwise(names)))
    return runtime.run(graph, plan, budget, hidden, shared_inputs=context)


@torch.inference_mode()
def stream_denoising_step(
    config: ImageConfig,
    boundaries: ImageDenoiser,
    checkpoints: dict[str, Path],
    inputs: dict[str, torch.Tensor],
    step: int,
    group_size: int,
    prefetch_depth: int,
) -> StreamingResult:
    """Run resident projections and the selected velocity head around a streamed stack."""
    if len(checkpoints) != config.num_layers or len(boundaries.transformer_blocks):
        raise ValueError("Supply one checkpoint per layer and a boundary-only denoiser")
    if not 0 <= step < len(boundaries.pdd_proj_out):
        raise ValueError("No output head for this sampling step")
    boundaries = boundaries.to("cuda").eval()
    tensors = {name: value.to("cuda") for name, value in inputs.items()}
    hidden, time, indices, cos, sin = boundaries.prepare_inputs(**tensors)
    result = stream_blocks(
        config,
        checkpoints,
        hidden,
        (time, indices, cos, sin),
        group_size,
        prefetch_depth,
    )
    velocity = boundaries.finish(
        result.output,
        time,
        tensors["timestep_indices"],
        tensors["image_indices"],
        step,
    )
    return replace(result, output=velocity)
