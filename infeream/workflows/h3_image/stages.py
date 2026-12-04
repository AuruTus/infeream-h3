"""Prepare H3 DiT weight slots and their execution schedule for repeated solver steps."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, Optional

import torch
from torch import Tensor

from infeream.adapters.h3.image_weights import load_packed_layer_into
from infeream.graph import GraphNode, ModelDAG, TensorDependency
from infeream.module.denoisers.image import ImageConfig
from infeream.module.denoisers.image_block import SwiGLU
from infeream.module.denoisers.image_pruned import (
    empty_pruned_image_block,
    run_pruned_block_chunked,
)
from infeream.runtime.graph import ExecutionDAG
from infeream.runtime.two_slot import TwoSlotBlockRunner
from infeream.workflows.h3_image.subblocks import Q4SubblockRunner

if TYPE_CHECKING:
    from infeream.quant.gguf.weights import GGUFWeights
    from infeream.workflows.h3_image.fc1_precision import FC1Dispatch


def plan_dit_chain(count: int, slots: int = 1) -> ExecutionDAG:
    names = tuple(f"blocks.{i}" for i in range(count))
    graph = ModelDAG(
        nodes=tuple(GraphNode(name, ("hidden",), ("hidden",)) for name in names),
        tensor_dependencies=tuple(
            TensorDependency(previous, "hidden", name, "hidden")
            for previous, name in zip((None, *names[:-1]), names, strict=True)
        ),
        inputs=("hidden",),
    )
    return ExecutionDAG.from_groups(
        graph, ((name,) for name in graph.topological_order()), prefetch_depth=slots - 1
    )


def prepare_dit_stages(
    weights: "GGUFWeights",
    config: ImageConfig,
    project: Callable[[Tensor], Tensor],
    tags: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
    execution: Literal["direct", "dag"],
    dit_slots: int,
    dit_partition: str,
    block_row_chunk: int,
    attention_query_rows: int,
    fc1_dispatch: Optional["FC1Dispatch"] = None,
) -> Callable[[Tensor, Tensor], Tensor]:
    """Return a (patches, step embedding) callable for the active reader scope.

    The owning runner receives the projected activation directly so it can release
    that storage after the first consuming stage. The same slots serve all steps.
    """
    if dit_partition == "attention-ffn":
        split = Q4SubblockRunner(
            weights,
            range(config.num_layers),
            device=device,
            dtype=dtype,
            row_chunk=block_row_chunk,
            attention_query_rows=attention_query_rows,
        )

        def run_split(patches: Tensor, embedding: Tensor) -> Tensor:
            load, compute = split.step_operations(embedding, tags, cos, sin)
            # Pass the temporary directly. A partial call holds its first
            # argument through every layer, including after its final consumer.
            output = split.runner.run(project(patches), load, compute)
            assert isinstance(output, Tensor)
            return output

        return run_split

    program = (
        plan_dit_chain(config.num_layers, dit_slots) if execution == "dag" else None
    )
    blocks = [
        empty_pruned_image_block(
            config,
            device=device,
            dtype=dtype,
            attention_query_rows=attention_query_rows,
        )
        for _ in range(dit_slots)
    ]
    if fc1_dispatch is not None:
        # Both modules belong to this request's one reusable dense weight slot.
        swiglu = blocks[0].ff.net[0]
        assert isinstance(swiglu, SwiGLU)
        swiglu.fc1_dispatch = fc1_dispatch.project
        blocks[0].ff.net[2].register_forward_hook(fc1_dispatch.observe_fc2)
    overlap = (
        TwoSlotBlockRunner(program, device)
        if dit_slots == 2 and program is not None
        else None
    )

    def load(layer_id: str, slot: int = 0) -> None:
        load_packed_layer_into(weights, layer_id + ".", blocks[slot])

    def run_layers(patches: Tensor, embedding: Tensor) -> Tensor:

        def compute(hidden: Tensor, slot: int = 0) -> Tensor:
            block = blocks[slot]
            if block_row_chunk:
                result = run_pruned_block_chunked(
                    block,
                    hidden,
                    embedding,
                    tags,
                    cos,
                    sin,
                    block_row_chunk,
                )
            else:
                result = block(hidden, embedding, tags, cos, sin)
            if fc1_dispatch is not None:
                fc1_dispatch.finish_block()
            return result

        if program is None:
            x = project(patches)
            for i in range(config.num_layers):
                load(f"blocks.{i}")
                x = compute(x)
            return x
        if overlap is not None:
            return overlap.run(project(patches), load, compute)
        return program.run_single_slot(project(patches), load, compute)

    return run_layers
