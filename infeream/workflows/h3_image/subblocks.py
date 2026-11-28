"""Single-GPU DiT chain overlapping attention and FFN weight reloads."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Union, cast

import torch
from torch import Tensor

from infeream.adapters.h3.image_weights import (
    packed_image_config,
    split_block_reads,
)
from infeream.graph import GraphNode, ModelDAG, TensorDependency
from infeream.module.denoisers.image_pruned import (
    chunked_gated_ffn,
    chunked_modulated_attention,
    empty_pruned_image_block,
)
from infeream.runtime.graph import ExecutionDAG
from infeream.runtime.two_slot import TwoSlotBlockRunner

if TYPE_CHECKING:
    from infeream.quant.gguf.weights import GGUFWeights


@dataclass(frozen=True)
class _AfterAttention:
    residual: Tensor
    attended: Tensor
    modulation: tuple[Tensor, ...]


class Q4SubblockRunner:
    """Alternate two disjoint sets of weights in one dense block's storage.

    The caller owns the reader (including its retention scope, if used) and
    supplies the current solver step embedding and geometry on each pass.
    """

    def __init__(
        self,
        weights: "GGUFWeights",
        block_ids: Sequence[int],
        *,
        device: Union[str, torch.device],
        dtype: torch.dtype,
        row_chunk: int = 0,
        attention_query_rows: int = 0,
    ):
        ids = tuple(block_ids)
        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(type(i) is not int or i < 0 for i in ids)
        ):
            raise ValueError("Supply distinct nonnegative trained block IDs")
        if type(row_chunk) is not int or row_chunk < 0:
            raise ValueError("Row chunk must be a nonnegative integer")
        device = torch.device(device)
        if device.type != "cuda" or not weights.cuda_decode:
            raise ValueError("Sub-block overlap requires CUDA packed decoding")
        self.weights = weights
        self.row_chunk = row_chunk
        config = packed_image_config(weights)
        self.embedding_width = config.time_embed_dim
        self.block = empty_pruned_image_block(
            config,
            device=device,
            dtype=dtype,
            attention_query_rows=attention_query_rows,
        )
        self.reads: dict[str, list[tuple[str, int, Tensor]]] = {}
        for i in ids:
            prefix = f"blocks.{i}."
            attention, ffn = prefix + "attention", prefix + "ffn"
            self.reads[attention], self.reads[ffn] = split_block_reads(
                weights, prefix, self.block
            )
        names = tuple(self.reads)
        graph = ModelDAG(
            nodes=tuple(GraphNode(n, ("state",), ("state",)) for n in names),
            inputs=("state",),
            tensor_dependencies=tuple(
                TensorDependency(previous, "state", n, "state")
                for previous, n in zip((None, *names[:-1]), names, strict=True)
            ),
        )
        program = ExecutionDAG.from_groups(
            graph, ((n,) for n in graph.topological_order()), 1
        )
        self.runner = TwoSlotBlockRunner(program, device)

    @torch.inference_mode()
    def run(
        self, hidden: Tensor, embedding: Tensor, tags: Tensor, cos: Tensor, sin: Tensor
    ) -> Tensor:
        if embedding.shape != (1, self.embedding_width) or tags.shape != (
            hidden.size(1),
        ):
            raise ValueError(
                "Supply the prepared embedding for one solver step and one tag per row"
            )
        destination = next(self.block.parameters())
        if hidden.dtype != destination.dtype or any(
            t.device != destination.device for t in (hidden, embedding, tags, cos, sin)
        ):
            raise ValueError(
                "Sub-block inputs must use the configured activation dtype and device"
            )

        return self.prepare_step(embedding, tags, cos, sin)(hidden)

    def prepare_step(
        self, embedding: Tensor, tags: Tensor, cos: Tensor, sin: Tensor
    ) -> Callable[[Tensor], Tensor]:
        """Return a callable that runs the chain on a caller-supplied activation."""
        load, compute = self.step_operations(embedding, tags, cos, sin)
        return cast(
            Callable[[Tensor], Tensor],
            partial(self.runner.run, load=load, compute=compute),
        )

    def step_operations(
        self, embedding: Tensor, tags: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[
        Callable[[str, int], None],
        Callable[[Union[Tensor, _AfterAttention], int], Union[Tensor, _AfterAttention]],
    ]:
        """Bind per-step operations so the stream runner can own a temporary activation."""

        def load(name: str, slot: int) -> None:
            for key, offset, dest in self.reads[name]:
                self.weights.read_into(key, offset, dest)

        def compute(
            state: Union[Tensor, _AfterAttention], slot: int
        ) -> Union[Tensor, _AfterAttention]:
            if slot == 0:
                assert isinstance(state, Tensor)
                modulation = self.block.adaln_proj(embedding)
                if self.row_chunk:
                    attended = chunked_modulated_attention(
                        self.block,
                        state,
                        modulation[0],
                        modulation[1],
                        tags,
                        cos,
                        sin,
                        self.row_chunk,
                    )
                else:
                    modulation = tuple(t.index_select(0, tags) for t in modulation)
                    attended = self.block.modulated_attention(
                        state, modulation[0], modulation[1], cos, sin
                    )
                return _AfterAttention(state, attended, modulation)
            assert isinstance(state, _AfterAttention)
            _, _, gate, shift, scale, ff_gate = state.modulation
            if self.row_chunk:
                return chunked_gated_ffn(
                    self.block,
                    state.residual,
                    state.attended,
                    gate,
                    shift,
                    scale,
                    ff_gate,
                    tags,
                    self.row_chunk,
                )
            return self.block.gated_ffn(
                state.residual, state.attended, gate, shift, scale, ff_gate
            )

        return load, compute
