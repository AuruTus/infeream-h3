"""Qwen prefix conditioning for the pruned MiniMax H3 Q4_K_M GGUF."""

from dataclasses import dataclass
from typing import Optional, Union

import torch
from torch import Tensor

from infeream.adapters.h3.text_weights import (
    EditProjectionInputs,
    ProjectionArena,
    validate_layer_layout,
    weight_groups,
)
from infeream.module.encoders.qwen import QwenConfig, QwenLayer, TextRotary
from infeream.quant.gguf.weights import GGUFWeights

_TEXT_CONFIG = QwenConfig()


@dataclass(frozen=True)
class QwenVisualInputs:
    start: int
    positions: Tensor
    merged: Tensor
    deepstack: tuple[Tensor, ...]


class Q4TextEncoder:
    """Read selected embedding rows and stream successive GGUF layers into one dense slot.

    The file uses HF projection layout under model.layers and omits the final
    RMS norm. H3 consumes the residual state after layer 50. Ordered visual spans
    replace their placeholder rows and receive per-layer DeepStack residuals.
    """

    def __init__(
        self,
        weights: GGUFWeights,
        config: QwenConfig = _TEXT_CONFIG,
        *,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.float32,
        layer_budget_bytes: Optional[int] = None,
        placement: str = "layer",
    ):
        if placement not in ("layer", "projection"):
            raise ValueError("Qwen placement must be layer or projection")
        self.placement = placement
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Qwen execution requires a floating compute dtype")
        with torch.device("meta"):
            template = QwenLayer(config)
        self.layer_bytes = (
            sum(p.numel() for p in template.parameters()) * dtype.itemsize
        )
        self.weight_storage_bytes = self.layer_bytes
        if placement == "projection":
            self.weight_storage_bytes = max(
                sum(p.numel() for _, p in group) * dtype.itemsize
                for group in weight_groups(template).values()
            )
        if (
            layer_budget_bytes is not None
            and self.weight_storage_bytes > layer_budget_bytes
        ):
            raise ValueError(
                f"Qwen {placement} placement requires {self.weight_storage_bytes} bytes of weight storage"
            )
        if weights.shape("model.embed_tokens.weight") != (
            config.vocab_size,
            config.hidden_size,
        ):
            raise ValueError("GGUF embedding shape differs from the Qwen configuration")
        self.weights = weights
        self.config = config
        self.device = torch.device(device)
        self.dtype = dtype

    @torch.inference_mode()
    def __call__(
        self,
        tokens: Tensor,
        depth: int = 50,
        *,
        visual: QwenVisualInputs | tuple[QwenVisualInputs, ...] | None = None,
    ) -> Tensor:
        """Return the pre-normalization state of an unpadded [batch, length] token tensor."""
        if not 1 <= depth <= self.config.num_hidden_layers:
            raise ValueError("Qwen prefix depth exceeds the configured layer range")
        if (
            tokens.ndim != 2
            or tokens.dtype not in (torch.int32, torch.int64)
            or not tokens.numel()
        ):
            raise ValueError(
                "Supply a nonempty batch of equal-length integer token IDs"
            )
        ids, inverse = torch.unique(
            tokens.to(device="cpu", dtype=torch.int64), return_inverse=True
        )
        if ids[0].item() < 0 or ids[-1].item() >= self.config.vocab_size:
            raise ValueError("Token ID outside the Qwen vocabulary")

        with torch.device("meta"):
            layer = QwenLayer(self.config).to(self.dtype).eval()
        validate_layer_layout(self.weights, layer, depth)

        width = self.config.hidden_size
        rows = torch.empty((ids.numel(), width), dtype=self.dtype, device=self.device)
        for i, token in enumerate(ids.tolist()):
            self.weights.read_into("model.embed_tokens.weight", token * width, rows[i])
        hidden = rows[inverse.to(self.device)]
        del rows
        spans = (visual,) if isinstance(visual, QwenVisualInputs) else visual or ()
        positions = None
        previous_stop = 0
        for span in spans:
            if positions is None:
                positions = span.positions
            start = span.start
            if span.merged.ndim != 2:
                raise ValueError("Vision merger must return [rows, width]")
            stop = start + span.merged.size(0)
            if (
                tokens.size(0) != 1
                or not previous_stop <= start < stop <= tokens.size(1)
                or span.merged.shape[1] != width
                or any(x.shape != span.merged.shape for x in span.deepstack)
                or (
                    span.positions is not positions
                    and not torch.equal(span.positions, positions)
                )
                or span.positions.shape != (3, 1, tokens.size(1))
                or any(
                    x.device != hidden.device or x.dtype != hidden.dtype
                    for x in (span.merged, *span.deepstack)
                )
            ):
                raise ValueError(
                    "Multimodal positions or visual embeddings do not match the Qwen input"
                )
            previous_stop = stop
            hidden[0, start:stop].copy_(span.merged)
        if positions is not None:
            positions = positions.to(hidden.device)
        rotary = TextRotary(self.config).to(device=self.device, dtype=self.dtype)(
            hidden, positions
        )
        arena = None
        if self.placement == "projection":
            arena = ProjectionArena(
                layer,
                self.weights,
                self.weight_storage_bytes // self.dtype.itemsize,
                self.device,
                self.dtype,
            )
        else:
            layer.to_empty(device=self.device)
        edit_inputs = (
            EditProjectionInputs(layer, self.weights)
            if spans and hidden.is_cuda and self.dtype == torch.float32
            else None
        )
        for i in range(depth):
            prefix = f"model.layers.{i}."
            if edit_inputs is not None:
                edit_inputs.prefix = prefix
            if arena is None:
                for key, param in layer.named_parameters():
                    self.weights.read_into(prefix + key, 0, param)
            else:
                arena.begin_layer(prefix)
            hidden = layer(hidden, rotary)
            for span in spans:
                if i < len(span.deepstack):
                    extra = span.deepstack[i]
                    hidden[0, span.start : span.start + extra.size(0)].add_(extra)
        return hidden
