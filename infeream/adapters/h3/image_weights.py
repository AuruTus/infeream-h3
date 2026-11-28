"""Map H3 GGUF tensor names, shapes and ranges to model parameter views."""

from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import asdict
from typing import TYPE_CHECKING, Union

import torch
from torch import Tensor

from infeream.module.denoisers.backbone import RefinerBlock
from infeream.module.denoisers.image import ImageConfig
from infeream.module.denoisers.image_block import BlockConfig, ImageTransformerBlock
from infeream.module.denoisers.image_pruned import empty_pruned_image_block
from infeream.planning.q4_residency import select_packed_blocks

if TYPE_CHECKING:
    from infeream.quant.gguf.weights import GGUFWeights


def load_adaln_curve(
    weights: "GGUFWeights", *, device: Union[str, torch.device] = "cpu"
) -> Tensor:
    """Read the shared table once for all blocks and final normalization."""
    shape = weights.shape("adaln_t_table")
    if len(shape) != 2 or shape[0] < 2 or shape[1] < 1:
        raise ValueError("Expected a time grid with at least two rows")
    table = torch.empty(shape, dtype=torch.float32, device=device)
    weights.read_into("adaln_t_table", 0, table)
    return table


def packed_image_config(weights: "GGUFWeights") -> BlockConfig:
    """Derive block dimensions from the released packed checkpoint."""
    prefix = "blocks.0."
    hidden, inner = weights.shape(prefix + "attn.out_proj.weight")
    (head_dim,) = weights.shape(prefix + "attn.q_norm.weight")
    _, ffn = weights.shape(prefix + "mlp.fc2.weight")
    _, curve_width = weights.shape(prefix + "adaln_proj.linear.weight")
    if head_dim < 1 or inner % head_dim:
        raise ValueError("Expected complete attention heads")
    return BlockConfig(
        hidden_size=hidden,
        num_attention_heads=inner // head_dim,
        attention_head_dim=head_dim,
        ffn_dim=ffn,
        time_embed_dim=curve_width,
    )


def load_pruned_image_block(
    weights: "GGUFWeights",
    index: int,
    *,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ImageTransformerBlock:
    """Dequantize one H3 Image block directly into its dense parameter storage."""
    block = empty_pruned_image_block(
        packed_image_config(weights), device=device, dtype=dtype
    )
    load_packed_layer_into(weights, f"blocks.{index}.", block)
    return block


@torch.no_grad()
def load_packed_layer_into(
    weights: "GGUFWeights",
    prefix: str,
    block: Union[ImageTransformerBlock, RefinerBlock],
) -> None:
    """Fill a reusable dense block or text refiner from the named packed layer."""
    for name, offset, destination in packed_layer_reads(weights, prefix, block):
        weights.read_into(name, offset, destination)


def packed_layer_reads(
    weights: "GGUFWeights",
    prefix: str,
    block: Union[ImageTransformerBlock, RefinerBlock],
) -> Iterator[tuple[str, int, Tensor]]:
    """Validate and bind packed checkpoint ranges to dense parameter views."""
    direct = {
        "norm1.weight": "norm1.weight",
        "norm2.weight": "norm2.weight",
        "attn.q_norm.weight": "attn.norm_q.weight",
        "attn.k_norm.weight": "attn.norm_k.weight",
        "attn.out_proj.weight": "attn.to_out.0.weight",
        "mlp.fc2.weight": "ff.net.2.weight",
    }
    if isinstance(block, ImageTransformerBlock):
        direct.update(
            {
                "adaln_proj.linear.weight": "adaln_proj.linear.weight",
                "adaln_proj.linear.bias": "adaln_proj.linear.bias",
            }
        )
    inner, hidden = block.attn.to_q.weight.shape
    ffn = block.get_parameter("ff.net.2.weight").shape[1]
    expected = {
        key: tuple(block.get_parameter(name).shape) for key, name in direct.items()
    }
    expected["attn.qkv_proj.weight"] = (3 * inner, hidden)
    expected["mlp.fc1.weight"] = (2 * ffn, hidden)
    actual = {
        name.removeprefix(prefix): tuple(weights.shape(name))
        for name in weights.names
        if name.startswith(prefix)
    }
    if actual != expected:
        raise ValueError(
            f"Tensor names or shapes differ from the packed H3 Image layer {prefix}"
        )
    for name, dest in direct.items():
        yield prefix + name, 0, block.get_parameter(dest)
    offset = 0
    for name in ("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"):
        weight = block.get_parameter(name)
        yield prefix + "attn.qkv_proj.weight", offset, weight
        offset += weight.numel()
    # GGML applies SiLU to the first half. The native PyTorch block gates the second.
    value, gate = block.get_parameter("ff.net.0.proj.weight").chunk(2)
    yield prefix + "mlp.fc1.weight", 0, gate
    yield prefix + "mlp.fc1.weight", gate.numel(), value


def split_block_reads(
    weights: "GGUFWeights", prefix: str, block: ImageTransformerBlock
) -> tuple[list[tuple[str, int, Tensor]], list[tuple[str, int, Tensor]]]:
    """Bind disjoint attention and feed-forward checkpoint reads for one block."""
    attention = []
    ffn = []
    for read in packed_layer_reads(weights, prefix, block):
        name = read[0].removeprefix(prefix)
        (ffn if name.startswith(("norm2.", "mlp.")) else attention).append(read)
    return attention, ffn


def _require_layers(weights: "GGUFWeights", prefix: str, count: int) -> None:
    names = {
        name.removeprefix(prefix).partition(".")[0]
        for name in weights.names
        if name.startswith(prefix)
    }
    if names != {str(i) for i in range(count)}:
        raise ValueError(f"Expected all {count} indexed layers under {prefix}")


class PrunedImageCheckpoint:
    """Bind the pruned H3 file layout to the sampler's parameter groups."""

    def __init__(self, weights: "GGUFWeights", device: torch.device):
        self.weights = weights
        self.device = device
        _require_layers(weights, "blocks.", 50)
        _require_layers(weights, "token_refiner.blocks.", 2)
        _, text_dim = weights.shape("condition_proj.weight")
        _, patch_dim = weights.shape("video_patch_proj.weight")
        if patch_dim % 4:
            raise ValueError("The patch projection must fit 2 by 2 image patches")
        self.patch_dim = patch_dim
        self.config = ImageConfig(
            **asdict(packed_image_config(weights)),
            num_layers=50,
            num_refiner_layers=2,
            in_channels=patch_dim // 4,
            text_dim=text_dim,
            num_pdd_heads=6,
        )

    def _read(
        self, name: str, shape: tuple[int, ...], dtype: torch.dtype = torch.float32
    ) -> Tensor:
        if tuple(self.weights.shape(name)) != shape:
            raise ValueError(f"Invalid H3 image boundary shape for {name}")
        value = torch.empty(shape, device=self.device, dtype=dtype)
        self.weights.read_into(name, 0, value)
        return value

    def _linear(
        self, name: str, rows: int, cols: int, dtype: torch.dtype = torch.float32
    ) -> tuple[Tensor, Tensor]:
        return self._read(name + ".weight", (rows, cols), dtype), self._read(
            name + ".bias", (rows,), dtype
        )

    def condition_projection(self, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        return self._linear(
            "condition_proj", self.config.hidden_size, self.config.text_dim, dtype
        )

    def load_refiner(self, index: int, refiner: RefinerBlock) -> None:
        load_packed_layer_into(self.weights, f"token_refiner.blocks.{index}.", refiner)

    def refiner_norm(self, dtype: torch.dtype) -> Tensor:
        return self._read(
            "token_refiner.final_norm.weight", (self.config.hidden_size,), dtype
        )

    def patch_projection(self) -> tuple[Tensor, Tensor]:
        return self._linear("video_patch_proj", self.config.hidden_size, self.patch_dim)

    def modulation_curve(self) -> Tensor:
        curve = load_adaln_curve(self.weights, device=self.device)
        if curve.size(1) != self.config.time_embed_dim:
            raise ValueError("Modulation curve width differs from the block input")
        return curve

    def rotary_frequencies(self) -> Tensor:
        (width,) = self.weights.shape("rope.inv_freq")
        if not 0 < 6 * width <= self.config.attention_head_dim:
            raise ValueError("Partial rotary coordinates must fit the attention head")
        return self._read("rope.inv_freq", (width,))

    def output_modulation(self) -> tuple[Tensor, Tensor]:
        return self._linear(
            "final_layer.adaln_proj.linear",
            2 * self.config.hidden_size,
            self.config.time_embed_dim,
        )

    def output_heads(self) -> tuple[Tensor, Tensor, Tensor]:
        hidden = self.config.hidden_size
        count = self.config.num_pdd_heads
        norm = self._read("final_layer.norm.weight", (hidden,))
        heads, biases = self._linear(
            "final_layer.video_out", count * self.patch_dim, hidden
        )
        return (
            norm,
            heads.reshape(count, self.patch_dim, hidden),
            biases.reshape(count, self.patch_dim),
        )

    def retain_blocks(self, budget: int, stats: dict):
        if budget:
            groups = [
                tuple(n for n in self.weights.names if n.startswith(f"blocks.{i}."))
                for i in range(self.config.num_layers)
            ]
            indices = select_packed_blocks(
                [self.weights.group_storage(g) for g in groups], budget
            )
            stats["selected_blocks"] = list(indices)
            if indices:
                return self.weights.retain_packed(
                    [groups[i] for i in indices],
                    device=self.device,
                    budget=budget,
                    stats=stats,
                )
        return nullcontext(self.weights)
