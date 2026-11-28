"""Load the trained H3 Qwen vision checkpoint one transformer block at a time."""

import torch
from torch import Tensor, nn

from infeream.adapters.h3.vision_math import norm_vision, packed_offsets
from infeream.module.encoders.vision import (
    QwenVisionEncoder,
    VisionAttention,
    VisionConfig,
)
from infeream.quant.gguf.weights import GGUFWeights


def _mixed_projection(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """GGML CUDA rounds the input to the weight precision and returns FP32."""
    operands = x.reshape(-1, x.shape[-1]).to(weight.dtype)
    if x.is_cuda:
        product = torch.mm(operands, weight.T, out_dtype=torch.float32)
    else:
        product = torch.mm(operands.float(), weight.T.float())
    return (product + bias).reshape(*x.shape[:-1], weight.shape[0])


class _BF16VisionLinear(nn.Linear):
    def forward(self, input: Tensor) -> Tensor:
        assert self.bias is not None
        return _mixed_projection(input, self.weight, self.bias)


class _TrainedVisionNorm(nn.LayerNorm):
    def forward(self, input: Tensor) -> Tensor:
        return norm_vision(input, self.weight, self.bias, self.eps)


class _TrainedVisionAttention(VisionAttention):
    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        from infeream.adapters.h3.vision_cuda import reverse_tile_attention

        return reverse_tile_attention(q, k, v)


class _TrainedTower(QwenVisionEncoder):
    def position_offsets(self, height: int, width: int, order: Tensor) -> Tensor:
        return packed_offsets(
            self.pos_embed.weight, height, width, self.config.spatial_merge_size
        )


def _setup_trained_vision(tower: QwenVisionEncoder) -> None:
    for name, module in list(tower.named_modules()):
        if isinstance(module, VisionAttention):
            tower.set_submodule(name, _TrainedVisionAttention(tower.config))
        elif isinstance(module, nn.LayerNorm):
            tower.set_submodule(
                name, _TrainedVisionNorm(module.normalized_shape, eps=module.eps)
            )


def _setup_packed_projections(tower: QwenVisionEncoder, weights: GGUFWeights) -> None:
    """Configure weight storage on the meta device before any real allocations."""
    for name, module in list(tower.named_modules()):
        if (
            isinstance(module, nn.Linear)
            and weights.tensor_type(f"visual.{name}.weight") == "BF16"
        ):
            linear = _BF16VisionLinear(
                module.in_features,
                module.out_features,
                device="meta",
                dtype=torch.float32,
            )
            linear.weight = nn.Parameter(linear.weight.bfloat16(), requires_grad=False)
            tower.set_submodule(name, linear)


def validate_vision_layout(weights: GGUFWeights, tower: QwenVisionEncoder) -> None:
    expected = dict(tower.named_parameters(prefix="visual"))
    if set(expected) != {n for n in weights.names if n.startswith("visual.")}:
        raise ValueError(
            "GGUF visual keys differ from the configured Qwen vision tower"
        )
    for name, param in expected.items():
        shape = tuple(param.shape)
        if name == "visual.patch_embed.proj.weight":
            # GGUF has at most four axes. The two leading Conv3d axes are folded.
            shape = (shape[0] * shape[1], *shape[2:])
        if weights.shape(name) != shape:
            raise ValueError(f"GGUF vision shape differs for {name}")


def load_group(weights: GGUFWeights, prefix: str, module: nn.Module) -> None:
    for name, target in module.named_parameters():
        weights.read_into(f"visual.{prefix}.{name}", 0, target)


@torch.inference_mode()
def stream_vision(
    weights: GGUFWeights, config: VisionConfig, patches: Tensor, height: int, width: int
) -> tuple[Tensor, tuple[Tensor, ...]]:
    """Return final and DeepStack merged features from a single processor-packed frame."""
    device = patches.device
    mixed_patch = False
    native_precision = (
        patches.dtype == torch.float32
        and patches.is_cuda
        and config.hidden_size // config.num_heads == 72
        and weights.tensor_type("visual.patch_embed.proj.weight") == "BF16"
    )
    with torch.device("meta"):
        tower_type = _TrainedTower if native_precision else QwenVisionEncoder
        tower = tower_type(config).to(patches.dtype).eval()
        if native_precision:
            _setup_trained_vision(tower)
    validate_vision_layout(weights, tower)
    if patches.dtype == torch.float32:
        _setup_packed_projections(tower, weights)
        mixed_patch = weights.tensor_type("visual.patch_embed.proj.weight") == "BF16"
        if mixed_patch:
            # The stock Conv3d backend stores its kernel and im2col input in FP16.
            conv = tower.patch_embed.proj
            conv.weight = nn.Parameter(conv.weight.half(), requires_grad=False)
    tower.patch_embed.to_empty(device=device)
    load_group(weights, "patch_embed", tower.patch_embed)
    if mixed_patch:
        proj = tower.patch_embed.proj
        assert proj.bias is not None
        if native_precision:
            from infeream.adapters.h3.vision_cuda import patch_projection

            hidden = patch_projection(
                patches, proj.weight.flatten(1), proj.bias
            ).unsqueeze(0)
        else:
            hidden = _mixed_projection(
                patches, proj.weight.flatten(1), proj.bias
            ).unsqueeze(0)
    else:
        hidden = tower.patch_embed(patches).unsqueeze(0)
    tower.patch_embed.to("meta")
    tower.pos_embed.to_empty(device=device)
    load_group(weights, "pos_embed", tower.pos_embed)
    offsets, rotary = tower.frame_positions(height, width)
    hidden = hidden + offsets
    del offsets
    tower.pos_embed.to("meta")
    deep = []
    block = tower.blocks[0].to_empty(device=device)
    for index in range(config.depth):
        load_group(weights, f"blocks.{index}", block)
        hidden = block(hidden, rotary)
        if index in config.deepstack_visual_indexes:
            j = config.deepstack_visual_indexes.index(index)
            merger = tower.deepstack_merger_list[j].to_empty(device=device)
            load_group(weights, f"deepstack_merger_list.{j}", merger)
            deep.append(merger(hidden))
            merger.to("meta")
    block.to("meta")
    tower.merger.to_empty(device=device)
    load_group(weights, "merger", tower.merger)
    return tower.merger(hidden), tuple(deep)
