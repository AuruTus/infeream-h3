"""Bind the H3 text checkpoint to Qwen attention and feed-forward weights."""

from functools import partial

import torch
from torch import Tensor, nn

from infeream.module.encoders.qwen import QwenLayer
from infeream.quant.gguf.weights import GGUFWeights


def weight_groups(layer: QwenLayer) -> dict[str, list[tuple[str, nn.Parameter]]]:
    groups: dict[str, list[tuple[str, nn.Parameter]]] = {
        "attention": [],
        "mlp.gate_proj": [],
        "mlp.up_proj": [],
        "mlp.down_proj": [],
    }
    for key, parameter in layer.named_parameters():
        group = key.rpartition(".")[0] if key.startswith("mlp.") else "attention"
        groups[group].append((key, parameter))
    return groups


class ProjectionArena:
    """Bind one private layer's four weight groups to overlapping storage."""

    def __init__(
        self,
        layer: QwenLayer,
        weights: GGUFWeights,
        capacity: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.weights = weights
        self.prefix = ""
        self.views: dict[str, list[tuple[str, Tensor]]] = {}
        arena = torch.empty(capacity, dtype=dtype, device=device)
        for group, entries in weight_groups(layer).items():
            offset = 0
            self.views[group] = []
            for key, original in entries:
                view = arena.narrow(0, offset, original.numel()).view(original.shape)
                owner, _, attr = key.rpartition(".")
                setattr(
                    layer.get_submodule(owner),
                    attr,
                    nn.Parameter(view, requires_grad=False),
                )
                self.views[group].append((key, view))
                offset += view.numel()
            if group != "attention":
                # The native MLP calls gate, up, then down on the same stream.
                layer.get_submodule(group).register_forward_pre_hook(
                    partial(self._before_projection, group)
                )

    def _before_projection(self, group: str, module: nn.Module, args: tuple) -> None:
        self._load(group)

    def _load(self, group: str) -> None:
        for name, destination in self.views[group]:
            self.weights.read_into(self.prefix + name, 0, destination)

    def begin_layer(self, prefix: str) -> None:
        self.prefix = prefix
        # Both residual norms run before the first FFN projection overwrites this group.
        self._load("attention")


def validate_layer_layout(weights: GGUFWeights, layer: QwenLayer, depth: int) -> None:
    names = weights.names
    for i in range(depth):
        prefix = f"model.layers.{i}."
        if {
            name.removeprefix(prefix) for name in names if name.startswith(prefix)
        } != set(layer.state_dict()):
            raise ValueError(f"GGUF layer {i} keys differ from the Qwen block")
        for key, param in layer.named_parameters():
            if weights.shape(prefix + key) != tuple(param.shape):
                raise ValueError(f"GGUF shape differs for {prefix + key}")


def q8_operands(hidden, tensor_type):
    """Reconstruct GGML MMQ's per-32 operand, before its packed affine dot."""
    groups = hidden.unflatten(-1, (-1, 32))
    maximum = groups.abs().amax(dim=-1, keepdim=True)
    inverse = torch.where(maximum == 0, 0, 127 / maximum)
    code = groups * inverse
    # This FP32 half-up reconstruction rounds the float immediately below 0.5
    # up as well. The edit path uses a dense approximate dot and has been
    # qualified for conditioning under this precise operand convention.
    code = code.sign() * (code.abs() + 0.5).floor()
    scale = torch.where(maximum == 0, 0, inverse.reciprocal())
    if tensor_type == "Q4_K":
        scale = scale.half().float()
    return (scale * code).flatten(-2)


class EditProjectionInputs:
    """Apply the trained MMQ activation precision to this private Qwen layer."""

    def __init__(self, layer: QwenLayer, weights: GGUFWeights):
        self.weights = weights
        self.prefix = ""
        for name, module in layer.named_modules():
            if isinstance(module, nn.Linear):
                module.register_forward_pre_hook(partial(self._operands, name))

    def _operands(self, name: str, module: nn.Module, inputs: tuple):
        kind = self.weights.tensor_type(self.prefix + name + ".weight")
        if kind in ("Q4_K", "Q6_K"):
            return (q8_operands(inputs[0], kind),)
        return None
