import pytest
import torch


class _Weights:
    def __init__(self, tensors):
        self.tensors = tensors
        self.names = tuple(tensors)
        self.dtypes = {}
        self.loads = []

    def shape(self, name):
        return self.tensors[name].shape

    def read_into(self, name, offset, target):
        self.dtypes[name] = target.dtype
        if name.startswith("blocks.") and name.endswith(".norm1.weight"):
            self.loads.append((name, target.data_ptr()))
        source = self.tensors[name].flatten().narrow(0, offset, target.numel())
        target.copy_(source.reshape_as(target))


@pytest.fixture
def tiny_q4_request():
    # Uniform attention with an identity value projection makes every row interact.
    gen = torch.Generator().manual_seed(212)
    width, patch = 8, 4
    eye = torch.eye(width)
    packed = {
        "norm1.weight": torch.ones(width),
        "norm2.weight": torch.ones(width),
        "attn.qkv_proj.weight": torch.cat([torch.zeros_like(eye)] * 2 + [eye]),
        "attn.out_proj.weight": eye,
        "attn.q_norm.weight": torch.ones(width),
        "attn.k_norm.weight": torch.ones(width),
        "mlp.fc1.weight": torch.zeros(2 * width, width),
        "mlp.fc2.weight": torch.zeros_like(eye),
    }
    bias = torch.zeros(3, 6, width)
    bias[:, 2, :] = 0.01
    table = torch.tensor([[0.0], [2.0]])
    w = {
        "adaln_t_table": table,
        "rope.inv_freq": torch.ones(1),
        "condition_proj.weight": eye,
        "condition_proj.bias": torch.zeros(width),
        "token_refiner.final_norm.weight": torch.ones(width),
        "video_patch_proj.weight": torch.randn(width, patch, generator=gen),
        "video_patch_proj.bias": torch.zeros(width),
        "final_layer.norm.weight": torch.ones(width),
        "final_layer.adaln_proj.linear.bias": torch.zeros(2 * width),
        "final_layer.adaln_proj.linear.weight": torch.randn(
            2 * width, 1, generator=gen
        ),
        "final_layer.video_out.weight": 0.01
        * torch.randn(6 * patch, width, generator=gen),
        "final_layer.video_out.bias": 0.01 * torch.randn(6 * patch, generator=gen),
    }
    for i in range(2):
        w.update({f"token_refiner.blocks.{i}.{k}": v for k, v in packed.items()})
    for i in range(50):
        w.update({f"blocks.{i}.{k}": v for k, v in packed.items()})
        w[f"blocks.{i}.adaln_proj.linear.weight"] = torch.zeros(18 * width, 1)
        w[f"blocks.{i}.adaln_proj.linear.bias"] = bias.flatten()
    noise = torch.randn(1, 1, 2, 4, generator=gen)
    prompt = torch.randn(1, 3, width, generator=gen)
    return w, prompt, noise
