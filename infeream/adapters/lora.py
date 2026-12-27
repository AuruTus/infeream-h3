"""Inspect linear LoRA pairs on CPU and load ordered activation residuals."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import SafetensorError, safe_open
from torch import Tensor
from torch.nn import functional as F

if TYPE_CHECKING:
    from infeream.adapters.h3.bf16_checkpoint import PrunedImageIndex
    from infeream.adapters.h3.video_checkpoint import VideoCheckpointIndex

_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "base_model.model.",
)
_PAIRS = (
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_down.weight", ".lora_up.weight"),
)
_VIDEO_TARGETS = {
    "attn.qkv_proj": "qkv",
    "attn.out_proj": "out",
    "mlp.fc1": "fc1",
    "mlp.fc2": "fc2",
}


@dataclass(frozen=True)
class LoraSpec:
    target: str
    down: str
    up: str
    alpha: str | None
    rank: int
    shape: tuple[int, int]


@dataclass(frozen=True)
class LoraIndex:
    path: Path
    strength: float
    specs: tuple[LoraSpec, ...]
    device_bytes: int


@dataclass(frozen=True)
class LoraLayer:
    down: Tensor
    up: Tensor
    scale: float


def add_lora_residual(out: Tensor, x: Tensor, layers: Sequence[LoraLayer]) -> None:
    """Accumulate into a private [tokens, out] projection on the current stream.

    Strided inputs and factors share out's floating dtype and device. Only the
    [tokens, rank] intermediate is needed for each ordered update.
    """
    for layer in layers:
        if layer.scale:
            out.addmm_(F.linear(x, layer.down), layer.up.T, alpha=layer.scale)


def _target(name: str) -> str:
    while name.startswith(_PREFIXES):
        prefix = next(p for p in _PREFIXES if name.startswith(p))
        name = name.removeprefix(prefix)
    return name


def inspect_lora(path: Path, strength: float, *, dtype: torch.dtype) -> LoraIndex:
    """Read only Safetensors metadata. Scalar alpha values are read at load time."""
    if not math.isfinite(strength):
        raise ValueError("LoRA strength must be finite")
    try:
        with safe_open(path, framework="pt", device="cpu", backend="pread") as source:
            fields = {
                key: (tuple(field.get_shape()), field.get_dtype())
                for key in source.offset_keys()
                for field in (source.get_slice(key),)
            }
    except SafetensorError as exc:
        raise ValueError(f"Invalid LoRA Safetensors header: {path}: {exc}") from exc
    specs = []
    used: set[str] = set()
    targets: set[str] = set()
    elements = 0
    for down, (a, a_type) in fields.items():
        for suffix, other in _PAIRS:
            if not down.endswith(suffix):
                continue
            root = down.removesuffix(suffix)
            target = _target(root)
            up = root + other
            if up not in fields or not target or target in targets:
                raise ValueError(f"Missing or duplicate LoRA pair for {root}")
            b, b_type = fields[up]
            if (
                len(a) != 2
                or len(b) != 2
                or min(*a, *b) < 1
                or a[0] != b[1]
                or not {a_type, b_type} <= {"F16", "BF16", "F32", "F64"}
            ):
                raise ValueError(
                    f"Invalid LoRA factor shapes or dtypes for {root}: {a}, {b}"
                )
            alpha = root + ".alpha"
            if alpha in fields:
                shape, code = fields[alpha]
                if shape not in ((), (1,)) or code not in {
                    "F16",
                    "BF16",
                    "F32",
                    "F64",
                    "I32",
                    "I64",
                }:
                    raise ValueError(f"Expected scalar LoRA alpha for {root}")
                used.add(alpha)
            specs.append(
                LoraSpec(
                    target,
                    down,
                    up,
                    alpha if alpha in fields else None,
                    a[0],
                    (b[0], a[1]),
                )
            )
            targets.add(target)
            used.update((down, up))
            elements += a[0] * (a[1] + b[0])
    if not specs or used != fields.keys():
        raise ValueError(
            f"Empty or unsupported LoRA tensors in {path}: {sorted(fields.keys() - used)[:3]}"
        )
    return LoraIndex(path, strength, tuple(specs), elements * dtype.itemsize)


def _video_target(target: str) -> tuple[str, str]:
    block, _, projection = target.rpartition(".")
    layer, _, kind = block.rpartition(".")
    key = _VIDEO_TARGETS.get(f"{kind}.{projection}")
    if key is None:
        raise ValueError(f"Unsupported video LoRA projection: {target}")
    return layer, key


def inspect_video_loras(
    loras: Sequence[tuple[Path, float]],
    checkpoint: "VideoCheckpointIndex",
    *,
    dtype: torch.dtype,
) -> tuple[LoraIndex, ...]:
    indexes = []
    for path, strength in loras:
        index = inspect_lora(path, strength, dtype=dtype)
        for spec in index.specs:
            block, _ = _video_target(spec.target)
            weight = checkpoint.tensors.get(spec.target + ".weight")
            if (
                block not in checkpoint.matrices
                or weight is None
                or weight[0] != spec.shape
            ):
                raise ValueError(
                    f"Unknown or mismatched video LoRA target {spec.target}: {spec.shape}"
                )
        indexes.append(index)
    return tuple(indexes)


def load_video_loras(
    loras: Sequence[tuple[Path, float]],
    checkpoint: "VideoCheckpointIndex",
    *,
    device: str | torch.device,
    dtype: torch.dtype,
) -> dict[str, dict[str, tuple[LoraLayer, ...]]]:
    """Load factors once per sampler, preserving request order and base storage."""
    result: dict[str, dict[str, tuple[LoraLayer, ...]]] = {}
    for index in inspect_video_loras(loras, checkpoint, dtype=dtype):
        with safe_open(
            index.path, framework="pt", device="cpu", backend="pread"
        ) as source:
            for spec in index.specs:
                alpha = (
                    float(source.get_tensor(spec.alpha).item())
                    if spec.alpha
                    else float(spec.rank)
                )
                scale = index.strength * (alpha / spec.rank)
                if not math.isfinite(scale):
                    raise ValueError(f"Nonfinite LoRA scale for {spec.target}")
                layer = LoraLayer(
                    source.get_tensor(spec.down).to(device=device, dtype=dtype),
                    source.get_tensor(spec.up).to(device=device, dtype=dtype),
                    scale,
                )
                block, key = _video_target(spec.target)
                projections = result.setdefault(block, {})
                projections[key] = (*projections.get(key, ()), layer)
    return result


def inspect_image_bf16_loras(
    loras: Sequence[tuple[Path, float]],
    checkpoint: "PrunedImageIndex",
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[LoraIndex, ...]:
    """Validate image projection names and shapes using headers only."""
    if not loras:
        return ()
    schemas = {
        name: checkpoint.blocks.get(name, checkpoint.block)
        for name in checkpoint.block_names
    }
    schemas.update(
        {
            f"token_refiner.blocks.{i}": checkpoint.refiner
            for i in range(checkpoint.config.num_refiner_layers)
        }
    )
    indexes = []
    for path, strength in loras:
        index = inspect_lora(path, strength, dtype=dtype)
        for spec in index.specs:
            block, _ = _video_target(spec.target)
            projection = spec.target.removeprefix(block + ".") + ".weight"
            weight = schemas.get(block, {}).get(projection)
            if weight is None or weight[0] != spec.shape:
                raise ValueError(
                    f"Unknown or mismatched image LoRA target {spec.target}: {spec.shape}"
                )
        indexes.append(index)
    return tuple(indexes)


def load_image_bf16_loras(
    loras: Sequence[tuple[Path, float]],
    checkpoint: "PrunedImageIndex",
    *,
    device: str | torch.device,
) -> dict[str, dict[str, tuple[tuple[Tensor, Tensor, float], ...]]]:
    """Own BF16 factors for one sampler; return leaf-compatible ordered residuals."""
    result: dict[str, dict[str, tuple[tuple[Tensor, Tensor, float], ...]]] = {}
    for index in inspect_image_bf16_loras(loras, checkpoint):
        with safe_open(
            index.path, framework="pt", device="cpu", backend="pread"
        ) as source:
            for spec in index.specs:
                alpha = (
                    float(source.get_tensor(spec.alpha).item())
                    if spec.alpha
                    else float(spec.rank)
                )
                scale = index.strength * (alpha / spec.rank)
                if not math.isfinite(scale):
                    raise ValueError(f"Nonfinite LoRA scale for {spec.target}")
                layer = (
                    source.get_tensor(spec.down).to(
                        device=device, dtype=torch.bfloat16
                    ),
                    source.get_tensor(spec.up).to(device=device, dtype=torch.bfloat16),
                    scale,
                )
                block, key = _video_target(spec.target)
                projections = result.setdefault(block, {})
                projections[key] = (*projections.get(key, ()), layer)
    return result
