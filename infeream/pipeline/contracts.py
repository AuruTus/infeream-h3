"""Declarations for logical model stages. Shapes use pipeline-wide dimension names."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Optional, Union

import torch
from torch import nn


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[Union[int, str], ...]
    dtype: torch.dtype
    role: str
    optional: bool = False
    layout: Optional[str] = None

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        if not self.name or not self.role or not isinstance(self.dtype, torch.dtype):
            raise ValueError("A tensor port requires a name, role and torch dtype")
        for dim in self.shape:
            if type(dim) is int and dim >= 0:
                continue
            if isinstance(dim, str) and dim.isidentifier():
                continue
            raise ValueError(f"Invalid dimension {dim!r} on {self.name}")


@dataclass(frozen=True)
class Stage:
    stage_id: str
    module: nn.Module
    inputs: tuple[TensorSpec, ...] = ()
    outputs: tuple[TensorSpec, ...] = ()
    weight_metadata: Mapping[str, object] = field(default_factory=dict)
    memory_metadata: Mapping[str, object] = field(default_factory=dict)
    execution_metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if not self.stage_id or not isinstance(self.module, nn.Module):
            raise ValueError("A stage requires an ID and a module")
        for attr in ("inputs", "outputs"):
            ports = tuple(getattr(self, attr))
            if len({p.name for p in ports}) != len(ports):
                raise ValueError(f"Duplicate {attr} on {self.stage_id}")
            object.__setattr__(self, attr, ports)
        for attr in ("weight_metadata", "memory_metadata", "execution_metadata"):
            object.__setattr__(self, attr, MappingProxyType(dict(getattr(self, attr))))


def check_tensor_value(
    spec: TensorSpec, value: object, dimensions: dict[str, int]
) -> None:
    if value is None and spec.optional:
        return
    if not torch.is_tensor(value):
        raise ValueError(f"{spec.name}: expected a tensor")
    if value.dtype != spec.dtype:
        raise ValueError(f"{spec.name}: expected {spec.dtype}, got {value.dtype}")
    if value.ndim != len(spec.shape):
        raise ValueError(
            f"{spec.name}: expected rank {len(spec.shape)}, got {value.ndim}"
        )
    for index, (dim, actual) in enumerate(zip(spec.shape, value.shape)):
        expected = dimensions.setdefault(dim, actual) if isinstance(dim, str) else dim
        if expected != actual:
            raise ValueError(
                f"{spec.name}: dimension {index} ({dim}) expected {expected}, got {actual}"
            )
