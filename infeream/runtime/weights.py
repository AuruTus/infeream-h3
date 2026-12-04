"""Read individual safetensors blocks into a reusable flat CPU staging tensor."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Union

import torch
from safetensors import safe_open

CheckpointPaths = Mapping[str, Union[str, Path]]


class WeightLayout:
    """Packed state and slot views shared by both checkpoint layouts."""

    def __init__(self, template: torch.nn.Module):
        self.fields = tuple(
            (name, t.shape, t.numel()) for name, t in template.state_dict().items()
        )
        dtypes = {t.dtype for t in template.state_dict().values()}
        if len(dtypes) != 1:
            raise ValueError("The streaming block must have one state dtype")
        self.dtype = dtypes.pop()
        if not self.dtype.is_floating_point:
            raise ValueError("The block weights must be floating point")
        self.elements = sum(count for _, _, count in self.fields)
        self.block_bytes = self.elements * self.dtype.itemsize
        if not self.elements:
            raise ValueError("The streaming block must have weights")

    def state_views(self, slot: torch.Tensor, index: int) -> dict[str, torch.Tensor]:
        offset = index * self.elements
        state = {}
        for name, shape, count in self.fields:
            state[name] = slot.narrow(0, offset, count).view(shape)
            offset += count
        return state


class WeightLoader(WeightLayout):
    """Read one checkpoint file per block ID."""

    def __init__(self, template: torch.nn.Module, checkpoints: CheckpointPaths):
        super().__init__(template)
        self.checkpoints = {name: Path(path) for name, path in checkpoints.items()}

    def load(self, block_ids: Sequence[str], destination: torch.Tensor) -> torch.Tensor:
        if destination.device.type != "cpu" or destination.dtype != self.dtype:
            raise ValueError("Invalid CPU staging tensor")
        if (
            destination.ndim != 1
            or destination.numel() < len(block_ids) * self.elements
        ):
            raise ValueError("CPU staging tensor too small")
        offset = 0
        for block in block_ids:
            with safe_open(
                self.checkpoints[block], framework="pt", device="cpu"
            ) as source:
                if set(source.keys()) != {name for name, _, _ in self.fields}:
                    raise ValueError(
                        f"{block}: checkpoint keys differ from the block template"
                    )
                for name, shape, count in self.fields:
                    value = source.get_tensor(name)
                    if value.shape != shape or value.dtype != self.dtype:
                        raise ValueError(
                            f"{block}.{name}: incompatible checkpoint shape or dtype"
                        )
                    destination.narrow(0, offset, count).view(shape).copy_(value)
                    del value  # release the mmap view before opening the next block
                    offset += count
        return destination[:offset]
