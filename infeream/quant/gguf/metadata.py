"""Inspect GGUF tensor storage without loading the execution backend."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from pathlib import Path

import gguf


@dataclass(frozen=True)
class _Tensor:
    path: Path
    offset: int
    shape: tuple[int, ...]
    kind: gguf.GGMLQuantizationType


def aligned_bytes(size: int, alignment: int) -> int:
    return (size + alignment - 1) // alignment * alignment


def _tensor_index(path: Path) -> dict[str, _Tensor]:
    if path.suffix == ".gguf":
        reader = gguf.GGUFReader(path)
        if reader.endianess != gguf.GGUFEndian.LITTLE:
            raise ValueError("H3 weights require a little-endian GGUF")
        return {
            t.name: _Tensor(
                path, t.data_offset, tuple(map(int, reversed(t.shape))), t.tensor_type
            )
            for t in reader.tensors
        }

    # The range probe stores one unchanged packed payload per file.
    tensors = {}
    for t in json.loads(path.read_text())["tensors"]:
        name = t["name"]
        source = (path.parent / t["file"]).resolve()
        if not source.is_relative_to(path.parent.resolve()) or name in tensors:
            raise ValueError(f"Invalid GGUF probe entry for {name}")
        kind = gguf.GGMLQuantizationType[t["type"]]
        shape = tuple(t["shape"])
        block, size = gguf.GGML_QUANT_SIZES[kind]
        if (
            not shape
            or any(type(n) is not int or n <= 0 for n in shape)
            or shape[-1] % block
        ):
            raise ValueError(f"Invalid GGUF shape for {name}")
        nbytes = prod(shape) // block * size
        if nbytes != t["nbytes"] or nbytes != source.stat().st_size:
            raise ValueError(f"Packed length differs for {name}")
        tensors[name] = _Tensor(source, 0, shape, kind)
    return tensors


class GGUFDirectory:
    """Tensor shapes, storage formats and aligned group sizes in a GGUF or probe manifest."""

    def __init__(self, path: Path):
        self._tensors = _tensor_index(Path(path))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    def shape(self, name: str) -> tuple[int, ...]:
        """Return dimensions in PyTorch storage order."""
        return self._tensors[name].shape

    def tensor_type(self, name: str) -> str:
        return self._tensors[name].kind.name

    def _packed_bytes(self, name: str) -> int:
        tensor = self._tensors[name]
        block, size = gguf.GGML_QUANT_SIZES[tensor.kind]
        return prod(tensor.shape) // block * size

    def group_storage(self, names: Sequence[str]) -> tuple[int, int]:
        """Return payload bytes and aligned arena charge for an indivisible group."""
        sizes = [self._packed_bytes(name) for name in names]
        return sum(sizes), aligned_bytes(sum(aligned_bytes(n, 4) for n in sizes), 512)
