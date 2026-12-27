"""Plan and read packed block state from immutable, indexed safetensors shards."""

import json
import mmap
import os
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self

import torch
from safetensors import safe_open

from infeream.runtime.weights import WeightLayout


@dataclass(frozen=True)
class ByteRange:
    path: Path
    source: int
    destination: int
    size: int


@dataclass(frozen=True)
class TensorRange(ByteRange):
    name: str
    shape: torch.Size
    dtype: torch.dtype


def coalesce_ranges(fields: Sequence[TensorRange]) -> tuple[ByteRange, ...]:
    runs: list[ByteRange] = []
    for field in fields:
        if not field.size:
            continue
        if runs:
            last = runs[-1]
            if (
                last.path == field.path
                and last.source + last.size == field.source
                and last.destination + last.size == field.destination
            ):
                runs[-1] = ByteRange(
                    last.path, last.source, last.destination, last.size + field.size
                )
                continue
        runs.append(ByteRange(field.path, field.source, field.destination, field.size))
    return tuple(runs)


def read_shard_header(path: Path) -> tuple[dict, int, int]:
    # Let safetensors validate offset coverage, shape sizes and format limits
    # before using the on-disk offsets for direct positional I/O.
    with safe_open(path, framework="pt", device="cpu", backend="pread"):
        pass
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        length = int.from_bytes(stream.read(8), "little")
        return json.loads(stream.read(length)), 8 + length, size


_DTYPES = {
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "BOOL": torch.bool,
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E4M3FNUZ": torch.float8_e4m3fnuz,
    "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
}


def safetensor_dtype(code: str) -> torch.dtype | None:
    return _DTYPES.get(code)


class _ReadLayout(Protocol):
    @property
    def block_bytes(self) -> int: ...

    @property
    def dtype(self) -> torch.dtype: ...


class _RangePlan(Protocol):
    @property
    def layout(self) -> _ReadLayout: ...

    fields: dict[str, tuple[TensorRange, ...]]
    runs: dict[str, tuple[ByteRange, ...]]
    sizes: dict[Path, int]


class ShardReadPlan:
    """Resolve block IDs to packed state ranges once for arbitrary stage order."""

    def __init__(
        self, template: torch.nn.Module, index: Path, prefixes: Mapping[str, str]
    ) -> None:
        self.layout = WeightLayout(template)
        self.fields: dict[str, tuple[TensorRange, ...]] = {}
        self.runs: dict[str, tuple[ByteRange, ...]] = {}
        self.sizes: dict[Path, int] = {}
        weight_map = json.loads(index.read_text())["weight_map"]
        headers: dict[Path, tuple[dict, int, int]] = {}
        expected = {name for name, _, _ in self.layout.fields}
        if not prefixes:
            raise ValueError("No checkpoint blocks requested")
        for block, prefix in prefixes.items():
            ns = prefix + "." if prefix else ""
            names = {key.removeprefix(ns) for key in weight_map if key.startswith(ns)}
            if names != expected:
                raise ValueError(
                    f"{block}: checkpoint keys differ from the block template"
                )
            destination = 0
            fields: list[TensorRange] = []
            for local, shape, count in self.layout.fields:
                name = ns + local
                path = index.parent / weight_map[name]
                if path not in headers:
                    headers[path] = read_shard_header(path)
                header, data_start, file_size = headers[path]
                self.sizes[path] = file_size
                if name not in header:
                    raise ValueError(f"Missing {name} from {path}")
                metadata = header[name]
                if (
                    tuple(metadata["shape"]) != tuple(shape)
                    or _DTYPES.get(metadata["dtype"]) != self.layout.dtype
                ):
                    raise ValueError(f"{name}: incompatible checkpoint shape or dtype")
                start, end = metadata["data_offsets"]
                size = count * self.layout.dtype.itemsize
                if start < 0 or end - start != size or data_start + end > file_size:
                    raise ValueError(f"Invalid byte range for {name}")
                fields.append(
                    TensorRange(
                        path,
                        data_start + start,
                        destination,
                        size,
                        name,
                        shape,
                        self.layout.dtype,
                    )
                )
                destination += size
            if destination != self.layout.block_bytes:
                raise ValueError(f"Incomplete packed state for {block}")
            self.fields[block] = tuple(fields)
            self.runs[block] = coalesce_ranges(fields)

    def open_reader(self, method: str) -> "ShardReader[ShardReadPlan]":
        return ShardReader(self, method)


class ShardReader[PlanT: _RangePlan]:
    """Read byte slices directly into caller-owned contiguous CPU chunks."""

    def __init__(self, plan: PlanT, method: str) -> None:
        if method not in ("named", "mmap", "pread"):
            raise ValueError(f"Unknown shard reader {method}")
        self.plan = plan
        self.method = method
        self._resources = ExitStack()
        self._named: dict[Path, safe_open] = {}
        self._maps: dict[Path, mmap.mmap] = {}
        self._fds: dict[Path, int] = {}
        self._closed = False
        try:
            for path, size in plan.sizes.items():
                if path.stat().st_size != size:
                    raise ValueError(f"Shard size changed after planning: {path}")
                if method == "named":
                    self._named[path] = self._resources.enter_context(
                        safe_open(path, framework="pt", device="cpu", backend="mmap")
                    )
                else:
                    file = self._resources.enter_context(path.open("rb", buffering=0))
                    self._fds[path] = file.fileno()
                    if method == "mmap":
                        self._maps[path] = self._resources.enter_context(
                            mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
                        )
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._resources.close()
        self._named.clear()
        self._maps.clear()
        self._fds.clear()
        self._closed = True

    def read_into(
        self, block_ids: Sequence[str], offset_bytes: int, destination: torch.Tensor
    ) -> None:
        if self._closed:
            raise RuntimeError("Shard reader is closed")
        if (
            destination.device.type != "cpu"
            or destination.ndim != 1
            or not destination.is_contiguous()
        ):
            raise ValueError("Expected a flat contiguous CPU chunk")
        if destination.dtype not in (torch.uint8, self.plan.layout.dtype):
            raise ValueError("Chunk dtype must be uint8 or the block dtype")
        target = destination.detach().view(torch.uint8)
        block_bytes = self.plan.layout.block_bytes
        stop = offset_bytes + target.numel()
        if not 0 <= offset_bytes <= stop <= len(block_ids) * block_bytes:
            raise ValueError("Chunk extends outside the requested stage")
        for i in range(
            offset_bytes // block_bytes, (stop + block_bytes - 1) // block_bytes
        ):
            block = block_ids[i]
            ranges = (
                self.plan.fields[block]
                if self.method == "named"
                else self.plan.runs[block]
            )
            for field in ranges:
                base = i * block_bytes + field.destination
                start = max(offset_bytes, base)
                end = min(stop, base + field.size)
                if start >= end:
                    continue
                chunk = target[start - offset_bytes : end - offset_bytes]
                local = start - base
                if isinstance(field, TensorRange):
                    value = self._named[field.path].get_tensor(field.name)
                    chunk.copy_(
                        value.reshape(-1).view(torch.uint8)[local : local + end - start]
                    )
                else:
                    absolute = field.source + local
                    buf = memoryview(chunk.numpy())
                    if self.method == "mmap":
                        buf[:] = memoryview(self._maps[field.path])[
                            absolute : absolute + len(buf)
                        ]
                    else:
                        _pread_into(self._fds[field.path], absolute, buf)


def _pread_into(fd: int, offset: int, destination: memoryview) -> None:
    while destination:
        count = os.preadv(fd, [destination], offset)
        if not count:
            raise EOFError(f"Unexpected end of shard at byte {offset}")
        offset += count
        destination = destination[count:]
