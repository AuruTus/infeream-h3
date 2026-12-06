"""Read slices of mixed-precision H3 GGUF tensors into dense weight buffers."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from threading import Lock
from typing import Optional

import gguf
import numpy as np
import torch

from infeream.quant.gguf.metadata import GGUFDirectory, aligned_bytes


@dataclass
class _RetainedRanges:
    arena: Optional[torch.Tensor]
    offsets: dict[str, int]
    filled: set[tuple[str, int, int]] = field(default_factory=set)
    hits: int = 0
    avoided: int = 0
    lock: Lock = field(default_factory=Lock)


@dataclass
class _FileReads:
    completed_bytes: int = 0
    lock: Lock = field(default_factory=Lock)

    def record(self, size: int) -> None:
        with self.lock:
            self.completed_bytes += size


class GGUFWeights(GGUFDirectory):
    """Read packed weight ranges on demand from a GGUF file or a range-probe manifest.

    For CPU decoding, decode_chunk_bytes bounds each FP32 output chunk. Packed input
    and NumPy decoder workspace scale with that chunk. With cuda_decode enabled,
    each GPU read uses a pinned buffer and a device buffer of packed bytes, each
    bounded by decode_chunk_bytes. Two optional host buffers overlap the next read
    with the current transfer and bound active pinned payload at twice that size.
    Destination storage belongs to the caller.
    """

    def __init__(
        self,
        path: Path,
        *,
        decode_chunk_bytes: int = 1 << 20,
        cuda_decode: bool = False,
        cuda_host_buffers: int = 1,
    ):
        if decode_chunk_bytes < 4:
            raise ValueError("Decode chunk must hold at least one FP32 value")
        if cuda_host_buffers not in (1, 2):
            raise ValueError("Use one or two packed CUDA host buffers")
        self.decode_chunk_bytes = decode_chunk_bytes
        self.cuda_decode = cuda_decode
        self.cuda_host_buffers = cuda_host_buffers
        super().__init__(path)
        # Shared by retained reader views of this file, including DAG loader threads.
        self._file_reads = _FileReads()
        self._retained: Optional[_RetainedRanges] = None

    @property
    def completed_file_read_bytes(self) -> int:
        """Packed file payload in completed tensor ranges, including OS cache hits."""
        with self._file_reads.lock:
            return self._file_reads.completed_bytes

    @contextmanager
    def retain_packed(
        self,
        groups: Sequence[Sequence[str]],
        *,
        device: torch.device,
        budget: int,
        stats: dict,
    ) -> Generator["GGUFWeights"]:
        """Keep first-read packed ranges in a request-owned, bounded CUDA allocation."""
        if budget < 0 or device.type != "cuda" or not self.cuda_decode:
            raise ValueError(
                "Packed retention requires CUDA decoding and a nonnegative budget"
            )
        offsets: dict[str, int] = {}
        charge = payload = 0
        for group in groups:
            for name in group:
                if name in offsets:
                    raise ValueError(f"Duplicate cached tensor {name}")
                offsets[name] = charge
                size = self._packed_bytes(name)
                charge += aligned_bytes(size, 4)
                payload += size
            charge = aligned_bytes(charge, 512)
        if charge > budget:
            raise ValueError("Selected packed weights exceed the cache budget")
        stats.update(
            charged_bytes=charge,
            payload_bytes=payload,
            avoided_transfer_bytes=0,
            cache_hits=0,
        )
        retained = _RetainedRanges(
            torch.empty(charge, dtype=torch.uint8, device=device), offsets
        )
        reader = copy(self)
        reader._retained = retained
        try:
            yield reader
        finally:
            # Every read_into drains its stream before publishing a filled range.
            with retained.lock:
                stats.update(
                    avoided_transfer_bytes=retained.avoided, cache_hits=retained.hits
                )
                retained.arena = None

    @torch.no_grad()
    def read_into(
        self, name: str, element_offset: int, destination: torch.Tensor
    ) -> None:
        """Decode a flat element range into a contiguous FP32, BF16 or FP16 tensor."""
        retained = self._retained
        if retained is not None:
            with retained.lock:
                if retained.arena is None:
                    raise RuntimeError("Packed residency context is closed")
                self._read_into(name, element_offset, destination, retained)
        else:
            self._read_into(name, element_offset, destination, None)

    def _read_into(
        self,
        name: str,
        element_offset: int,
        destination: torch.Tensor,
        retained: Optional[_RetainedRanges],
    ) -> None:
        tensor = self._tensors[name]
        stop = element_offset + destination.numel()
        if not 0 <= element_offset <= stop <= prod(tensor.shape):
            raise ValueError(f"Requested elements outside {name}")
        if (
            not destination.is_contiguous()
            or destination.device.type not in ("cpu", "cuda")
            or destination.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        ):
            raise ValueError("Expected a contiguous CPU or CUDA floating destination")
        if stop == element_offset:
            return
        if tensor.kind.name not in ("F32", "F16", "BF16", "Q4_K", "Q6_K", "Q8_0"):
            raise ValueError(f"Unsupported H3 GGUF tensor type {tensor.kind.name}")
        block, size = gguf.GGML_QUANT_SIZES[tensor.kind]
        if self.cuda_decode and destination.is_cuda:
            from infeream.quant.gguf.cuda import read_packed_cuda

            if self.decode_chunk_bytes < size:
                raise ValueError(
                    f"Packed CUDA buffer must hold a full {tensor.kind.name} block"
                )
            cached = None
            first = element_offset // block
            last = (stop + block - 1) // block
            key = (name, first, last)
            if retained is not None and name in retained.offsets:
                if (
                    retained.arena is None
                    or retained.arena.device != destination.device
                ):
                    raise ValueError(
                        "Cached weights must be used on their owning device"
                    )
                cached = retained.arena.narrow(
                    0, retained.offsets[name] + first * size, (last - first) * size
                )
            hit = cached is not None and retained is not None and key in retained.filled
            try:
                with (
                    nullcontext(None) if hit else tensor.path.open("rb", buffering=0)
                ) as source:
                    if source is not None:
                        source.seek(tensor.offset + first * size)
                    read_packed_cuda(
                        source,
                        name,
                        tensor.kind.name,
                        block,
                        size,
                        element_offset,
                        destination,
                        self.decode_chunk_bytes,
                        cached,
                        self.cuda_host_buffers,
                    )
                if not hit:
                    self._file_reads.record((last - first) * size)
                if cached is not None and retained is not None:
                    if hit:
                        retained.hits += 1
                        retained.avoided += cached.numel()
                    else:
                        retained.filled.add(key)
            except BaseException as failure:
                if retained is not None and getattr(
                    failure, "_gguf_drain_failed", False
                ):
                    # Cross-stream storage lifetime was registered before submission.
                    # An unknown finish point also forbids explicit cache reuse.
                    retained.arena = None
                raise
            finally:
                # A caller can hold the exception traceback beyond the request lifetime.
                del cached
            return
        blocks_per_chunk = self.decode_chunk_bytes // (block * 4)
        if not blocks_per_chunk:
            raise ValueError(f"Decode chunk must hold a full {tensor.kind.name} block")
        first = element_offset // block
        last = (stop + block - 1) // block
        output = destination.view(-1)
        with tensor.path.open("rb", buffering=0) as source:
            source.seek(tensor.offset + first * size)
            for start in range(first, last, blocks_per_chunk):
                count = min(last - start, blocks_per_chunk)
                packed = np.fromfile(source, dtype=np.uint8, count=count * size)
                if packed.size != count * size:
                    raise EOFError(f"Short GGUF tensor read for {name}")
                values = gguf.dequantize(packed, tensor.kind).reshape(-1)
                left = max(element_offset, start * block)
                right = min(stop, (start + count) * block)
                chunk = torch.from_numpy(
                    values[left - start * block : right - start * block]
                )
                output[left - element_offset : right - element_offset].copy_(chunk)
        self._file_reads.record((last - first) * size)
