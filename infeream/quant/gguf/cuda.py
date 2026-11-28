"""Decode little-endian GGUF weight blocks directly into CUDA parameter storage."""

from io import FileIO
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_k_blocks(packed, output, first, stop, Q4: tl.constexpr):
    block = tl.program_id(0)
    lane = tl.arange(0, 256)
    if Q4:
        # Eight 6-bit scale/min pairs occupy twelve bytes after the two FP16 factors.
        data = packed + block * 144
        multiplier = tl.load(data.to(tl.pointer_type(tl.float16))).to(tl.float32)
        minimum = tl.load((data + 2).to(tl.pointer_type(tl.float16))).to(tl.float32)
        group = lane // 32
        scales = tl.load(data + 4 + group % 4).to(tl.int32)
        mins = tl.load(data + 8 + group % 4).to(tl.int32)
        high = tl.load(data + 12 + group % 4).to(tl.int32)
        scale = tl.where(group < 4, scales & 63, (high & 15) | ((scales >> 2) & 48))
        bias = tl.where(group < 4, mins & 63, (high >> 4) | ((mins >> 2) & 48))
        quants = tl.load(data + 16 + lane // 64 * 32 + lane % 32).to(tl.int32)
        q = (quants >> ((group % 2) * 4)) & 15
        value = (multiplier * scale) * q - minimum * bias
    else:
        # Each 128-value half packs its low nibbles and high two-bit lanes separately.
        data = packed + block * 210
        multiplier = tl.load((data + 208).to(tl.pointer_type(tl.float16))).to(
            tl.float32
        )
        scale = tl.load((data + 192 + lane // 16).to(tl.pointer_type(tl.int8))).to(
            tl.int32
        )
        ql = tl.load(data + lane // 128 * 64 + lane % 64).to(tl.int32)
        qh = tl.load(data + 128 + lane // 128 * 32 + lane % 32).to(tl.int32)
        low = (ql >> ((lane // 64 % 2) * 4)) & 15
        high = (qh >> ((lane // 32 % 4) * 2)) & 3
        value = (multiplier * scale) * ((low | (high << 4)) - 32)
    index = block * 256 + lane
    tl.store(output + index - first, value, mask=(index >= first) & (index < stop))


@triton.jit
def _decode_q8_0(packed, output, first, stop, TILE: tl.constexpr):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    source = first + index
    valid = source < stop
    # GGML stores one little-endian FP16 scale followed by 32 signed bytes.
    data = packed + (source // 32) * 34
    scale = tl.load(data.to(tl.pointer_type(tl.float16)), mask=valid, other=0).to(
        tl.float32
    )
    quant = tl.load(
        (data + 2 + source % 32).to(tl.pointer_type(tl.int8)), mask=valid, other=0
    )
    tl.store(output + index, scale * quant.to(tl.float32), mask=valid)


def read_packed_cuda(
    source: Optional[FileIO],
    name: str,
    kind: str,
    block: int,
    size: int,
    offset: int,
    destination: torch.Tensor,
    capacity: int,
    retained: Optional[torch.Tensor] = None,
    host_buffers: int = 1,
) -> None:
    """Decode the requested range from the positioned file or its retained packed copy."""
    first_block, first_lane = divmod(offset, block)
    total = triton.cdiv(first_lane + destination.numel(), block)
    per_chunk = min(total, capacity // size)
    if not per_chunk:
        raise ValueError(f"Packed CUDA buffer must hold a full {kind} block")
    staging_bytes = per_chunk * size
    slots = min(host_buffers, triton.cdiv(total, per_chunk))
    host = (
        torch.empty(slots * staging_bytes, dtype=torch.uint8, pin_memory=True)
        if source is not None
        else None
    )
    view = memoryview(host.numpy()) if host is not None else None
    device = destination.device
    staging = (
        torch.empty(staging_bytes, dtype=torch.uint8, device=device)
        if retained is None
        else retained
    )
    output = destination.view(-1)
    stream = torch.cuda.current_stream(device)
    copied = [torch.cuda.Event() for _ in range(slots)] if host is not None else []
    packed = None
    with torch.cuda.device(device):
        try:
            for chunk, start in enumerate(range(0, total, per_chunk)):
                count = min(total - start, per_chunk)
                nbytes = count * size
                start_byte = start * size if retained is not None else 0
                packed = staging.narrow(0, start_byte, nbytes)
                if source is not None and host is not None and view is not None:
                    slot = chunk % slots
                    if chunk >= slots:
                        copied[slot].synchronize()
                    host_start = slot * staging_bytes
                    if (
                        source.readinto(view[host_start : host_start + nbytes])
                        != nbytes
                    ):
                        raise EOFError(f"Short GGUF tensor read for {name}")
                    # Only this slot's preceding DMA owns its host bytes. The next slot
                    # can accept a file read while the current transfer is in flight.
                    packed.copy_(host.narrow(0, host_start, nbytes), non_blocking=True)
                    copied[slot].record(stream)
                base = (first_block + start) * block
                left = max(0, offset - base)
                right = min(count * block, offset + output.numel() - base)
                target = output[base + left - offset : base + right - offset]
                if kind in ("Q4_K", "Q6_K"):
                    _decode_k_blocks[(count,)](
                        packed, target, left, right, Q4=kind == "Q4_K"
                    )
                elif kind == "Q8_0":
                    _decode_q8_0[(triton.cdiv(right - left, 256),)](
                        packed, target, left, right, 256
                    )
                else:
                    dtype = {
                        "F32": torch.float32,
                        "BF16": torch.bfloat16,
                        "F16": torch.float16,
                    }[kind]
                    target.copy_(packed.view(dtype)[left:right])
        finally:
            # Preserve read_into's completion guarantee on success and on partial reads.
            try:
                stream.synchronize()
            finally:
                del packed, staging, retained, view, host
