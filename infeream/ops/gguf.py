"""Asynchronous Triton decoding of staged, block-aligned GGUF data."""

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


def launch_quantized_chunk(
    kind: str, packed: torch.Tensor, target: torch.Tensor, first: int, stop: int
) -> None:
    """Enqueue one quantized chunk on the current stream, after staging is ready."""
    geometry = {"Q4_K": (256, 144), "Q6_K": (256, 210), "Q8_0": (32, 34)}
    if kind not in geometry:
        raise ValueError(f"Unsupported quantized chunk type {kind}")
    block, size = geometry[kind]
    if (
        not packed.is_cuda
        or packed.device != target.device
        or packed.dtype != torch.uint8
        or target.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not packed.is_contiguous()
        or not target.is_contiguous()
        or packed.storage_offset() % 2
        or not 0 <= first <= stop
        or target.numel() != stop - first
        or ((stop + block - 1) // block) * size > packed.numel()
    ):
        raise ValueError("Invalid packed CUDA block slice or floating destination")
    if stop == first:
        return
    with torch.cuda.device(packed.device):
        if kind == "Q8_0":
            _decode_q8_0[((stop - first + 255) // 256,)](
                packed,
                target,
                first,
                stop,
                256,  # ty: ignore[invalid-argument-type]  # JIT specializes the tile literal.
            )
        else:
            _decode_k_blocks[((stop + 255) // 256,)](
                packed,
                target,
                first,
                stop,
                Q4=kind == "Q4_K",  # ty: ignore[invalid-argument-type]  # Triton constexpr flag.
            )
