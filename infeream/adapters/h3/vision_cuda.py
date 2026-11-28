"""Bounded CUDA patch and reverse-tile attention arithmetic for trained H3 vision."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _attend(Q, K, V, Out, rows: tl.constexpr, dim: tl.constexpr, scale: tl.constexpr):
    head = tl.program_id(1)
    row = tl.program_id(0) * 64 + tl.arange(0, 64)
    col = tl.arange(0, 128)
    base = head * rows * dim
    q = tl.load(
        Q + base + row[:, None] * dim + col[None, :],
        mask=(row[:, None] < rows) & (col[None, :] < dim),
        other=0.0,
    )
    q = (q * scale).to(tl.float16)
    acc = tl.full((64, 128), 0.0, tl.float32)
    denom = tl.full((64,), 0.0, tl.float32)
    high = tl.full((64,), -float("inf"), tl.float32)
    for step in range(tl.cdiv(rows, 64)):
        key = (tl.cdiv(rows, 64) - 1 - step) * 64 + tl.arange(0, 64)
        offset = base + key[:, None] * dim + col[None, :]
        valid = (key[:, None] < rows) & (col[None, :] < dim)
        k = tl.load(K + offset, mask=valid, other=0.0).to(tl.float16)
        v = tl.load(V + offset, mask=valid, other=0.0).to(tl.float16)
        scores = tl.dot(q, tl.trans(k))
        scores = tl.where(key[None, :] < rows, scores, -float("inf"))
        new_high = tl.maximum(high, tl.max(scores, 1))
        rescale = tl.exp2((high - new_high) * 1.4426950408889634)
        prob = tl.exp2(
            scores * 1.4426950408889634 - new_high[:, None] * 1.4426950408889634
        )
        acc = tl.dot(prob.to(tl.float16), v, acc * rescale[:, None])
        denom = denom * rescale + tl.sum(prob, 1)
        high = new_high
    output = (acc * (1.0 / denom)[:, None]).to(tl.float16).to(tl.float32)
    tl.store(
        Out + base + row[:, None] * dim + col[None, :],
        output,
        mask=(row[:, None] < rows) & (col[None, :] < dim),
    )


def reverse_tile_attention(q, k, v):
    batch, heads, rows, dim = q.shape
    if (
        batch != 1
        or dim != 72
        or q.dtype != torch.float32
        or not q.is_cuda
        or k.shape != q.shape
        or v.shape != q.shape
    ):
        raise ValueError("Expected single-frame FP32 vision heads of width 72")
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    with torch.cuda.device(q.device):
        _attend[(triton.cdiv(rows, 64), heads)](
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            out,
            rows,
            dim,
            1 / math.sqrt(dim),
            num_warps=4,  # ty: ignore[unknown-argument]  # Triton launch metadata
            num_stages=1,  # ty: ignore[unknown-argument]
        )
    return out


@triton.jit
def _patch(X, W, Y, rows: tl.constexpr, cols: tl.constexpr, width: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 64 + tl.arange(0, 64)
    inner = tl.arange(0, 32)
    acc = tl.full((32, 64), 0.0, tl.float16)
    for i in range(tl.cdiv(width, 32)):
        ix = i * 32 + inner
        x = tl.load(
            X + row[:, None] * width + ix[None, :],
            mask=(row[:, None] < rows) & (ix[None, :] < width),
            other=0.0,
        )
        w = tl.load(
            W + col[None, :] * width + ix[:, None],
            mask=(col[None, :] < cols) & (ix[:, None] < width),
            other=0.0,
        )
        acc = tl.dot(x, w, acc, out_dtype=tl.float16)
    tl.store(
        Y + row[:, None] * cols + col[None, :],
        acc,
        mask=(row[:, None] < rows) & (col[None, :] < cols),
    )


def patch_projection(patches, weight, bias):
    """Accumulate the im2col dot in FP16, then add the checkpoint bias in FP32."""
    x = patches.to(torch.float16).contiguous()
    cols, width = weight.shape
    y = torch.empty((len(x), cols), device=x.device, dtype=torch.float16)
    with torch.cuda.device(x.device):
        _patch[(triton.cdiv(len(x), 32), triton.cdiv(cols, 64))](
            x, weight.contiguous(), y, len(x), cols, width
        )
    return y.float() + bias
