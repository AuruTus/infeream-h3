"""Inference-only ConvRot and symmetric INT8 linear operations.

Inputs may be strided. All results stay on the input device. No input is
modified unless a caller-owned output buffer is supplied. CPU calls complete
synchronously. CUDA work is ordered on the caller's current stream, so other
streams must wait before consuming results.
"""

from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import functional as F

try:
    import triton
    import triton.language
    from triton.language.extra.cuda import libdevice

    tl = cast(Any, triton.language)
    # Triton specializes both nested JIT calls and launch-time constants.
    jit = cast(Any, triton.jit)
except ImportError:
    triton = None

VALID_CONVROT_GROUPSIZES = (0, 16, 64, 256)
VALID_INT8_BACKENDS = ("auto", "triton_fused", "int_mm")


@dataclass(frozen=True)
class CodedActivation:
    """Row-quantized INT8 activations with per-row FP32 scales.

    `codes` has shape `[M, K]` and dtype `torch.int8`; `scales` has shape `[M]`
    and dtype `torch.float32`; `convrot_groupsize` records the applied ConvRot
    group size (0 if unrotated); `dtype` records the original floating dtype.
    """

    codes: Tensor
    scales: Tensor
    convrot_groupsize: int
    dtype: torch.dtype


@dataclass(frozen=True)
class QuantizedWeight:
    """Pre-quantized INT8 weight matrix `[N, K]` with FP32 scales `[N]` or scalar."""

    codes: Tensor
    scales: Tensor
    convrot_groupsize: int = 0


def _check_group(k: int, group: int) -> None:
    if (
        type(group) is not int
        or group not in VALID_CONVROT_GROUPSIZES
        or (group and k % group)
    ):
        raise ValueError(f"Invalid convrot_groupsize {group} for width {k}")


def convrot_transform(x: Tensor, groupsize: int) -> Tensor:
    """Apply H4 tensor powers to disjoint last-axis groups in FP32.

    Returns the same shape. Disabled rotation is an FP32 cast and can alias
    x. Each stage transforms one base-four digit, moving it to the front of
    the group. The original digit order is restored after the last stage.
    """
    _check_group(x.size(-1), groupsize)
    y = x.float()
    if groupsize:
        for _ in range(groupsize.bit_length() // 2):
            a, b, c, d = y.reshape(-1, groupsize // 4, 4).unbind(-1)
            ab, cd = a + b, c + d
            diff_ab, diff_cd = a - b, c - d
            y = torch.stack(
                (ab + diff_cd, ab - diff_cd, cd + diff_ab, cd - diff_ab), dim=1
            )
        y = y.reshape(x.shape) * (groupsize**-0.5)
    return y


if triton is not None:

    @jit
    def _rotate(x, BLOCK: tl.constexpr, GROUP: tl.constexpr, STAGES: tl.constexpr):
        if GROUP:
            for _ in tl.static_range(STAGES):
                pairs = tl.reshape(x, (BLOCK // GROUP, GROUP // 4, 2, 2))
                ac, bd = tl.split(pairs)
                a, c = tl.split(ac)
                b, d = tl.split(bd)
                ab, cd = a + b, c + d
                diff_ab, diff_cd = a - b, c - d
                first = tl.join(ab + diff_cd, ab - diff_cd)
                last = tl.join(cd + diff_ab, cd - diff_ab)
                # Move the two newly transformed bits ahead of the rest.
                x = tl.reshape(tl.permute(tl.join(first, last), (0, 3, 2, 1)), (BLOCK,))
            x = x * (1.0 / (1 << STAGES))
        return x

    @jit
    def _encode(x, scale):
        divisor = tl.full(x.shape, 1.0, tl.float32) * tl.where(scale == 0, 1.0, scale)
        return tl.clamp(libdevice.rint(tl.div_rn(x, divisor)), -127.0, 127.0).to(
            tl.int8
        )

    @jit
    def _quantize(
        X,
        Q,
        S,
        row_stride,
        col_stride,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
        GROUP: tl.constexpr,
        STAGES: tl.constexpr,
        CHUNKS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        X += row * row_stride
        Q += row * K
        if CHUNKS == 1:
            x = tl.load(X + cols * col_stride, cols < K, 0.0).to(tl.float32)
            x = _rotate(x, BLOCK, GROUP, STAGES)
            scale = tl.div_rn(tl.max(tl.abs(x), 0), tl.full((), 127.0, tl.float32))
            tl.store(Q + cols, _encode(x, scale), cols < K)
        elif CHUNKS == 2:
            x0 = _rotate(
                tl.load(X + cols * col_stride, cols < K, 0.0).to(tl.float32),
                BLOCK,
                GROUP,
                STAGES,
            )
            c1 = BLOCK + cols
            x1 = _rotate(
                tl.load(X + c1 * col_stride, c1 < K, 0.0).to(tl.float32),
                BLOCK,
                GROUP,
                STAGES,
            )
            peak = tl.maximum(tl.max(tl.abs(x0), 0), tl.max(tl.abs(x1), 0))
            scale = tl.div_rn(peak, tl.full((), 127.0, tl.float32))
            tl.store(Q + cols, _encode(x0, scale), cols < K)
            tl.store(Q + c1, _encode(x1, scale), c1 < K)
        elif CHUNKS == 3:
            x0 = _rotate(
                tl.load(X + cols * col_stride, cols < K, 0.0).to(tl.float32),
                BLOCK,
                GROUP,
                STAGES,
            )
            c1 = BLOCK + cols
            x1 = _rotate(
                tl.load(X + c1 * col_stride, c1 < K, 0.0).to(tl.float32),
                BLOCK,
                GROUP,
                STAGES,
            )
            c2 = 2 * BLOCK + cols
            x2 = _rotate(
                tl.load(X + c2 * col_stride, c2 < K, 0.0).to(tl.float32),
                BLOCK,
                GROUP,
                STAGES,
            )
            peak = tl.maximum(
                tl.maximum(tl.max(tl.abs(x0), 0), tl.max(tl.abs(x1), 0)),
                tl.max(tl.abs(x2), 0),
            )
            scale = tl.div_rn(peak, tl.full((), 127.0, tl.float32))
            tl.store(Q + cols, _encode(x0, scale), cols < K)
            tl.store(Q + c1, _encode(x1, scale), c1 < K)
            tl.store(Q + c2, _encode(x2, scale), c2 < K)
        else:
            peak = tl.full((), 0.0, tl.float32)
            for start in range(0, K, BLOCK):
                idx = start + cols
                x = tl.load(X + idx * col_stride, idx < K, 0.0).to(tl.float32)
                peak = tl.maximum(
                    peak, tl.max(tl.abs(_rotate(x, BLOCK, GROUP, STAGES)), 0)
                )
            scale = tl.div_rn(peak, tl.full((), 127.0, tl.float32))
            for start in range(0, K, BLOCK):
                idx = start + cols
                x = tl.load(X + idx * col_stride, idx < K, 0.0).to(tl.float32)
                tl.store(
                    Q + idx, _encode(_rotate(x, BLOCK, GROUP, STAGES), scale), idx < K
                )
        tl.store(S + row, scale)

    @jit
    def _apply_adaln(
        x,
        rms,
        idx,
        mask,
        NormW,
        Scale,
        Shift,
        row,
        stride_nw,
        stride_sm,
        stride_sk,
        stride_shm,
        stride_shk,
        HAS_NORM_W: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        SCALE_2D: tl.constexpr,
        HAS_SHIFT: tl.constexpr,
        SHIFT_2D: tl.constexpr,
    ):
        h = x * rms
        if HAS_NORM_W:
            nw = tl.load(NormW + idx.to(tl.int64) * stride_nw, mask, 0.0).to(tl.float32)
            h = h * nw
        if HAS_SCALE:
            if SCALE_2D:
                sc = tl.load(
                    Scale + row * stride_sm + idx.to(tl.int64) * stride_sk, mask, 0.0
                ).to(tl.float32)
            else:
                sc = tl.load(Scale + idx.to(tl.int64) * stride_sk, mask, 0.0).to(
                    tl.float32
                )
            h = h * (1.0 + sc)
        if HAS_SHIFT:
            if SHIFT_2D:
                sh = tl.load(
                    Shift + row * stride_shm + idx.to(tl.int64) * stride_shk, mask, 0.0
                ).to(tl.float32)
            else:
                sh = tl.load(Shift + idx.to(tl.int64) * stride_shk, mask, 0.0).to(
                    tl.float32
                )
            h = h + sh
        return h

    @jit
    def _quantize_rmsnorm_adaln(
        X,
        NormW,
        Scale,
        Shift,
        Q,
        S,
        row_stride,
        col_stride,
        stride_nw,
        stride_sm,
        stride_sk,
        stride_shm,
        stride_shk,
        eps,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
        GROUP: tl.constexpr,
        STAGES: tl.constexpr,
        CHUNKS: tl.constexpr,
        HAS_NORM_W: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        SCALE_2D: tl.constexpr,
        HAS_SHIFT: tl.constexpr,
        SHIFT_2D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        X += row * row_stride
        Q += row * K
        inv_k = 1.0 / K
        if CHUNKS == 1:
            m0 = cols < K
            x0 = tl.load(X + cols * col_stride, m0, 0.0).to(tl.float32)
            mean_sq = tl.sum(x0 * x0, axis=0) * inv_k
            rms = libdevice.rsqrt(mean_sq + eps)
            h0 = _apply_adaln(
                x0,
                rms,
                cols,
                m0,
                NormW,
                Scale,
                Shift,
                row,
                stride_nw,
                stride_sm,
                stride_sk,
                stride_shm,
                stride_shk,
                HAS_NORM_W,
                HAS_SCALE,
                SCALE_2D,
                HAS_SHIFT,
                SHIFT_2D,
            )
            h0 = _rotate(h0, BLOCK, GROUP, STAGES)
            scale = tl.div_rn(tl.max(tl.abs(h0), 0), tl.full((), 127.0, tl.float32))
            tl.store(Q + cols, _encode(h0, scale), m0)
        elif CHUNKS == 2:
            m0 = cols < K
            x0 = tl.load(X + cols * col_stride, m0, 0.0).to(tl.float32)
            c1 = BLOCK + cols
            m1 = c1 < K
            x1 = tl.load(X + c1 * col_stride, m1, 0.0).to(tl.float32)
            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) * inv_k
            rms = libdevice.rsqrt(mean_sq + eps)
            h0 = _rotate(
                _apply_adaln(
                    x0,
                    rms,
                    cols,
                    m0,
                    NormW,
                    Scale,
                    Shift,
                    row,
                    stride_nw,
                    stride_sm,
                    stride_sk,
                    stride_shm,
                    stride_shk,
                    HAS_NORM_W,
                    HAS_SCALE,
                    SCALE_2D,
                    HAS_SHIFT,
                    SHIFT_2D,
                ),
                BLOCK,
                GROUP,
                STAGES,
            )
            h1 = _rotate(
                _apply_adaln(
                    x1,
                    rms,
                    c1,
                    m1,
                    NormW,
                    Scale,
                    Shift,
                    row,
                    stride_nw,
                    stride_sm,
                    stride_sk,
                    stride_shm,
                    stride_shk,
                    HAS_NORM_W,
                    HAS_SCALE,
                    SCALE_2D,
                    HAS_SHIFT,
                    SHIFT_2D,
                ),
                BLOCK,
                GROUP,
                STAGES,
            )
            peak = tl.maximum(tl.max(tl.abs(h0), 0), tl.max(tl.abs(h1), 0))
            scale = tl.div_rn(peak, tl.full((), 127.0, tl.float32))
            tl.store(Q + cols, _encode(h0, scale), m0)
            tl.store(Q + c1, _encode(h1, scale), m1)
        elif CHUNKS == 3:
            m0 = cols < K
            x0 = tl.load(X + cols * col_stride, m0, 0.0).to(tl.float32)
            c1 = BLOCK + cols
            m1 = c1 < K
            x1 = tl.load(X + c1 * col_stride, m1, 0.0).to(tl.float32)
            c2 = 2 * BLOCK + cols
            m2 = c2 < K
            x2 = tl.load(X + c2 * col_stride, m2, 0.0).to(tl.float32)
            mean_sq = (
                tl.sum(x0 * x0, axis=0)
                + tl.sum(x1 * x1, axis=0)
                + tl.sum(x2 * x2, axis=0)
            ) * inv_k
            rms = libdevice.rsqrt(mean_sq + eps)
            h0 = _rotate(
                _apply_adaln(
                    x0,
                    rms,
                    cols,
                    m0,
                    NormW,
                    Scale,
                    Shift,
                    row,
                    stride_nw,
                    stride_sm,
                    stride_sk,
                    stride_shm,
                    stride_shk,
                    HAS_NORM_W,
                    HAS_SCALE,
                    SCALE_2D,
                    HAS_SHIFT,
                    SHIFT_2D,
                ),
                BLOCK,
                GROUP,
                STAGES,
            )
            h1 = _rotate(
                _apply_adaln(
                    x1,
                    rms,
                    c1,
                    m1,
                    NormW,
                    Scale,
                    Shift,
                    row,
                    stride_nw,
                    stride_sm,
                    stride_sk,
                    stride_shm,
                    stride_shk,
                    HAS_NORM_W,
                    HAS_SCALE,
                    SCALE_2D,
                    HAS_SHIFT,
                    SHIFT_2D,
                ),
                BLOCK,
                GROUP,
                STAGES,
            )
            h2 = _rotate(
                _apply_adaln(
                    x2,
                    rms,
                    c2,
                    m2,
                    NormW,
                    Scale,
                    Shift,
                    row,
                    stride_nw,
                    stride_sm,
                    stride_sk,
                    stride_shm,
                    stride_shk,
                    HAS_NORM_W,
                    HAS_SCALE,
                    SCALE_2D,
                    HAS_SHIFT,
                    SHIFT_2D,
                ),
                BLOCK,
                GROUP,
                STAGES,
            )
            peak = tl.maximum(
                tl.maximum(tl.max(tl.abs(h0), 0), tl.max(tl.abs(h1), 0)),
                tl.max(tl.abs(h2), 0),
            )
            scale = tl.div_rn(peak, tl.full((), 127.0, tl.float32))
            tl.store(Q + cols, _encode(h0, scale), m0)
            tl.store(Q + c1, _encode(h1, scale), m1)
            tl.store(Q + c2, _encode(h2, scale), m2)
        else:
            sum_sq = tl.full((), 0.0, tl.float32)
            for start in range(0, K, BLOCK):
                idx = start + cols
                x = tl.load(X + idx * col_stride, idx < K, 0.0).to(tl.float32)
                sum_sq += tl.sum(x * x, axis=0)
            rms = libdevice.rsqrt(sum_sq * inv_k + eps)
            peak = tl.full((), 0.0, tl.float32)
            for start in range(0, K, BLOCK):
                idx = start + cols
                m = idx < K
                x = tl.load(X + idx * col_stride, m, 0.0).to(tl.float32)
                h = _apply_adaln(
                    x,
                    rms,
                    idx,
                    m,
                    NormW,
                    Scale,
                    Shift,
                    row,
                    stride_nw,
                    stride_sm,
                    stride_sk,
                    stride_shm,
                    stride_shk,
                    HAS_NORM_W,
                    HAS_SCALE,
                    SCALE_2D,
                    HAS_SHIFT,
                    SHIFT_2D,
                )
                peak = tl.maximum(
                    peak, tl.max(tl.abs(_rotate(h, BLOCK, GROUP, STAGES)), 0)
                )
            scale = tl.div_rn(peak, tl.full((), 127.0, tl.float32))
            for start in range(0, K, BLOCK):
                idx = start + cols
                m = idx < K
                x = tl.load(X + idx * col_stride, m, 0.0).to(tl.float32)
                h = _apply_adaln(
                    x,
                    rms,
                    idx,
                    m,
                    NormW,
                    Scale,
                    Shift,
                    row,
                    stride_nw,
                    stride_sm,
                    stride_sk,
                    stride_shm,
                    stride_shk,
                    HAS_NORM_W,
                    HAS_SCALE,
                    SCALE_2D,
                    HAS_SHIFT,
                    SHIFT_2D,
                )
                tl.store(Q + idx, _encode(_rotate(h, BLOCK, GROUP, STAGES), scale), m)
        tl.store(S + row, scale)

    @jit
    def _rescale(
        Acc,
        A,
        B,
        Bias,
        Out,
        row_stride,
        col_stride,
        out_row_stride,
        out_col_stride,
        stride_a,
        stride_b,
        stride_bias,
        N: tl.constexpr,
        SCALAR: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < N
        acc = tl.load(Acc + row * row_stride + col * col_stride, mask, 0).to(tl.float32)
        a = tl.load(A + row * stride_a)
        if SCALAR:
            b = tl.load(B)
        else:
            b = tl.load(B + col * stride_b, mask, 0.0)
        val = (acc * a) * b
        if HAS_BIAS:
            val = val + tl.load(Bias + col * stride_bias, mask, 0.0).to(tl.float32)
        tl.store(
            Out + row * out_row_stride + col * out_col_stride,
            val.to(Out.dtype.element_ty),
            mask,
        )

    @jit
    def _fused_int8_gemm_kernel(
        A,
        B,
        ScaleA,
        ScaleB,
        Bias,
        Residual,
        Gate,
        Out,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_om,
        stride_on,
        stride_sa,
        stride_sb,
        stride_bias,
        stride_rm,
        stride_rn,
        stride_gm,
        stride_gn,
        SCALAR_B: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RESIDUAL_GATE: tl.constexpr,
        GATE_2D: tl.constexpr,
        EVEN_M: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_K: tl.constexpr,
        CONTIGUOUS_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        mask_m = offs_m < M
        mask_n = offs_n < N

        if EVEN_M:
            row_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
        else:
            row_m = offs_m
        if EVEN_N:
            row_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)
        else:
            row_n = offs_n

        if CONTIGUOUS_K:
            a_ptrs = A + row_m[:, None].to(tl.int64) * stride_am + offs_k[None, :]
            b_ptrs = B + row_n[:, None].to(tl.int64) * stride_bn + offs_k[None, :]
        else:
            a_ptrs = (
                A
                + row_m[:, None].to(tl.int64) * stride_am
                + offs_k[None, :].to(tl.int64) * stride_ak
            )
            b_ptrs = (
                B
                + row_n[:, None].to(tl.int64) * stride_bn
                + offs_k[None, :].to(tl.int64) * stride_bk
            )

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for k_idx in range(tl.cdiv(K, BLOCK_K)):
            if EVEN_K:
                if EVEN_M:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    b = tl.load(b_ptrs)
                else:
                    b = tl.load(b_ptrs, mask=mask_n[:, None], other=0)
            else:
                k_mask = (k_idx * BLOCK_K + offs_k) < K
                if EVEN_M:
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0)
                if EVEN_N:
                    b = tl.load(b_ptrs, mask=k_mask[None, :], other=0)
                else:
                    b = tl.load(b_ptrs, mask=mask_n[:, None] & k_mask[None, :], other=0)
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
            if CONTIGUOUS_K:
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K
            else:
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk

        sa = tl.load(ScaleA + offs_m.to(tl.int64) * stride_sa, mask=mask_m, other=0.0)
        if SCALAR_B:
            sb = tl.load(ScaleB)
            out = (acc.to(tl.float32) * sa[:, None]) * sb
        else:
            sb = tl.load(
                ScaleB + offs_n.to(tl.int64) * stride_sb, mask=mask_n, other=0.0
            )
            out = (acc.to(tl.float32) * sa[:, None]) * sb[None, :]

        if HAS_BIAS:
            bias = tl.load(
                Bias + offs_n.to(tl.int64) * stride_bias, mask=mask_n, other=0.0
            ).to(tl.float32)
            out = out + bias[None, :]

        if HAS_RESIDUAL_GATE:
            res_ptrs = Residual + (
                offs_m[:, None].to(tl.int64) * stride_rm
                + offs_n[None, :].to(tl.int64) * stride_rn
            )
            res = tl.load(
                res_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0
            ).to(tl.float32)
            if GATE_2D:
                g_ptrs = Gate + (
                    offs_m[:, None].to(tl.int64) * stride_gm
                    + offs_n[None, :].to(tl.int64) * stride_gn
                )
                g = tl.load(
                    g_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0
                ).to(tl.float32)
            else:
                g = tl.load(
                    Gate + offs_n.to(tl.int64) * stride_gn, mask=mask_n, other=0.0
                ).to(tl.float32)[None, :]
            out = res + g * out

        out_ptrs = Out + (
            offs_m[:, None].to(tl.int64) * stride_om
            + offs_n[None, :].to(tl.int64) * stride_on
        )
        tl.store(
            out_ptrs,
            out.to(Out.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @jit
    def _swiglu_quantize(
        X,
        Q,
        S,
        row_stride,
        col_stride,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
        GROUP: tl.constexpr,
        STAGES: tl.constexpr,
        CHUNKS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        Gate = X + row * row_stride
        Up = Gate + H * col_stride
        Q += row * H
        if CHUNKS == 1:
            m0 = cols < H
            g0 = tl.load(Gate + cols * col_stride, m0, 0.0).to(tl.float32)
            u0 = tl.load(Up + cols * col_stride, m0, 0.0).to(tl.float32)
            x0 = _rotate((g0 * tl.sigmoid(g0)) * u0, BLOCK, GROUP, STAGES)
            scale = tl.div_rn(tl.max(tl.abs(x0), 0), tl.full((), 127.0, tl.float32))
            tl.store(Q + cols, _encode(x0, scale), m0)
        elif CHUNKS == 2:
            m0 = cols < H
            g0 = tl.load(Gate + cols * col_stride, m0, 0.0).to(tl.float32)
            u0 = tl.load(Up + cols * col_stride, m0, 0.0).to(tl.float32)
            x0 = _rotate((g0 * tl.sigmoid(g0)) * u0, BLOCK, GROUP, STAGES)
            c1 = BLOCK + cols
            m1 = c1 < H
            g1 = tl.load(Gate + c1 * col_stride, m1, 0.0).to(tl.float32)
            u1 = tl.load(Up + c1 * col_stride, m1, 0.0).to(tl.float32)
            x1 = _rotate((g1 * tl.sigmoid(g1)) * u1, BLOCK, GROUP, STAGES)
            peak = tl.maximum(tl.max(tl.abs(x0), 0), tl.max(tl.abs(x1), 0))
            scale = tl.div_rn(peak, tl.full((), 127.0, tl.float32))
            tl.store(Q + cols, _encode(x0, scale), m0)
            tl.store(Q + c1, _encode(x1, scale), m1)
        elif CHUNKS == 3:
            m0 = cols < H
            g0 = tl.load(Gate + cols * col_stride, m0, 0.0).to(tl.float32)
            u0 = tl.load(Up + cols * col_stride, m0, 0.0).to(tl.float32)
            x0 = _rotate((g0 * tl.sigmoid(g0)) * u0, BLOCK, GROUP, STAGES)
            c1 = BLOCK + cols
            m1 = c1 < H
            g1 = tl.load(Gate + c1 * col_stride, m1, 0.0).to(tl.float32)
            u1 = tl.load(Up + c1 * col_stride, m1, 0.0).to(tl.float32)
            x1 = _rotate((g1 * tl.sigmoid(g1)) * u1, BLOCK, GROUP, STAGES)
            c2 = 2 * BLOCK + cols
            m2 = c2 < H
            g2 = tl.load(Gate + c2 * col_stride, m2, 0.0).to(tl.float32)
            u2 = tl.load(Up + c2 * col_stride, m2, 0.0).to(tl.float32)
            x2 = _rotate((g2 * tl.sigmoid(g2)) * u2, BLOCK, GROUP, STAGES)
            peak = tl.maximum(
                tl.maximum(tl.max(tl.abs(x0), 0), tl.max(tl.abs(x1), 0)),
                tl.max(tl.abs(x2), 0),
            )
            scale = tl.div_rn(peak, tl.full((), 127.0, tl.float32))
            tl.store(Q + cols, _encode(x0, scale), m0)
            tl.store(Q + c1, _encode(x1, scale), m1)
            tl.store(Q + c2, _encode(x2, scale), m2)
        else:
            peak = tl.full((), 0.0, tl.float32)
            for start in range(0, H, BLOCK):
                idx = start + cols
                m = idx < H
                g = tl.load(Gate + idx * col_stride, m, 0.0).to(tl.float32)
                u = tl.load(Up + idx * col_stride, m, 0.0).to(tl.float32)
                peak = tl.maximum(
                    peak,
                    tl.max(
                        tl.abs(_rotate((g * tl.sigmoid(g)) * u, BLOCK, GROUP, STAGES)),
                        0,
                    ),
                )
            scale = tl.div_rn(peak, tl.full((), 127.0, tl.float32))
            for start in range(0, H, BLOCK):
                idx = start + cols
                m = idx < H
                g = tl.load(Gate + idx * col_stride, m, 0.0).to(tl.float32)
                u = tl.load(Up + idx * col_stride, m, 0.0).to(tl.float32)
                tl.store(
                    Q + idx,
                    _encode(
                        _rotate((g * tl.sigmoid(g)) * u, BLOCK, GROUP, STAGES), scale
                    ),
                    m,
                )
        tl.store(S + row, scale)

    @jit
    def _fused_int8_gemm_swiglu_kernel(
        A,
        B,
        ScaleA,
        ScaleB,
        Out,
        M,
        N_half,
        K,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_om,
        stride_on,
        stride_sa,
        stride_sb,
        SCALAR_B: tl.constexpr,
        EVEN_M: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_K: tl.constexpr,
        CONTIGUOUS_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N_half, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        mask_m = offs_m < M
        mask_n = offs_n < N_half

        if EVEN_M:
            row_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
        else:
            row_m = offs_m
        if EVEN_N:
            row_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)
        else:
            row_n = offs_n
        row_n_up = row_n + N_half

        if CONTIGUOUS_K:
            a_ptrs = A + row_m[:, None].to(tl.int64) * stride_am + offs_k[None, :]
            bg_ptrs = B + row_n[:, None].to(tl.int64) * stride_bn + offs_k[None, :]
            bu_ptrs = B + row_n_up[:, None].to(tl.int64) * stride_bn + offs_k[None, :]
        else:
            a_ptrs = (
                A
                + row_m[:, None].to(tl.int64) * stride_am
                + offs_k[None, :].to(tl.int64) * stride_ak
            )
            bg_ptrs = (
                B
                + row_n[:, None].to(tl.int64) * stride_bn
                + offs_k[None, :].to(tl.int64) * stride_bk
            )
            bu_ptrs = (
                B
                + row_n_up[:, None].to(tl.int64) * stride_bn
                + offs_k[None, :].to(tl.int64) * stride_bk
            )

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for k_idx in range(tl.cdiv(K, BLOCK_K)):
            if EVEN_K:
                if EVEN_M:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    bg = tl.load(bg_ptrs)
                    bu = tl.load(bu_ptrs)
                else:
                    bg = tl.load(bg_ptrs, mask=mask_n[:, None], other=0)
                    bu = tl.load(bu_ptrs, mask=mask_n[:, None], other=0)
            else:
                k_mask = (k_idx * BLOCK_K + offs_k) < K
                if EVEN_M:
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0)
                if EVEN_N:
                    bg = tl.load(bg_ptrs, mask=k_mask[None, :], other=0)
                    bu = tl.load(bu_ptrs, mask=k_mask[None, :], other=0)
                else:
                    bg = tl.load(
                        bg_ptrs, mask=mask_n[:, None] & k_mask[None, :], other=0
                    )
                    bu = tl.load(
                        bu_ptrs, mask=mask_n[:, None] & k_mask[None, :], other=0
                    )
            acc_g = tl.dot(a, tl.trans(bg), acc_g, out_dtype=tl.int32)
            acc_u = tl.dot(a, tl.trans(bu), acc_u, out_dtype=tl.int32)
            if CONTIGUOUS_K:
                a_ptrs += BLOCK_K
                bg_ptrs += BLOCK_K
                bu_ptrs += BLOCK_K
            else:
                a_ptrs += BLOCK_K * stride_ak
                bg_ptrs += BLOCK_K * stride_bk
                bu_ptrs += BLOCK_K * stride_bk

        sa = tl.load(ScaleA + offs_m.to(tl.int64) * stride_sa, mask=mask_m, other=0.0)
        if SCALAR_B:
            sb = tl.load(ScaleB)
            gate = (acc_g.to(tl.float32) * sa[:, None]) * sb
            up = (acc_u.to(tl.float32) * sa[:, None]) * sb
        else:
            sbg = tl.load(
                ScaleB + offs_n.to(tl.int64) * stride_sb, mask=mask_n, other=0.0
            )
            sbu = tl.load(
                ScaleB + (offs_n + N_half).to(tl.int64) * stride_sb,
                mask=mask_n,
                other=0.0,
            )
            gate = (acc_g.to(tl.float32) * sa[:, None]) * sbg[None, :]
            up = (acc_u.to(tl.float32) * sa[:, None]) * sbu[None, :]

        act = (gate * tl.sigmoid(gate)) * up
        out_ptrs = Out + (
            offs_m[:, None].to(tl.int64) * stride_om
            + offs_n[None, :].to(tl.int64) * stride_on
        )
        tl.store(
            out_ptrs,
            act.to(Out.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


def _select_quantize_config(k: int) -> tuple[int, int, int]:
    """Select (BLOCK, CHUNKS, num_warps) for single-pass or tiled ConvRot quantization.

    Targets memory-bandwidth saturation on SM89 for H3 widths
    (3840, 5376, 7168, 14336) while keeping register/SMEM pressure bounded.
    """
    if k <= 4096:
        return (1 << (k - 1).bit_length(), 1, 4)
    if k <= 6144:
        return (2048, 3, 4)
    if k <= 8192:
        return (4096, 2, 4)
    if k <= 16384:
        return (8192, 2, 4)
    return (4096, 0, 4)


def _select_fused_int8_config(
    m: int, n: int, k: int, cc: tuple[int, int]
) -> tuple[int, int, int, int, int]:
    """Deterministic SM75+/SM89 tile config selector: (BM, BN, BK, stages, warps)."""
    ampere_plus = cc >= (8, 0)
    if m <= 16:
        return (16, 64, 128 if k >= 128 else 64, 3 if ampere_plus else 2, 4)
    if m <= 64:
        return (64, 64, 128 if k >= 128 else 64, 3 if ampere_plus else 2, 4)
    if m <= 512:
        if n >= 16384 and k >= 128 and ampere_plus:
            return (128, 128, 128, 4, 8)
        return (128, 64, 128 if k >= 128 else 64, 4 if ampere_plus else 2, 4)
    # Large M (> 512): 128x128x64 with 4 warps saturates SM89 m16n8k32 at 150-157 TOPS.
    return (128, 128, 64, 4 if ampere_plus else 3, 4)


def _select_fused_swiglu_config(
    m: int, n_half: int, k: int, cc: tuple[int, int]
) -> tuple[int, int, int, int, int]:
    """Deterministic SM75+/SM89 tile config for dual-GEMM SwiGLU: (BM, BN, BK, stages, warps)."""
    ampere_plus = cc >= (8, 0)
    if m <= 16:
        return (16, 64, 128 if k >= 128 else 64, 3 if ampere_plus else 2, 4)
    if m <= 64:
        return (64, 64, 128 if k >= 128 else 64, 3 if ampere_plus else 2, 4)
    if m <= 512:
        if n_half >= 4096 and k >= 128 and ampere_plus:
            return (128, 64, 128, 4, 8)
        return (128, 64, 64, 4 if ampere_plus else 2, 4)
    return (128, 64, 64, 4 if ampere_plus else 3, 4)


def _normalize_scale(
    scale: Tensor, rows: int, device: torch.device, *, scalar: bool = False
) -> Tensor:
    """Validate FP32 scale `[rows]`, `[rows, 1]`, or scalar (`()` / `(1,)`), returning 1D or 0D."""
    if scale.dtype != torch.float32 or scale.device != device:
        raise ValueError(f"Expected FP32 scale for {rows} rows on {device}")
    if scale.shape == (rows,):
        return scale
    if scale.shape == (rows, 1):
        return scale.squeeze(1)
    if scalar and scale.numel() == 1 and scale.ndim <= 2:
        return scale.reshape(())
    raise ValueError(f"Expected FP32 scale for {rows} rows on {device}")


def _check_scale(
    scale: Tensor, rows: int, device: torch.device, *, scalar: bool = False
) -> None:
    _normalize_scale(scale, rows, device, scalar=scalar)


def _check_bias(bias: Tensor, cols: int, device: torch.device) -> None:
    if (
        bias.ndim != 1
        or bias.shape != (cols,)
        or bias.device != device
        or not bias.is_floating_point()
    ):
        raise ValueError(f"Expected 1D floating bias of length {cols} on {device}")


def _check_broadcast_2d(
    tensor: Tensor,
    rows: int,
    cols: int,
    device: torch.device,
    name: str,
) -> tuple[bool, int, int]:
    """Validate floating tensor of shape `[cols]`, `[1, cols]`, or `[rows, cols]`.

    Returns `(is_2d, stride_m, stride_n)` where `is_2d` is True only when
    per-row indexing is required.
    """
    if tensor.device != device or not tensor.is_floating_point():
        raise ValueError(
            f"Expected floating {name} of shape ({cols},), (1, {cols}), or "
            f"({rows}, {cols}) on {device}"
        )
    if tensor.ndim == 1 and tensor.shape == (cols,):
        return (False, 0, tensor.stride(0))
    if tensor.ndim == 2 and tensor.shape == (1, cols):
        return (False, 0, tensor.stride(1))
    if tensor.ndim == 2 and tensor.shape == (rows, cols):
        return (rows > 1, tensor.stride(0), tensor.stride(1))
    raise ValueError(
        f"Expected floating {name} of shape ({cols},), (1, {cols}), or "
        f"({rows}, {cols}) on {device}, got {tuple(tensor.shape)}"
    )


def _resolve_out_buffer(
    m: int,
    n: int,
    device: torch.device,
    default_dtype: torch.dtype,
    out: Tensor | None,
    out_dtype: torch.dtype | None,
) -> tuple[Tensor | None, torch.dtype]:
    if out is not None:
        target_dtype = out.dtype if out_dtype is None else out_dtype
        if (
            out.shape != (m, n)
            or out.device != device
            or out.dtype != target_dtype
            or not out.is_floating_point()
        ):
            raise ValueError(
                f"Expected floating out buffer {(m, n)} with dtype {target_dtype} on {device}"
            )
        return out, target_dtype
    target_dtype = default_dtype if out_dtype is None else out_dtype
    if not target_dtype.is_floating_point:
        raise ValueError("Expected floating output dtype")
    return None, target_dtype


def quantize_activation(
    x: Tensor,
    *,
    convrot_groupsize: int = 0,
    out_codes: Tensor | None = None,
    out_scales: Tensor | None = None,
) -> CodedActivation:
    """Encode floating `[M, K]` activations into `CodedActivation`.

    Computes FP32 `max(abs(rotated row)) / 127`, zero scale for a zero row,
    and nearest-even INT8 codes in `[-127, 127]`. Optional `out_codes`
    (contiguous INT8 `[M, K]`) and `out_scales` (contiguous FP32 `[M]`) allow
    caller-owned workspace reuse. Inputs are read-only; CUDA work runs on the
    current stream.
    """
    if x.ndim != 2:
        raise ValueError("Expected 2D activation tensor [M, K]")
    m, k = x.shape
    _check_group(k, convrot_groupsize)
    if not x.is_floating_point() or not k:
        raise ValueError("Expected floating rows with nonzero width")

    if out_codes is not None and (
        out_codes.shape != (m, k)
        or out_codes.dtype != torch.int8
        or out_codes.device != x.device
        or not out_codes.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous INT8 out_codes {(m, k)} on {x.device}")
    if out_scales is not None and (
        out_scales.shape != (m,)
        or out_scales.dtype != torch.float32
        or out_scales.device != x.device
        or not out_scales.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous FP32 out_scales {(m,)} on {x.device}")

    if triton is not None and x.is_cuda and m:
        q = (
            out_codes
            if out_codes is not None
            else torch.empty((m, k), dtype=torch.int8, device=x.device)
        )
        scales = (
            out_scales
            if out_scales is not None
            else torch.empty(m, dtype=torch.float32, device=x.device)
        )
        with torch.cuda.device(x.device):
            block, chunks, num_warps = _select_quantize_config(k)
            _quantize[(m,)](
                x,
                q,
                scales,
                *x.stride(),
                k,
                block,
                convrot_groupsize,
                convrot_groupsize.bit_length() // 2,
                chunks,
                num_warps=num_warps,
            )
        return CodedActivation(
            codes=q,
            scales=scales,
            convrot_groupsize=convrot_groupsize,
            dtype=x.dtype,
        )

    y = convrot_transform(x, convrot_groupsize)
    scales_val = y.abs().amax(dim=1) / 127.0
    divisor = torch.where(scales_val == 0, 1.0, scales_val)
    rounded = (y / divisor[:, None]).round_().clamp_(-127, 127).to(torch.int8)

    if out_codes is not None:
        out_codes.copy_(rounded)
        q = out_codes
    else:
        q = rounded.contiguous()
    if out_scales is not None:
        out_scales.copy_(scales_val)
        scales = out_scales
    else:
        scales = scales_val
    return CodedActivation(
        codes=q,
        scales=scales,
        convrot_groupsize=convrot_groupsize,
        dtype=x.dtype,
    )


def quantize_rmsnorm_adaln(
    x: Tensor,
    *,
    scale: Tensor | None = None,
    shift: Tensor | None = None,
    norm_weight: Tensor | None = None,
    eps: float = 1e-6,
    convrot_groupsize: int = 0,
    out_codes: Tensor | None = None,
    out_scales: Tensor | None = None,
) -> CodedActivation:
    """Fused RMSNorm + AdaLN modulation + ConvRot + symmetric INT8 quantization.

    Computes in FP32 without materializing the normalized activation `[M, K]`
    to HBM on CUDA:
      `rms = rsqrt(mean(x.float() ** 2, dim=-1, keepdim=True) + eps)`
      `h = x.float() * rms` (multiplied by `norm_weight.float()` if provided)
      `h = h * (1.0 + scale.float())` (if `scale` is provided)
      `h = h + shift.float()` (if `shift` is provided)
    followed by ConvRot (`convrot_groupsize`) and row-wise symmetric INT8
    quantization. `scale` and `shift` each support shapes `[K]`, `[1, K]`, or
    `[M, K]`. `norm_weight` has shape `[K]`. Optional `out_codes` (contiguous
    INT8 `[M, K]`) and `out_scales` (contiguous FP32 `[M]`) enable workspace
    reuse. Inputs are read-only; CUDA work runs on the current stream.
    """
    if x.ndim != 2:
        raise ValueError("Expected 2D activation tensor [M, K]")
    m, k = x.shape
    _check_group(k, convrot_groupsize)
    if not x.is_floating_point() or not k:
        raise ValueError("Expected floating rows with nonzero width")
    if eps < 0:
        raise ValueError(f"Expected non-negative eps, got {eps}")

    device = x.device
    if norm_weight is not None and (
        norm_weight.ndim != 1
        or norm_weight.shape != (k,)
        or norm_weight.device != device
        or not norm_weight.is_floating_point()
    ):
        raise ValueError(f"Expected 1D floating norm_weight of length {k} on {device}")

    scale_2d, stride_sm, stride_sk = (False, 0, 0)
    if scale is not None:
        scale_2d, stride_sm, stride_sk = _check_broadcast_2d(
            scale, m, k, device, "scale"
        )
    shift_2d, stride_shm, stride_shk = (False, 0, 0)
    if shift is not None:
        shift_2d, stride_shm, stride_shk = _check_broadcast_2d(
            shift, m, k, device, "shift"
        )

    if out_codes is not None and (
        out_codes.shape != (m, k)
        or out_codes.dtype != torch.int8
        or out_codes.device != device
        or not out_codes.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous INT8 out_codes {(m, k)} on {device}")
    if out_scales is not None and (
        out_scales.shape != (m,)
        or out_scales.dtype != torch.float32
        or out_scales.device != device
        or not out_scales.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous FP32 out_scales {(m,)} on {device}")

    if triton is not None and x.is_cuda and m:
        q = (
            out_codes
            if out_codes is not None
            else torch.empty((m, k), dtype=torch.int8, device=device)
        )
        scales = (
            out_scales
            if out_scales is not None
            else torch.empty(m, dtype=torch.float32, device=device)
        )
        nw_ptr = norm_weight if norm_weight is not None else x
        sc_ptr = scale if scale is not None else x
        sh_ptr = shift if shift is not None else x
        stride_nw = norm_weight.stride(0) if norm_weight is not None else 0
        with torch.cuda.device(device):
            block, chunks, num_warps = _select_quantize_config(k)
            _quantize_rmsnorm_adaln[(m,)](
                x,
                nw_ptr,
                sc_ptr,
                sh_ptr,
                q,
                scales,
                *x.stride(),
                stride_nw,
                stride_sm,
                stride_sk,
                stride_shm,
                stride_shk,
                float(eps),
                k,
                block,
                convrot_groupsize,
                convrot_groupsize.bit_length() // 2,
                chunks,
                norm_weight is not None,
                scale is not None,
                scale_2d,
                shift is not None,
                shift_2d,
                num_warps=num_warps,
            )
        return CodedActivation(
            codes=q,
            scales=scales,
            convrot_groupsize=convrot_groupsize,
            dtype=x.dtype,
        )

    if not m:
        q = (
            out_codes
            if out_codes is not None
            else torch.empty((0, k), dtype=torch.int8, device=device)
        )
        scales = (
            out_scales
            if out_scales is not None
            else torch.empty(0, dtype=torch.float32, device=device)
        )
        return CodedActivation(
            codes=q,
            scales=scales,
            convrot_groupsize=convrot_groupsize,
            dtype=x.dtype,
        )

    xf = x.float()
    rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    h = xf * rms
    if norm_weight is not None:
        h = h * norm_weight.float()
    if scale is not None:
        h = h * (1.0 + scale.float())
    if shift is not None:
        h = h + shift.float()

    y = convrot_transform(h, convrot_groupsize)
    scales_val = y.abs().amax(dim=1) / 127.0
    divisor = torch.where(scales_val == 0, 1.0, scales_val)
    rounded = (y / divisor[:, None]).round_().clamp_(-127, 127).to(torch.int8)

    if out_codes is not None:
        out_codes.copy_(rounded)
        q = out_codes
    else:
        q = rounded.contiguous()
    if out_scales is not None:
        out_scales.copy_(scales_val)
        scales = out_scales
    else:
        scales = scales_val
    return CodedActivation(
        codes=q,
        scales=scales,
        convrot_groupsize=convrot_groupsize,
        dtype=x.dtype,
    )


def quantize_int8_rowwise(
    x: Tensor, *, convrot_groupsize: int = 0
) -> tuple[Tensor, Tensor]:
    """Encode floating [M,K] as contiguous INT8 [M,K] and FP32 [M].

    FP32 max(abs(rotated row))/127, zero scale for a zero row, nearest
    even codes in [-127,127]. Triton uses bounded row tiles and recomputes
    rotation for wide rows. The PyTorch reference uses FP32 row storage.
    """
    coded = quantize_activation(x, convrot_groupsize=convrot_groupsize)
    return coded.codes, coded.scales


def quantize_int8_weight(
    weight: Tensor, *, convrot_groupsize: int = 256, chunk_rows: int = 1024
) -> tuple[Tensor, Tensor]:
    """Encode floating [N,K] in bounded row chunks into INT8 [N,K], FP32 [N]."""
    n, k = weight.shape
    _check_group(k, convrot_groupsize)
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    codes = torch.empty((n, k), device=weight.device, dtype=torch.int8)
    scales = torch.empty(n, device=weight.device, dtype=torch.float32)
    for start in range(0, n, chunk_rows):
        span = slice(start, start + chunk_rows)
        codes[span], scales[span] = quantize_int8_rowwise(
            weight[span], convrot_groupsize=convrot_groupsize
        )
    return codes, scales


def rescale_int32_mm(
    acc: Tensor,
    scale_a: Tensor,
    scale_b: Tensor,
    *,
    out_dtype: torch.dtype,
    bias: Tensor | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Scale INT32 [M,N] by FP32 [M] then [N] or scalar, adding optional bias.

    Triton stores directly to the output buffer (or a newly allocated
    contiguous floating tensor) with a single final rounding to `out_dtype`.
    PyTorch uses FP32 scratch.
    """
    m, n = acc.shape
    scale_a = _normalize_scale(scale_a, m, acc.device)
    scale_b = _normalize_scale(scale_b, n, acc.device, scalar=True)
    if bias is not None:
        _check_bias(bias, n, acc.device)
    if acc.dtype != torch.int32 or not out_dtype.is_floating_point:
        raise ValueError("Expected INT32 sums and floating output")
    out_buf, target_dtype = _resolve_out_buffer(
        m, n, acc.device, out_dtype, out, out_dtype
    )

    if triton is not None and acc.is_cuda and m and n:
        dest = (
            out_buf
            if out_buf is not None
            else torch.empty((m, n), dtype=target_dtype, device=acc.device)
        )
        bias_ptr = bias if bias is not None else scale_b
        stride_b = scale_b.stride(0) if scale_b.ndim > 0 else 0
        stride_bias = bias.stride(0) if bias is not None else 0
        with torch.cuda.device(acc.device):
            block = min(1024, 1 << (n - 1).bit_length())
            _rescale[(m, (n + block - 1) // block)](
                acc,
                scale_a,
                scale_b,
                bias_ptr,
                dest,
                *acc.stride(),
                *dest.stride(),
                scale_a.stride(0),
                stride_b,
                stride_bias,
                n,
                scale_b.numel() == 1,
                bias is not None,
                block,
            )
        return dest

    val = acc.float().mul_(scale_a[:, None]).mul_(scale_b.reshape(-1))
    if bias is not None:
        val.add_(bias.float())
    result = val.to(target_dtype)
    if out_buf is not None:
        out_buf.copy_(result)
        return out_buf
    return result.contiguous()


def _launch_fused_int8_gemm(
    codes: Tensor,
    weight: Tensor,
    scale_a: Tensor,
    scale_b: Tensor,
    bias: Tensor | None,
    out: Tensor,
    *,
    residual: Tensor | None = None,
    gate: Tensor | None = None,
    gate_2d: bool = False,
    stride_gm: int = 0,
    stride_gn: int = 0,
) -> Tensor:
    m, k = codes.shape
    n, _ = weight.shape
    cc = torch.cuda.get_device_capability(codes.device)
    bm, bn, bk, num_stages, num_warps = _select_fused_int8_config(m, n, k, cc)
    grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
    bias_ptr = bias if bias is not None else scale_b
    res_ptr = residual if residual is not None else out
    gate_ptr = gate if gate is not None else scale_b
    stride_sb = scale_b.stride(0) if scale_b.ndim > 0 else 0
    stride_bias = bias.stride(0) if bias is not None else 0
    stride_rm = residual.stride(0) if residual is not None else 0
    stride_rn = residual.stride(1) if residual is not None else 0
    with torch.cuda.device(codes.device):
        _fused_int8_gemm_kernel[grid](
            codes,
            weight,
            scale_a,
            scale_b,
            bias_ptr,
            res_ptr,
            gate_ptr,
            out,
            m,
            n,
            k,
            codes.stride(0),
            codes.stride(1),
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            scale_a.stride(0),
            stride_sb,
            stride_bias,
            stride_rm,
            stride_rn,
            stride_gm,
            stride_gn,
            SCALAR_B=scale_b.numel() == 1,
            HAS_BIAS=bias is not None,
            HAS_RESIDUAL_GATE=residual is not None,
            GATE_2D=gate_2d,
            EVEN_M=(m % bm) == 0,
            EVEN_N=(n % bn) == 0,
            EVEN_K=(k % bk) == 0,
            CONTIGUOUS_K=(codes.stride(1) == 1 and weight.stride(1) == 1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_SIZE_M=8,
            num_stages=num_stages,
            num_warps=num_warps,
        )
    return out


def multiply_coded(
    coded: CodedActivation,
    weight: Tensor,
    weight_scale: Tensor,
    *,
    convrot_groupsize: int = 0,
    bias: Tensor | None = None,
    out: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    backend: str = "auto",
) -> Tensor:
    """Multiply pre-coded INT8 activations by INT8 weight `[N, K]` with FP32 epilogue.

    Rejects mismatched `coded.convrot_groupsize != convrot_groupsize`.
    `backend` must be one of `{"auto", "triton_fused", "int_mm"}`.
    On CUDA SM75+ with Triton, `"auto"` dispatches to `_fused_int8_gemm_kernel`
    (register-resident FP32 rescale + optional bias epilogue, zero INT32 global
    scratch, no 32-row padding for `M <= 16`). `"int_mm"` uses `torch._int_mm`
    + `rescale_int32_mm` on CUDA or INT32 matmul on CPU. Results are written
    into `out` if provided, else into a newly allocated contiguous tensor.
    """
    if backend not in VALID_INT8_BACKENDS:
        raise ValueError(
            f"Invalid backend {backend!r}; expected one of {VALID_INT8_BACKENDS}"
        )
    if coded.convrot_groupsize != convrot_groupsize:
        raise ValueError(
            f"Mismatched convrot_groupsize: activation has {coded.convrot_groupsize}, "
            f"weight expects {convrot_groupsize}"
        )
    if coded.codes.ndim != 2 or coded.codes.dtype != torch.int8:
        raise ValueError("Expected 2D INT8 coded.codes")
    m, k = coded.codes.shape
    device = coded.codes.device
    _check_group(k, convrot_groupsize)
    _check_scale(coded.scales, m, device)

    if weight.ndim != 2 or weight.dtype != torch.int8 or weight.device != device:
        raise ValueError("Expected 2D INT8 weight on same device as coded activations")
    n, width = weight.shape
    if width != k:
        raise ValueError(f"Weight width {width} does not match activation width {k}")
    weight_scale = _normalize_scale(weight_scale, n, device, scalar=True)
    if bias is not None:
        _check_bias(bias, n, device)

    out_buf, target_dtype = _resolve_out_buffer(
        m, n, device, coded.dtype, out, out_dtype
    )

    if not m or not n or not k:
        dest = (
            out_buf.zero_()
            if out_buf is not None
            else torch.zeros((m, n), dtype=target_dtype, device=device)
        )
        if m and n and bias is not None:
            dest.copy_(bias.to(target_dtype).unsqueeze(0).expand(m, n))
        return dest

    can_triton_fused = (
        coded.codes.is_cuda
        and triton is not None
        and torch.cuda.get_device_capability(device) >= (7, 5)
    )
    if backend == "triton_fused":
        if not can_triton_fused:
            raise RuntimeError("backend='triton_fused' requires CUDA SM75+ and Triton")
        dest = (
            out_buf
            if out_buf is not None
            else torch.empty((m, n), dtype=target_dtype, device=device)
        )
        return _launch_fused_int8_gemm(
            coded.codes, weight, coded.scales, weight_scale, bias, dest
        )

    if backend == "auto" and can_triton_fused:
        dest = (
            out_buf
            if out_buf is not None
            else torch.empty((m, n), dtype=target_dtype, device=device)
        )
        return _launch_fused_int8_gemm(
            coded.codes, weight, coded.scales, weight_scale, bias, dest
        )

    # backend == "int_mm" or non-CUDA / no-Triton fallback.
    if coded.codes.is_cuda:
        can_int_mm = (
            weight.is_contiguous()
            and k % 8 == 0
            and n % 8 == 0
            and torch.cuda.get_device_capability(device) >= (7, 5)
        )
        if can_int_mm:
            q = coded.codes.contiguous()
            sa = coded.scales
            padded_m = 32 if m <= 16 else ((m + 7) // 8) * 8
            if padded_m != m:
                q = F.pad(q, (0, 0, 0, padded_m - m))
                sa = F.pad(sa, (0, padded_m - m))
            acc = torch._int_mm(q, weight.t())
            if padded_m != m:
                acc = acc[:m]
                sa = sa[:m]
            return rescale_int32_mm(
                acc,
                sa,
                weight_scale,
                out_dtype=target_dtype,
                bias=bias,
                out=out_buf,
            )
        decoded_a = coded.codes.float() * coded.scales[:, None]
        decoded_w = weight.float() * weight_scale.reshape(-1, 1)
        res = F.linear(
            decoded_a, decoded_w, bias.float() if bias is not None else None
        ).to(target_dtype)
        if out_buf is not None:
            out_buf.copy_(res)
            return out_buf
        return res.contiguous()

    acc = coded.codes.int() @ weight.int().t()
    return rescale_int32_mm(
        acc,
        coded.scales,
        weight_scale,
        out_dtype=target_dtype,
        bias=bias,
        out=out_buf,
    )


def multiply_coded_residual_gate(
    coded: CodedActivation,
    weight: Tensor,
    weight_scale: Tensor,
    residual: Tensor,
    gate: Tensor,
    *,
    convrot_groupsize: int = 0,
    bias: Tensor | None = None,
    out: Tensor | None = None,
    backend: str = "auto",
) -> Tensor:
    """Fused INT8 GEMM with FP32 residual-gate epilogue: `residual + gate * (gemm + bias)`.

    Computes `rescaled_gemm + bias` in FP32 inside the Triton GEMM epilogue,
    multiplies by `gate.float()`, adds `residual.float()`, and stores directly
    into `out` (or a newly allocated tensor of `residual.dtype`). Supports
    in-place `out is residual` with zero `[M, N]` temporary VRAM allocation.
    `gate` supports shapes `[N]`, `[1, N]`, or `[M, N]` (broadcast across `M`
    when 1D or `shape[0] == 1`). Non-CUDA or `backend="int_mm"` uses a clean
    fallback with identical FP32 epilogue semantics. CUDA work runs on the
    current stream.
    """
    if backend not in VALID_INT8_BACKENDS:
        raise ValueError(
            f"Invalid backend {backend!r}; expected one of {VALID_INT8_BACKENDS}"
        )
    if coded.convrot_groupsize != convrot_groupsize:
        raise ValueError(
            f"Mismatched convrot_groupsize: activation has {coded.convrot_groupsize}, "
            f"weight expects {convrot_groupsize}"
        )
    if coded.codes.ndim != 2 or coded.codes.dtype != torch.int8:
        raise ValueError("Expected 2D INT8 coded.codes")
    m, k = coded.codes.shape
    device = coded.codes.device
    _check_group(k, convrot_groupsize)
    _check_scale(coded.scales, m, device)

    if weight.ndim != 2 or weight.dtype != torch.int8 or weight.device != device:
        raise ValueError("Expected 2D INT8 weight on same device as coded activations")
    n, width = weight.shape
    if width != k:
        raise ValueError(f"Weight width {width} does not match activation width {k}")
    weight_scale = _normalize_scale(weight_scale, n, device, scalar=True)
    if bias is not None:
        _check_bias(bias, n, device)

    if (
        residual.ndim != 2
        or residual.shape != (m, n)
        or residual.device != device
        or not residual.is_floating_point()
    ):
        raise ValueError(f"Expected 2D floating residual {(m, n)} on {device}")
    gate_2d, stride_gm, stride_gn = _check_broadcast_2d(gate, m, n, device, "gate")

    out_buf, target_dtype = _resolve_out_buffer(m, n, device, residual.dtype, out, None)

    if not m or not n or not k:
        if not m or not n:
            return (
                out_buf
                if out_buf is not None
                else torch.empty((m, n), dtype=target_dtype, device=device)
            )
        val = residual.float()
        if bias is not None:
            val = val + gate.float() * bias.float()
        result = val.to(target_dtype)
        if out_buf is not None:
            out_buf.copy_(result)
            return out_buf
        return result.contiguous()

    can_triton_fused = (
        coded.codes.is_cuda
        and triton is not None
        and torch.cuda.get_device_capability(device) >= (7, 5)
    )
    if backend == "triton_fused":
        if not can_triton_fused:
            raise RuntimeError("backend='triton_fused' requires CUDA SM75+ and Triton")
        dest = (
            out_buf
            if out_buf is not None
            else torch.empty((m, n), dtype=target_dtype, device=device)
        )
        return _launch_fused_int8_gemm(
            coded.codes,
            weight,
            coded.scales,
            weight_scale,
            bias,
            dest,
            residual=residual,
            gate=gate,
            gate_2d=gate_2d,
            stride_gm=stride_gm,
            stride_gn=stride_gn,
        )

    if backend == "auto" and can_triton_fused:
        dest = (
            out_buf
            if out_buf is not None
            else torch.empty((m, n), dtype=target_dtype, device=device)
        )
        return _launch_fused_int8_gemm(
            coded.codes,
            weight,
            coded.scales,
            weight_scale,
            bias,
            dest,
            residual=residual,
            gate=gate,
            gate_2d=gate_2d,
            stride_gm=stride_gm,
            stride_gn=stride_gn,
        )

    # Fallback path (CPU / non-CUDA / backend="int_mm") with identical FP32 epilogue.
    y_fp32 = multiply_coded(
        coded,
        weight,
        weight_scale,
        convrot_groupsize=convrot_groupsize,
        bias=bias,
        out_dtype=torch.float32,
        backend=backend,
    )
    result = (residual.float() + gate.float() * y_fp32).to(target_dtype)
    if out_buf is not None:
        out_buf.copy_(result)
        return out_buf
    return result.contiguous()


def int8_w8a8_linear(
    x: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    *,
    convrot_groupsize: int = 0,
    bias: Tensor | None = None,
    out: Tensor | None = None,
    backend: str = "auto",
) -> Tensor:
    """Project floating [M,K] by pre-rotated INT8 [N,K] with FP32 [N] or scalar.

    Returns contiguous [M,N] (or caller-owned `out`) on x's device in x's dtype.
    All tensors share a device. Inputs are read-only, including strided views.
    CPU computes the integer reference using widened INT32 operands. Aligned
    contiguous CUDA weights on SM75+ quantize activations and dispatch to
    `multiply_coded` (`"auto"` selects the native Triton fused INT8 GEMM +
    FP32 rescale epilogue with zero INT32 global scratch; `"int_mm"` uses
    `torch._int_mm` + `rescale_int32_mm`). Assume sums fit INT32. Unaligned or
    non-contiguous CUDA weights use FP32 rotated activations and decoded
    weights, omitting activation rounding. No persistent scratch. CUDA
    completion follows the current stream, CPU returns a ready result.
    """
    if backend not in VALID_INT8_BACKENDS:
        raise ValueError(
            f"Invalid backend {backend!r}; expected one of {VALID_INT8_BACKENDS}"
        )
    m, k = x.shape
    n, width = weight.shape
    if (
        width != k
        or weight.device != x.device
        or weight.dtype != torch.int8
        or not x.is_floating_point()
    ):
        raise ValueError("Expected floating inputs and matching INT8 weight")
    weight_scale = _normalize_scale(weight_scale, n, x.device, scalar=True)
    _check_group(k, convrot_groupsize)
    if bias is not None:
        _check_bias(bias, n, x.device)
    out_buf, target_dtype = _resolve_out_buffer(m, n, x.device, x.dtype, out, None)

    if not m or not n or not k:
        dest = (
            out_buf.zero_()
            if out_buf is not None
            else torch.zeros((m, n), dtype=target_dtype, device=x.device)
        )
        if m and n and bias is not None:
            dest.copy_(bias.to(target_dtype).unsqueeze(0).expand(m, n))
        return dest

    fast = (
        x.is_cuda
        and weight.is_contiguous()
        and k % 8 == 0
        and n % 8 == 0
        and torch.cuda.get_device_capability(x.device) >= (7, 5)
    )
    if not fast and x.device.type != "cpu":
        decoded = weight.float() * weight_scale.reshape(-1, 1)
        res = F.linear(
            convrot_transform(x, convrot_groupsize),
            decoded,
            bias.float() if bias is not None else None,
        ).to(target_dtype)
        if out_buf is not None:
            out_buf.copy_(res)
            return out_buf
        return res

    coded = quantize_activation(x, convrot_groupsize=convrot_groupsize)
    return multiply_coded(
        coded,
        weight,
        weight_scale,
        convrot_groupsize=convrot_groupsize,
        bias=bias,
        out=out_buf,
        out_dtype=target_dtype,
        backend=backend,
    )


def _launch_fused_int8_gemm_swiglu(
    codes: Tensor,
    weight: Tensor,
    scale_a: Tensor,
    scale_b: Tensor,
    out: Tensor,
) -> Tensor:
    m, k = codes.shape
    n_half = weight.shape[0] // 2
    cc = torch.cuda.get_device_capability(codes.device)
    bm, bn, bk, num_stages, num_warps = _select_fused_swiglu_config(m, n_half, k, cc)
    grid = (((m + bm - 1) // bm) * ((n_half + bn - 1) // bn),)
    stride_sb = scale_b.stride(0) if scale_b.ndim > 0 else 0
    with torch.cuda.device(codes.device):
        _fused_int8_gemm_swiglu_kernel[grid](
            codes,
            weight,
            scale_a,
            scale_b,
            out,
            m,
            n_half,
            k,
            codes.stride(0),
            codes.stride(1),
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            scale_a.stride(0),
            stride_sb,
            SCALAR_B=scale_b.numel() == 1,
            EVEN_M=(m % bm) == 0,
            EVEN_N=(n_half % bn) == 0,
            EVEN_K=(k % bk) == 0,
            CONTIGUOUS_K=(codes.stride(1) == 1 and weight.stride(1) == 1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_SIZE_M=8,
            num_stages=num_stages,
            num_warps=num_warps,
        )
    return out


def multiply_coded_swiglu(
    coded: CodedActivation,
    fc1_weight: Tensor,
    fc1_scale: Tensor,
    *,
    convrot_groupsize: int = 0,
    out: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    backend: str = "auto",
) -> Tensor:
    """Fused INT8 FC1 dual-GEMM with register-resident FP32 SwiGLU epilogue.

    Given `fc1_weight` of shape `[2 * H, K]` (first `H` rows = `gate`, last `H`
    rows = `up`, matching H3 Image/Video `gate, up = fc1_out.chunk(2, dim=-1);
    F.silu(gate) * up`), computes both `gate` and `up` half-tiles in registers
    while loading each activation tile once, applies FP32 rescaling and
    `SiLU(gate) * up`, and stores directly to `[M, H]` without materializing
    the `[M, 2 * H]` intermediate. Supports `fc1_scale` of shape `[2 * H]`,
    `[2 * H, 1]`, or scalar. Inputs are read-only; CUDA work runs on the
    current stream.
    """
    if backend not in VALID_INT8_BACKENDS:
        raise ValueError(
            f"Invalid backend {backend!r}; expected one of {VALID_INT8_BACKENDS}"
        )
    if coded.convrot_groupsize != convrot_groupsize:
        raise ValueError(
            f"Mismatched convrot_groupsize: activation has {coded.convrot_groupsize}, "
            f"weight expects {convrot_groupsize}"
        )
    if coded.codes.ndim != 2 or coded.codes.dtype != torch.int8:
        raise ValueError("Expected 2D INT8 coded.codes")
    m, k = coded.codes.shape
    device = coded.codes.device
    _check_group(k, convrot_groupsize)
    _check_scale(coded.scales, m, device)

    if (
        fc1_weight.ndim != 2
        or fc1_weight.dtype != torch.int8
        or fc1_weight.device != device
    ):
        raise ValueError("Expected 2D INT8 fc1_weight on same device as coded")
    n_full, width = fc1_weight.shape
    if width != k or n_full % 2 != 0:
        raise ValueError(
            f"Expected fc1_weight shape [2*H, {k}], got {tuple(fc1_weight.shape)}"
        )
    n_half = n_full // 2
    fc1_scale = _normalize_scale(fc1_scale, n_full, device, scalar=True)

    out_buf, target_dtype = _resolve_out_buffer(
        m, n_half, device, coded.dtype, out, out_dtype
    )

    if not m or not n_half or not k:
        return (
            out_buf.zero_()
            if out_buf is not None
            else torch.zeros((m, n_half), dtype=target_dtype, device=device)
        )

    can_triton_fused = (
        coded.codes.is_cuda
        and triton is not None
        and torch.cuda.get_device_capability(device) >= (7, 5)
    )
    if backend == "triton_fused":
        if not can_triton_fused:
            raise RuntimeError("backend='triton_fused' requires CUDA SM75+ and Triton")
        dest = (
            out_buf
            if out_buf is not None
            else torch.empty((m, n_half), dtype=target_dtype, device=device)
        )
        return _launch_fused_int8_gemm_swiglu(
            coded.codes, fc1_weight, coded.scales, fc1_scale, dest
        )

    if backend == "auto" and can_triton_fused:
        dest = (
            out_buf
            if out_buf is not None
            else torch.empty((m, n_half), dtype=target_dtype, device=device)
        )
        return _launch_fused_int8_gemm_swiglu(
            coded.codes, fc1_weight, coded.scales, fc1_scale, dest
        )

    # Fallback path (CPU / non-CUDA / backend="int_mm") with identical FP32 SwiGLU.
    fc1_fp32 = multiply_coded(
        coded,
        fc1_weight,
        fc1_scale,
        convrot_groupsize=convrot_groupsize,
        out_dtype=torch.float32,
        backend=backend,
    )
    gate, up = fc1_fp32.chunk(2, dim=-1)
    result = (F.silu(gate) * up).to(target_dtype)
    if out_buf is not None:
        out_buf.copy_(result)
        return out_buf
    return result.contiguous()


def swiglu_quantize_int8(
    fc1_out: Tensor,
    *,
    convrot_groupsize: int = 256,
    out_codes: Tensor | None = None,
    out_scales: Tensor | None = None,
) -> CodedActivation:
    """Fused SwiGLU (`F.silu(gate) * up`) + ConvRot + row-wise INT8 quantization.

    Takes `[M, 2 * H]` floating `fc1_out` (first `H` columns = `gate`, last `H`
    columns = `up`) and produces `CodedActivation` of shape `[M, H]` in a
    single Triton kernel pass on CUDA without materializing `[M, H]` BF16/FP32
    activations to HBM. Optional `out_codes` (contiguous INT8 `[M, H]`) and
    `out_scales` (contiguous FP32 `[M]`) enable workspace reuse. Inputs are
    read-only; CUDA work runs on the current stream.
    """
    if fc1_out.ndim != 2:
        raise ValueError("Expected 2D fc1_out tensor [M, 2 * H]")
    m, n_full = fc1_out.shape
    if not fc1_out.is_floating_point() or not n_full or n_full % 2 != 0:
        raise ValueError(
            f"Expected floating [M, 2*H] with positive even width, got {tuple(fc1_out.shape)}"
        )
    h = n_full // 2
    _check_group(h, convrot_groupsize)
    device = fc1_out.device

    if out_codes is not None and (
        out_codes.shape != (m, h)
        or out_codes.dtype != torch.int8
        or out_codes.device != device
        or not out_codes.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous INT8 out_codes {(m, h)} on {device}")
    if out_scales is not None and (
        out_scales.shape != (m,)
        or out_scales.dtype != torch.float32
        or out_scales.device != device
        or not out_scales.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous FP32 out_scales {(m,)} on {device}")

    if triton is not None and fc1_out.is_cuda and m:
        q = (
            out_codes
            if out_codes is not None
            else torch.empty((m, h), dtype=torch.int8, device=device)
        )
        scales = (
            out_scales
            if out_scales is not None
            else torch.empty(m, dtype=torch.float32, device=device)
        )
        with torch.cuda.device(device):
            block, chunks, num_warps = _select_quantize_config(h)
            _swiglu_quantize[(m,)](
                fc1_out,
                q,
                scales,
                *fc1_out.stride(),
                h,
                block,
                convrot_groupsize,
                convrot_groupsize.bit_length() // 2,
                chunks,
                num_warps=num_warps,
            )
        return CodedActivation(
            codes=q,
            scales=scales,
            convrot_groupsize=convrot_groupsize,
            dtype=fc1_out.dtype,
        )

    if not m:
        q = (
            out_codes
            if out_codes is not None
            else torch.empty((0, h), dtype=torch.int8, device=device)
        )
        scales = (
            out_scales
            if out_scales is not None
            else torch.empty(0, dtype=torch.float32, device=device)
        )
        return CodedActivation(
            codes=q,
            scales=scales,
            convrot_groupsize=convrot_groupsize,
            dtype=fc1_out.dtype,
        )

    gate, up = fc1_out.float().chunk(2, dim=-1)
    activated = F.silu(gate) * up
    y = convrot_transform(activated, convrot_groupsize)
    scales_val = y.abs().amax(dim=1) / 127.0
    divisor = torch.where(scales_val == 0, 1.0, scales_val)
    rounded = (y / divisor[:, None]).round_().clamp_(-127, 127).to(torch.int8)

    if out_codes is not None:
        out_codes.copy_(rounded)
        q = out_codes
    else:
        q = rounded.contiguous()
    if out_scales is not None:
        out_scales.copy_(scales_val)
        scales = out_scales
    else:
        scales = scales_val
    return CodedActivation(
        codes=q,
        scales=scales,
        convrot_groupsize=convrot_groupsize,
        dtype=fc1_out.dtype,
    )
