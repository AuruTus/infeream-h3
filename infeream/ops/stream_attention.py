"""Inference-only noncausal attention, without dropout or input mutation.

Q/K/V are matching FP16/BF16/FP32 [batch,head,tokens,width] tensors.
K and V share length. CUDA tiles require width 64/128 and unit last stride.
Outer strides may vary. Outputs follow Q shape, dtype and device. Tile LSE
is natural log FP32 [batch,head,queries]. FP32 online reductions with rounded
tile outputs are numerically equivalent within rounding to SDPA over selected
keys. CPU reference paths are synchronous and materialize tile scores.
CUDA kernels use on-chip score tiles on the caller stream. Consumers on
other streams must wait for it. Sparse selection uses FP32 pooled features
and quadratic block scores, plus byte masks and top-k indices.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, cast

import torch
from torch import Tensor

try:
    import triton
    import triton.language

    # Triton rewrites DSL operations and launch arguments during JIT compilation.
    tl = cast(Any, triton.language)
except ImportError:
    triton = None

State = tuple[Tensor, Tensor]


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


Grid = tuple[int, int, int]


@dataclass(frozen=True)
class AttentionPolicy:
    """Explicit inference settings. Sparse blocks may span multiple bricks."""

    mode: Literal["dense", "stream_kv", "sparse_3d", "sparse_stream_kv"] = "dense"
    q_block: int = 8192
    kv_block: int = 4096
    keep_ratio: float = 0.5
    brick: Grid = (2, 4, 8)
    block_size: int = 64
    dense_sigma: float = 0.0
    dense_boundary_blocks: int = 0
    kv_dtype: Literal["bf16", "fp8"] = "bf16"

    def use_dense_for(self, *, sigma: float, block_index: int, num_blocks: int) -> bool:
        boundary = self.dense_boundary_blocks
        return self.mode == "dense" or (
            self.mode in ("sparse_3d", "sparse_stream_kv")
            and (
                (self.dense_sigma > 0 and sigma >= self.dense_sigma)
                or (
                    boundary > 0
                    and (block_index < boundary or block_index >= num_blocks - boundary)
                )
            )
        )

    def __post_init__(self) -> None:
        if type(self.dense_sigma) not in (int, float) or not 0 <= self.dense_sigma <= 1:
            raise ValueError("dense_sigma must be in [0, 1]")
        if (
            type(self.dense_boundary_blocks) is not int
            or self.dense_boundary_blocks < 0
        ):
            raise ValueError("dense_boundary_blocks must be a nonnegative integer")
        if self.kv_dtype not in ("bf16", "fp8"):
            raise ValueError("kv_dtype must be bf16 or fp8")
        if self.mode not in ("dense", "stream_kv", "sparse_3d", "sparse_stream_kv"):
            raise ValueError("invalid attention mode")
        if (
            not isinstance(self.brick, tuple)
            or len(self.brick) != 3
            or any(
                type(x) is not int or x <= 0
                for x in (self.q_block, self.kv_block, *self.brick)
            )
        ):
            raise ValueError("expected positive integer tile and brick dimensions")
        if type(self.block_size) is not int or self.block_size not in (64, 128):
            raise ValueError("block_size must be 64 or 128")
        if type(self.keep_ratio) not in (int, float) or not 0 < self.keep_ratio <= 1:
            raise ValueError("keep_ratio must be in (0, 1]")


def merge_attention_states(
    acc: Tensor, lse: Tensor, block_out: Tensor, block_lse: Tensor
) -> State:
    """Merge normalized [..., D] outputs and natural-log [...] masses in FP32."""
    a, b = lse.float(), block_lse.float()
    m = torch.maximum(a, b)
    m = torch.where(m == -math.inf, 0.0, m)
    left, right = (a - m).exp(), (b - m).exp()
    denom = (left + right).clamp_min(1)
    result = acc.float() * (left / denom).unsqueeze(-1)
    result.addcmul_(block_out.float(), (right / denom).unsqueeze(-1))
    return result, torch.logaddexp(a, b)


def _eager_attn_lse(q: Tensor, k: Tensor, v: Tensor, scale: float) -> State:
    scores = (q.float() @ k.float().transpose(-1, -2)) * scale
    return (scores.softmax(-1) @ v.float()).to(q.dtype), scores.logsumexp(-1)


if triton is not None:

    @triton.jit
    def _flash(
        Q,
        K,
        V,
        O,
        Z,
        scale,
        nq,
        nk,
        heads,
        qb,
        qh,
        qt,
        kb,
        kh,
        kt,
        vb,
        vh,
        vt,
        USE_IEEE: tl.constexpr,
        D: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
    ):
        qk_scale = scale * 1.4426950408889634
        bh = tl.program_id(1)
        b, h = bh // heads, bh % heads
        rows = tl.program_id(0) * M + tl.arange(0, M)
        dims = tl.arange(0, D)
        q = tl.load(
            Q + b * qb + h * qh + rows[:, None] * qt + dims[None, :],
            rows[:, None] < nq,
            0.0,
        )
        m = tl.full((M,), -float("inf"), tl.float32)
        mass = tl.zeros((M,), tl.float32)
        acc = tl.zeros((M, D), tl.float32)
        for start in range(0, nk, N):
            cols = start + tl.arange(0, N)
            k = tl.load(
                K + b * kb + h * kh + cols[:, None] * kt + dims[None, :],
                cols[:, None] < nk,
                0.0,
            )
            v = tl.load(
                V + b * vb + h * vh + cols[:, None] * vt + dims[None, :],
                cols[:, None] < nk,
                0.0,
            )
            if USE_IEEE:
                scores = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale
            else:
                scores = tl.dot(q, tl.trans(k)) * qk_scale
            scores = tl.where(cols[None, :] < nk, scores, -float("inf"))
            new_m = tl.maximum(m, tl.max(scores, 1))
            alpha = tl.exp2(m - new_m)
            p = tl.exp2(scores - new_m[:, None])
            mass = mass * alpha + tl.sum(p, 1)
            if USE_IEEE:
                pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                pv = tl.dot(p.to(v.dtype), v)
            acc = acc * alpha[:, None] + pv
            m = new_m
        idx = bh * nq + rows
        # Empty shards retain zero acc and -inf m, the merge identity.
        denom = tl.where(mass > 0, mass, 1.0)
        tl.store(
            O + idx[:, None] * D + dims[None, :],
            acc / denom[:, None],
            rows[:, None] < nq,
        )
        tl.store(Z + idx, m * 0.6931471805599453 + tl.log(denom), rows < nq)


def _validate(q: Tensor, k: Tensor, v: Tensor, *, fp8: bool = False) -> None:
    if (
        q.ndim != 4
        or k.ndim != 4
        or v.shape != k.shape
        or q.shape[:2] != k.shape[:2]
        or q.size(-1) != k.size(-1)
        or not q.numel()
        or not k.numel()
    ):
        raise ValueError("expected nonempty [B,H,T,D] inputs with matching K/V")
    if (
        q.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or (torch.float8_e4m3fn if fp8 else q.dtype) != k.dtype
        or k.dtype != v.dtype
    ):
        raise TypeError("expected matching FP32, FP16 or BF16 inputs")


def triton_flash_attn_lse(q: Tensor, k: Tensor, v: Tensor, scale: float) -> State:
    """Forward only. Apply scaled dense attention under the module contract."""
    _validate(q, k, v)
    if q.device != k.device or q.device != v.device:
        raise ValueError("tile inputs must share a device")
    if q.device.type == "cpu":
        return _eager_attn_lse(q, k, v, scale)
    if not q.is_cuda or triton is None:
        raise RuntimeError("GPU tiles require CUDA and Triton")
    b, h, n, d = q.shape
    if d not in (64, 128) or any(x.stride(-1) != 1 for x in (q, k, v)):
        raise ValueError("CUDA needs unit inner stride and D=64 or 128")
    with torch.cuda.device(q.device):
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        z = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        wide = d == 128 and q.dtype != torch.float32
        rows = 128 if wide else 64
        cast(Any, _flash)[(_ceil_div(n, rows), b * h)](
            q,
            k,
            v,
            out,
            z,
            scale,
            n,
            k.size(2),
            h,
            *q.stride()[:3],
            *k.stride()[:3],
            *v.stride()[:3],
            q.dtype == torch.float32,
            d,
            rows,
            64 if wide else 32,
            num_warps=8 if wide else 4,
            num_stages=2,
        )
    return out, z


def _pool_kv_blocks(k: Tensor, block: int) -> Tensor:
    return pool_kv_blocks(k, block)


def pool_kv_blocks(
    k: Tensor,
    block: int,
    *,
    device: str | torch.device | None = None,
    chunk_tokens: int = 16384,
) -> Tensor:
    """Vectorized FP32 means [B,H,ceil(T/block),D], with an unpadded tail.

    CPU banks optionally stream to CUDA, returning means there on the caller stream.
    The full blocks are a strided view, including for token-major host banks.
    """
    if k.ndim != 4 or not k.numel() or block <= 0:
        raise ValueError("expected nonempty [B,H,T,D] and a positive block size")
    if chunk_tokens <= 0:
        raise ValueError("expected positive chunk_tokens")
    if not k.is_cuda and device is not None and torch.device(device).type == "cuda":
        chunk = max(1, chunk_tokens // block) * block
        means = []
        for part in k.split(chunk, dim=2):
            major = part.permute(2, 0, 1, 3)
            if major.is_contiguous():
                tile = major.to(device).permute(1, 2, 0, 3)
            else:
                tile = part.contiguous().to(device)
            means.append(pool_kv_blocks(tile, block))
            del tile
        return torch.cat(means, dim=2)
    n = k.size(2)
    full, tail = divmod(n, block)
    parts = []
    if full:
        tiles = k[:, :, : full * block].unflatten(2, (full, block))
        parts.append(tiles.mean(3, dtype=torch.float32))
    if tail:
        parts.append(k[:, :, full * block :].mean(2, keepdim=True, dtype=torch.float32))
    return torch.cat(parts, dim=2)


class _HostStagingRing:
    """Call-owned token-major slots; fence DMA before each host overwrite."""

    def __init__(self, k: Tensor, block: int, *, pin_memory: bool = True) -> None:
        b, h, _, d = k.shape
        shape = (2, block, b, h, d)
        self.keys = torch.empty(shape, dtype=k.dtype, pin_memory=pin_memory).permute(
            0, 2, 3, 1, 4
        )
        self.values = torch.empty_like(self.keys, pin_memory=pin_memory)
        self.used = [False, False]

    def stage(
        self, slot: int, k: Tensor, v: Tensor, done: torch.cuda.Event
    ) -> tuple[Tensor, Tensor]:
        if self.used[slot]:
            done.synchronize()
        kt, vt = (x[slot, :, :, : k.size(2)] for x in (self.keys, self.values))
        kt.copy_(k)
        vt.copy_(v)
        self.used[slot] = True
        return kt, vt


def _transfer(dst: Tensor, src: Tensor) -> None:
    # Avoid implicit CUDA packing of strided CPU slices. Fast path for token-major banks.
    if dst.stride(2) != dst.size(3):
        dst.permute(2, 0, 1, 3).copy_(src.permute(2, 0, 1, 3), non_blocking=True)
    else:
        for t, s in zip(dst, src, strict=True):
            for x, y in zip(t, s, strict=True):
                x.copy_(y, non_blocking=True)


@torch.no_grad()
def quantize_fp8_kv(tensor: Tensor) -> tuple[Tensor, Tensor]:
    """Round [B,H,T,D] to E4M3 with one FP32 [B,H,1,1] scale per head."""
    if (
        tensor.ndim != 4
        or not tensor.numel()
        or tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        raise ValueError("expected nonempty floating [B,H,T,D] KV")
    values = tensor.float()
    scale = (values.abs().amax(dim=(2, 3), keepdim=True) / 448.0).clamp_min_(1e-12)
    return (values / scale).clamp_(-448, 448).to(torch.float8_e4m3fn), scale


@torch.no_grad()
def dequantize_fp8_kv(q_tensor: Tensor, scale: Tensor, dtype: torch.dtype) -> Tensor:
    """Restore one tile on its device with per-head or per-token FP32 scales."""
    return q_tensor.float().mul_(scale).to(dtype)


@torch.no_grad()
def stream_kv_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    q_block: int = 8192,
    kv_block: int = 4096,
    device: str | torch.device | None = None,
    k_scale: Tensor | None = None,
    v_scale: Tensor | None = None,
) -> Tensor:
    """Tile Q against immutable CPU banks, pinned or pageable.

    Execution defaults to Q's device. With CPU Q and a CUDA device, upload
    one Q tile at a time and synchronously return each result to CPU.

    Call owns two device KV pairs and, for pageable banks, two pinned
    pairs. DMA completion releases host slots and admits compute. Compute
    completion releases device slots to the copy stream. Copies drain before
    return. FP32 merge scratch scales with one Q tile plus a Q-like result.
    E4M3 banks stay compressed through DMA. FP32 [B,H,1 or T,1] scales
    restore approximate KV in query precision on the compute stream.
    """
    return _stream_attention(q, k, v, q_block, kv_block, device, k_scale, v_scale)


@torch.no_grad()
def sparse_stream_kv_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    grid: Grid,
    brick: Grid = (2, 4, 8),
    prefix_tokens: int = 0,
    keep_ratio: float = 0.25,
    block_size: int = 64,
    q_block: int = 8192,
    kv_block: int = 4096,
    device: str | torch.device | None = None,
    k_scale: Tensor | None = None,
    v_scale: Tensor | None = None,
    copy_stream: torch.cuda.Stream | None = None,
) -> Tensor:
    """Stream immutable CPU self-attention banks under the stream_kv_attention contract.

    CUDA stages two head groups (at most 256 MiB pinned total), reorders
    on the caller stream and overlaps DMA on a private stream. CPU tiles token-major banks
    along both axes. Both return a synchronous [B,H,T,D] CPU
    result in original order. Round tile sizes down to whole blocks (minimum
    one). Device scratch adds two FP32 block pools and one query tile's
    rankings and mask. An optional caller-owned private copy stream on the
    execution device is drained before return. Reuse it across serial calls
    to bound stream-specific allocator pools. Top-k is augmented with prefix and adjacent blocks.
    """
    policy = AttentionPolicy(
        mode="sparse_stream_kv",
        brick=brick,
        keep_ratio=keep_ratio,
        block_size=block_size,
        q_block=q_block,
        kv_block=kv_block,
    )
    if (
        q.device.type != "cpu"
        or q.shape != k.shape
        or q.ndim != 4
        or q.size(2) != prefix_tokens + math.prod(grid)
    ):
        raise ValueError("expected CPU self-attention with prefix plus grid volume")
    if any(x is not None and x.device.type != "cpu" for x in (k_scale, v_scale)):
        raise ValueError("expected CPU scales")
    return _stream_attention(
        q,
        k,
        v,
        max(1, q_block // block_size) * block_size,
        max(1, kv_block // block_size) * block_size,
        device,
        k_scale,
        v_scale,
        policy,
        grid,
        prefix_tokens,
        copy_stream,
    )


def _token_major(x: Tensor, order: Tensor) -> Tensor:
    return x.permute(2, 0, 1, 3).index_select(0, order).permute(1, 2, 0, 3)


def _stream_pool(
    bank: Tensor,
    scale: Tensor | None,
    dtype: torch.dtype,
    device: torch.device,
    chunk: int,
    block: int,
) -> Tensor:
    b, h, n, d = bank.shape
    result = torch.empty(
        (b, h, _ceil_div(n, block), d), device=device, dtype=torch.float32
    )
    for start in range(0, n, chunk):
        span = slice(start, start + chunk)
        tile = bank[:, :, span].permute(2, 0, 1, 3).to(device).permute(1, 2, 0, 3)
        if scale is not None:
            tile = dequantize_fp8_kv(tile, scale[:, :, span], dtype)
        result[:, :, start // block : _ceil_div(start + tile.size(2), block)].copy_(
            pool_kv_blocks(tile, block)
        )
        del tile
    return result


if triton is not None:

    @triton.jit
    def _pool(
        K,
        Scale,
        Result,
        n,
        D: tl.constexpr,
        B: tl.constexpr,
        TOKEN: tl.constexpr,
        DTYPE: tl.constexpr,
    ):
        block = tl.program_id(0)
        head = tl.program_id(1)
        rows = block * B + tl.arange(0, B)
        dims = tl.arange(0, D)
        values = tl.load(
            K + (head * n + rows[:, None]) * D + dims[None, :], rows[:, None] < n, 0.0
        )
        if DTYPE is not None:
            if TOKEN:
                scale = tl.load(Scale + head * n + rows, rows < n, 0.0)[:, None]
            else:
                scale = tl.load(Scale + head)
            values = (values.to(tl.float32) * scale).to(DTYPE)
        mean = tl.sum(values.to(tl.float32), 0) / tl.minimum(B, n - block * B)
        tl.store(Result + (head * tl.cdiv(n, B) + block) * D + dims, mean)

    @triton.jit
    def _pool_dot(Q, K, S, nq, nk, D: tl.constexpr):
        # Q is a slice of a full [B,H,nk,D] pool, with the same head stride as K.
        bh = tl.program_id(2)
        rows = tl.program_id(0) * 16 + tl.arange(0, 16)
        cols = tl.program_id(1) * 32 + tl.arange(0, 32)
        dims = tl.arange(0, D)
        q = tl.load(
            Q + (bh * nk + rows[:, None]) * D + dims[None, :], rows[:, None] < nq, 0.0
        )
        k = tl.load(
            K + (bh * nk + cols[:, None]) * D + dims[None, :], cols[:, None] < nk, 0.0
        )
        scores = tl.dot(q, tl.trans(k), input_precision="ieee")
        tl.store(
            S + (bh * nq + rows[:, None]) * nk + cols[None, :],
            scores,
            (rows[:, None] < nq) & (cols[None, :] < nk),
        )


def _pool_scores(q: Tensor, k: Tensor) -> Tensor:
    """FP32 Q-tile @ K.T on the caller stream, without a persistent BLAS workspace.

    Input pools are contiguous [B,H,blocks,D] before slicing Q. Only the
    [B,H,tile_blocks,blocks] result is allocated. Neither pool is mutated.
    """
    if not q.is_cuda:
        return q @ k.transpose(-1, -2)
    b, h, nq, d = q.shape
    nk = k.size(2)
    if triton is None or d not in (64, 128):
        raise ValueError("CUDA sparse streaming requires Triton and D=64 or 128")
    scores = q.new_empty((b, h, nq, nk))
    with torch.cuda.device(q.device):
        cast(Any, _pool_dot)[(_ceil_div(nq, 16), _ceil_div(nk, 32), b * h)](
            q, k, scores, nq, nk, d
        )
    return scores


def _stream_mask(
    q_pool: Tensor, k_pool: Tensor, first: int, prefix: int, ratio: float
) -> tuple[Tensor, int]:
    """Return the mask and a safe row capacity without a device-to-host fence."""
    count = k_pool.size(2)
    budget = max(1, math.ceil(count * ratio))
    mask = torch.empty(
        (*q_pool.shape[:3], count), dtype=torch.bool, device=q_pool.device
    )
    if budget == count:
        return mask.fill_(True), count
    scores = _pool_scores(q_pool, k_pool)
    ids = scores.topk(budget, sorted=False).indices
    mask.zero_().scatter_(-1, ids, True)
    mask[..., :prefix] = True
    for offset in (first - 1, first, first + 1):
        mask.diagonal(offset, dim1=-2, dim2=-1).fill_(True)
    # Only prefix and the three diagonals can add entries beyond top-k.
    return mask, min(count, budget + prefix + 3)


def _validate_scaled_kv(
    q: Tensor, k: Tensor, v: Tensor, k_scale: Tensor | None, v_scale: Tensor | None
) -> None:
    fp8 = k.dtype == torch.float8_e4m3fn
    _validate(q, k, v, fp8=fp8)
    for scale in (k_scale, v_scale):
        if fp8:
            if (
                scale is None
                or scale.dtype != torch.float32
                or scale.shape not in ((*k.shape[:2], 1, 1), (*k.shape[:3], 1))
            ):
                raise ValueError("FP8 KV requires FP32 [B,H,1 or T,1] scales")
        elif scale is not None:
            raise ValueError("scales require FP8 KV")


def _cuda_block_means(
    x: Tensor, block: int, scale: Tensor | None = None, dtype: torch.dtype | None = None
) -> Tensor:
    """Contiguous CUDA [B,H,N,D] to FP32 means on the caller stream.

    Optional contiguous FP32 head/token scales decode E4M3FN to the query
    dtype before reduction. No mutations or scratch beyond the output.
    """
    b, h, n, d = x.shape
    count = _ceil_div(n, block)
    pool = x.new_empty((b, h, count, d), dtype=torch.float32)
    decoded = None
    if scale is not None:
        assert dtype is not None
        decoded = {
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
            torch.float32: tl.float32,
        }[dtype]
    with torch.cuda.device(x.device):
        cast(Any, _pool)[(count, b * h)](
            x,
            scale,
            pool,
            n,
            d,
            block,
            scale is not None and scale.size(2) > 1,
            decoded,
        )
    return pool


_RESIDENT_BYTES = 128 << 20  # Per pinned slot, mirrored in planning.resources.


class _SparseSlot:
    """Call-owned pinned bytes shared by upload and subsequent download.

    The copy stream orders both uses. Only the CPU consumes the downloaded
    result, after d2h_done and before refilling the slot. A single oversized
    head uses synchronous stripes through the same bounded arena.
    """

    def __init__(self, size: int) -> None:
        self.arena = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
        self.h2d_done = torch.cuda.Event()
        self.compute_done = torch.cuda.Event()
        self.d2h_done = torch.cuda.Event()
        self.pending: Tensor | None = None

    def _view(self, x: Tensor, offset: int = 0) -> Tensor:
        return self.arena[offset : offset + x.nbytes].view(x.dtype).view(x.shape)

    def _striped(self, host: Tensor, gpu: Tensor, *, upload: bool) -> None:
        rows = self.arena.numel() // (host.size(-1) * host.element_size())
        for cpu, dev in zip(host.split(rows, 2), gpu.split(rows, 2), strict=True):
            temp = self._view(cpu)
            if upload:
                temp.copy_(cpu)
                dev.copy_(temp)
            else:
                temp.copy_(dev)
                cpu.copy_(temp)

    def upload(self, sources: list[Tensor], device: torch.device) -> list[Tensor]:
        raw = []
        offset = 0
        striped = sum(x.nbytes for x in sources) > self.arena.numel()
        for x in sources:
            if striped:
                dst = torch.empty(x.shape, device=device, dtype=x.dtype)
                self._striped(x, dst, upload=True)
            else:
                temp = self._view(x, offset)
                temp.copy_(x)
                dst = temp.to(device, non_blocking=True)
                offset += x.nbytes
            raw.append(dst)
        self.h2d_done.record()
        return raw

    def download(self, result: Tensor, target: Tensor) -> None:
        stream = torch.cuda.current_stream(result.device)
        stream.wait_event(self.compute_done)
        result.record_stream(stream)
        if result.nbytes > self.arena.numel():
            self._striped(target, result, upload=False)
        else:
            self._view(target).copy_(result, non_blocking=True)
            self.pending = target
        self.d2h_done.record(stream)

    def publish(self) -> None:
        if self.pending is not None:
            self.d2h_done.synchronize()
            self.pending.copy_(self._view(self.pending))
            self.pending = None


def sparse_device_group(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    grid: Grid,
    prefix_tokens: int,
    policy: AttentionPolicy,
) -> Tensor:
    """Attend one strided BF16 CUDA group [1,G,N,D] on the current stream.

    Immutable inputs in token order. Return a fresh contiguous result of like
    shape, dtype and device, enqueued with the same ranked mask and arithmetic
    as staged BF16 attention. Caller admits packed QKV, output and routing
    scratch before dispatch. No host activation staging or side streams.
    """
    return _attend_sparse_group(q, k, v, grid, prefix_tokens, policy)


def prepare_sparse_device_group(
    device: torch.device, *, grid: Grid, prefix_tokens: int, policy: AttentionPolicy
) -> Callable[[Tensor, Tensor, Tensor], Tensor]:
    """Share the two int64 token permutations across one block's head groups.

    The returned sparse_device_group callable owns the tables. Prepare and
    consume on the same CUDA stream, then release after the last group.
    """
    order, inv = _order(grid, policy.brick, prefix_tokens)
    permutations = order.to(device), inv.to(device)

    def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return _attend_sparse_group(q, k, v, grid, prefix_tokens, policy, permutations)

    return attend


def _attend_sparse_group(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    grid: Grid,
    prefix_tokens: int,
    policy: AttentionPolicy,
    permutations: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    _validate(q, k, v)
    if (
        not q.is_cuda
        or q.device != k.device
        or q.device != v.device
        or q.dtype != torch.bfloat16
        or q.shape != k.shape
        or q.size(0) != 1
        or q.size(2) != prefix_tokens + math.prod(grid)
        or policy.mode != "sparse_stream_kv"
        or policy.kv_dtype != "bf16"
    ):
        raise ValueError("expected a CUDA BF16 sparse self-attention group")
    if triton is None or q.size(-1) not in (64, 128):
        raise ValueError("CUDA sparse streaming requires Triton and D=64 or 128")
    if permutations is None:
        order, inv = _order(grid, policy.brick, prefix_tokens)
        permutations = order.to(q.device), inv.to(q.device)
    elif q.device != permutations[0].device:
        raise ValueError("expected a CUDA BF16 sparse self-attention group")
    return _resident_sparse_attention(
        q, k, v, None, None, *permutations, policy, prefix_tokens, q.device
    )


def _resident_sparse_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    k_scale: Tensor | None,
    v_scale: Tensor | None,
    order_gpu: Tensor,
    inv_gpu: Tensor,
    policy: AttentionPolicy,
    prefix: int,
    device: torch.device,
    copy_stream: torch.cuda.Stream | None = None,
) -> Tensor:
    """Pack CPU banks or a resident CUDA group into contiguous [1,H,N,D]."""
    b, h, n, d = q.shape
    if triton is None or d not in (64, 128):
        raise ValueError("CUDA sparse streaming requires Triton and D=64 or 128")
    block = policy.block_size
    step = max(1, policy.q_block // block) * block
    compute = torch.cuda.current_stream(device)

    def run(raw: list[Tensor]) -> Tensor:
        def pack() -> Tensor:
            x = raw.pop(0)
            x.record_stream(compute)
            if x.size(2) == 1:
                # _pool addresses packed heads even for broadcast singleton views.
                return x.contiguous()
            if x.dtype == torch.float8_e4m3fn:
                # Byte permutation also works on builds without FP8 indexing.
                return x.view(torch.uint8).index_select(2, order_gpu).view(x.dtype)
            return x.index_select(2, order_gpu)

        ks = pack() if k_scale is not None else None
        vs = pack() if v_scale is not None else None
        queries, keys, values = pack(), pack(), pack()
        qp = _cuda_block_means(queries, block)
        kp = _cuda_block_means(keys, block, ks, q.dtype)
        result = torch.empty_like(queries)
        for first in range(0, n, step):
            span = slice(first, first + step)
            row = first // block
            mask, capacity = _stream_mask(
                qp[:, :, row : row + step // block],
                kp,
                row,
                _ceil_div(prefix, block),
                policy.keep_ratio,
            )
            result[:, :, span].copy_(
                _sparse_attn_lse(
                    queries[:, :, span],
                    keys,
                    values,
                    mask,
                    block,
                    capacity=capacity,
                    k_scale=ks,
                    v_scale=vs,
                )[0]
            )
            del mask
        del queries, keys, values, qp, kp, ks, vs
        return result.index_select(2, inv_gpu)

    if q.is_cuda:
        return run([q, k, v])

    # FP32 scales first keep all typed arena offsets naturally aligned.
    banks = [x for x in (k_scale, v_scale, q, k, v) if x is not None]
    # Match the planner even with broadcast FP8 scales.
    per_head = n * (
        d * (q.element_size() + 2 * k.element_size())
        + (8 if k_scale is not None else 0)
    )
    capacity = max(_RESIDENT_BYTES, d * q.element_size())
    chunk = max(1, min(h, capacity // per_head))
    slots = [_SparseSlot(min(capacity, chunk * per_head)) for _ in range(2)]
    output = torch.empty(q.shape, dtype=q.dtype, device="cpu")
    copy = torch.cuda.Stream(device=device) if copy_stream is None else copy_stream
    # Queue the next upload before waiting for the previous computation
    # on the copy stream. Otherwise the D2H wait serializes the pipeline.
    previous: tuple[_SparseSlot, Tensor, Tensor] | None = None
    try:
        index = 0
        for batch in range(b):
            for start in range(0, h, chunk):
                slot = slots[index % 2]
                index += 1
                slot.publish()
                span = (slice(batch, batch + 1), slice(start, start + chunk))
                with torch.cuda.stream(copy):
                    raw = slot.upload([x[span] for x in banks], device)
                    if previous is not None:
                        previous[0].download(previous[1], previous[2])
                        previous = None
                compute.wait_event(slot.h2d_done)
                previous = (slot, run(raw), output[span])
                slot.compute_done.record(compute)
        assert previous is not None
        with torch.cuda.stream(copy):
            previous[0].download(previous[1], previous[2])
        copy.synchronize()
        for slot in slots:
            slot.publish()
        return output
    except BaseException as exc:
        for stream in (copy, compute):
            try:
                stream.synchronize()
            except RuntimeError as cleanup:
                exc.add_note(f"stream drain failed: {cleanup!r}")
        raise


def _stream_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_block: int,
    kv_block: int,
    device: str | torch.device | None,
    k_scale: Tensor | None,
    v_scale: Tensor | None,
    sparse: AttentionPolicy | None = None,
    grid: Grid | None = None,
    prefix_tokens: int = 0,
    sparse_copy_stream: torch.cuda.Stream | None = None,
) -> Tensor:
    _validate_scaled_kv(q, k, v, k_scale, v_scale)
    if (
        q_block <= 0
        or kv_block <= 0
        or k.device.type != "cpu"
        or v.device.type != "cpu"
    ):
        raise ValueError("positive block sizes and CPU KV required")
    b, h, _, d = q.shape
    kv_block = min(kv_block, k.size(2))
    exec_device = q.device if device is None else torch.device(device)
    if q.is_cuda:
        if exec_device.type != "cuda" or exec_device.index not in (
            None,
            q.device.index,
        ):
            raise ValueError("CUDA queries must run on their own device")
        exec_device = q.device
    cuda = exec_device.type == "cuda"
    offload = cuda and q.device.type == "cpu"
    if not cuda and exec_device.type != "cpu":
        raise ValueError("expected CPU or CUDA execution")
    if sparse is not None:
        assert grid is not None
        block = sparse.block_size
        order, inv = _order(grid, sparse.brick, prefix_tokens)
        if cuda:
            return _resident_sparse_attention(
                q,
                k,
                v,
                k_scale,
                v_scale,
                order.to(exec_device),
                inv.to(exec_device),
                sparse,
                prefix_tokens,
                exec_device,
                sparse_copy_stream,
            )
        q, k, v = (_token_major(x, order) for x in (q, k, v))
        if k_scale is not None and k_scale.size(2) > 1:
            k_scale = _token_major(k_scale, order)
        if v_scale is not None and v_scale.size(2) > 1:
            v_scale = _token_major(v_scale, order)
    if k_scale is not None and v_scale is not None:
        shape = (*k.shape[:3], 1)
        k_scale = k_scale.to(exec_device).expand(shape)
        v_scale = v_scale.to(exec_device).expand(shape)
    if sparse is not None:
        q_pool = _stream_pool(q, None, q.dtype, exec_device, q_block, block)
        k_pool = _stream_pool(k, k_scale, q.dtype, exec_device, kv_block, block)
    if cuda:
        major = all(x.permute(2, 0, 1, 3).is_contiguous() for x in (k, v))
        if not major and any(not x[0, 0].is_contiguous() for x in (k, v)):
            raise ValueError("use token-major or contiguous per-head KV banks")
        compute_stream = torch.cuda.current_stream(exec_device)
        copy_stream = torch.cuda.Stream(device=exec_device)
        staging = (
            None if k.is_pinned() and v.is_pinned() else _HostStagingRing(k, kv_block)
        )

        def slots() -> Tensor:
            if major or staging is not None:
                return k.new_empty((2, kv_block, b, h, d), device=exec_device).permute(
                    0, 2, 3, 1, 4
                )
            return k.new_empty((2, b, h, kv_block, d), device=exec_device)

        keys, values = slots(), slots()
        h2d_done = [torch.cuda.Event() for _ in range(2)]
        compute_done = [torch.cuda.Event() for _ in range(2)]
        copy_stream.wait_stream(compute_stream)
    output = torch.empty_like(q)
    step = 0
    try:
        for i, source in enumerate(q.split(q_block, dim=2)):
            qt = source.to(exec_device) if offload else source
            state = None
            mask = None
            active = None
            if sparse is not None:
                first = i * q_block // block
                mask, _ = _stream_mask(
                    q_pool[:, :, first : first + _ceil_div(qt.size(2), block)],
                    k_pool,
                    first,
                    _ceil_div(prefix_tokens, block),
                    sparse.keep_ratio,
                )
                # Read all skip decisions together so DMA can overlap compute.
                used = mask.any(dim=(0, 1, 2))
                group = _ceil_div(kv_block, block)
                padded = torch.nn.functional.pad(used, (0, -used.numel() % group))
                active = padded.view(-1, group).any(1).tolist()
            for j, start in enumerate(range(0, k.size(2), kv_block)):
                if active is not None and not active[j]:
                    continue
                kt, vt = (x[:, :, start : start + kv_block] for x in (k, v))
                if cuda:
                    s = step % 2
                    kd, vd = (x[s, :, :, : kt.size(2)] for x in (keys, values))
                    if staging is not None:
                        kt, vt = staging.stage(s, kt, vt, h2d_done[s])
                    with torch.cuda.stream(copy_stream):
                        if step >= 2:
                            copy_stream.wait_event(compute_done[s])
                        _transfer(kd, kt)
                        _transfer(vd, vt)
                        h2d_done[s].record(copy_stream)
                    compute_stream.wait_event(h2d_done[s])
                    kt, vt = kd, vd
                if k_scale is not None and v_scale is not None:
                    span = slice(start, start + kv_block)
                    kt = dequantize_fp8_kv(kt, k_scale[:, :, span], q.dtype)
                    vt = dequantize_fp8_kv(vt, v_scale[:, :, span], q.dtype)
                if mask is None:
                    partial = triton_flash_attn_lse(qt, kt, vt, d**-0.5)
                else:
                    tile_mask = mask[
                        ..., start // block : _ceil_div(start + kt.size(2), block)
                    ]
                    partial = triton_sparse_flash_attn_lse(qt, kt, vt, tile_mask, block)
                    del tile_mask
                del kt, vt
                state = (
                    (partial[0].float(), partial[1])
                    if state is None
                    else merge_attention_states(*state, *partial)
                )
                del partial
                if cuda:
                    compute_done[s].record(compute_stream)
                step += 1
            assert state is not None
            result = state[0].to(dtype=q.dtype, device="cpu") if offload else state[0]
            output[:, :, i * q_block : i * q_block + qt.size(2)].copy_(result)
            del result, state, qt, mask
        if cuda:
            copy_stream.synchronize()
        return _token_major(output, inv) if sparse is not None else output
    except BaseException as exc:
        if cuda:
            for stream in (copy_stream, compute_stream):
                try:
                    stream.synchronize()
                except RuntimeError as cleanup:
                    exc.add_note(f"stream drain failed: {cleanup!r}")
        raise


@lru_cache(maxsize=16)
def _order(grid: Grid, brick: Grid, prefix: int) -> tuple[Tensor, Tensor]:
    if len(grid) != 3 or len(brick) != 3 or min(*grid, *brick) < 1 or prefix < 0:
        raise ValueError("expected positive 3D sizes and nonnegative prefix")
    # Keep intact bricks aligned. Concatenate clipped boundary bricks last,
    # so no fake keys enter softmax. Fill any partial prefix from that fringe.
    video = torch.arange(math.prod(grid)).view(grid) + prefix
    complete, fringe = [], []
    for t in video.split(brick[0], 0):
        for h in t.split(brick[1], 1):
            for w in h.split(brick[2], 2):
                (complete if w.shape == brick else fringe).append(w.flatten())
    edge = torch.cat([torch.empty(0, dtype=torch.long), *fringe])
    fill = (-prefix) % math.prod(brick)
    if len(edge) < fill and complete:
        edge = torch.cat([edge, complete.pop()])
    order = torch.cat([torch.arange(prefix), edge[:fill], *complete, edge[fill:]])
    return order, order.argsort()


def _permute(x: Tensor, grid: Grid, brick: Grid, prefix: int, inverse: bool) -> Tensor:
    if x.ndim < 2 or x.size(-2) != prefix + math.prod(grid):
        raise ValueError("token count must equal prefix plus grid volume")
    return x.index_select(-2, _order(grid, brick, prefix)[inverse].to(x.device))


def pack_3d_bricks(
    x: Tensor, grid: Grid, brick: Grid = (2, 4, 8), prefix_tokens: int = 0
) -> Tensor:
    """Copy [...,T,D] in brick order, preserving prefix, shape, device and dtype.

    Boundary bricks are compacted. A partial prefix shares its final block
    with video tokens, preferably from the fringe. No padding or mutation.
    """
    return _permute(x, grid, brick, prefix_tokens, False)


def unpack_3d_bricks(
    x: Tensor, grid: Grid, brick: Grid = (2, 4, 8), prefix_tokens: int = 0
) -> Tensor:
    """Invert pack_3d_bricks with identical geometry on the current stream."""
    return _permute(x, grid, brick, prefix_tokens, True)


if triton is not None:

    @triton.jit
    def _compact_mask(Mask, Ids, width, capacity, TILE: tl.constexpr):
        row = tl.program_id(0)
        written = 0
        for start in range(0, width, TILE):
            col = start + tl.arange(0, TILE)
            active = tl.load(Mask + row * width + col, col < width, 0) != 0
            flags = active.to(tl.int32)
            rank = tl.cumsum(flags, 0) - 1
            tl.store(Ids + row * capacity + written + rank, col, active)
            written += tl.sum(flags, 0)

    @triton.jit
    def _sparse_flash(
        Q,
        K,
        V,
        KS,
        VS,
        Ids,
        Counts,
        capacity,
        O,
        Z,
        scale,
        nq,
        nk,
        heads,
        qb,
        qh,
        qt,
        kb,
        kh,
        kt,
        vb,
        vh,
        vt,
        FP8_KV: tl.constexpr,
        PER_TOKEN_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        D: tl.constexpr,
        B: tl.constexpr,
    ):
        qk_scale = scale * 1.4426950408889634
        bh = tl.program_id(1)
        b, h = bh // heads, bh % heads
        tile = tl.program_id(0)
        rows = tile * 64 + tl.arange(0, 64)
        dims = tl.arange(0, D)
        q = tl.load(
            Q + b * qb + h * qh + rows[:, None] * qt + dims[None, :],
            rows[:, None] < nq,
            0.0,
        )
        m = tl.full((64,), -float("inf"), tl.float32)
        mass = tl.zeros((64,), tl.float32)
        acc = tl.zeros((64, D), tl.float32)
        row = bh * tl.cdiv(nq, B) + tile * 64 // B
        count = tl.load(Counts + row)
        for pos in range(count):
            j = tl.load(Ids + row * capacity + pos)
            for offset in tl.static_range(0, B, 64):
                cols = j * B + offset + tl.arange(0, 64)
                k = tl.load(
                    K + b * kb + h * kh + cols[:, None] * kt + dims[None, :],
                    cols[:, None] < nk,
                    0.0,
                )
                v = tl.load(
                    V + b * vb + h * vh + cols[:, None] * vt + dims[None, :],
                    cols[:, None] < nk,
                    0.0,
                )
                if FP8_KV:
                    if PER_TOKEN_SCALE:
                        idx_scale = bh * nk + cols
                        ks = tl.load(KS + idx_scale, cols < nk, 0.0)[:, None]
                        vs = tl.load(VS + idx_scale, cols < nk, 0.0)[:, None]
                    else:
                        ks = tl.load(KS + bh)
                        vs = tl.load(VS + bh)
                    k = (k.to(tl.float32) * ks).to(q.dtype)
                    v = (v.to(tl.float32) * vs).to(q.dtype)
                if USE_IEEE:
                    scores = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale
                else:
                    scores = tl.dot(q, tl.trans(k)) * qk_scale
                scores = tl.where(cols[None, :] < nk, scores, -float("inf"))
                new_m = tl.maximum(m, tl.max(scores, 1))
                alpha = tl.exp2(m - new_m)
                p = tl.exp2(scores - new_m[:, None])
                mass = mass * alpha + tl.sum(p, 1)
                if USE_IEEE:
                    pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
                else:
                    pv = tl.dot(p.to(v.dtype), v)
                acc = acc * alpha[:, None] + pv
                m = new_m
        idx = bh * nq + rows
        # Empty shards retain zero acc and -inf m, the merge identity.
        denom = tl.where(mass > 0, mass, 1.0)
        tl.store(
            O + idx[:, None] * D + dims[None, :],
            acc / denom[:, None],
            rows[:, None] < nq,
        )
        tl.store(Z + idx, m * 0.6931471805599453 + tl.log(denom), rows < nq)


def pool_blocks(x: Tensor, block_size: int = 64) -> Tensor:
    """FP32 [B,H,M,D] means on input device, excluding missing tail rows."""
    if (
        triton is None
        or not x.is_cuda
        or not x.is_contiguous()
        or block_size not in (64, 128)
        or x.size(-1) not in (64, 128)
    ):
        return _pool_kv_blocks(x, block_size)
    return _cuda_block_means(x, block_size)


def build_per_head_block_mask(
    q: Tensor,
    k: Tensor,
    keep_ratio: float = 0.5,
    *,
    block_size: int = 64,
    prefix_tokens: int = 0,
) -> Tensor:
    """Rank independently within each batch/head. Prefix KV and diagonal
    count toward ceil(ratio*M_k), exceeding it only when mandatory.
    Build globally before slicing for streaming. No device-to-host reads.
    """
    _validate(q, k, k)
    if (
        q.device != k.device
        or not 0 < keep_ratio <= 1
        or not 0 <= prefix_tokens <= k.size(2)
        or block_size < 1
    ):
        raise ValueError("invalid device, ratio, prefix or block size")
    b, h, n, d = q.shape
    mq, mk = _ceil_div(n, block_size), _ceil_div(k.size(2), block_size)
    mask = q.new_zeros((b, h, mq, mk), dtype=torch.uint8)
    budget = math.ceil(mk * keep_ratio)
    if budget == mk:
        return mask.fill_(1)
    scores = (
        pool_blocks(q, block_size) @ pool_blocks(k, block_size).transpose(-1, -2)
    ) * d**-0.5
    prefix = _ceil_div(prefix_tokens, block_size)
    scores[..., :prefix] = math.inf
    scores.diagonal(dim1=-2, dim2=-1).fill_(math.inf)
    ids = scores.topk(budget, sorted=False).indices
    mask.scatter_(-1, ids.expand(b, h, mq, budget), 1)
    mask[..., :prefix] = 1
    mask.diagonal(dim1=-2, dim2=-1).fill_(1)
    return mask


def _eager_sparse_attn_lse(
    q: Tensor, k: Tensor, v: Tensor, block_mask: Tensor, block_size: int = 64
) -> tuple[Tensor, Tensor]:
    """CPU oracle with quadratic FP32 scratch. Empty rows are merge identities."""
    rows = torch.arange(q.size(2), device=q.device) // block_size
    cols = torch.arange(k.size(2), device=q.device) // block_size
    keep = block_mask[..., rows[:, None], cols].bool()
    scores = (q.float() @ k.float().transpose(-1, -2)) * q.size(-1) ** -0.5
    scores.masked_fill_(~keep, -math.inf)
    p = scores.softmax(-1).masked_fill_(~keep, 0)
    return (p @ v.float()).to(q.dtype), scores.logsumexp(-1)


def triton_sparse_flash_attn_lse(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block_mask: Tensor,
    block_size: int = 64,
    *,
    k_scale: Tensor | None = None,
    v_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Restricted scaled attention on matching FP32/FP16/BF16 [B,H,T,D].

    Optional E4M3FN KV with same-device FP32 [B,H,1 or Tk,1] scales
    rounds to Q dtype before dot products. CUDA packs scales if needed
    and decodes active tiles in registers. CPU decodes eagerly.
    Allow distinct Q/KV lengths, arbitrary outer strides, unit inner stride.
    CUDA compacts nonzero bool/byte mask entries in ascending KV order.
    One host sync sizes int32 scratch [B,H,ceil(Tq/S),max_active] plus
    one count per row and a contiguous bool mask when needed.
    No mutations. CUDA uses on-chip tiles, FP32 accumulation, rounded PV
    operands. Returns contiguous Q-like output and natural FP32 [B,H,Tq]
    LSE on input device (zero and -inf for empty shards). CPU synchronous,
    CUDA ordered on caller stream. Fence before cross-stream slot reuse.
    """
    return _sparse_attn_lse(
        q, k, v, block_mask, block_size, k_scale=k_scale, v_scale=v_scale
    )


def _sparse_attn_lse(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block_mask: Tensor,
    block_size: int = 64,
    *,
    capacity: int | None = None,
    k_scale: Tensor | None = None,
    v_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    _validate_scaled_kv(q, k, v, k_scale, v_scale)
    per_token = False
    if k_scale is not None and v_scale is not None:
        if k_scale.device != q.device or v_scale.device != q.device:
            raise ValueError("scales must share the input device")
        if q.device.type == "cpu":
            k = dequantize_fp8_kv(k, k_scale, q.dtype)
            v = dequantize_fp8_kv(v, v_scale, q.dtype)
        else:
            per_token = k_scale.size(2) > 1 or v_scale.size(2) > 1
            length = k.size(2) if per_token else 1
            k_scale = k_scale.expand(-1, -1, length, -1).contiguous()
            v_scale = v_scale.expand(-1, -1, length, -1).contiguous()
    b, h, n, d = q.shape
    if (
        block_size not in (64, 128)
        or (q.is_cuda and d not in (64, 128))
        or any(x.stride(-1) != 1 for x in (q, k, v))
    ):
        raise ValueError(
            "expected block size and CUDA width in (64,128), unit inner stride"
        )
    if any(x.device != q.device for x in (k, v, block_mask)):
        raise ValueError("inputs must share device")
    if block_mask.dtype not in (torch.uint8, torch.bool) or block_mask.shape != (
        b,
        h,
        _ceil_div(n, block_size),
        _ceil_div(k.size(2), block_size),
    ):
        raise ValueError("invalid block mask")
    if q.device.type == "cpu":
        return _eager_sparse_attn_lse(q, k, v, block_mask, block_size)
    if not q.is_cuda or triton is None:
        raise RuntimeError("GPU tiles require CUDA and Triton")
    out = q.new_empty(q.shape)
    z = q.new_empty(q.shape[:-1], dtype=torch.float32)
    with torch.cuda.device(q.device):
        mask = block_mask.bool().contiguous()
        active_counts = mask.sum(dim=-1, dtype=torch.int32)
        # Only internally constructed stream masks carry a proven upper bound.
        max_active = (
            capacity if capacity is not None else int(active_counts.max().item())
        )
        if max_active == 0:
            return out.zero_(), z.fill_(-math.inf)
        active_ids = active_counts.new_empty((*active_counts.shape, max_active))
        cast(Any, _compact_mask)[(active_counts.numel(),)](
            mask,
            active_ids,
            mask.size(-1),
            max_active,
            min(4096, 1 << (mask.size(-1) - 1).bit_length()),
        )
        stages = 2
        if q.dtype == torch.float32 and d == 128:
            # Two unrolled FP32 KV tiles exceed Ada's shared memory at depth two.
            stages = 1
        elif (
            q.dtype == torch.bfloat16
            and k_scale is None
            and d == 128
            and block_size == 64
        ):
            stages = 3
        cast(Any, _sparse_flash)[(_ceil_div(n, 64), b * h)](
            q,
            k,
            v,
            k_scale,
            v_scale,
            active_ids,
            active_counts,
            max_active,
            out,
            z,
            d**-0.5,
            n,
            k.size(2),
            h,
            *q.stride()[:3],
            *k.stride()[:3],
            *v.stride()[:3],
            k_scale is not None,
            per_token,
            q.dtype == torch.float32,
            d,
            block_size,
            num_warps=4,
            num_stages=stages,
        )
    return out, z
