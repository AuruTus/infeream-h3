"""Inference math for a packed H3 audiovisual block, independent of ring storage."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from traceback import clear_frames
from typing import Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

MAX_RESIDENT_HEADS = 28

type AttentionFn = Callable[[Tensor, Tensor, Tensor], Tensor]

type GroupedProjection = Callable[[Tensor, Tensor, int], Callable[[int, int], Tensor]]


@dataclass(frozen=True)
class ResidentAttention:
    """Sparse adapter with a compatible CPU bank fallback and a CUDA group path.

    A successful resident dispatch reports its width to completed once after
    submitting every group on the caller's stream. This does not synchronize CUDA.
    A staged retry never reports the abandoned group's width.
    """

    bank: AttentionFn
    group: AttentionFn
    prepare_group: Callable[[torch.device], AttentionFn] | None = None
    completed: Callable[[int], None] | None = None

    def __call__(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return self.bank(q, k, v)


def _resident_available(device: torch.device, ceiling: int) -> int:
    """Remaining live allocation budget, also bounded by CUDA free memory."""
    if device.type != "cuda":
        return 0
    limit = int(
        torch.cuda.get_device_properties(device).total_memory
        * torch.cuda.get_per_process_memory_fraction(device)
    )
    return min(
        min(limit, ceiling) - torch.cuda.memory_allocated(device),
        torch.cuda.mem_get_info(device)[0],
    )


def plan_resident_group(
    tokens: int,
    hidden: int,
    inner: int,
    dim: int,
    available: int,
    *,
    max_heads: int | None = None,
) -> tuple[int, int]:
    """Return BF16 head count and incremental bytes after QKV weight assembly.

    Keep 256 MiB margin for allocator granularity and small workspaces. Count
    INT8 hoist, FP32 scales, two int64 permutations, and full BF16 output.
    Per head allow raw and packed QKV, result, unpack and FP32 tile scratch,
    plus worst-case square routing at minimum block 64. This is an admission
    estimate only. The native allocator limit remains authoritative.
    """
    if max_heads is not None and (type(max_heads) is not int or max_heads < 1):
        raise ValueError("max_heads must be a positive integer or None")
    if min(tokens, hidden, inner) <= 0 or dim not in (64, 128) or inner % dim:
        return 0, 0
    fixed = (256 << 20) + tokens * (hidden + 20 + 2 * inner)
    per_head = 24 * tokens * dim + 24 * ((tokens + 63) // 64) ** 2
    cap = (
        MAX_RESIDENT_HEADS if max_heads is None else min(MAX_RESIDENT_HEADS, max_heads)
    )
    group = max(0, min(cap, inner // dim, (available - fixed) // per_head))
    return group, fixed + group * per_head if group else 0


def resident_head_group(
    tokens: int,
    hidden: int,
    inner: int,
    dim: int,
    available: int,
    *,
    max_heads: int | None = None,
) -> int:
    """Select a runtime group using the same cost model as request admission."""
    return plan_resident_group(
        tokens, hidden, inner, dim, available, max_heads=max_heads
    )[0]


def _attend_groups(
    x: Tensor,
    condition: "VideoCondition",
    inner: int,
    group: int,
    project: Callable[[int, int], Tensor],
    attend: AttentionFn,
) -> Tensor:
    """Fill token-major BF16 output on the projection stream, borrowing one group."""
    d = condition.q_norm.numel()
    output = x.new_empty((len(x), inner))
    for start in range(0, inner, group * d):
        stop = min(inner, start + group * d)
        qkv = project(start, stop)
        q, k, v = condition.apply_qk_norm_rope(qkv, 0, len(x))
        # Copy head-major results straight into the final token-major slice.
        result = attend(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None]
        )
        output[:, start:stop].view(len(x), -1, d).copy_(result[0].transpose(0, 1))
        del qkv, q, k, v, result
    return output.view(len(x), 1, -1, d).permute(1, 2, 0, 3)


@dataclass(frozen=True)
class CompressedAttention:
    """Optional chunk encoder and scaled attention supplied by the adapter."""

    storage_dtype: torch.dtype
    encode: Callable[[Tensor], tuple[Tensor, Tensor]]
    attend: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]

    def __call__(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        keys, ks = self.encode(k)
        values, vs = self.encode(v)
        return self.attend(q, keys, values, ks, vs)


class _FusedRope(Protocol):
    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        freqs: Tensor,
        q_gain: Tensor,
        k_gain: Tensor,
        /,
        *,
        epsilon: float,
        rot_dim: int,
    ) -> object: ...


@dataclass(frozen=True)
class VideoRotationTable:
    """Pack one request's immutable positions on the sampling stream.

    Strided [N,half] cos and sin must stay unchanged for the table's lifetime.
    The contiguous [1,N,1,half,2,2] result has the same dtype and device and
    exactly the bytes of per-span packing, including signed zero. Construction
    uses one temporary negated sin. Fused calls borrow read-only spans in
    stream order without synchronization.
    """

    cos: Tensor
    sin: Tensor
    freqs_cis: Tensor = field(init=False)

    def __post_init__(self) -> None:
        c, s = self.cos, self.sin
        if (
            c.ndim != 2
            or c.shape != s.shape
            or c.dtype != s.dtype
            or c.device != s.device
        ):
            raise ValueError("Incompatible video rotation tensors")
        packed = torch.stack((c, -s, s, c), dim=-1).view(1, len(c), 1, c.size(1), 2, 2)
        object.__setattr__(self, "freqs_cis", packed)


@dataclass(frozen=True)
class VideoCondition:
    """Projected AdaLN rows [M,6,H], contiguous (start,stop,row) runs and RMS gains."""

    modulation: Tensor
    segments: tuple[tuple[int, int, int], ...]
    norm1: Tensor
    norm2: Tensor
    q_norm: Tensor
    k_norm: Tensor
    cos: Tensor
    sin: Tensor
    native: bool = False
    fused_rope: _FusedRope | None = None
    rotation_table: VideoRotationTable | None = None

    def validate(self, x: Tensor, inner: int) -> None:
        n, h = x.shape
        d = self.q_norm.numel()
        if (
            not n
            or not d
            or inner % d
            or self.q_norm.shape != (d,)
            or self.k_norm.shape != (d,)
        ):
            raise ValueError("invalid attention dimensions")
        if (
            self.cos.ndim != 2
            or self.cos.shape != self.sin.shape
            or self.cos.size(0) != n
            or not 0 < 2 * self.cos.size(1) <= d
        ):
            raise ValueError("invalid split-half rotation")
        if (
            self.modulation.shape[1:] != (6, h)
            or self.norm1.shape != (h,)
            or self.norm2.shape != (h,)
        ):
            raise ValueError("invalid modulation or hidden width")
        cursor = 0
        for start, stop, row in self.segments:
            if start != cursor or stop <= start or not 0 <= row < len(self.modulation):
                raise ValueError("invalid modulation segment")
            cursor = stop
        if cursor != n:
            raise ValueError("segments must cover packed tokens")

    def normalized(self, x: Tensor, stage: int) -> Tensor:
        return self.normalized_slice(x, stage, 0, len(x))

    def normalized_slice(self, x: Tensor, stage: int, start: int, stop: int) -> Tensor:
        gain = self.norm1 if stage == 0 else self.norm2
        out = torch.empty_like(x[start:stop])
        for a, b, row in self.segments:
            a, b = max(a, start), min(b, stop)
            if a >= b:
                continue
            shift, scale = self.modulation[row, stage : stage + 2].to(x.dtype)
            for src, dst in zip(
                x[a:b].split(512), out[a - start : b - start].split(512), strict=True
            ):
                dst.copy_(F.rms_norm(src, gain.shape, gain, 1e-5)).mul_(1 + scale).add_(
                    shift
                )
        return out

    def residual(self, x: Tensor, update: Tensor, stage: int) -> None:
        self.residual_slice(x, update, stage, 0, len(x))

    def residual_slice(
        self, x: Tensor, update: Tensor, stage: int, start: int, stop: int
    ) -> None:
        for a, b, row in self.segments:
            a, b = max(a, start), min(b, stop)
            if a < b:
                x[a:b].addcmul_(
                    update[a - start : b - start],
                    self.modulation[row, stage + 2].to(x.dtype),
                )

    def apply_qk_norm_rope(
        self, qkv: Tensor, start: int, stop: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Normalize and rotate private [chunk,3I] scratch using global positions.

        Return [chunk,heads,D] views on the current stream. Q and K are
        updated in place while V is unchanged.
        """
        cos, sin = self.cos[start:stop], self.sin[start:stop]
        n = len(qkv)
        d = self.q_norm.numel()
        half = self.cos.size(1)
        q, k, v = qkv.view(n, 3, -1, d).unbind(1)
        fused = self.fused_rope if self.native and qkv.is_cuda else None
        if fused is not None:
            # A merge or same-length reorder replaces the position tensors.
            # Either change invalidates the original request's packed rows.
            table = self.rotation_table
            packed = (
                table.freqs_cis[0, start:stop]
                if table is not None
                and table.cos is self.cos
                and table.sin is self.sin
                and table.freqs_cis.dtype == q.dtype
                and table.freqs_cis.device == q.device
                else None
            )
            for i in range(0, n, 256):
                span = slice(i, i + 256)
                if packed is None:
                    c, s = cos[span], sin[span]
                    freqs_cis = (
                        torch.stack((c, -s, s, c), dim=-1)
                        .reshape(1, len(c), 1, half, 2, 2)
                        .to(q.dtype)
                    )
                else:
                    freqs_cis = packed[span].unsqueeze(0)
                fused(
                    q[None, span],
                    k[None, span],
                    freqs_cis,
                    self.q_norm,
                    self.k_norm,
                    epsilon=1e-5,
                    rot_dim=2 * half,
                )
        else:
            for head, gain in ((q, self.q_norm), (k, self.k_norm)):
                for i in range(0, n, 256):
                    span = slice(i, i + 256)
                    if self.native:
                        y = F.rms_norm(head[span], (d,), gain, 1e-5)
                    else:
                        y = F.rms_norm(head[span].float(), (d,), gain.float(), 1e-5)
                    a, b = y[..., : 2 * half].chunk(2, -1)
                    c, s = cos[span, None], sin[span, None]
                    if self.native:
                        head[span, ..., :half] = (a * c).addcmul_(b, -s)
                        head[span, ..., half : 2 * half] = (b * c).addcmul_(a, s)
                    else:
                        head[span, ..., :half] = a * c - b * s
                        head[span, ..., half : 2 * half] = a * s + b * c
                    head[span, ..., 2 * half :] = y[..., 2 * half :]
        return q, k, v

    def attention(self, qkv: Tensor, attention_fn: AttentionFn | None = None) -> Tensor:
        """Consume private contiguous [N,3I] scratch; mutate its strided Q/K views.

        Native CUDA uses the optional ComfyUI fused RMSNorm/RoPE operator.
        Its rounding can differ from the PyTorch fallback. V is unchanged.
        Each fused span borrows a contiguous view of the request's rotation
        table or packs up to 256 rows in Q's dtype and device. All work and
        scratch consumption occur on the caller's current stream. The returned
        [N,I] attention result has QKV's dtype and device.
        """
        n = len(qkv)
        q, k, v = self.apply_qk_norm_rope(qkv, 0, n)
        if attention_fn is not None:
            result = attention_fn(
                q.transpose(0, 1)[None],
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
            )
            return result[0].transpose(0, 1).reshape(len(qkv), -1)
        result = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None]
        )
        return result[0].transpose(0, 1).reshape(n, -1)


@dataclass(frozen=True)
class RefinerCondition:
    """Text-only pre-norm residual paths with no rotation or modulation."""

    norm1: Tensor
    norm2: Tensor
    q_norm: Tensor
    k_norm: Tensor

    def validate(self, x: Tensor, inner: int) -> None:
        if (
            not len(x)
            or inner % self.q_norm.numel()
            or self.k_norm.shape != self.q_norm.shape
        ):
            raise ValueError("invalid refiner dimensions")

    def normalized(self, x: Tensor, stage: int) -> Tensor:
        gain = self.norm1 if stage == 0 else self.norm2
        return F.rms_norm(x, gain.shape, gain, 1e-5)

    def residual(self, x: Tensor, update: Tensor, stage: int) -> None:
        x.add_(update)

    def normalized_slice(self, x: Tensor, stage: int, start: int, stop: int) -> Tensor:
        return self.normalized(x[start:stop], stage)

    def residual_slice(
        self, x: Tensor, update: Tensor, stage: int, start: int, stop: int
    ) -> None:
        self.residual(x[start:stop], update, stage)

    def apply_qk_norm_rope(
        self, qkv: Tensor, start: int, stop: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        d = self.q_norm.numel()
        q, k, v = qkv.view(len(qkv), 3, -1, d).unbind(1)
        q = F.rms_norm(q, (d,), self.q_norm, 1e-5)
        k = F.rms_norm(k, (d,), self.k_norm, 1e-5)
        return q, k, v

    def attention(self, qkv: Tensor, attention_fn: AttentionFn | None = None) -> Tensor:
        q, k, v = self.apply_qk_norm_rope(qkv, 0, len(qkv))
        if attention_fn is not None:
            result = attention_fn(
                q.transpose(0, 1)[None],
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
            )
            return result[0].transpose(0, 1).reshape(len(qkv), -1)
        result = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None]
        )
        return result[0].transpose(0, 1).reshape(len(qkv), -1)


TileConsumer = Callable[[str, int, Tensor], None]
Phase = Callable[[str], None]


@torch.inference_mode()
def streamed_video_block(
    hidden: Tensor,
    condition: VideoCondition | RefinerCondition,
    *,
    inner: int,
    ffn: int,
    stream: Callable[[TileConsumer], None],
    chunked_ffn: Callable[[Tensor, Tensor, Tensor, int], Tensor],
    ffn_chunk: int = 256,
    phase: Phase = lambda name: None,
    attention_fn: AttentionFn | None = None,
    chunked_attention: AttentionFn | None = None,
    token_chunk: int = 2048,
) -> Tensor:
    """Return fresh contiguous [N,H] with hidden's device and floating dtype.

    The synchronous stream supplies borrowed row tiles in QKV, O, FC1, FC2
    order on the current stream. No borrow escapes the callback. Private
    activation scratch is released between phases. By default only the FFN weights are
    assembled, for reuse across token chunks. Final residual is enqueued on
    the same stream. The optional attention callback borrows strided [1,H,N,D]
    Q/K/V on this stream and returns the same shape, dtype and device.
    GEMM tiling may change rounding relative to dense math.
    """
    if chunked_attention is not None:
        return chunked_video_block(
            hidden,
            condition,
            inner=inner,
            ffn=ffn,
            stream=stream,
            chunked_ffn=chunked_ffn,
            ffn_chunk=ffn_chunk,
            phase=phase,
            chunked_attention=chunked_attention,
            token_chunk=token_chunk,
        )
    condition.validate(hidden, inner)
    if min(ffn_chunk, inner, ffn) < 1:
        raise ValueError("positive projection widths and chunk required")
    n, h = hidden.shape
    phase("norm1")
    x = hidden.contiguous().clone()
    inputs = condition.normalized(x, 0)
    projected = x.new_empty((n, 3 * inner))
    weights: dict[str, Tensor] = {}
    phase("qkv")

    def consume(name: str, start: int, w: Tensor) -> None:
        nonlocal inputs, projected
        stop = start + len(w)
        if name in ("fc1", "fc2"):
            if name not in weights:
                weights[name] = x.new_empty((2 * ffn, h) if name == "fc1" else (h, ffn))
            weights[name][start:stop].copy_(w)
            return
        torch.mm(inputs, w.T, out=projected[:, start:stop])
        if stop != projected.size(1):
            return
        inputs = x.new_empty(0)
        if name == "qkv":
            phase("attention")
            inputs = condition.attention(projected, attention_fn)
            projected = x.new_empty((n, h))
            phase("o")
        else:
            condition.residual(x, projected, 0)
            projected = x.new_empty(0)
            phase("ffn_load")

    stream(consume)
    phase("norm2")
    inputs = condition.normalized(x, 3)
    phase("ffn")
    update = chunked_ffn(inputs, weights["fc1"], weights["fc2"], ffn_chunk)
    condition.residual(x, update, 3)
    phase("end")
    return x


@contextmanager
def _dma_stream(device: torch.device) -> Generator[torch.cuda.Stream, None, None]:
    stream = torch.cuda.Stream(device=device)
    failure = None
    try:
        yield stream
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            stream.synchronize()
        except BaseException as cleanup:
            if failure is None:
                raise
            failure.add_note(f"CUDA projection DMA drain failed: {cleanup!r}")


def _download_chunks(
    banks: list[Tensor],
    chunk: int,
    weight: Tensor,
    produce: Callable[[Tensor, int, int], list[Tensor]],
) -> None:
    """Publish token-major chunks only after DMA, broadcasting optional head scales."""
    device = weight.device
    compute = torch.cuda.current_stream(device)
    compute_done = [torch.cuda.Event() for _ in range(2)]
    d2h_done = [torch.cuda.Event() for _ in range(2)]
    n = len(banks[0])
    pinned: list[Tensor] = []

    def publish(start: int, slot: int) -> None:
        d2h_done[slot].synchronize()
        for bank, pair in zip(banks, pinned, strict=True):
            target = bank[start : start + chunk]
            target.copy_(pair[slot, : len(target)])

    with _dma_stream(device) as d2h:
        for i, start in enumerate(range(0, n, chunk)):
            slot = i % 2
            sources = produce(weight, start, min(n, start + chunk))
            compute_done[slot].record(compute)
            if not pinned:
                pinned = [
                    torch.empty(
                        (2, *src.shape), dtype=src.dtype, device="cpu", pin_memory=True
                    )
                    for src in sources
                ]
            with torch.cuda.stream(d2h):
                d2h.wait_event(compute_done[slot])
                for src, pair in zip(sources, pinned, strict=True):
                    src.record_stream(d2h)
                    pair[slot, : len(src)].copy_(src, non_blocking=True)
                d2h_done[slot].record(d2h)
            del sources, src
            # Publish the previous slot while this slot is in flight.
            if i:
                publish(start - chunk, 1 - slot)
        publish(start, slot)


def _upload_chunks(
    attended: Tensor,
    chunk: int,
    device: torch.device,
    consume: Callable[[Tensor, int, int], None],
) -> None:
    """Host reuse waits for H2D, device reuse waits for the caller's projection."""
    tokens = attended[0].transpose(0, 1)
    n, heads, width = tokens.shape
    shape = (2, min(chunk, n), heads, width)
    pinned = torch.empty(shape, dtype=tokens.dtype, device="cpu", pin_memory=True)
    gpu = torch.empty(shape, dtype=tokens.dtype, device=device)
    compute = torch.cuda.current_stream(device)
    ready = [torch.cuda.Event() for _ in range(2)]
    used = [torch.cuda.Event() for _ in range(2)]
    with _dma_stream(device) as copy:
        copy.wait_stream(compute)
        for i, start in enumerate(range(0, n, chunk)):
            slot = i % 2
            count = min(n - start, chunk)
            host = pinned[slot, :count]
            rows = gpu[slot, :count]
            if i >= 2:
                ready[slot].synchronize()
                copy.wait_event(used[slot])
            host.copy_(tokens[start : start + count])
            with torch.cuda.stream(copy):
                rows.copy_(host, non_blocking=True)
                ready[slot].record(copy)
            compute.wait_event(ready[slot])
            consume(rows.view(count, -1), start, start + count)
            used[slot].record(compute)


@torch.inference_mode()
def chunked_video_block(
    hidden: Tensor,
    condition: VideoCondition | RefinerCondition,
    *,
    inner: int,
    ffn: int,
    stream: Callable[[TileConsumer], None],
    chunked_ffn: Callable[[Tensor, Tensor, Tensor, int], Tensor],
    ffn_chunk: int,
    phase: Phase,
    chunked_attention: AttentionFn,
    token_chunk: int,
    projection: Callable[[Tensor, Tensor, str], Tensor] | None = None,
    cached_ffn: Callable[[], tuple[Tensor, Tensor]] | None = None,
    project_normalized: Callable[[Tensor, int, int, int, Tensor, str], Tensor]
    | None = None,
    project_residual: Callable[[Tensor, Tensor, Tensor, int, int, int, str], None]
    | None = None,
    resident_bytes: int = 0,
    resident_max_heads: int | None = None,
    grouped_projection: GroupedProjection | None = None,
    fused_ffn_residual: Callable[[Tensor, Tensor, Tensor, int, int], None]
    | None = None,
) -> Tensor:
    """Return a fresh contiguous residual with the input shape, dtype and device.

    Assemble one attention matrix at a time on the caller's current stream.
    CUDA double buffers publish pageable token-major [1,heads,N,D] CPU banks to
    chunked_attention, which returns a ready CPU tensor of like shape and dtype.
    With admitted grouped projection, the residual, coded input and BF16
    attention result span N on device instead. Group allocation failure retries
    with staged banks before any residual update. Chunked GEMMs may round differently.
    """
    condition.validate(hidden, inner)
    if min(token_chunk, ffn_chunk, inner, ffn) < 1:
        raise ValueError("positive projection widths and chunks required")
    n, h = hidden.shape
    d = condition.q_norm.numel()
    shapes = {
        "qkv": (3 * inner, h),
        "o": (h, inner),
        "fc1": (2 * ffn, h),
        "fc2": (h, ffn),
    }
    phase("norm1")
    x = hidden.clone(memory_format=torch.contiguous_format)
    weights: dict[str, Tensor] = {}
    attended: Tensor | None = None

    def project(rows: Tensor, weight: Tensor, name: str) -> Tensor:
        if projection is None:
            return torch.mm(rows, weight.T)
        return projection(rows, weight, name)

    def attend_from(weight: Tensor) -> Tensor:
        attention_started = False
        if (
            resident_bytes > 0
            and grouped_projection is not None
            and isinstance(chunked_attention, ResidentAttention)
            and isinstance(condition, VideoCondition)
            and weight.dtype == torch.int8
            and x.dtype == torch.bfloat16
        ):
            available = _resident_available(x.device, resident_bytes)
            # Uncapped observers consume the original five positional arguments.
            if resident_max_heads is None:
                group = resident_head_group(n, h, inner, d, available)
            else:
                group = resident_head_group(
                    n, h, inner, d, available, max_heads=resident_max_heads
                )
            if group:
                try:
                    project_group = grouped_projection(x, weight, inner)
                except torch.OutOfMemoryError as error:
                    clear_frames(error.__traceback__)
                else:
                    phase("attention")
                    attention_started = True
                    prepare = chunked_attention.prepare_group
                    try:
                        result = _attend_groups(
                            x,
                            condition,
                            inner,
                            group,
                            project_group,
                            prepare(x.device) if prepare else chunked_attention.group,
                        )
                    except torch.OutOfMemoryError as error:
                        # Only private group output has changed. Drop coded rows
                        # and partial groups before allocating the staged path.
                        del project_group
                        clear_frames(error.__traceback__)
                    else:
                        if chunked_attention.completed is not None:
                            chunked_attention.completed(group)
                        return result

        def bank(dtype: torch.dtype) -> Tensor:
            return torch.empty(
                (n, 1, inner // d, d), dtype=dtype, device="cpu"
            ).permute(1, 2, 0, 3)

        codec = (
            chunked_attention
            if isinstance(chunked_attention, CompressedAttention)
            else None
        )
        kv_dtype = x.dtype if codec is None else codec.storage_dtype
        q, k, v = bank(x.dtype), bank(kv_dtype), bank(kv_dtype)
        scales = None
        if codec is not None:
            scales = torch.empty(
                (2, 1, inner // d, n, 1), dtype=torch.float32, device="cpu"
            )
        if x.is_cuda:
            banks = [bank[0].transpose(0, 1) for bank in (q, k, v)]
            if scales is not None:
                banks.extend(scale[0].transpose(0, 1) for scale in scales)

            def produce(weight: Tensor, start: int, stop: int) -> list[Tensor]:
                if project_normalized is not None:
                    qkv = project_normalized(x, 0, start, stop, weight, "qkv")
                else:
                    rows = condition.normalized_slice(x, 0, start, stop)
                    qkv = project(rows, weight, "qkv")
                query, key, value = condition.apply_qk_norm_rope(qkv, start, stop)
                if codec is None:
                    return [t.contiguous() for t in (query, key, value)]
                keys, ks = codec.encode(key.transpose(0, 1).unsqueeze(0))
                values, vs = codec.encode(value.transpose(0, 1).unsqueeze(0))
                return [
                    query.contiguous(),
                    *[
                        t[0].transpose(0, 1).contiguous()
                        for t in (keys, values, ks, vs)
                    ],
                ]

            _download_chunks(banks, token_chunk, weight, produce)
        else:
            for start in range(0, n, token_chunk):
                stop = min(n, start + token_chunk)
                if project_normalized is not None:
                    qkv = project_normalized(x, 0, start, stop, weight, "qkv")
                else:
                    rows = condition.normalized_slice(x, 0, start, stop)
                    qkv = project(rows, weight, "qkv")
                    del rows
                query, key, value = condition.apply_qk_norm_rope(qkv, start, stop)
                q[0, :, start:stop].copy_(query.transpose(0, 1))
                for index, (dst, src) in enumerate(((k, key), (v, value))):
                    tile = src.transpose(0, 1).unsqueeze(0)
                    if codec is not None and scales is not None:
                        tile, scale = codec.encode(tile)
                        # Repeat only the small head scales so KV tiles may cross chunk boundaries.
                        scales[index, :, :, start:stop].copy_(scale.cpu())
                    dst[:, :, start:stop].copy_(tile)
                del src, tile, query, key, value, qkv
        del weight
        if not attention_started:
            phase("attention")
        if codec is not None and scales is not None:
            return codec.attend(q, k, v, scales[0], scales[1])
        return chunked_attention(q, k, v)

    def consume(name: str, start: int, tile: Tensor) -> None:
        nonlocal attended
        stop = start + len(tile)
        if name in ("fc1", "fc2"):
            if name not in weights:
                weights[name] = tile.new_empty(shapes[name])
            weights[name][start:stop].copy_(tile)
            return
        if start == 0 and stop == shapes[name][0] and name not in weights:
            weight = tile
        else:
            if name not in weights:
                weights[name] = tile.new_empty(shapes[name])
            weights[name][start:stop].copy_(tile)
            if stop != shapes[name][0]:
                return
            weight = weights.pop(name)
        if name == "qkv":
            attended = attend_from(weight)
            phase("o")
        elif name == "o":
            assert attended is not None
            if x.is_cuda and not attended.is_cuda:

                def apply_output(rows: Tensor, a: int, b: int) -> None:
                    if project_residual is not None:
                        project_residual(x, rows, weight, 0, a, b, name)
                    else:
                        condition.residual_slice(
                            x, project(rows, weight, name), 0, a, b
                        )

                _upload_chunks(attended, token_chunk, x.device, apply_output)
            else:
                for a in range(0, n, token_chunk):
                    b = min(n, a + token_chunk)
                    rows = (
                        attended[0, :, a:b]
                        .transpose(0, 1)
                        .reshape(-1, inner)
                        .to(x.device)
                    )
                    if project_residual is not None:
                        project_residual(x, rows, weight, 0, a, b, name)
                    else:
                        condition.residual_slice(
                            x, project(rows, weight, name), 0, a, b
                        )
                    del rows
            del weight
            attended = None
            phase("ffn_load")

    phase("qkv")
    stream(consume)
    if cached_ffn is not None:
        weights["fc1"], weights["fc2"] = cached_ffn()
    phase("norm2")
    phase("ffn")
    for start in range(0, n, ffn_chunk):
        stop = min(n, start + ffn_chunk)
        if fused_ffn_residual is not None:
            fused_ffn_residual(x, weights["fc1"], weights["fc2"], start, stop)
        else:
            rows = condition.normalized_slice(x, 3, start, stop)
            update = chunked_ffn(rows, weights["fc1"], weights["fc2"], ffn_chunk)
            condition.residual_slice(x, update, 3, start, stop)
            del rows, update
    phase("end")
    return x
