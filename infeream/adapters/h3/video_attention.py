"""Bind an explicit attention policy to one H3 video sequence."""

from collections.abc import Callable
from functools import partial

import torch
from torch import Tensor

from infeream.module.denoisers.video_stream_block import (
    CompressedAttention,
    ResidentAttention,
)
from infeream.ops.stream_attention import (
    AttentionPolicy,
    build_per_head_block_mask,
    pack_3d_bricks,
    prepare_sparse_device_group,
    quantize_fp8_kv,
    sparse_device_group,
    sparse_stream_kv_attention,
    stream_kv_attention,
    triton_sparse_flash_attn_lse,
    unpack_3d_bricks,
)

__all__ = [
    "AttentionPolicy",
    "build_video_attention_fn",
    "build_video_chunked_attention_fn",
]


def build_video_chunked_attention_fn(
    policy: AttentionPolicy,
    *,
    device: str | torch.device,
    grid: tuple[int, int, int] | None = None,
    prefix_tokens: int = 0,
    copy_stream: torch.cuda.Stream | None = None,
) -> Callable[[Tensor, Tensor, Tensor], Tensor] | None:
    """Attend directly over token-major CPU banks and return a CPU result."""
    if policy.mode not in ("stream_kv", "sparse_stream_kv"):
        return None
    if policy.mode == "sparse_stream_kv" and grid is None:
        raise ValueError("sparse_stream_kv requires a video grid")

    def stream(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        ks: Tensor | None = None,
        vs: Tensor | None = None,
    ) -> Tensor:
        attend = stream_kv_attention
        if policy.mode == "sparse_stream_kv":
            assert grid is not None
            attend = partial(
                sparse_stream_kv_attention,
                grid=grid,
                copy_stream=copy_stream,
                prefix_tokens=prefix_tokens,
                brick=policy.brick,
                keep_ratio=policy.keep_ratio,
                block_size=policy.block_size,
            )
        return attend(
            q,
            k,
            v,
            q_block=policy.q_block,
            kv_block=policy.kv_block,
            device=device,
            k_scale=ks,
            v_scale=vs,
        )

    if policy.kv_dtype == "fp8":
        return CompressedAttention(torch.float8_e4m3fn, quantize_fp8_kv, stream)
    if policy.mode == "sparse_stream_kv" and grid is not None:
        return ResidentAttention(
            stream,
            partial(
                sparse_device_group,
                grid=grid,
                prefix_tokens=prefix_tokens,
                policy=policy,
            ),
            prepare_group=partial(
                prepare_sparse_device_group,
                grid=grid,
                prefix_tokens=prefix_tokens,
                policy=policy,
            ),
        )
    return stream


def build_video_attention_fn(
    policy: AttentionPolicy, *, grid: tuple[int, int, int], prefix_tokens: int
) -> Callable[[Tensor, Tensor, Tensor], Tensor] | None:
    """Accept [B,H,T,D] views. None leaves the block's SDPA dispatch intact."""
    if policy.mode == "dense":
        return None

    if policy.mode in ("stream_kv", "sparse_stream_kv"):

        def stream(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
            # Copy before making contiguous to avoid full-size CUDA temporaries.
            attend = build_video_chunked_attention_fn(
                policy, device=q.device, grid=grid, prefix_tokens=prefix_tokens
            )
            assert attend is not None
            if policy.mode == "sparse_stream_kv":
                return attend(q.cpu(), k.cpu(), v.cpu()).to(q.device)
            return attend(q, k.cpu().contiguous(), v.cpu().contiguous())

        return stream

    def sparse(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        qp, kp, vp = (
            pack_3d_bricks(x, grid, policy.brick, prefix_tokens) for x in (q, k, v)
        )
        mask = build_per_head_block_mask(
            qp,
            kp,
            policy.keep_ratio,
            block_size=policy.block_size,
            prefix_tokens=prefix_tokens,
        )
        out, _ = triton_sparse_flash_attn_lse(qp, kp, vp, mask, policy.block_size)
        return unpack_3d_bricks(out, grid, policy.brick, prefix_tokens)

    return sparse
