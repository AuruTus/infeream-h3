"""Experimental dense H3 attention with a shorter post-RoPE key/value sequence."""

import math

from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from infeream.module.denoisers.video_stream_block import AttentionFn
from infeream.workflows.h3_video.token_merge import TemporalMergePlan


def temporal_kv_attention(plan: TemporalMergePlan, *, correction: bool) -> AttentionFn:
    """Bind a target-video plan to the sampler's dense attention callback.

    Expects strided [1,H,N,D] floating Q,K,V after normalization and rotation,
    all on the plan's device. Returns SDPA's Q-shaped output in Q's dtype
    and device without mutating inputs. Only target pairs share a K/V mean.
    With log(2) bias, identical post-RoPE pairs reproduce dense attention up
    to rounding. Distinct keys generally change every query's update.

    The block owns two compact K/V tensors and up to two pair gathers at a
    time, plus optional linear bias and backend SDPA scratch. All producers
    and consumers run on the caller's current stream, with no host wait.
    """
    kept = plan.kept_orig_indices

    def compact(x: Tensor) -> Tensor:
        rows = x[0].transpose(0, 1)
        result = rows.index_select(0, kept)
        means = rows.index_select(0, plan.pair_even)
        means.lerp_(rows.index_select(0, plan.pair_odd), 0.5)
        result.index_copy_(0, plan.merged_indices, means)
        return result.transpose(0, 1)[None]

    def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if (
            q.ndim != 4
            or q.shape[0] != 1
            or q.shape != k.shape
            or q.shape != v.shape
            or q.shape[2] != len(kept) + plan.merged_pairs
        ):
            raise ValueError("Expected full H3 [1,H,N,D] tensors matching the plan")
        bias = None
        if correction:
            # Preserve an aligned row stride for memory-efficient CUDA SDPA.
            width = len(kept)
            bias = q.new_zeros((1, 1, 1, (width + 15) // 16 * 16))[..., :width]
            bias.index_fill_(-1, plan.merged_indices, math.log(2))
            if q.is_cuda:
                # Request-level Flash alone cannot take additive masks.
                # Keep quadratic math fallback disabled for long videos.
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    return scaled_dot_product_attention(
                        q, compact(k), compact(v), attn_mask=bias
                    )
        return scaled_dot_product_attention(q, compact(k), compact(v), attn_mask=bias)

    return attend
