"""Inference arithmetic for the Comfy-Org pruned H3 Image weight layout."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

type ProjectionLoras = Mapping[str, Sequence[tuple[Tensor, Tensor, float]]]


class Int8LinearFn(Protocol):
    """Callable contract for pre-rotated symmetric INT8 linear projections."""

    def __call__(
        self,
        x: Tensor,
        weight: Tensor,
        weight_scale: Tensor,
        *,
        convrot_groupsize: int = 0,
    ) -> Tensor: ...


class QuantizeActivationFn[CodedT](Protocol):
    """Callable contract for row-wise INT8 activation quantization."""

    def __call__(
        self,
        x: Tensor,
        *,
        convrot_groupsize: int = 0,
        out_codes: Tensor | None = None,
        out_scales: Tensor | None = None,
    ) -> CodedT: ...


class QuantizeRmsNormAdaLNFn[CodedT](Protocol):
    """Callable contract for fused RMSNorm + AdaLN + ConvRot + INT8 quantization."""

    def __call__(
        self,
        x: Tensor,
        *,
        scale: Tensor | None = None,
        shift: Tensor | None = None,
        norm_weight: Tensor | None = None,
        eps: float = 1e-6,
        convrot_groupsize: int = 0,
        out_codes: Tensor | None = None,
        out_scales: Tensor | None = None,
    ) -> CodedT: ...


class MultiplyCodedFn[CodedT](Protocol):
    """Callable contract for INT8 GEMM on pre-coded activations."""

    def __call__(
        self,
        coded: CodedT,
        weight: Tensor,
        weight_scale: Tensor,
        *,
        convrot_groupsize: int = 0,
    ) -> Tensor: ...


class MultiplyCodedResidualGateFn[CodedT](Protocol):
    """Callable contract for fused INT8 GEMM with residual-gate epilogue."""

    def __call__(
        self,
        coded: CodedT,
        weight: Tensor,
        weight_scale: Tensor,
        residual: Tensor,
        gate: Tensor,
        *,
        convrot_groupsize: int = 0,
        out: Tensor | None = None,
    ) -> Tensor: ...


class MultiplyCodedSwiGLUFn[CodedT](Protocol):
    """Callable contract for fused INT8 FC1 dual-GEMM with SwiGLU epilogue."""

    def __call__(
        self,
        coded: CodedT,
        fc1_weight: Tensor,
        fc1_scale: Tensor,
        *,
        convrot_groupsize: int = 0,
    ) -> Tensor: ...


@dataclass(frozen=True)
class Int8BlockOps[CodedT]:
    """Optional INT8 op bundle injected by workflows without module->ops imports."""

    linear: Int8LinearFn
    quantize_activation: QuantizeActivationFn[CodedT]
    multiply_coded: MultiplyCodedFn[CodedT]
    quantize_rmsnorm_adaln: QuantizeRmsNormAdaLNFn[CodedT]
    multiply_coded_residual_gate: MultiplyCodedResidualGateFn[CodedT]
    multiply_coded_swiglu: MultiplyCodedSwiGLUFn[CodedT] | None = None


def _flat_weight_scale(scale: Tensor) -> Tensor:
    return scale.reshape(-1) if scale.ndim > 1 else scale


def _has_active_lora(loras: ProjectionLoras | None, key: str) -> bool:
    if loras is None:
        return False
    layers = loras.get(key)
    return bool(layers) and any(scale != 0 for _, _, scale in layers)


def _slice_workspace(
    workspace: tuple[Tensor, Tensor] | None, rows: int, width: int
) -> tuple[Tensor | None, Tensor | None]:
    """Return contiguous `[rows, width]` INT8 and `[rows]` FP32 views of workspace."""
    if workspace is None:
        return None, None
    codes_buf, scales_buf = workspace
    needed = rows * width
    if codes_buf.numel() < needed or scales_buf.numel() < rows:
        raise ValueError(
            f"INT8 activation workspace too small for ({rows}, {width}): "
            f"codes has {codes_buf.numel()} elements, scales has {scales_buf.numel()}"
        )
    if not codes_buf.is_contiguous() or not scales_buf.is_contiguous():
        raise ValueError("INT8 activation workspace buffers must be contiguous")
    return (
        codes_buf.view(-1).narrow(0, 0, needed).view(rows, width),
        scales_buf.view(-1).narrow(0, 0, rows),
    )


def _project(
    weights: Mapping[str, Tensor],
    name: str,
    x: Tensor,
    *,
    int8_linear_fn: Int8LinearFn | None = None,
    convrot_groupsizes: Mapping[str, int] | None = None,
) -> Tensor:
    """Apply a BF16 or INT8 linear projection without dequantizing INT8 weights."""
    weight = weights[f"{name}.weight"]
    if weight.dtype == torch.int8:
        if int8_linear_fn is None:
            raise ValueError(
                f"Projection {name} has INT8 weights without int8_linear_fn"
            )
        groupsize = 0 if convrot_groupsizes is None else convrot_groupsizes.get(name, 0)
        scale = _flat_weight_scale(weights[f"{name}.weight_scale"])
        return int8_linear_fn(
            x,
            weight,
            scale,
            convrot_groupsize=groupsize,
        )
    return F.linear(x, weight)


def _residual(
    out: Tensor, x: Tensor, layers: Sequence[tuple[Tensor, Tensor, float]]
) -> Tensor:
    """Update fresh projection storage on the caller's stream, without mutating weights.

    Factors match input dtype/device. Strided rows are supported; scratch is
    [rows, rank] plus [rows, output]. Completion follows PyTorch stream semantics.
    Residual evaluation can round differently from a dense merged BF16 weight.
    """
    for down, up, scale in layers:
        if scale:
            out.add_(F.linear(F.linear(x, down), up), alpha=scale)
    return out


def rotation_table(positions: Tensor, frequencies: Tensor) -> Tensor:
    angles = (positions.float().unsqueeze(-1) * frequencies).flatten(1)
    cosine, sine = angles.cos(), angles.sin()
    return (
        torch.stack((cosine, -sine, sine, cosine), dim=-1)
        .reshape(1, len(positions), 1, angles.shape[-1], 2, 2)
        .to(torch.bfloat16)
    )


def curve_projection(weights: Mapping[str, Tensor], time: Tensor) -> Tensor:
    # The released matrix and bias retain their storage types in the slot.
    return F.linear(
        time.float(),
        weights["adaln_proj.linear.weight"].float(),
        weights["adaln_proj.linear.bias"].float(),
    )


def _attend_qkv(
    weights: Mapping[str, Tensor],
    qkv: Tensor,
    rows: int,
    rotation: Tensor | None,
    int8_attention: bool,
    eps: float,
    attention_fn: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None,
) -> Tensor:
    head_dim = weights["attn.q_norm.weight"].numel()
    query, key, value = (t.reshape(1, rows, -1, head_dim) for t in qkv.chunk(3, dim=-1))
    if rotation is None:
        query = F.rms_norm(query, (head_dim,), weights["attn.q_norm.weight"], eps)
        key = F.rms_norm(key, (head_dim,), weights["attn.k_norm.weight"], eps)
    else:
        import comfy_kitchen

        comfy_kitchen.rms_rope_split_half_(
            query,
            key,
            rotation,
            weights["attn.q_norm.weight"],
            weights["attn.k_norm.weight"],
            eps,
            rotation.size(-3) * 2,
        )
    query, key, value = (t.transpose(1, 2) for t in (query, key, value))
    if attention_fn is not None:
        attended = attention_fn(query, key, value)
    elif int8_attention:
        import comfy_kitchen

        attended = comfy_kitchen.int8_attention(query, key, value)
    else:
        attended = F.scaled_dot_product_attention(query, key, value)
    return attended.transpose(1, 2).reshape(rows, -1)


def _attention(
    weights: Mapping[str, Tensor],
    hidden: Tensor,
    rotation: Tensor | None,
    int8_attention: bool,
    eps: float,
    loras: ProjectionLoras | None = None,
    int8_linear_fn: Int8LinearFn | None = None,
    convrot_groupsizes: Mapping[str, int] | None = None,
) -> Tensor:
    qkv = _project(
        weights,
        "attn.qkv_proj",
        hidden,
        int8_linear_fn=int8_linear_fn,
        convrot_groupsizes=convrot_groupsizes,
    )
    if loras is not None:
        qkv = _residual(qkv, hidden, loras.get("qkv", ()))
    attended = _attend_qkv(weights, qkv, hidden.size(0), rotation, int8_attention, eps)
    out = _project(
        weights,
        "attn.out_proj",
        attended,
        int8_linear_fn=int8_linear_fn,
        convrot_groupsizes=convrot_groupsizes,
    )
    return out if loras is None else _residual(out, attended, loras.get("out", ()))


def _feed_forward(
    weights: Mapping[str, Tensor],
    hidden: Tensor,
    loras: ProjectionLoras | None = None,
    int8_linear_fn: Int8LinearFn | None = None,
    convrot_groupsizes: Mapping[str, int] | None = None,
) -> Tensor:
    projected = _project(
        weights,
        "mlp.fc1",
        hidden,
        int8_linear_fn=int8_linear_fn,
        convrot_groupsizes=convrot_groupsizes,
    )
    if loras is not None:
        projected = _residual(projected, hidden, loras.get("fc1", ()))
    gate, up = projected.chunk(2, dim=-1)
    activated = F.silu(gate) * up
    out = _project(
        weights,
        "mlp.fc2",
        activated,
        int8_linear_fn=int8_linear_fn,
        convrot_groupsizes=convrot_groupsizes,
    )
    return out if loras is None else _residual(out, activated, loras.get("fc2", ()))


def refine_text(
    weights: Mapping[str, Tensor],
    hidden: Tensor,
    eps: float,
    loras: ProjectionLoras | None = None,
) -> Tensor:
    width = (hidden.size(-1),)
    hidden = (
        _attention(
            weights,
            F.rms_norm(hidden, width, weights["norm1.weight"], eps),
            None,
            False,
            eps,
            loras,
        )
        + hidden
    )
    return (
        _feed_forward(
            weights, F.rms_norm(hidden, width, weights["norm2.weight"], eps), loras
        )
        + hidden
    )


def image_bf16_block[CodedT](
    weights: Mapping[str, Tensor],
    hidden: Tensor,
    time: Tensor,
    tags: Tensor,
    rotation: Tensor | None,
    *,
    int8_attention: bool,
    eps: float,
    loras: ProjectionLoras | None = None,
    int8_linear_fn: Int8LinearFn | None = None,
    int8_ops: Int8BlockOps[CodedT] | None = None,
    int8_workspace: tuple[Tensor, Tensor] | None = None,
    convrot_groupsizes: Mapping[str, int] | None = None,
    attention_fn: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None,
) -> Tensor:
    """Transform packed BF16 rows. Tags select timestep × modality in FP32 AdaLN.

    Optional attention receives normalized, rotated [B,H,N,D] views and returns
    the same layout, dtype and device, overriding the dense backend.
    The caller owns the current device stream and keeps weights alive through
    completion. The input residual is read-only. Q/K rotation only mutates fresh
    QKV projection storage. When ``int8_ops`` is provided and a projection has
    ``dtype == torch.int8`` with no active LoRA hook, ``attn.qkv_proj`` and
    ``mlp.fc1`` fuse RMSNorm + AdaLN + ConvRot + INT8 quantization (Stage J1),
    ``mlp.fc1`` fuses dual-GEMM + SwiGLU (Stage J3) when
    ``multiply_coded_swiglu`` is provided, while ``attn.out_proj`` and
    ``mlp.fc2`` fuse the residual-gate epilogue (Stage J2), reusing
    ``int8_workspace`` sequentially across projections on the current stream. Otherwise projections dispatch via ``int8_linear_fn``
    (or ``int8_ops.linear``) or BF16 ``F.linear``. Each output has the input
    shape, device and dtype.
    """
    rows, width = hidden.shape
    modulation = curve_projection(weights, time).reshape(-1, 6 * width)
    shift, scale, gate, ff_shift, ff_scale, ff_gate = modulation.to(hidden.dtype).chunk(
        6, dim=1
    )
    effective_linear_fn = (
        int8_linear_fn
        if int8_linear_fn is not None
        else (int8_ops.linear if int8_ops is not None else None)
    )

    def modulate(
        residual: Tensor, norm: Tensor, offset: Tensor, gain: Tensor
    ) -> Tensor:
        normalized = F.rms_norm(residual, (width,), norm, eps)
        return normalized.mul_(1 + gain.index_select(0, tags)).add_(
            offset.index_select(0, tags)
        )

    def groupsize_for(name: str) -> int:
        return 0 if convrot_groupsizes is None else convrot_groupsizes.get(name, 0)

    # Attention QKV projection (Stage J1 fused when INT8 without active LoRA).
    qkv_weight = weights["attn.qkv_proj.weight"]
    if (
        int8_ops is not None
        and qkv_weight.dtype == torch.int8
        and not _has_active_lora(loras, "qkv")
    ):
        groupsize = groupsize_for("attn.qkv_proj")
        out_codes, out_scales = _slice_workspace(int8_workspace, rows, width)
        coded = int8_ops.quantize_rmsnorm_adaln(
            hidden,
            scale=scale.index_select(0, tags),
            shift=shift.index_select(0, tags),
            norm_weight=weights["norm1.weight"],
            eps=eps,
            convrot_groupsize=groupsize,
            out_codes=out_codes,
            out_scales=out_scales,
        )
        qkv = int8_ops.multiply_coded(
            coded,
            qkv_weight,
            _flat_weight_scale(weights["attn.qkv_proj.weight_scale"]),
            convrot_groupsize=groupsize,
        )
    else:
        normalized = modulate(hidden, weights["norm1.weight"], shift, scale)
        qkv = _project(
            weights,
            "attn.qkv_proj",
            normalized,
            int8_linear_fn=effective_linear_fn,
            convrot_groupsizes=convrot_groupsizes,
        )
        if loras is not None:
            qkv = _residual(qkv, normalized, loras.get("qkv", ()))

    attended = _attend_qkv(
        weights, qkv, rows, rotation, int8_attention, eps, attention_fn
    )

    # Attention output projection + residual gate (Stage J2 fused when INT8 without active LoRA).
    out_weight = weights["attn.out_proj.weight"]
    if (
        int8_ops is not None
        and out_weight.dtype == torch.int8
        and not _has_active_lora(loras, "out")
    ):
        groupsize = groupsize_for("attn.out_proj")
        out_codes, out_scales = _slice_workspace(
            int8_workspace, rows, attended.size(-1)
        )
        coded = int8_ops.quantize_activation(
            attended,
            convrot_groupsize=groupsize,
            out_codes=out_codes,
            out_scales=out_scales,
        )
        # Keep caller-owned `hidden` read-only by writing the fused residual into a new buffer.
        residual = int8_ops.multiply_coded_residual_gate(
            coded,
            out_weight,
            _flat_weight_scale(weights["attn.out_proj.weight_scale"]),
            residual=hidden,
            gate=gate.index_select(0, tags),
            convrot_groupsize=groupsize,
            out=None,
        )
    else:
        attn_out = _project(
            weights,
            "attn.out_proj",
            attended,
            int8_linear_fn=effective_linear_fn,
            convrot_groupsizes=convrot_groupsizes,
        )
        if loras is not None:
            attn_out = _residual(attn_out, attended, loras.get("out", ()))
        residual = torch.addcmul(hidden, attn_out, gate.index_select(0, tags))

    # FFN fc1 projection + SwiGLU (Stage J1 + J3 fused when INT8 without active LoRA).
    fc1_weight = weights["mlp.fc1.weight"]
    if (
        int8_ops is not None
        and fc1_weight.dtype == torch.int8
        and not _has_active_lora(loras, "fc1")
    ):
        groupsize = groupsize_for("mlp.fc1")
        out_codes, out_scales = _slice_workspace(int8_workspace, rows, width)
        coded = int8_ops.quantize_rmsnorm_adaln(
            residual,
            scale=ff_scale.index_select(0, tags),
            shift=ff_shift.index_select(0, tags),
            norm_weight=weights["norm2.weight"],
            eps=eps,
            convrot_groupsize=groupsize,
            out_codes=out_codes,
            out_scales=out_scales,
        )
        if int8_ops.multiply_coded_swiglu is not None:
            activated = int8_ops.multiply_coded_swiglu(
                coded,
                fc1_weight,
                _flat_weight_scale(weights["mlp.fc1.weight_scale"]),
                convrot_groupsize=groupsize,
            )
        else:
            projected = int8_ops.multiply_coded(
                coded,
                fc1_weight,
                _flat_weight_scale(weights["mlp.fc1.weight_scale"]),
                convrot_groupsize=groupsize,
            )
            ff_gate_act, up = projected.chunk(2, dim=-1)
            activated = F.silu(ff_gate_act) * up
    else:
        normalized = modulate(residual, weights["norm2.weight"], ff_shift, ff_scale)
        projected = _project(
            weights,
            "mlp.fc1",
            normalized,
            int8_linear_fn=effective_linear_fn,
            convrot_groupsizes=convrot_groupsizes,
        )
        if loras is not None:
            projected = _residual(projected, normalized, loras.get("fc1", ()))
        ff_gate_act, up = projected.chunk(2, dim=-1)
        activated = F.silu(ff_gate_act) * up

    # FFN fc2 projection + in-place residual gate (Stage J2 fused when INT8 without active LoRA).
    fc2_weight = weights["mlp.fc2.weight"]
    if (
        int8_ops is not None
        and fc2_weight.dtype == torch.int8
        and not _has_active_lora(loras, "fc2")
    ):
        groupsize = groupsize_for("mlp.fc2")
        out_codes, out_scales = _slice_workspace(
            int8_workspace, rows, activated.size(-1)
        )
        coded = int8_ops.quantize_activation(
            activated,
            convrot_groupsize=groupsize,
            out_codes=out_codes,
            out_scales=out_scales,
        )
        return int8_ops.multiply_coded_residual_gate(
            coded,
            fc2_weight,
            _flat_weight_scale(weights["mlp.fc2.weight_scale"]),
            residual=residual,
            gate=ff_gate.index_select(0, tags),
            convrot_groupsize=groupsize,
            out=residual,
        )
    ffn_out = _project(
        weights,
        "mlp.fc2",
        activated,
        int8_linear_fn=effective_linear_fn,
        convrot_groupsizes=convrot_groupsizes,
    )
    if loras is not None:
        ffn_out = _residual(ffn_out, activated, loras.get("fc2", ()))
    return residual.addcmul_(ffn_out, ff_gate.index_select(0, tags))
