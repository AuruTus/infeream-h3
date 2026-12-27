"""Connect the audiovisual tensor block to the ordered file-backed ring."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import torch
from torch import Tensor

from infeream.adapters.h3.video_checkpoint import (
    VideoCheckpointIndex,
    VideoProjectionRange,
)
from infeream.adapters.lora import LoraLayer, add_lora_residual
from infeream.module.denoisers.video_stream_block import (
    AttentionFn,
    Phase,
    RefinerCondition,
    ResidentAttention,
    TileConsumer,
    VideoCondition,
    VideoRotationTable,
    _FusedRope,
    chunked_video_block,
    streamed_video_block,
)
from infeream.quant.int8 import (
    CodedActivation,
    multiply_coded,
    multiply_coded_residual_gate,
    multiply_coded_swiglu,
    quantize_activation,
    quantize_rmsnorm_adaln,
    swiglu_quantize_int8,
)
from infeream.runtime.streaming.ring import (
    SubBlockStreamPipeline,
    SubBlockTilePlan,
    WeightTileSpec,
    _chunk_linear,
    _supports_scaled_mm,
    chunked_swiglu_ffn,
    clear_borrowed_frames,
    dequantize_fp8_weight,
)

type BlockLoras = Mapping[str, tuple[LoraLayer, ...]]


def cached_conditioning_specs(
    checkpoint: VideoCheckpointIndex,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Storage after the sampler's load-time casts, shared with admission."""
    adaln = (
        torch.float32
        if checkpoint.native and "adaln_t_table" in checkpoint.boundaries
        else checkpoint.dtype
    )
    return {
        name: (checkpoint.block[name][0], dtype)
        for name, dtype in (
            ("adaln_proj.linear.weight", adaln),
            ("adaln_proj.linear.bias", adaln),
            ("norm1.weight", checkpoint.dtype),
            ("norm2.weight", checkpoint.dtype),
            ("attn.q_norm.weight", checkpoint.dtype),
            ("attn.k_norm.weight", checkpoint.dtype),
        )
    }


@dataclass(frozen=True)
class CachedBlockWeights:
    """Sampler-owned storage, populated on the compute stream before ring reuse."""

    qkv: Tensor
    out: Tensor
    fc1: Tensor
    fc2: Tensor
    scales: Mapping[str, Tensor] = field(default_factory=dict)
    conditioning: dict[str, Tensor] = field(default_factory=dict)
    convrot: Mapping[str, int] = field(default_factory=dict)

    def matrix(self, name: str) -> Tensor:
        return {"qkv": self.qkv, "o": self.out, "fc1": self.fc1, "fc2": self.fc2}[name]


def _projection(
    weight: Tensor,
    name: str,
    scales: Mapping[str, Tensor] | None,
    dtype: torch.dtype,
    *,
    chunked: bool,
) -> Tensor:
    if weight.dtype not in (torch.int8, torch.float8_e4m3fn):
        return weight.to(dtype)
    if scales is None or name not in scales:
        raise ValueError(f"Missing weight_scale for {name}")
    if weight.dtype == torch.int8:
        return weight
    if name in ("qkv", "o") and not (
        chunked and _supports_scaled_mm(weight.device, dtype)
    ):
        return dequantize_fp8_weight(weight, scales[name], dtype)
    return weight


def _native_rotation() -> _FusedRope | None:
    try:
        from comfy_kitchen import rms_rope_split_half_
    except ImportError:
        return None
    return rms_rope_split_half_


def prepare_rotation_table(cos: Tensor, sin: Tensor) -> VideoRotationTable | None:
    """Pack only when the optional native backend can consume the table."""
    if not cos.is_cuda or _native_rotation() is None:
        return None
    try:
        return VideoRotationTable(cos, sin)
    except torch.OutOfMemoryError as error:
        # Packing is optional. Retry the original small spans on demand.
        clear_borrowed_frames(error)
        return None


def _bind_rotation(condition: VideoCondition) -> VideoCondition:
    """Keep the optional native backend outside the tensor-only block."""
    if condition.native and condition.cos.is_cuda and condition.fused_rope is None:
        fused = _native_rotation()
        if fused is not None:
            return replace(condition, fused_rope=fused)
    return condition


def run_cached_video_block(
    hidden: Tensor,
    condition: VideoCondition,
    cached: CachedBlockWeights,
    *,
    device: str,
    attention_fn: AttentionFn | None = None,
    chunked_attention: AttentionFn | None = None,
    token_chunk: int = 2048,
    resident_bytes: int = 0,
    resident_max_heads: int | None = None,
    loras: BlockLoras | None = None,
) -> Tensor:
    """Replay the original attention tiles and use the resident FFN pair directly.

    Host-cached attention tiles (pinned or pageable) are borrowed for one
    multiply. The FFN pair stays live across token chunks, within the usual
    assembled FFN allowance.
    """
    condition = _bind_rotation(condition)
    inner, ffn = cached.out.size(1), cached.fc2.size(1)
    plan = SubBlockTilePlan(hidden.size(-1), inner, ffn, cached.qkv.dtype)
    target = torch.device(device)
    scales = {
        k: v.to(target, non_blocking=v.is_pinned()) for k, v in cached.scales.items()
    }

    def stream(consume: TileConsumer) -> None:
        if chunked_attention is not None:
            for name in ("qkv", "o"):
                matrix = cached.matrix(name)
                can_whole = matrix.device == target or (
                    matrix.dtype != torch.float8_e4m3fn
                    or _supports_scaled_mm(target, hidden.dtype)
                )
                if can_whole:
                    source = (
                        matrix
                        if matrix.device == target
                        else matrix.to(target, non_blocking=matrix.is_pinned())
                    )
                    consume(
                        name,
                        0,
                        _projection(
                            source,
                            name,
                            scales,
                            hidden.dtype,
                            chunked=True,
                        ),
                    )
                else:
                    for tile in plan.tiles:
                        if tile.matrix != name:
                            continue
                        rows = matrix.narrow(0, tile.row_start, tile.rows)
                        consume(
                            name,
                            tile.row_start,
                            _projection(
                                rows.to(target, non_blocking=rows.is_pinned()),
                                name,
                                scales,
                                hidden.dtype,
                                chunked=True,
                            ),
                        )
            return

        for name in ("qkv", "o"):
            matrix = cached.matrix(name)
            if matrix.device == target and matrix.dtype == torch.int8:
                consume(
                    name,
                    0,
                    _projection(
                        matrix,
                        name,
                        scales,
                        hidden.dtype,
                        chunked=False,
                    ),
                )
                continue
            for tile in plan.tiles:
                if tile.matrix != name:
                    continue
                rows = matrix.narrow(0, tile.row_start, tile.rows)
                consume(
                    name,
                    tile.row_start,
                    _projection(
                        rows.to(target, non_blocking=rows.is_pinned()),
                        name,
                        scales,
                        hidden.dtype,
                        chunked=False,
                    ),
                )

    return _scaled_block(
        hidden,
        condition,
        inner,
        ffn,
        stream,
        scales,
        plan.tile_bytes // plan.dtype.itemsize,
        256,
        lambda name: None,
        loras,
        cached,
        resident_bytes=resident_bytes,
        resident_max_heads=resident_max_heads,
        convrot=cached.convrot,
        attention_fn=attention_fn,
        chunked_attention=chunked_attention,
        token_chunk=token_chunk,
    )


def run_video_block(
    hidden: Tensor,
    condition: VideoCondition | RefinerCondition,
    ring: SubBlockStreamPipeline,
    fd: int,
    *,
    base: int = 0,
    attention_fn: AttentionFn | None = None,
    chunked_attention: AttentionFn | None = None,
    token_chunk: int = 2048,
    resident_bytes: int = 0,
    resident_max_heads: int | None = None,
    loras: BlockLoras | None = None,
    capture: CachedBlockWeights | None = None,
    matrices: Mapping[str, VideoProjectionRange] | None = None,
    next_matrices: Mapping[str, VideoProjectionRange] | None = None,
    direct_capture: bool = False,
    release_qkv: bool = False,
    scales: Mapping[str, Tensor] | None = None,
    convrot: Mapping[str, int] | None = None,
    ffn_chunk: int = 256,
    mark: Callable[[int, str], None] | None = None,
    phase: Phase = lambda name: None,
) -> Tensor:
    """Read packed projections at absolute byte offset base in the caller's fd."""
    if isinstance(condition, VideoCondition):
        condition = _bind_rotation(condition)
    widths = {t.matrix: t.columns for t in ring.plan.tiles}
    if (matrices is None and hidden.dtype != ring.plan.dtype) or hidden.size(
        -1
    ) != widths["qkv"]:
        raise ValueError("hidden tensor does not match ring plan")

    def stream(consume: TileConsumer) -> None:
        host = None
        if (
            direct_capture
            and capture is not None
            and matrices is not None
            and capture.qkv.device.type == "cpu"
        ):
            host = {name: capture.matrix(name) for name in widths}

        # Only the split INT8 path already assembles a full QKV matrix.
        # Fill exactly that storage here, then pass it as one owned matrix.
        # Other paths retain the normal callback lifetime, including O.
        separate = (
            release_qkv
            and isinstance(condition, VideoCondition)
            and condition.native
            and hidden.dtype == torch.bfloat16
            and resident_bytes > 0
            and isinstance(chunked_attention, ResidentAttention)
            and matrices is not None
            and matrices["qkv"].dtype == torch.int8
            and matrices["qkv"].nbytes > ring.plan.tile_bytes
            and not loras
        )
        assembled: Tensor | None = None

        def attend() -> None:
            nonlocal assembled
            assert assembled is not None
            weight, assembled = assembled, None
            consume("qkv", 0, weight)

        def project(tile: WeightTileSpec, weight: Tensor) -> None:
            nonlocal assembled
            if capture is not None and host is None:
                # Blocking for pageable host destinations. Device copies precede
                # the ring's last-use event on this same compute stream.
                capture.matrix(tile.matrix).narrow(0, tile.row_start, tile.rows).copy_(
                    weight
                )
            weight = _projection(
                weight,
                tile.matrix,
                scales,
                hidden.dtype,
                chunked=chunked_attention is not None,
            )
            if separate and tile.matrix == "qkv":
                if assembled is None:
                    assembled = weight.new_empty((3 * widths["o"], widths["qkv"]))
                assembled.narrow(0, tile.row_start, tile.rows).copy_(weight)
                return
            consume(tile.matrix, tile.row_start, weight)

        if matrices is None:
            ring.run(fd, project, base=base, mark=mark)
        else:
            sources = {
                key: (value.offset, value.dtype) for key, value in matrices.items()
            }
            if next_matrices is None and host is None and not separate:
                ring.run(fd, project, base=base, mark=mark, matrices=sources)
            else:
                upcoming = (
                    {
                        key: (value.offset, value.dtype)
                        for key, value in next_matrices.items()
                    }
                    if next_matrices
                    else None
                )
                ring.run(
                    fd,
                    project,
                    base=base,
                    mark=mark,
                    matrices=sources,
                    next_matrices=upcoming,
                    host_capture=host,
                    after_qkv=attend if separate else None,
                )

    if scales or loras:
        return _scaled_block(
            hidden,
            condition,
            widths["o"],
            widths["fc2"],
            stream,
            scales or {},
            ring.plan.tile_bytes // ring.plan.dtype.itemsize,
            ffn_chunk,
            phase,
            loras,
            resident_bytes=resident_bytes,
            resident_max_heads=resident_max_heads,
            convrot=convrot,
            attention_fn=attention_fn,
            chunked_attention=chunked_attention,
            token_chunk=token_chunk,
        )
    return streamed_video_block(
        hidden,
        condition,
        inner=widths["o"],
        ffn=widths["fc2"],
        stream=stream,
        chunked_ffn=chunked_swiglu_ffn,
        ffn_chunk=ffn_chunk,
        phase=phase,
        attention_fn=attention_fn,
        chunked_attention=chunked_attention,
        token_chunk=token_chunk,
    )


def _has_active_lora(loras: BlockLoras | None, name: str) -> bool:
    if not loras:
        return False
    return bool(loras.get("out" if name == "o" else name))


def _quantize_normalized_slice(
    x: Tensor,
    condition: VideoCondition | RefinerCondition,
    stage: int,
    start: int,
    stop: int,
    convrot_groupsize: int,
) -> CodedActivation:
    """Fuse RMSNorm + AdaLN + ConvRot + INT8 quantization (Stage J1) on x[start:stop]."""
    gain = condition.norm1 if stage == 0 else condition.norm2
    if isinstance(condition, RefinerCondition):
        return quantize_rmsnorm_adaln(
            x[start:stop],
            norm_weight=gain,
            eps=1e-5,
            convrot_groupsize=convrot_groupsize,
        )
    overlapping = [
        (max(a, start), min(b, stop), row)
        for a, b, row in condition.segments
        if max(a, start) < min(b, stop)
    ]
    if len(overlapping) == 1:
        a, b, row = overlapping[0]
        mod = condition.modulation[row]
        return quantize_rmsnorm_adaln(
            x[a:b],
            scale=mod[stage + 1],
            shift=mod[stage],
            norm_weight=gain,
            eps=1e-5,
            convrot_groupsize=convrot_groupsize,
        )
    m = stop - start
    h = x.size(1)
    codes = torch.empty((m, h), dtype=torch.int8, device=x.device)
    q_scales = torch.empty(m, dtype=torch.float32, device=x.device)
    for a, b, row in overlapping:
        mod = condition.modulation[row]
        quantize_rmsnorm_adaln(
            x[a:b],
            scale=mod[stage + 1],
            shift=mod[stage],
            norm_weight=gain,
            eps=1e-5,
            convrot_groupsize=convrot_groupsize,
            out_codes=codes[a - start : b - start],
            out_scales=q_scales[a - start : b - start],
        )
    return CodedActivation(
        codes=codes,
        scales=q_scales,
        convrot_groupsize=convrot_groupsize,
        dtype=x.dtype,
    )


def _multiply_coded_residual_slice(
    coded: CodedActivation,
    weight: Tensor,
    weight_scale: Tensor,
    x: Tensor,
    condition: VideoCondition | RefinerCondition,
    stage: int,
    start: int,
    stop: int,
    col_start: int,
    col_stop: int,
    *,
    convrot_groupsize: int,
) -> None:
    """Fuse INT8 GEMM + gated residual update (Stage J2) in-place into x[start:stop, col_start:col_stop]."""
    if isinstance(condition, RefinerCondition):
        gate = torch.ones(col_stop - col_start, dtype=x.dtype, device=x.device)
        target = x[start:stop, col_start:col_stop]
        multiply_coded_residual_gate(
            coded,
            weight,
            weight_scale,
            residual=target,
            gate=gate,
            convrot_groupsize=convrot_groupsize,
            out=target,
        )
        return
    overlapping = [
        (max(a, start), min(b, stop), row)
        for a, b, row in condition.segments
        if max(a, start) < min(b, stop)
    ]
    if len(overlapping) == 1:
        a, b, row = overlapping[0]
        gate = condition.modulation[row, stage + 2, col_start:col_stop]
        target = x[a:b, col_start:col_stop]
        multiply_coded_residual_gate(
            coded,
            weight,
            weight_scale,
            residual=target,
            gate=gate,
            convrot_groupsize=convrot_groupsize,
            out=target,
        )
        return
    for a, b, row in overlapping:
        seg_coded = CodedActivation(
            codes=coded.codes[a - start : b - start],
            scales=coded.scales[a - start : b - start],
            convrot_groupsize=coded.convrot_groupsize,
            dtype=coded.dtype,
        )
        gate = condition.modulation[row, stage + 2, col_start:col_stop]
        target = x[a:b, col_start:col_stop]
        multiply_coded_residual_gate(
            seg_coded,
            weight,
            weight_scale,
            residual=target,
            gate=gate,
            convrot_groupsize=convrot_groupsize,
            out=target,
        )


@torch.inference_mode()
def _scaled_block(
    hidden: Tensor,
    condition: VideoCondition | RefinerCondition,
    inner: int,
    ffn: int,
    stream: Callable[[TileConsumer], None],
    scales: Mapping[str, Tensor],
    tile_elements: int,
    ffn_chunk: int,
    phase: Phase,
    loras: BlockLoras | None,
    cached: CachedBlockWeights | None = None,
    *,
    convrot: Mapping[str, int] | None = None,
    attention_fn: AttentionFn | None = None,
    chunked_attention: AttentionFn | None = None,
    token_chunk: int = 2048,
    resident_bytes: int = 0,
    resident_max_heads: int | None = None,
) -> Tensor:
    """Keep FFN storage in each tile's dtype until its token chunk is evaluated.

    Chunked attention assembles native FP8 tiles on supported devices. FFN copies belong to this
    invocation on the ring's compute stream, independent of the borrowed slots.
    """

    groups = convrot or {}

    def cached_pair() -> tuple[Tensor, Tensor]:
        assert cached is not None

        def load(matrix: Tensor) -> Tensor:
            dtype = (
                matrix.dtype
                if matrix.dtype in (torch.int8, torch.float8_e4m3fn)
                else hidden.dtype
            )
            if matrix.device == hidden.device and matrix.dtype == dtype:
                return matrix
            return matrix.to(
                device=hidden.device, dtype=dtype, non_blocking=matrix.is_pinned()
            )

        return load(cached.fc1), load(cached.fc2)

    def project(rows: Tensor, weight: Tensor, name: str) -> Tensor:
        if weight.dtype == torch.int8:
            group = groups.get(name, 0)
            coded = quantize_activation(rows, convrot_groupsize=group)
            result = multiply_coded(
                coded, weight, scales[name], convrot_groupsize=group
            )
        else:
            result = _chunk_linear(
                rows,
                weight,
                scales.get(name),
                tile_elements,
                use_scaled_mm=chunked_attention is not None,
            )
        if loras:
            add_lora_residual(
                result, rows, loras.get("out" if name == "o" else name, ())
            )
        return result

    def evaluate_ffn(inputs: Tensor, fc1: Tensor, fc2: Tensor, chunk: int) -> Tensor:
        if torch.int8 not in (fc1.dtype, fc2.dtype) and (
            not loras or ("fc1" not in loras and "fc2" not in loras)
        ):
            return chunked_swiglu_ffn(
                inputs,
                fc1,
                fc2,
                chunk,
                scales.get("fc1"),
                scales.get("fc2"),
                tile_elements=tile_elements,
                use_scaled_mm=chunked_attention is not None,
            )

        update = torch.empty_like(inputs)
        for start in range(0, len(inputs), chunk):
            span = slice(start, start + chunk)
            gate, up = project(inputs[span], fc1, "fc1").chunk(2, dim=-1)
            update[span] = project(torch.nn.functional.silu(gate) * up, fc2, "fc2")
            del gate, up
        return update

    def grouped_projection(
        residual: Tensor, weight: Tensor, width: int
    ) -> Callable[[int, int], Tensor]:
        # One full-width ConvRot and row scale per token across all groups.
        group = groups.get("qkv", 0)
        coded_rows = _quantize_normalized_slice(
            residual, condition, 0, 0, len(residual), group
        )
        scale = scales["qkv"]

        def project_group(start: int, stop: int) -> Tensor:
            size = stop - start
            output = residual.new_empty((len(residual), 3 * size))
            for part in range(3):
                span = slice(part * width + start, part * width + stop)
                multiply_coded(
                    coded_rows,
                    weight[span],
                    scale[span] if scale.numel() > 1 else scale,
                    convrot_groupsize=group,
                    out=output[:, part * size : (part + 1) * size],
                )
            return output

        return project_group

    def project_normalized(
        residual: Tensor, stage: int, start: int, stop: int, weight: Tensor, name: str
    ) -> Tensor:
        if weight.dtype == torch.int8 and not _has_active_lora(loras, name):
            group = groups.get(name, 0)
            coded_rows = _quantize_normalized_slice(
                residual, condition, stage, start, stop, group
            )
            return multiply_coded(
                coded_rows, weight, scales[name], convrot_groupsize=group
            )
        rows = condition.normalized_slice(residual, stage, start, stop)
        return project(rows, weight, name)

    def project_residual(
        residual: Tensor,
        rows: Tensor,
        weight: Tensor,
        stage: int,
        start: int,
        stop: int,
        name: str,
    ) -> None:
        if weight.dtype == torch.int8 and not _has_active_lora(loras, name):
            group = groups.get(name, 0)
            coded_rows = quantize_activation(rows, convrot_groupsize=group)
            _multiply_coded_residual_slice(
                coded_rows,
                weight,
                scales[name],
                residual,
                condition,
                stage,
                start,
                stop,
                0,
                residual.size(1),
                convrot_groupsize=group,
            )
            return
        condition.residual_slice(
            residual, project(rows, weight, name), stage, start, stop
        )

    def apply_ffn_residual(
        residual: Tensor, fc1: Tensor, fc2: Tensor, start: int, stop: int
    ) -> None:
        if torch.int8 not in (fc1.dtype, fc2.dtype):
            rows = condition.normalized_slice(residual, 3, start, stop)
            update_chunk = evaluate_ffn(rows, fc1, fc2, ffn_chunk)
            condition.residual_slice(residual, update_chunk, 3, start, stop)
            return
        fc1_fused = fc1.dtype == torch.int8 and not _has_active_lora(loras, "fc1")
        fc2_fused = fc2.dtype == torch.int8 and not _has_active_lora(loras, "fc2")
        if fc1_fused:
            group1 = groups.get("fc1", 0)
            coded_fc1 = _quantize_normalized_slice(
                residual, condition, 3, start, stop, group1
            )
            activated = multiply_coded_swiglu(
                coded_fc1, fc1, scales["fc1"], convrot_groupsize=group1
            )
            if fc2_fused:
                group2 = groups.get("fc2", 0)
                coded_fc2 = quantize_activation(activated, convrot_groupsize=group2)
                _multiply_coded_residual_slice(
                    coded_fc2,
                    fc2,
                    scales["fc2"],
                    residual,
                    condition,
                    3,
                    start,
                    stop,
                    0,
                    residual.size(1),
                    convrot_groupsize=group2,
                )
            else:
                condition.residual_slice(
                    residual, project(activated, fc2, "fc2"), 3, start, stop
                )
            return
        rows = condition.normalized_slice(residual, 3, start, stop)
        fc1_out = project(rows, fc1, "fc1")
        if fc2_fused:
            group2 = groups.get("fc2", 0)
            coded_fc2 = swiglu_quantize_int8(fc1_out, convrot_groupsize=group2)
            _multiply_coded_residual_slice(
                coded_fc2,
                fc2,
                scales["fc2"],
                residual,
                condition,
                3,
                start,
                stop,
                0,
                residual.size(1),
                convrot_groupsize=group2,
            )
        else:
            gate, up = fc1_out.chunk(2, dim=-1)
            condition.residual_slice(
                residual,
                project(torch.nn.functional.silu(gate) * up, fc2, "fc2"),
                3,
                start,
                stop,
            )

    if chunked_attention is not None:
        return chunked_video_block(
            hidden,
            condition,
            inner=inner,
            ffn=ffn,
            stream=stream,
            chunked_ffn=evaluate_ffn,
            ffn_chunk=ffn_chunk,
            phase=phase,
            chunked_attention=chunked_attention,
            token_chunk=token_chunk,
            projection=project,
            cached_ffn=cached_pair if cached is not None else None,
            resident_bytes=resident_bytes,
            resident_max_heads=resident_max_heads,
            grouped_projection=None
            if _has_active_lora(loras, "qkv")
            else grouped_projection,
            project_normalized=project_normalized,
            project_residual=project_residual,
            fused_ffn_residual=apply_ffn_residual,
        )

    condition.validate(hidden, inner)
    if ffn_chunk < 1:
        raise ValueError("positive FFN chunk required")
    n, h = hidden.shape
    phase("norm1")
    x = hidden.contiguous().clone()
    inputs: Tensor | None = None
    projected: Tensor | None = x.new_empty((n, 3 * inner))
    weights: dict[str, Tensor] = {}
    coded: CodedActivation | None = None
    coded_key: tuple[str, int, int] | None = None
    phase("qkv")

    def consume(name: str, start: int, weight: Tensor) -> None:
        nonlocal inputs, projected, coded, coded_key
        stop = start + len(weight)
        if name in ("fc1", "fc2"):
            if name not in weights:
                shape = (2 * ffn, h) if name == "fc1" else (h, ffn)
                weights[name] = weight.new_empty(shape)
            weights[name][start:stop].copy_(weight)
            return
        if name == "qkv":
            assert projected is not None
            if weight.dtype == torch.int8:
                group = groups.get(name, 0)
                fused_j1 = not _has_active_lora(loras, name)
                if fused_j1:
                    key = (name, id(x), group)
                    if coded is None or coded_key != key:
                        coded = _quantize_normalized_slice(x, condition, 0, 0, n, group)
                        coded_key = key
                else:
                    if inputs is None:
                        inputs = condition.normalized(x, 0)
                    key = (name, id(inputs), group)
                    if coded is None or coded_key != key:
                        coded = quantize_activation(inputs, convrot_groupsize=group)
                        coded_key = key
                scale = scales[name]
                tile_scale = scale[start:stop] if scale.numel() > 1 else scale
                multiply_coded(
                    coded,
                    weight,
                    tile_scale,
                    convrot_groupsize=group,
                    out=projected[:, start:stop],
                )
            else:
                if inputs is None:
                    inputs = condition.normalized(x, 0)
                torch.mm(inputs, weight.T, out=projected[:, start:stop])
            if stop != projected.size(1):
                return
            coded = None
            coded_key = None
            if loras and inputs is not None:
                add_lora_residual(projected, inputs, loras.get("qkv", ()))
            inputs = None
            phase("attention")
            inputs = condition.attention(projected, attention_fn)
            projected = None
            phase("o")
            return

        # name == "o"
        assert inputs is not None
        if weight.dtype == torch.int8:
            group = groups.get(name, 0)
            key = (name, id(inputs), group)
            if coded is None or coded_key != key:
                coded = quantize_activation(inputs, convrot_groupsize=group)
                coded_key = key
            scale = scales[name]
            tile_scale = scale[start:stop] if scale.numel() > 1 else scale
            if not _has_active_lora(loras, name):
                _multiply_coded_residual_slice(
                    coded,
                    weight,
                    tile_scale,
                    x,
                    condition,
                    0,
                    0,
                    n,
                    start,
                    stop,
                    convrot_groupsize=group,
                )
                if stop != h:
                    return
                coded = None
                coded_key = None
                inputs = None
                phase("ffn_load")
                return
            if projected is None:
                projected = x.new_empty((n, h))
            multiply_coded(
                coded,
                weight,
                tile_scale,
                convrot_groupsize=group,
                out=projected[:, start:stop],
            )
        else:
            if projected is None:
                projected = x.new_empty((n, h))
            torch.mm(inputs, weight.T, out=projected[:, start:stop])
        if stop != projected.size(1):
            return
        coded = None
        coded_key = None
        if loras:
            add_lora_residual(projected, inputs, loras.get("out", ()))
        inputs = None
        condition.residual(x, projected, 0)
        projected = None
        phase("ffn_load")

    stream(consume)
    if cached is not None:
        weights["fc1"], weights["fc2"] = cached_pair()
    phase("norm2")
    if torch.int8 in (weights["fc1"].dtype, weights["fc2"].dtype):
        phase("ffn")
        for start in range(0, n, ffn_chunk):
            stop = min(n, start + ffn_chunk)
            apply_ffn_residual(x, weights["fc1"], weights["fc2"], start, stop)
    else:
        ffn_inputs = condition.normalized(x, 3)
        phase("ffn")
        update = evaluate_ffn(ffn_inputs, weights["fc1"], weights["fc2"], ffn_chunk)
        condition.residual(x, update, 3)
    phase("end")
    return x
