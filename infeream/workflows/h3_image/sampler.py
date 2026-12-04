"""Six-step pruned H3 Image sampling from packed GGUF weights and Qwen features."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from infeream.adapters.h3.image_weights import PrunedImageCheckpoint
from infeream.module.denoisers.backbone import RefinerBlock
from infeream.module.denoisers.image_pruned import (
    interpolate_adaln_curve,
    validate_attention_query_rows,
)
from infeream.workflows.generate_image import _prepare_image_sampling
from infeream.workflows.h3_image.edit_policy import require_isolated_fc1_worker
from infeream.workflows.h3_image.fc1_precision import FC1Dispatch
from infeream.workflows.h3_image.stages import prepare_dit_stages

if TYPE_CHECKING:
    from infeream.quant.gguf.weights import GGUFWeights


PDD_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)


@dataclass(frozen=True)
class ImageReference:
    """Augmented normalized NCHW reference and Qwen vision tags including delimiters."""

    latent: Tensor
    visual_tokens: Tensor


def _joint_image_rows(state, config, reference: ImageReference, text_length: int):
    latent, visual = reference.latent, reference.visual_tokens
    if (
        latent.ndim != 4
        or latent.shape[0] != 1
        or latent.shape[0] != state.patches.shape[0]
        or latent.device != state.patches.device
        or latent.dtype != torch.float32
        or visual.shape != (1, text_length)
        or visual.dtype != torch.bool
    ):
        raise ValueError(
            "Expected one reference latent and a visual-token mask matching the prompt"
        )
    ref = _prepare_image_sampling(latent, config, text_length, PDD_SIGMAS)
    target_positions = state.positions[text_length:].clone()
    # An IMAGE reference occupies one rotary frame before the target.
    target_positions[:, 0] += 1
    positions = torch.cat((ref.positions, target_positions))
    # Row = 3 * timestep index + modality. The fixed reference is time index 1.
    tags = torch.cat(
        (
            (~visual[0]).to(device=latent.device, dtype=torch.long),
            torch.full_like(ref.image, 3),
            torch.zeros_like(state.image),
        )
    )
    return ref.patches, positions, tags, state.image + len(ref.image)


def _validate_dit_slots(
    slots: int,
    execution: str,
    device: torch.device,
    cuda_decode: bool,
    partition: str = "block",
) -> None:
    if type(slots) is not int or slots not in (1, 2):
        raise ValueError("DiT slots must be one or two")
    if partition not in ("block", "attention-ffn"):
        raise ValueError("DiT partition must be block or attention-ffn")
    if partition == "attention-ffn" and (
        slots != 1 or execution != "dag" or device.type != "cuda" or not cuda_decode
    ):
        raise ValueError(
            "The attention-ffn partition requires one full block of storage, DAG execution and CUDA packed decoding"
        )
    if slots == 2 and (execution != "dag" or device.type != "cuda" or not cuda_decode):
        raise ValueError(
            "Two DiT slots require DAG execution with CUDA packed decoding"
        )


def _modulated_image_rows(
    residual: Tensor,
    image: Tensor,
    norm: Tensor,
    eps: float,
    scale: Tensor,
    shift: Tensor,
) -> Tensor:
    # The final block result has one owner here. Only image rows feed the head.
    selected = residual.index_select(1, image)
    del residual
    rows = selected.float()
    del selected
    output = F.rms_norm(rows, (norm.numel(),), norm, eps)
    del rows
    # RMSNorm returns fresh FP32 storage. Keep the original two rounding steps.
    return output.mul_(1 + scale).add_(shift)


@torch.inference_mode()
def sample_q4_image_latents(
    weights: "GGUFWeights",
    prompt: Tensor,
    noise: Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    on_step: Optional[Callable[[int, Tensor], None]] = None,
    packed_cache_bytes: int = 0,
    dit_slots: int = 1,
    dit_partition: str = "block",
    cache_stats: Optional[dict] = None,
    block_row_chunk: int = 0,
    attention_query_rows: int = 0,
    execution: Literal["direct", "dag"] = "direct",
    reference: Optional[ImageReference] = None,
    fc1_precision: str = "fp32_highest",
    dispatch_stats: Optional[dict] = None,
    fc1_diagnostics: bool = False,
) -> Tensor:
    """Run six trained steps with one dense block slot or two overlapping DAG slots.

    Supply equal-length unpadded Qwen features and normalized initial NCHW noise.
    The returned normalized latents feed decode_image_latents.
    """
    if fc1_precision not in ("fp32_highest", "tf32_first_five"):
        raise ValueError("Unknown H3 FC1 policy")
    if fc1_precision == "tf32_first_five":
        require_isolated_fc1_worker()
        if (
            reference is None
            or dtype != torch.float32
            or dit_slots != 1
            or dit_partition != "block"
            or execution != "dag"
            or block_row_chunk != 256
            or packed_cache_bytes
            or attention_query_rows
            or not noise.is_cuda
            or not getattr(weights, "cuda_decode", False)
        ):
            raise ValueError(
                "Five-step FC1 requires the capped FP32 single-slot CUDA Q4 edit configuration"
            )
    if execution not in ("direct", "dag"):
        raise ValueError("Q4 execution must be direct or dag")
    _validate_dit_slots(
        dit_slots,
        execution,
        noise.device,
        getattr(weights, "cuda_decode", False),
        dit_partition,
    )
    validate_attention_query_rows(attention_query_rows, dtype)
    if block_row_chunk < 0:
        raise ValueError("Block row chunk must be nonnegative")
    if packed_cache_bytes < 0:
        raise ValueError("Packed cache budget must be nonnegative")
    if packed_cache_bytes and (not noise.is_cuda or not weights.cuda_decode):
        raise ValueError("Packed retention requires CUDA decoding on the noise device")
    stats = cache_stats if cache_stats is not None else {}
    stats.update(
        max_bytes=packed_cache_bytes,
        selected_blocks=[],
        charged_bytes=0,
        payload_bytes=0,
        avoided_transfer_bytes=0,
        cache_hits=0,
    )
    device = noise.device
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("Choose FP32, BF16 or FP16 for the dense block slot")
    checkpoint = PrunedImageCheckpoint(weights, device)
    config = checkpoint.config
    hidden = config.hidden_size
    if (
        prompt.ndim != 3
        or prompt.shape[0] != noise.shape[0]
        or prompt.shape[1] < 1
        or prompt.shape[2] != config.text_dim
    ):
        raise ValueError("Supply Qwen features with matching batch and text width")
    state = _prepare_image_sampling(noise, config, prompt.shape[1], PDD_SIGMAS)

    positions, tags, target_rows = state.positions, state.tags, state.image
    reference_patches = None
    if reference is not None:
        reference_patches, positions, tags, target_rows = _joint_image_rows(
            state, config, reference, prompt.shape[1]
        )

    dispatch = None
    if dispatch_stats is not None:
        dispatch_stats.update(fc1_precision=None, fc1_dispatch=None)
    if (
        reference is not None
        and dtype == torch.float32
        and dit_slots == 1
        and dit_partition == "block"
        and (dispatch_stats is not None or fc1_precision == "tf32_first_five")
    ):
        dispatch = FC1Dispatch(
            fc1_precision,
            config.num_layers,
            tags.numel(),
            block_row_chunk,
            diagnostics=fc1_diagnostics and fc1_precision == "tf32_first_five",
        )
    text = F.linear(
        prompt.to(device=device, dtype=dtype), *checkpoint.condition_projection(dtype)
    )
    with torch.device("meta"):
        refiner = RefinerBlock(config).to(dtype=dtype)
    refiner.to_empty(device=device).eval()
    for i in range(config.num_refiner_layers):
        checkpoint.load_refiner(i, refiner)
        text = refiner(text)
    del refiner
    text = F.rms_norm(
        text,
        (hidden,),
        checkpoint.refiner_norm(dtype),
        config.final_norm_eps,
    )
    patch_weight, patch_bias = checkpoint.patch_projection()
    curve = checkpoint.modulation_curve()
    embeddings = interpolate_adaln_curve(curve, state.times)
    reference_embedding = None
    if reference_patches is not None:
        reference_embedding = interpolate_adaln_curve(
            curve, state.times.new_tensor([0.999])
        )
    freq = checkpoint.rotary_frequencies()
    phase = (positions.float().unsqueeze(-1) * freq).flatten(1)
    cos, sin = phase.cos().repeat(1, 2), phase.sin().repeat(1, 2)
    shift, scale = F.linear(embeddings, *checkpoint.output_modulation()).chunk(
        2, dim=-1
    )
    norm, heads, biases = checkpoint.output_heads()
    reader_context = checkpoint.retain_blocks(packed_cache_bytes, stats)
    with reader_context as block_weights:
        if reference_patches is not None:
            # Its input projection is fixed. Joint transformer activations are step-specific.
            ref_hidden = F.linear(reference_patches, patch_weight, patch_bias)
            text = torch.cat((text, ref_hidden.to(dtype)), dim=1)
            del ref_hidden

        def project(patches: Tensor) -> Tensor:
            image = F.linear(patches, patch_weight, patch_bias)
            return torch.cat((text, image.to(dtype)), dim=1)

        run_layers = prepare_dit_stages(
            block_weights,
            config,
            project,
            tags,
            cos,
            sin,
            dtype=dtype,
            device=device,
            execution=execution,
            dit_slots=dit_slots,
            dit_partition=dit_partition,
            block_row_chunk=block_row_chunk,
            attention_query_rows=attention_query_rows,
            fc1_dispatch=dispatch,
        )

        def velocity(step: int, patches: Tensor) -> Tensor:
            if dispatch is not None:
                dispatch.begin_step(step)
            embedding = embeddings[step : step + 1]
            if reference_embedding is not None:
                embedding = torch.cat((embedding, reference_embedding))
            output = _modulated_image_rows(
                run_layers(patches, embedding),
                target_rows,
                norm,
                config.final_norm_eps,
                scale[step],
                shift[step],
            )
            base = F.linear(output, heads[0], biases[0])
            if step:
                base = base + F.linear(output, heads[step], biases[step])
            return base

        try:
            result = state.sample(velocity, on_step)
            if dispatch is not None:
                dispatch.verify_complete()
                if dispatch_stats is not None:
                    dispatch_stats["fc1_precision"] = fc1_precision
            return result
        finally:
            if dispatch is not None and dispatch_stats is not None:
                dispatch_stats["fc1_dispatch"] = dispatch.report()
