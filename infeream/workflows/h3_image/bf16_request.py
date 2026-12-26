"""Explicit streamed requests against an externally installed H3 Image pack."""

import errno
import json
import resource
import socket
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from functools import partial
from math import ceil, prod
from pathlib import Path
from time import perf_counter
from typing import TypeVar

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch.nn.attention import SDPBackend, sdpa_kernel

from infeream.adapters.h3.bf16_checkpoint import inspect_image_checkpoint
from infeream.adapters.h3.configuration import (
    read_config_object,
    read_image_codec_config,
)
from infeream.adapters.h3.reference_encoder import load_reference_encoder
from infeream.adapters.h3.reference_pixels import prepare_reference_pixels
from infeream.adapters.h3.video_attention import AttentionPolicy
from infeream.adapters.lora import inspect_image_bf16_loras
from infeream.module.encoders.qwen import QwenConfig
from infeream.module.encoders.vision import VisionConfig
from infeream.planning.cost import budget_mib
from infeream.planning.loop import LoopBudget, pinned_allocation_bytes
from infeream.planning.resources import AttentionBackendKind, estimate_qwen_encode_bytes
from infeream.quant.gguf.weights import GGUFWeights
from infeream.runtime.cuda_allocator import NativeAllocatorLimit
from infeream.runtime.storage_stats import (
    device_read_bytes,
    process_io,
    process_read_bytes,
    read_delta,
)
from infeream.workflows.generate_image import (
    decode_raw_image_latents,
    decoder_output_to_rgb,
)
from infeream.workflows.h3_image import _validate_request
from infeream.workflows.h3_image.artifacts import (
    _open_edit_reference,
    _stage_request_files,
    save_verified_png,
)
from infeream.workflows.h3_image.bf16_edit import (
    edit_phase_bytes,
    inspect_references,
    reference_host_bytes,
)
from infeream.workflows.h3_image.bf16_sampler import (
    BF16SamplerStats,
    available_host_bytes,
    bf16_attention_backend,
    estimate_bf16_sampler,
    plan_block_cache,
    sample_bf16_image_latents,
)
from infeream.workflows.h3_image.edit_conditioning import (
    prepare_edit_presentations,
    prepare_ordered_visual_inputs,
    verify_edit_processor,
)
from infeream.workflows.h3_image.phase_graph import _run_phase_dag
from infeream.workflows.h3_image.reference_vae import encode_clean_reference_latent
from infeream.workflows.h3_image.text import Q4TextEncoder
from infeream.workflows.h3_video.sampler import TeaCachePolicy
from infeream.workflows.h3_video.token_merge import TokenMergePolicy
from infeream.workflows.image_decoder import load_image_decoder

_MIB = 1 << 20
_T = TypeVar("_T")
_DIT = "diffusion_models/minimax_h3_image_pruned_bf16.safetensors"
_DIT_INT8 = "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"
_DIT_INT8_LEGACY = (
    "diffusion_models/minimax_h3_image_pruned_int8_convrot256.safetensors"
)
_VAE = "vae/minimax_h3_image_vae_fp16.safetensors"
_QWEN = "text/qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
_TOKENIZER = "image/tokenizer/tokenizer.json"
_TEXT_CONFIG = "image/text_encoder/config.json"
_CODEC_CONFIG = "image/vae_diffusers/config.json"
_PROCESSOR = "image/processor/preprocessor_config.json"


def resolve_image_dit_path(
    pack: Path,
    *,
    denoiser: str = "pruned-bf16",
    dit_checkpoint: Path | None = None,
) -> Path:
    """Resolve the pruned H3 Image DiT checkpoint path for BF16 or INT8."""
    if dit_checkpoint is not None:
        return dit_checkpoint
    if denoiser == "pruned-int8":
        official = pack / _DIT_INT8
        if official.exists():
            return official
        fallback = pack / _DIT_INT8_LEGACY
        if fallback.exists():
            return fallback
        return official
    if denoiser == "pruned-bf16":
        return pack / _DIT
    raise ValueError(f"Unsupported pruned H3 Image denoiser: {denoiser!r}")


def _pack_state(
    pack: Path, *, edit: bool = False, dit_path: Path | None = None
) -> dict[str, tuple[int, int, int, int]]:
    result = {}
    resolved_dit = pack / _DIT if dit_path is None else dit_path
    dit_info = resolved_dit.stat()
    result["dit"] = (
        dit_info.st_dev,
        dit_info.st_ino,
        dit_info.st_size,
        dit_info.st_mtime_ns,
    )
    names = (_VAE, _QWEN, _TOKENIZER, _TEXT_CONFIG, _CODEC_CONFIG)
    for name in (*names, _PROCESSOR) if edit else names:
        info = (pack / name).stat()
        result[name] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    return result


def _vae_bytes(path: Path) -> tuple[int, int]:
    decoded = largest = 0
    with safe_open(path, framework="pt", device="cpu") as source:
        parameter_names = source.keys()
        for name in parameter_names:
            if (
                name.startswith(("decoder.", "post_quant_conv."))
                and name != "decoder.mask_token"
            ):
                field = source.get_slice(name)
                if field.get_dtype() != "F16":
                    raise ValueError(f"Expected an FP16 VAE tensor for {name}")
                elements = prod(field.get_shape())
                decoded += elements * 4
                largest = max(largest, elements * 2)
    if not decoded:
        raise ValueError("Official Image VAE decoder weights are missing")
    return decoded, largest


def _rss_peak() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


@contextmanager
def _request_lease() -> Generator[None]:
    # The WSL2 target exposes one GPU. An abstract UNIX socket is shared by all
    # cooperating BF16 workers in its network namespace, including other users.
    # The kernel releases ownership on close or process exit; no stale lockfile.
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as owner:
        try:
            owner.bind(b"\0infeream.h3_image.bf16.single_gpu")
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            raise RuntimeError("Another BF16 request owns the single GPU") from exc
        yield


def validate_bf16_loras(
    pack: Path,
    loras: tuple[tuple[Path, float], ...],
    *,
    denoiser: str = "pruned-bf16",
    dit_checkpoint: Path | None = None,
) -> None:
    """Validate adapter headers against the native checkpoint before device setup."""
    dit_path = resolve_image_dit_path(
        pack, denoiser=denoiser, dit_checkpoint=dit_checkpoint
    )
    inspect_image_bf16_loras(loras, inspect_image_checkpoint(dit_path))


@_request_lease()
@torch.inference_mode()
def run_bf16_request(
    pack: Path,
    prompt: str,
    output: Path,
    *,
    width: int,
    height: int,
    seed: int,
    chunk_mib: int,
    allocator_cap_mib: int,
    pinned_budget_mib: int,
    host_budget_mib: int,
    diagnostics: Path | None,
    dit_slots: int | None = None,
    references: tuple[Path, ...] = (),
    loras: tuple[tuple[Path, float], ...] = (),
    denoiser: str = "pruned-bf16",
    dit_checkpoint: Path | None = None,
    int8_attention: bool | None = None,
    max_resident_blocks: int | None = None,
    max_host_resident_blocks: int | None = 0,
    attention_policy: AttentionPolicy | None = None,
    teacache_policy: TeaCachePolicy | None = None,
    token_merge_policy: TokenMergePolicy | None = None,
) -> dict[str, object]:
    """Render a text or ordered edit request in a fresh process with a native CUDA cap.

    Host CLI budgets cover pinned reservation and process RSS high-water. Read
    admission charges the mapped VAE pages conservatively; file cache outside
    RSS remains reclaimable guest memory. The native allocator enforces the
    device cap, and phase boundaries verify observed peaks before publication.
    """
    start = perf_counter()
    _validate_request(prompt, width, height, output)
    if dit_slots is not None and (
        type(dit_slots) is not int or dit_slots not in (1, 2)
    ):
        raise ValueError("BF16 slots must be 1 or 2")
    if max_resident_blocks is not None and (
        type(max_resident_blocks) is not int or max_resident_blocks < 0
    ):
        raise ValueError("max_resident_blocks must be a non-negative integer or None")
    if max_host_resident_blocks is not None and (
        type(max_host_resident_blocks) is not int or max_host_resident_blocks < 0
    ):
        raise ValueError(
            "max_host_resident_blocks must be a non-negative integer or None"
        )
    dit_path = resolve_image_dit_path(
        pack, denoiser=denoiser, dit_checkpoint=dit_checkpoint
    )

    geometries = inspect_references(references, output, width, height)

    def pack_state() -> dict[str, tuple[int, int, int, int]]:
        if dit_path == pack / _DIT:
            return _pack_state(pack, edit=True) if references else _pack_state(pack)
        return (
            _pack_state(pack, edit=True, dit_path=dit_path)
            if references
            else _pack_state(pack, dit_path=dit_path)
        )

    def guest_reads() -> int | None:
        try:
            return device_read_bytes(dit_path)
        except (OSError, ValueError, IndexError):
            return None

    before_io = process_read_bytes()
    guest_start = guest_reads()
    initial_state = pack_state()
    model = inspect_image_checkpoint(dit_path)
    model_is_int8 = bool(getattr(model, "is_int8", False))
    model_precision = str(getattr(model, "precision", "bf16"))
    if denoiser == "pruned-int8" and dit_checkpoint is None and not model_is_int8:
        raise ValueError(
            f"Expected an INT8 or mixed-precision H3 Image checkpoint at {dit_path}, "
            f"found {model_precision}"
        )
    inspect_image_bf16_loras(loras, model)
    decoded_weights, largest_vae = _vae_bytes(pack / _VAE)
    image_directory = pack / "image"
    codec_config = read_image_codec_config(image_directory)
    compression = prod(codec_config.spatial_downsample_factors)
    if compression != 16 or codec_config.latent_channels != model.config.in_channels:
        raise ValueError("Image VAE dimensions disagree with the pruned DiT")
    config = QwenConfig.from_dict(
        read_config_object(pack / _TEXT_CONFIG, "text_config")
    )
    if config.hidden_size != model.config.text_dim:
        raise ValueError("Qwen output width disagrees with H3 conditioning projection")
    try:
        tokenizer = Tokenizer.from_file(str(pack / _TOKENIZER))
    except Exception as exc:
        raise ValueError("Cannot load the H3 tokenizer") from exc
    presentation = None
    vision = VisionConfig()
    processor_digest = None
    if references:
        processor_digest = verify_edit_processor(pack / _PROCESSOR)
        vision = VisionConfig.from_dict(
            read_config_object(pack / _TEXT_CONFIG, "vision_config")
        )
        if vision != VisionConfig():
            raise ValueError("Uncalibrated H3 vision configuration")
        grids = tuple(
            (g.height // vision.patch_size, g.width // vision.patch_size)
            for g in geometries
        )
        presentation = prepare_edit_presentations(
            tokenizer, prompt, grids, vision.spatial_merge_size
        )
        ids = presentation.token_ids[0].tolist()
    else:
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids[:4096]
    if not ids:
        raise ValueError("The prompt produced an empty Qwen token sequence")
    chunk = chunk_mib * _MIB
    host_cap = host_budget_mib * _MIB
    pinned_cap = pinned_budget_mib * _MIB
    # VAE mappings can remain resident throughout its load. Charge all mapped
    # bytes, the largest reordered input + output, pinned pool, diagnostics,
    # and RGB publication buffers without equating mapping size to measured RSS.
    host_work = (
        initial_state[_VAE][2] + 2 * largest_vae + pinned_cap + 6 * width * height
    )
    if diagnostics is not None:
        host_work += 12 * width * height
        host_work += (
            14
            * 4
            * codec_config.latent_channels
            * (height // compression)
            * (width // compression)
        )
        host_work += 4 * len(ids) * config.hidden_size
    planned_pinned: dict[str, int] = {}
    if references:
        host_work += reference_host_bytes(geometries)
        host_work += (
            len(ids) * 64
            + sum(4 * 24 * (g.height // 16) * (g.width // 16) for g in geometries) * 3
        )
        # Vision and Qwen each stage one GGUF chunk. The caching host allocator
        # can retain a geometric series of smaller power-of-two blocks.
        stage = pinned_allocation_bytes(chunk)
        min_slots = 1 if dit_slots is None else dit_slots
        planned_pinned = {
            "vision": 2 * stage,
            "encode": 2 * stage,
            "reference_vae": 0,
            "sample": (1 + min_slots) * stage,
            "decode": 0,
        }
        if pinned_cap < max(planned_pinned.values()):
            raise MemoryError("Insufficient pinned staging budget")
    rss = _rss_peak()
    available = available_host_bytes()
    if rss + host_work > host_cap or (available is not None and host_work > available):
        raise MemoryError(
            "BF16 request host admission failed for VAE mapping and workspace"
        )
    # Always leave allocator slack inside the cap for CUDA library workspaces,
    # including Qwen GGUF staging; driver headroom is separate from this cap.
    cap = allocator_cap_mib * _MIB
    slack = max(128 * _MIB, cap // 10)
    if cap <= slack:
        raise MemoryError(
            "Native allocator cap is smaller than its workspace allowance"
        )
    budget = LoopBudget(cap - slack, pinned_cap, host_cap - rss)
    encoder: Q4TextEncoder | None = Q4TextEncoder(
        GGUFWeights(
            pack / _QWEN,
            cuda_decode=True,
            decode_chunk_bytes=chunk,
            cuda_host_buffers=1,
        ),
        config,
        device="cuda",
        placement="projection",
    )
    qwen_bytes = 0
    # The Qwen encoder, DiT and FP32 VAE allocations occur in separate phases.
    encode_backend = (
        AttentionBackendKind.EFFICIENT_SDPA
        if torch.backends.cuda.mem_efficient_sdp_enabled()
        else AttentionBackendKind.CONSERVATIVE_DENSE
    )
    tile_h, tile_w = min(height, 256), min(width, 256)
    columns = 1 + max(0, ceil((width - 256) / 192))
    tile_rows = 3 * columns * tile_w * tile_h * 3 * 4
    decode_work = 4 * 3 * width * height * 4 + tile_rows + 256 * _MIB
    planned = {
        "encode": estimate_qwen_encode_bytes(
            len(ids),
            backend=encode_backend,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            heads=config.num_attention_heads,
            head_dim=config.head_dim,
            gqa_kv_heads=config.num_key_value_heads,
            arena_bytes=encoder.weight_storage_bytes,
            chunk_bytes=chunk,
        ),
        "decode": decoded_weights + decode_work,
    }
    if references:
        if encoder.weights.tensor_type("visual.patch_embed.proj.weight") != "BF16":
            raise ValueError("Expected the trained BF16 vision patch projection")
        planned.update(
            edit_phase_bytes(
                geometries,
                len(ids),
                config,
                vision,
                encoder.weight_storage_bytes,
                chunk,
                attention_backend=encode_backend,
            )
        )
    for phase, charge in planned.items():
        if charge > budget.device_bytes:
            raise MemoryError(
                f"{phase} needs {charge} device bytes, limit {budget.device_bytes}"
            )
    limit = NativeAllocatorLimit.install(allocator_cap_mib)
    limit.verify_unused_cap()
    # Capability discovery can initialize CUDA. Install the native cap first.
    default_backend = bf16_attention_backend(limit.device)
    if int8_attention is False:
        backend = "conservative"
    elif int8_attention is True:
        if default_backend != "comfy_kitchen_int8":
            raise ValueError(
                "INT8 attention requested but comfy_kitchen_int8 is unavailable on this device"
            )
        backend = "comfy_kitchen_int8"
    else:
        backend = default_backend
    ref_meta = tuple(
        torch.empty(
            1, 24, g.height // 16, g.width // 16, device="meta", dtype=torch.float32
        )
        for g in geometries
    )
    vis_mask = presentation.vision_mask if presentation is not None else None

    def _estimate_for_slots(slot_count: int):
        return estimate_bf16_sampler(
            model,
            width=width,
            height=height,
            text_tokens=len(ids),
            chunk_bytes=chunk,
            slots=slot_count,
            attention_backend=backend,
            loras=loras,
            references=ref_meta,
            visual_tokens=vis_mask,
        )

    if dit_slots is None and model_is_int8:
        effective_slots = 1
        estimate = None
        if pinned_cap >= 3 * pinned_allocation_bytes(chunk):
            candidate = _estimate_for_slots(2)
            try:
                candidate.check_capacity(budget)
            except ValueError:
                pass
            else:
                effective_slots = 2
                estimate = candidate
        if estimate is None:
            estimate = _estimate_for_slots(1)
            try:
                estimate.check_capacity(budget)
            except ValueError as exc:
                raise MemoryError(str(exc)) from exc
    else:
        effective_slots = 1 if dit_slots is None else dit_slots
        estimate = _estimate_for_slots(effective_slots)
        try:
            estimate.check_capacity(budget)
        except ValueError as exc:
            raise MemoryError(str(exc)) from exc
    if model_is_int8:
        # Base admission above retains the general workspace allowance. The
        # cache margin includes that allowance inside the same native cap.
        budget = replace(budget, device_bytes=cap)
        estimate, max_resident_blocks, max_host_resident_blocks = plan_block_cache(
            model,
            estimate,
            budget,
            "cuda",
            max_resident_blocks,
            max_host_resident_blocks,
        )
        estimate.check_capacity(budget)
    if references:
        planned_pinned["sample"] = (1 + effective_slots) * pinned_allocation_bytes(
            chunk
        )
        planned["sample"] = max(row.device_bytes for row in estimate.envelopes)
    free, total = torch.cuda.mem_get_info(limit.device)
    if budget_mib(free, total, allocator_cap_mib) < allocator_cap_mib:
        raise MemoryError(
            "Insufficient driver-visible free VRAM after conservative headroom"
        )

    stats = BF16SamplerStats()
    phases: dict[str, dict[str, int | float]] = {}
    snapshots: dict[str, torch.Tensor] = {}

    def measure(name: str, fn: Callable[[], _T]) -> _T:
        torch.cuda.synchronize(limit.device)
        torch.cuda.reset_peak_memory_stats(limit.device)
        torch.cuda.memory.reset_peak_host_memory_stats()
        stage_io = process_io()
        began = perf_counter()

        def observe() -> None:
            pinned = torch.cuda.memory.host_memory_stats()
            phases[name] = {
                **read_delta(stage_io),
                "seconds": perf_counter() - began,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(limit.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(limit.device),
                "pinned_active_peak_bytes": pinned["active_bytes.peak"],
                "pinned_reserved_peak_bytes": pinned["allocated_bytes.peak"],
                "process_rss_high_water_bytes": _rss_peak(),
            }

        try:
            value = fn()
            torch.cuda.synchronize(limit.device)
        except BaseException as error:
            try:
                torch.cuda.synchronize(limit.device)
            except (OSError, RuntimeError, ValueError) as cleanup:
                error.add_note(f"{name} synchronization failed: {cleanup!r}")
            try:
                observe()
                elapsed_io = process_read_bytes()
                if elapsed_io is not None and before_io is not None:
                    error.add_note(
                        f"Process storage read bytes: {elapsed_io - before_io}"
                    )
                error.add_note("BF16 request phases: " + json.dumps(phases))
            except (KeyError, OSError, RuntimeError, ValueError) as measurement:
                error.add_note(f"{name} resource measurement failed: {measurement!r}")
            raise
        observe()
        if (
            phases[name]["pinned_reserved_peak_bytes"] > pinned_cap
            or _rss_peak() > host_cap
        ):
            failure = MemoryError(f"Measured host budget exceeded during {name}")
            failure.add_note("BF16 request phases: " + json.dumps(phases))
            raise failure
        return value

    def capture(step: int, velocity: torch.Tensor, updated: torch.Tensor) -> None:
        snapshots[f"velocity_{step}"] = velocity.cpu()
        snapshots[f"patches_{step}"] = updated.cpu()

    frames = []
    for path, geometry in zip(references, geometries, strict=True):
        with _open_edit_reference(path) as source:
            if source.size != (geometry.source_width, geometry.source_height):
                raise ValueError("Reference dimensions changed after admission")
            frames.append(prepare_reference_pixels(source))
    tokens = torch.tensor([ids], dtype=torch.long)
    noise = torch.randn(
        1,
        codec_config.latent_channels,
        height // compression,
        width // compression,
        generator=torch.Generator(device="cpu").manual_seed(seed),
        dtype=torch.float32,
    )
    with _stage_request_files(output, diagnostics) as (image, bundle, publish):

        def encode(token_ids: torch.Tensor) -> torch.Tensor:
            nonlocal encoder, qwen_bytes
            owned_encoder = encoder
            if owned_encoder is None:
                raise RuntimeError("The Qwen conditioning stage has already run")
            # GGUF reads own a short-lived file handle per read, and its dense
            # projection arena belongs to __call__. Drop its directory owner after
            # the final forward and release idle allocator pools before sampling.
            encoder = None
            encode_sdpa = (
                sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
                if encode_backend is AttentionBackendKind.EFFICIENT_SDPA
                else nullcontext()
            )
            if presentation is None:
                with encode_sdpa:
                    features = measure("encode", lambda: owned_encoder(token_ids))
            else:
                spans = measure(
                    "vision",
                    partial(
                        prepare_ordered_visual_inputs,
                        owned_encoder,
                        presentation,
                        tuple(frames),
                        vision=vision,
                    ),
                )
                torch.accelerator.memory.empty_host_cache()
                torch.cuda.empty_cache()
                with encode_sdpa:
                    features = measure(
                        "encode",
                        lambda: owned_encoder(token_ids, depth=50, visual=spans),
                    )
                del spans
            qwen_bytes = owned_encoder.weights.completed_file_read_bytes
            torch.accelerator.memory.empty_host_cache()
            torch.cuda.empty_cache()
            if bundle is not None:
                snapshots.update(
                    tokens=token_ids, noise=noise, prompt_features=features.cpu()
                )
            return features

        def encode_references() -> tuple[torch.Tensor, ...]:
            def encode_frames() -> tuple[torch.Tensor, ...]:
                vae = load_reference_encoder(
                    image_directory, limit.device, fp16_checkpoint=pack / _VAE
                )
                return tuple(
                    encode_clean_reference_latent(vae, frame) for frame in frames
                )

            clean = measure("reference_vae", encode_frames)
            frames.clear()
            torch.cuda.empty_cache()
            if bundle is not None and presentation is not None:
                snapshots["visual_tokens"] = presentation.vision_mask
                for i, z in enumerate(clean):
                    snapshots[f"reference_{i}"] = z.cpu()
            return clean

        def sample(
            features: torch.Tensor, initial: torch.Tensor, *clean: torch.Tensor
        ) -> torch.Tensor:
            sampler = sample_bf16_image_latents
            if attention_policy is not None:
                sampler = partial(sampler, attention_policy=attention_policy)
            if teacache_policy is not None:
                sampler = partial(sampler, teacache_policy=teacache_policy)
            if token_merge_policy is not None:
                sampler = partial(sampler, token_merge_policy=token_merge_policy)
            if loras:
                sampler = partial(sampler, loras=loras)
            if presentation is not None:
                sampler = partial(
                    sampler,
                    references=clean,
                    visual_tokens=presentation.vision_mask,
                    seed=seed,
                )
            if max_resident_blocks is not None:
                sampler = partial(sampler, max_resident_blocks=max_resident_blocks)
            sample_budget = budget
            if model_is_int8:
                sampler = partial(
                    sampler, max_host_resident_blocks=max_host_resident_blocks
                )
                # Recheck after encoder teardown. Reserve 1 GiB inside host_cap
                # for allocator/runtime RSS overhead so host residency never
                # pushes process VmHWM past the measured host budget.
                sample_budget = replace(
                    budget, host_bytes=max(0, host_cap - _rss_peak() - 1024 * _MIB)
                )
            latents = measure(
                "sample",
                lambda: sampler(
                    dit_path,
                    features,
                    initial,
                    device=limit.device,
                    chunk_bytes=chunk,
                    budget=sample_budget,
                    slots=effective_slots,
                    int8_attention=backend == "comfy_kitchen_int8",
                    stats=stats,
                    on_step=capture if bundle is not None else None,
                ),
            )
            if stats.completed_blocks != model.config.num_layers * (
                len(model.sigmas) - 1 - stats.teacache_skips
            ):
                raise RuntimeError("Incomplete BF16 denoising loop")
            if not torch.isfinite(latents).all().item():
                raise RuntimeError("Nonfinite BF16 denoising output")
            if bundle is not None:
                snapshots["latents"] = latents.cpu()
            # The sampler closed its pread reader and all exclusive leases.
            # Return free pinned blocks to the host before VAE staging starts.
            torch.accelerator.memory.empty_host_cache()
            torch.cuda.empty_cache()
            return latents

        def decode(latents: torch.Tensor) -> torch.Tensor:
            def decode_latents() -> torch.Tensor:
                codec = load_image_decoder(
                    image_directory,
                    limit.device,
                    preallocate_tiles=True,
                    fp16_checkpoint=pack / _VAE,
                )
                raw = decode_raw_image_latents(codec, latents)
                if not torch.isfinite(raw).all().item():
                    raise RuntimeError(
                        "H3 BF16 request produced a nonfinite VAE output"
                    )
                return decoder_output_to_rgb(raw)

            return measure("decode", decode_latents)

        _, pixels = _run_phase_dag(
            tokens,
            noise,
            encode,
            sample,
            decode,
            reference_count=len(references),
            encode_references=encode_references,
        )
        device_seconds = perf_counter() - start
        rgb = (pixels[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        digest = save_verified_png(rgb, image, (width, height))
        if bundle is not None:
            snapshots["rgb"] = pixels.cpu()
            save_file(snapshots, bundle / "request.safetensors")
        after_io = process_read_bytes()
        guest_end = guest_reads()
        report = {
            "denoiser": "pruned-int8" if model_is_int8 else "pruned-bf16",
            "device": str(limit.device),
            "decoder": "native",
            "execution": "dag",
            "unpack": "cuda",
            "dit_dtype": model_precision,
            "checkpoint_precision": model_precision,
            "linear_precision": stats.linear_precision or model_precision,
            "attention_precision": (
                "int8" if stats.attention_backend == "comfy_kitchen_int8" else "bf16"
            ),
            "dit_block_slot_bytes": stats.block_slot_bytes,
            "int8_linear_scratch_bytes": stats.int8_linear_scratch_bytes,
            "dit_slots": effective_slots,
            "resident_blocks": stats.resident_blocks,
            "resident_block_hits": stats.resident_block_hits,
            "host_resident_blocks": stats.host_resident_blocks,
            "host_resident_block_hits": stats.host_resident_block_hits,
            "disk_block_reads": stats.disk_block_reads,
            "qwen_placement": "projection",
            "dit_partition": "block",
            "host_buffers": effective_slots,
            "chunk_mib": chunk_mib,
            "dit_backend": "safetensors_pread",
            "qwen_backend": "gguf_cuda",
            "encode_attention_backend": encode_backend.value,
            "encode_attention_calibration_basis": (
                "PyTorch CUDA memory-efficient SDPA enabled; tiled workspace allowance"
                if encode_backend == AttentionBackendKind.EFFICIENT_SDPA
                else "Conservative dense FP32 scores and probabilities"
            ),
            "planned_encode_device_bytes": planned["encode"],
            "attention_backend": stats.attention_backend,
            "attention_mode": stats.attention_mode,
            "attention_kv_dtype": stats.attention_kv_dtype,
            "teacache_skips": stats.teacache_skips,
            "teacache_diffs": stats.teacache_diffs,
            "token_merge_steps": stats.token_merge_steps,
            "sampler_seconds": stats.sampler_seconds,
            "step_seconds": stats.step_seconds,
            "completed_blocks": stats.completed_blocks,
            "block_timing_scope": "host submission and stalls"
            if effective_slots == 2
            else "synchronous host wall time",
            "block_load_seconds": stats.block_load_seconds,
            "block_compute_seconds": stats.block_compute_seconds,
            "dit_transfers": asdict(stats.transfers),
            "qwen_file_bytes": qwen_bytes,
            "qwen_file_bytes_scope": "logical GGUF reads",
            "vae_parameter_read_bytes": decoded_weights // 2,
            "vae_parameter_read_bytes_scope": "logical FP16 decoder parameter ranges",
            "driver_free_at_admission_bytes": free,
            "driver_total_bytes": total,
            "native_allocator_cap_bytes": cap,
            "planned_host_work_bytes": host_work,
            "planned_decoder_bytes": decoded_weights + decode_work,
            "process_storage_read_bytes": after_io - before_io
            if after_io is not None and before_io is not None
            else None,
            "guest_dit_device_read_bytes": guest_end - guest_start
            if guest_end is not None and guest_start is not None
            else None,
            "guest_dit_device_read_scope": "all processes on the DiT guest block device",
            "phases": phases,
            "request_stage_order": list(phases),
            "width": width,
            "height": height,
            "seed": seed,
            "seconds_to_device_rgb": device_seconds,
            "target_rgb_sha256": digest,
            "request_peak_allocated_bytes": max(
                r["peak_allocated_bytes"] for r in phases.values()
            ),
            "request_peak_reserved_bytes": max(
                r["peak_reserved_bytes"] for r in phases.values()
            ),
            "process_rss_high_water_bytes": _rss_peak(),
            "host_budget_bytes": host_cap,
            "pinned_budget_bytes": pinned_cap,
        }
        if references:
            report.update(
                reference_geometry=[asdict(g) for g in geometries],
                processor_sha256=processor_digest,
                planned_phase_device_bytes=planned,
                planned_phase_pinned_bytes=planned_pinned,
                reference_patch_counts=[
                    (g.width // 32) * (g.height // 32) for g in geometries
                ],
                qwen_tokens=len(ids),
            )
        # Publication can allocate device RGB8 conversion buffers after decode.
        report["request_peak_allocated_bytes"] = max(
            report["request_peak_allocated_bytes"],
            torch.cuda.max_memory_allocated(limit.device),
        )
        report["request_peak_reserved_bytes"] = max(
            report["request_peak_reserved_bytes"],
            torch.cuda.max_memory_reserved(limit.device),
        )
        final_pinned = torch.cuda.memory.host_memory_stats()
        report["request_pinned_active_peak_bytes"] = max(
            max(row["pinned_active_peak_bytes"] for row in phases.values()),
            final_pinned["active_bytes.peak"],
        )
        report["request_pinned_reserved_peak_bytes"] = max(
            max(row["pinned_reserved_peak_bytes"] for row in phases.values()),
            final_pinned["allocated_bytes.peak"],
        )
        if report["request_pinned_reserved_peak_bytes"] > pinned_cap:
            raise MemoryError("Pinned host budget exceeded during image preparation")
        if references:
            assessment = limit.assess(
                report,
                raised_oom=False,
                required_phases=(
                    "vision",
                    "encode",
                    "reference_vae",
                    "sample",
                    "decode",
                ),
                alternate_phase_orders=(
                    ("reference_vae", "vision", "encode", "sample", "decode"),
                ),
            )
        else:
            assessment = limit.assess(report, raised_oom=False)
        if assessment["outcome"] != "completed":
            raise RuntimeError(
                f"BF16 allocator evidence failed: {assessment['reasons']}"
            )
        report["allocator_limit"] = assessment
        if _rss_peak() > host_cap:
            raise MemoryError("Host budget exceeded during image preparation")
        if pack_state() != initial_state:
            raise RuntimeError("Pack files changed during the BF16 request")
        if bundle is not None:
            (bundle / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        publish()
    report["seconds_to_return"] = perf_counter() - start
    return report
