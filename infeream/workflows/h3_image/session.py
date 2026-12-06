"""Persistent metadata and request-scoped execution for a trained H3 Image pack."""

import hashlib
import json
import os
import resource
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from math import prod
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal, Optional, Self, TypeVar

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer

from infeream.adapters.h3.assets import denoiser_filename
from infeream.adapters.h3.configuration import (
    read_config_object,
    read_image_codec_config,
)
from infeream.adapters.h3.reference_geometry import reference_geometry
from infeream.adapters.h3.request_phases import EDIT_PHASE_ORDERS, TEXT_PHASES
from infeream.module.denoisers.image_pruned import (
    validate_attention_query_rows,
)
from infeream.module.encoders.qwen import QwenConfig
from infeream.quant.gguf.weights import GGUFWeights
from infeream.runtime.storage_stats import device_read_bytes, process_read_bytes
from infeream.workflows.generate_image import (
    decode_raw_image_latents,
    decoder_output_to_rgb,
)
from infeream.workflows.h3_image import DEFAULT_EXECUTION, _validate_request
from infeream.workflows.h3_image.artifacts import (
    _open_edit_reference,
    _stage_request_files,
    _validate_edit_output,
    save_verified_png,
)
from infeream.workflows.h3_image.artifacts import decoded_rgb as decoded_rgb  # noqa: PLC0414
from infeream.workflows.h3_image.edit_policy import (
    FC1Precision,
    require_isolated_fc1_worker,
    validate_decoder,
    validate_edit_policy,
)
from infeream.workflows.h3_image.phase_graph import _RequestPhase as _RequestPhase  # noqa: PLC0414
from infeream.workflows.h3_image.phase_graph import _run_phase_dag, run_edit_phase_dag
from infeream.workflows.h3_image.resource_geometry import estimate_geometry
from infeream.workflows.h3_image.sampler import (
    PDD_SIGMAS,
    ImageReference,
    _validate_dit_slots,
    sample_q4_image_latents,
)
from infeream.workflows.h3_image.text import Q4TextEncoder
from infeream.workflows.image_decoder import load_image_decoder

T = TypeVar("T")


@dataclass(frozen=True)
class _Pack:
    directory: Path
    tokenizer: Tokenizer
    encoder: Q4TextEncoder
    denoiser: GGUFWeights


class Q4ImageSession:
    """Sequential generation or single-reference edits against one local H3 pack.

    Cache admission owns an exactly-sized pageable CPU tensor. Atomic replacement
    temporarily holds both entries, at most twice the retained payload budget.
    The first successful request includes session setup in its timers. The return
    timer includes image output, diagnostic tensors and cache admission, and
    stops before serializing the timing report itself.

    Request allocator peaks start after session setup, lock acquisition and
    request validation. They include already-live allocations and span tokenizing,
    phase transitions, image and diagnostic tensor output, and conditioning cache
    copies. Collection ends before timing-report serialization and publication of
    the cache entry. The first-request timer separately includes setup time.
    Request files are staged before publication. With separate destinations,
    diagnostics may be visible briefly before the final image replacement.

    Device peaks cover the selected device's PyTorch CUDA allocator. Pinned
    host peaks cover this process's PyTorch host allocator across all devices.
    Active bytes cover checked-out blocks until reusable. Reserved bytes cover
    all allocator-owned pinned blocks, including cached blocks inherited from
    earlier requests. Each request takes the maximum reported over the intervals
    separated by phase resets. PyTorch aggregates rounded size-bucket peaks, a
    best-effort estimate of simultaneous usage. These counters exclude pageable
    memory, external pinned allocations and other processes. Concurrent activity
    can contribute and concurrent peak resets interfere with measurement.
    """

    def __init__(
        self,
        pack: Path,
        *,
        device: str = "cuda",
        denoiser: str = "q4",
        unpack: str = "cuda",
        chunk_mib: int = 8,
        packed_cache_mib: int = 0,
        dit_dtype: str = "fp32",
        block_row_chunk: int = 0,
        attention_query_rows: int = 0,
        host_buffers: int = 1,
        dit_slots: int = 1,
        dit_partition: str = "block",
        qwen_placement: str = "layer",
        conditioning_cache_bytes: int = 0,
        execution: str = DEFAULT_EXECUTION,
    ):
        if execution not in ("direct", "dag"):
            raise ValueError("Request execution must be direct or dag")
        self._execution: Literal["direct", "dag"] = (
            "dag" if execution == "dag" else "direct"
        )
        if conditioning_cache_bytes < 0:
            raise ValueError("Conditioning cache budget must be nonnegative")
        compute_dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16}
        if dit_dtype not in compute_dtypes:
            raise ValueError("DiT precision must be fp32 or bf16")
        if unpack not in ("cuda", "cpu") or chunk_mib < 1:
            raise ValueError("Choose CPU or CUDA unpacking and a positive chunk size")
        if packed_cache_mib < 0 or (packed_cache_mib and unpack != "cuda"):
            raise ValueError(
                "Packed cache capacity must be nonnegative and requires CUDA unpacking"
            )
        if host_buffers not in (1, 2) or (host_buffers == 2 and unpack != "cuda"):
            raise ValueError("Choose one host buffer, or two with CUDA unpacking")
        validate_attention_query_rows(attention_query_rows, compute_dtypes[dit_dtype])
        if block_row_chunk < 0:
            raise ValueError("DiT block row chunk must be nonnegative")
        cuda = torch.device(device)
        _validate_dit_slots(dit_slots, execution, cuda, unpack == "cuda", dit_partition)
        self._dit_slots = dit_slots
        self._dit_partition = dit_partition
        if qwen_placement not in ("layer", "projection"):
            raise ValueError("Qwen placement must be layer or projection")
        dit_asset = denoiser_filename(denoiser)
        pack = Path(pack).resolve()
        image_dir = pack / "image"
        tokenizer_path = image_dir / "tokenizer/tokenizer.json"
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Missing H3 tokenizer: {tokenizer_path}")
        try:
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except Exception as error:
            # The tokenizer binding reports malformed JSON as a bare Exception.
            raise ValueError(
                f"Cannot load H3 tokenizer {tokenizer_path}: {error}"
            ) from error
        codec = read_image_codec_config(image_dir)
        self._compression = prod(codec.spatial_downsample_factors)
        self._latent_channels = codec.latent_channels
        if self._compression * 2 != 32:
            raise ValueError(
                "The H3 profile requires a 32-pixel projected latent patch"
            )
        torch.cuda.init()
        if cuda.type == "cuda" and cuda.index is None:
            cuda = torch.device("cuda", torch.cuda.current_device())
        start = perf_counter()
        text_path = pack / "text/qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
        dit_path = pack / "dit" / dit_asset
        config = QwenConfig.from_dict(
            read_config_object(image_dir / "text_encoder/config.json", "text_config")
        )

        def weights(path: Path) -> GGUFWeights:
            return GGUFWeights(
                path,
                cuda_decode=unpack == "cuda",
                decode_chunk_bytes=chunk_mib << 20,
                cuda_host_buffers=host_buffers,
            )

        encoder = Q4TextEncoder(
            weights(text_path), config, device=cuda, placement=qwen_placement
        )
        self._denoiser = denoiser

        self._pack: Optional[_Pack] = _Pack(pack, tokenizer, encoder, weights(dit_path))
        self._device = cuda
        self._dtype = compute_dtypes[dit_dtype]
        self._dit_dtype = dit_dtype
        self._packed_cache_mib = packed_cache_mib
        self._unpack = unpack
        self._chunk_mib = chunk_mib
        self._host_buffers = host_buffers
        self._block_row_chunk = block_row_chunk
        self._attention_query_rows = attention_query_rows
        self._cache_limit = conditioning_cache_bytes
        self._cache_key: Optional[tuple[int, ...]] = None
        self._cached: Optional[torch.Tensor] = None
        self._hits = self._misses = 0
        self._first_request = True
        self._lock = Lock()
        self.setup_seconds = perf_counter() - start

    def __enter__(self) -> Self:
        with self._lock:
            if self._pack is None:
                raise RuntimeError("Image session is closed")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._pack = None
            self._cached = None
            self._cache_key = None

    @torch.inference_mode()
    def run_request(
        self,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        output: Path,
        *,
        diagnostics: Optional[Path] = None,
        reference_image: Optional[Path] = None,
        fc1_precision: FC1Precision = "fp32_highest",
        edit_decoder: Optional[str] = None,
    ) -> dict:
        started = perf_counter()
        with self._lock:
            if self._pack is None:
                raise RuntimeError("Image session is closed")
            _validate_request(prompt, width, height, output)
            validate_decoder(
                "native" if edit_decoder is None else edit_decoder,
                reference_image is not None,
                width,
                height,
            )
            if reference_image is None and fc1_precision != "fp32_highest":
                raise ValueError("FC1 precision opt-in requires a Q4 reference edit")
            if reference_image is not None:
                if (
                    self._execution != "dag"
                    or self._pack.encoder.placement != "projection"
                    or self._cache_limit
                    or self._unpack != "cuda"
                ):
                    raise ValueError(
                        "Single-reference editing requires a CUDA DAG with projection-streamed Qwen and prompt caching disabled"
                    )
                _validate_edit_output(reference_image, output)
                fraction = torch.cuda.get_per_process_memory_fraction(self._device)
                if (
                    torch.cuda.get_allocator_backend() != "native"
                    or not 0 < fraction < 1
                ):
                    raise ValueError(
                        "Reference editing requires an explicitly enforced native memory limit"
                    )
                if fc1_precision == "tf32_first_five":
                    require_isolated_fc1_worker()
                    if (
                        not torch.cuda.is_tf32_supported()
                        or os.getenv("NVIDIA_TF32_OVERRIDE") == "0"
                    ):
                        raise ValueError(
                            "TF32 is unavailable or disabled on this device"
                        )
                if self._dtype == torch.float32 and (
                    torch.is_autocast_enabled("cuda")
                    or torch.get_float32_matmul_precision() != "highest"
                    or os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
                ):
                    raise ValueError(
                        "FP32 editing requires highest matmul precision outside FC1"
                    )
                if (
                    (width, height) != (512, 512)
                    or fc1_precision != "fp32_highest"
                    or self._denoiser == "q8"
                ):
                    cap_bytes = (
                        fraction
                        * torch.cuda.get_device_properties(self._device).total_memory
                    )
                    cap_mib = round(cap_bytes / (1 << 20))
                    if abs(cap_bytes - (cap_mib << 20)) >= 1:
                        raise ValueError(
                            "Expected the measured whole-MiB native allocator cap"
                        )
                    validate_edit_policy(
                        width,
                        height,
                        fc1_precision=fc1_precision,
                        denoiser=self._denoiser,
                        cap_mib=cap_mib,
                        dit_dtype=self._dit_dtype,
                        dit_slots=self._dit_slots,
                        dit_partition=self._dit_partition,
                        block_row_chunk=self._block_row_chunk,
                        attention_query_rows=self._attention_query_rows,
                        host_buffers=self._host_buffers,
                        chunk_mib=self._chunk_mib,
                        packed_cache_mib=self._packed_cache_mib,
                    )
                    if self._denoiser == "q8":
                        with _open_edit_reference(
                            reference_image, target=(width, height)
                        ) as image:
                            canvas = reference_geometry(*image.size)
                            geometry = estimate_geometry(
                                width,
                                height,
                                prompt,
                                reference_canvas=(canvas.width, canvas.height),
                                source_size=image.size,
                                denoiser=self._denoiser,
                                decoder=edit_decoder or "native",
                            )
                        if geometry.estimated_peak_bytes > cap_mib << 20:
                            raise ValueError(
                                "Q8 edit workload estimate exceeds the native allocator budget"
                            )
                    settings = torch.cuda.memory._snapshot(self._device)[
                        "allocator_settings"
                    ]
                    if (
                        settings.get("PYTORCH_CUDA_ALLOC_CONF")
                        != "expandable_segments:True"
                        or settings.get("expandable_segments") is not True
                    ):
                        raise ValueError(
                            "This edit profile requires active native expandable segments"
                        )
            edit_details: dict = {}
            try:
                with _stage_request_files(output, diagnostics) as (
                    image,
                    bundle,
                    publish,
                ):
                    return self._run(
                        self._pack,
                        prompt,
                        width,
                        height,
                        seed,
                        image,
                        bundle,
                        started,
                        publish,
                        edit_details=edit_details,
                        reference_image=reference_image,
                        edit_decoder=edit_decoder,
                        fc1_precision=fc1_precision,
                    )
            except BaseException as failure:
                if reference_image is not None:
                    # The output remains staged until publication succeeds.
                    failure.__dict__["h3_edit_observations"] = {
                        k: edit_details[k]
                        for k in (
                            "reference_rgb_sha256",
                            "fc1_precision",
                            "fc1_dispatch",
                        )
                        if k in edit_details
                    }
                # A phase may have queued kernels before its normal synchronization.
                if self._device.type == "cuda":
                    try:
                        torch.cuda.synchronize(self._device)
                    except BaseException as drain_error:
                        self._pack = None
                        self._cached = None
                        self._cache_key = None
                        failure.add_note(
                            f"Session closed after CUDA drain failed: {drain_error}"
                        )
                        cause = failure.__cause__ or failure.__context__
                        if cause is not None:
                            raise failure from cause
                        raise failure from drain_error
                raise

    def _run(
        self,
        resources: _Pack,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        output: Path,
        diagnostics: Optional[Path],
        started: float,
        publish: Callable[[], None],
        edit_details: dict,
        reference_image: Optional[Path] = None,
        fc1_precision: FC1Precision = "fp32_highest",
        edit_decoder: Optional[str] = None,
    ) -> dict:
        cuda = self._device
        torch.cuda.reset_peak_memory_stats(cuda)
        torch.cuda.memory.reset_peak_host_memory_stats()
        request_peak_allocated = request_peak_reserved = 0
        request_pinned_active = request_pinned_reserved = 0

        def collect_request_peaks() -> None:
            nonlocal request_peak_allocated, request_peak_reserved
            nonlocal request_pinned_active, request_pinned_reserved
            pinned = torch.cuda.memory.host_memory_stats()
            request_pinned_active = max(
                request_pinned_active, pinned["active_bytes.peak"]
            )
            request_pinned_reserved = max(
                request_pinned_reserved, pinned["allocated_bytes.peak"]
            )
            request_peak_allocated = max(
                request_peak_allocated, torch.cuda.max_memory_allocated(cuda)
            )
            request_peak_reserved = max(
                request_peak_reserved, torch.cuda.max_memory_reserved(cuda)
            )

        pack = resources.directory
        phase_stats: dict[str, dict] = {}
        samples: dict[str, torch.Tensor] = {}

        def guest_reads() -> Optional[int]:
            try:
                return device_read_bytes(pack)
            except OSError:
                return None

        def measure(name: str, run: Callable[[], T]) -> T:
            if name in phase_stats:
                raise RuntimeError(f"Repeated H3 request phase {name}")
            torch.cuda.synchronize(cuda)
            # Phase resets also clear the highs from work between measured phases.
            collect_request_peaks()
            torch.cuda.reset_peak_memory_stats(cuda)
            torch.cuda.memory.reset_peak_host_memory_stats()
            guest_before = guest_reads()
            disk_before = process_read_bytes()
            start = perf_counter()
            try:
                result = run()
                torch.cuda.synchronize(cuda)
            except EOFError as cause:
                # Short streamed reads are execution failures at the request boundary.
                failure = RuntimeError(str(cause))
                failure.__dict__["h3_phase"] = name
                raise failure from cause
            except RuntimeError as error:
                error.__dict__["h3_phase"] = name
                raise
            pinned = torch.cuda.memory.host_memory_stats()
            disk_after = process_read_bytes()
            guest_after = guest_reads()
            phase_stats[name] = {
                "pinned_active_peak_bytes": pinned["active_bytes.peak"],
                "pinned_reserved_peak_bytes": pinned["allocated_bytes.peak"],
                "seconds": perf_counter() - start,
                "guest_device_read_bytes": (
                    guest_after - guest_before
                    if guest_before is not None and guest_after is not None
                    else None
                ),
                "process_storage_read_bytes": (
                    disk_after - disk_before
                    if disk_before is not None and disk_after is not None
                    else None
                ),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(cuda),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(cuda),
            }
            if reference_image is not None:
                phase_stats[name]["process_rss_high_water_at_phase_end_bytes"] = (
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
                )
            return result

        image_dir = pack / "image"
        start = perf_counter()
        if reference_image is None:
            ids = resources.tokenizer.encode(prompt, add_special_tokens=False).ids[
                :4096
            ]
        else:
            # The conditioning stage builds the actual multimodal token sequence.
            ids = []
            qwen_reads_before = resources.encoder.weights.completed_file_read_bytes
            dit_reads_before = resources.denoiser.completed_file_read_bytes
            request_disk_before, request_guest_before = (
                process_read_bytes(),
                guest_reads(),
            )
        tokens = torch.tensor([ids], device="cpu", dtype=torch.long)
        noise = torch.randn(
            1,
            self._latent_channels,
            height // self._compression,
            width // self._compression,
            device="cpu",
            dtype=torch.float32,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        )

        key = tuple(ids)
        cached = self._cached
        hit = cached is not None and key == self._cache_key
        candidate: Optional[torch.Tensor] = None
        cache: dict = {}
        step_seconds: list[float] = []

        def encode(ids: torch.Tensor) -> torch.Tensor:
            nonlocal candidate
            if cached is not None and hit:
                features = measure("encode", lambda: cached.to(device=cuda, copy=True))
            else:
                features = measure("encode", lambda: resources.encoder(ids))
            if (
                not hit
                and features.numel() * features.element_size() <= self._cache_limit
            ):
                candidate = features
            if diagnostics is not None:
                samples.update(tokens=ids, noise=noise, prompt_features=features.cpu())
            return features

        def sample(
            features: torch.Tensor,
            initial: torch.Tensor,
            reference_latent: Optional[torch.Tensor] = None,
            visual: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            step_start = perf_counter()

            def capture(step: int, latent: torch.Tensor) -> None:
                nonlocal step_start
                samples[f"step_{step}"] = latent.cpu()
                now = perf_counter()
                step_seconds.append(now - step_start)
                step_start = now

            def sample_target() -> torch.Tensor:
                target = sample_q4_image_latents(
                    resources.denoiser,
                    features,
                    initial.to(cuda),
                    dtype=self._dtype,
                    on_step=capture if diagnostics else None,
                    packed_cache_bytes=self._packed_cache_mib << 20,
                    block_row_chunk=self._block_row_chunk,
                    attention_query_rows=self._attention_query_rows,
                    cache_stats=cache,
                    reference=(
                        ImageReference(reference_latent, visual)
                        if reference_latent is not None and visual is not None
                        else None
                    ),
                    fc1_precision=fc1_precision,
                    dispatch_stats=edit_details
                    if reference_image is not None
                    else None,
                    fc1_diagnostics=diagnostics is not None,
                    execution=self._execution,
                    dit_slots=self._dit_slots,
                    dit_partition=self._dit_partition,
                )
                if not torch.isfinite(target).all().item():
                    raise RuntimeError("H3 sampler produced a nonfinite target latent")
                return target

            latents = measure("sample", sample_target)
            if diagnostics is not None:
                samples["latents"] = latents.cpu()
            return latents

        def decode(latents: torch.Tensor) -> torch.Tensor:
            def load_and_decode() -> torch.Tensor:
                codec = load_image_decoder(image_dir, cuda, preallocate_tiles=True)
                if edit_decoder in ("quintic-v1", "quintic-v2"):
                    from infeream.workflows.h3_image.edit_decoder import (
                        decode_edit_quintic_v1,
                        decode_edit_quintic_v2,
                    )

                    if edit_decoder == "quintic-v1":
                        return decode_edit_quintic_v1(codec, latents)
                    return decode_edit_quintic_v2(codec, latents)
                raw = decode_raw_image_latents(codec, latents)
                del codec
                # RGB clipping would turn +/-infinity into valid endpoint colors.
                # Reduce to scalars before conversion to avoid a full-frame mask.
                low, high = torch.aminmax(raw)
                if not (torch.isfinite(low) & torch.isfinite(high)).item():
                    raise RuntimeError("H3 request produced nonfinite decoder output")
                return decoder_output_to_rgb(raw)

            return measure("decode", load_and_decode)

        if reference_image is not None:
            from infeream.adapters.h3.reference_pixels import prepare_reference_pixels
            from infeream.module.encoders.vision import VisionConfig
            from infeream.workflows.h3_image.edit_conditioning import (
                encode_edit_conditioning,
                verify_edit_processor,
            )
            from infeream.workflows.h3_image.reference_vae import (
                encode_reference_latent,
            )

            processor_digest = verify_edit_processor(
                image_dir / "processor/preprocessor_config.json"
            )
            vision = VisionConfig.from_dict(
                read_config_object(
                    image_dir / "text_encoder/config.json", "vision_config"
                )
            )
            with _open_edit_reference(
                reference_image, target=(width, height)
            ) as source:
                geometry = reference_geometry(*source.size)
                source_rgb = np.array(source, dtype=np.uint8)
            edit_details["reference_geometry"] = asdict(geometry)
            source_digest = hashlib.sha256(memoryview(source_rgb)).hexdigest()
            source_tensor = (
                torch.from_numpy(source_rgb)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
                .div_(255)
            )
            del source_rgb
            edit_details.update(
                processor_sha256=processor_digest,
                reference_rgb_sha256=source_digest,
                edit_decoder=edit_decoder or "legacy-v1",
            )

            def condition(rgb):
                nonlocal ids
                result = measure(
                    "condition",
                    lambda: encode_edit_conditioning(
                        resources.encoder,
                        resources.tokenizer,
                        prompt,
                        rgb,
                        vision=vision,
                    ),
                )
                ids = result.token_ids[0].tolist()
                edit_details["reference_vision_tokens"] = (
                    int(result.vision_mask.sum().item()) - 2
                )
                if diagnostics is not None:
                    samples.update(
                        tokens=result.token_ids.cpu(),
                        visual_tokens=result.vision_mask.cpu(),
                        noise=noise,
                        prompt_features=result.features.cpu(),
                    )
                return result.features, result.vision_mask

            def encode_reference(rgb):
                ref = measure(
                    "reference_encode",
                    lambda: encode_reference_latent(
                        image_dir,
                        prepare_reference_pixels(rgb),
                        device=cuda,
                        seed=seed,
                    ),
                )
                edit_details["reference_latent_shape"] = list(ref.shape)
                edit_details["reference_image_tokens"] = (ref.shape[-2] // 2) * (
                    ref.shape[-1] // 2
                )
                if diagnostics is not None:
                    samples["reference_latent"] = ref.cpu()
                return ref

            latents, pixels = run_edit_phase_dag(
                source_tensor, noise, condition, encode_reference, sample, decode
            )
        elif self._execution == "dag":
            latents, pixels = _run_phase_dag(tokens, noise, encode, sample, decode)
        else:
            latents = sample(encode(tokens), noise)
            pixels = decode(latents)
        expected = EDIT_PHASE_ORDERS if reference_image is not None else (TEXT_PHASES,)
        if tuple(phase_stats) not in expected:
            raise RuntimeError(
                f"H3 request observed {tuple(phase_stats)}, expected {expected}"
            )
        setup = self.setup_seconds if self._first_request else 0.0
        total = perf_counter() - start + setup
        if not torch.isfinite(pixels).all().item():
            raise ValueError("H3 request produced nonfinite values")
        raw = (pixels[0].permute(1, 2, 0).float() * 255).round().byte().cpu().numpy()
        if output.suffix.lower() in (".png", ".apng"):
            digest = save_verified_png(raw, output, (width, height))
            edit_details["target_rgb_sha256"] = digest
        else:
            with Image.fromarray(raw) as image:
                image.save(output)
        if diagnostics is not None:
            samples["pixels"] = pixels.cpu()
            save_file(samples, diagnostics / "request.safetensors")
        if reference_image is not None:
            edit_details["gguf_file_read_bytes"] = {
                "qwen": resources.encoder.weights.completed_file_read_bytes
                - qwen_reads_before,
                "dit": resources.denoiser.completed_file_read_bytes - dit_reads_before,
            }
            disk_after, guest_after = process_read_bytes(), guest_reads()
            edit_details["request_process_storage_read_bytes"] = (
                disk_after - request_disk_before
                if disk_after is not None and request_disk_before is not None
                else None
            )
            edit_details["request_guest_device_read_bytes"] = (
                guest_after - request_guest_before
                if guest_after is not None and request_guest_before is not None
                else None
            )
        report = dict(
            **edit_details,
            fc1_precision_requested=fc1_precision,
            task="reference_edit" if reference_image is not None else "text_to_image",
            denoiser_file=denoiser_filename(self._denoiser),
            sampler_sigmas=list(PDD_SIGMAS),
            prompt=prompt,
            seed=seed,
            width=width,
            height=height,
            target_latent_shape=list(noise.shape),
            target_image_tokens=(width // 32) * (height // 32),
            joint_sequence_length=len(ids)
            + (width // 32) * (height // 32)
            + edit_details.get("reference_image_tokens", 0),
            token_ids=ids,
            device=str(cuda),
            decoder=edit_decoder
            if edit_decoder in ("quintic-v1", "quintic-v2")
            else "native",
            execution=self._execution,
            dit_slots=self._dit_slots,
            dit_partition=self._dit_partition,
            qwen_placement=resources.encoder.placement,
            qwen_weight_storage_bytes=resources.encoder.weight_storage_bytes,
            request_stage_order=list(phase_stats),
            seconds_to_device_rgb=total,
            phases=phase_stats,
            unpack=self._unpack,
            dit_dtype=self._dit_dtype,
            denoiser=self._denoiser,
            vae_assembly=edit_decoder
            if edit_decoder in ("quintic-v1", "quintic-v2")
            else "preallocated",
            dit_rotary=(
                "scratch-reuse" if self._dtype == torch.bfloat16 else "out-of-place"
            ),
            block_row_chunk=self._block_row_chunk,
            attention_query_rows=self._attention_query_rows,
            host_buffers=self._host_buffers,
            chunk_mib=self._chunk_mib,
            diagnostic_step_seconds=step_seconds,
            packed_cache=cache,
            diagnostics_enabled=diagnostics is not None,
            gpu=torch.cuda.get_device_name(cuda),
            torch=str(torch.__version__),
            gguf=version("gguf"),
        )

        old_bytes = cached.untyped_storage().nbytes() if cached is not None else 0
        admission_start = perf_counter()
        candidate_cpu = (
            candidate.to(device="cpu", copy=True, memory_format=torch.contiguous_format)
            if candidate is not None
            else None
        )
        admission_seconds = (
            perf_counter() - admission_start if candidate_cpu is not None else 0.0
        )
        new_bytes = (
            candidate_cpu.untyped_storage().nbytes() if candidate_cpu is not None else 0
        )
        collect_request_peaks()
        report.update(
            request_peak_allocated_bytes=request_peak_allocated,
            request_peak_reserved_bytes=request_peak_reserved,
            request_pinned_active_peak_bytes=request_pinned_active,
            request_pinned_reserved_peak_bytes=request_pinned_reserved,
            session_setup_seconds=self.setup_seconds,
            session_first_request=self._first_request,
            conditioning_cache={
                "hit": hit,
                "hits": self._hits + int(hit),
                "misses": self._misses + int(not hit),
                "max_bytes": self._cache_limit,
                "charged_bytes": new_bytes or old_bytes,
                "admission_host_payload_peak_bytes": old_bytes + new_bytes,
                "admission_seconds": admission_seconds,
            },
            process_rss_high_water_bytes=resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss
            * 1024,
            seconds_to_return=perf_counter() - started + setup,
        )
        if diagnostics is not None:
            (diagnostics / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        publish()
        if candidate_cpu is not None:
            self._cached = candidate_cpu
            self._cache_key = key
        self._hits += int(hit)
        self._misses += int(not hit)
        self._first_request = False
        return report
