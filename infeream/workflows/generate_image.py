"""H3 text-to-image inference from token IDs and an initial latent noise tensor."""

import json
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import pairwise
from math import sqrt
from pathlib import Path
from typing import Optional, Union

import torch
from torch import Tensor

from infeream.graph import GraphNode, ModelDAG, TensorDependency
from infeream.graph.loop import LoopRegion
from infeream.module.codecs.visual import ImageCodec
from infeream.module.denoisers.image import ImageConfig, ImageDenoiser
from infeream.module.encoders.qwen import QwenTextEncoder
from infeream.runtime import StreamingSession
from infeream.workflows.stream_image import open_block_session


def generate_image(
    encoder: QwenTextEncoder,
    denoiser: ImageDenoiser,
    codec: ImageCodec,
    tokens: Tensor,
    noise: Tensor,
    sigmas: Sequence[float],
    *,
    encoder_depth: int = 50,
) -> Tensor:
    """Return resident RGB pixels in [0, 1] for equal-length, unpadded text prompts."""
    return _generate_image(
        encoder, denoiser, codec, tokens, noise, sigmas, encoder_depth, None
    )


class _ImageGenerationSession:
    """A persistent indexed block stack shared across H3 image requests."""

    def __init__(self, config: ImageConfig, blocks: StreamingSession):
        self._boundary_config = replace(config, num_layers=0)
        self._blocks: Optional[StreamingSession] = blocks

    def generate_image(
        self,
        encoder: QwenTextEncoder,
        boundaries: ImageDenoiser,
        codec: ImageCodec,
        tokens: Tensor,
        noise: Tensor,
        sigmas: Sequence[float],
        *,
        encoder_depth: int = 50,
    ) -> Tensor:
        """Generate RGB pixels with caller-owned components on the session device."""
        blocks = self._blocks
        if blocks is None:
            raise RuntimeError("Image generation session is closed")
        if boundaries.config != self._boundary_config or len(
            boundaries.transformer_blocks
        ):
            raise ValueError(
                "Supply a matching boundary-only denoiser with zero layers"
            )
        if noise.device != blocks.device:
            raise ValueError("Latent noise must be on the block session device")
        return _generate_image(
            encoder,
            boundaries,
            codec,
            tokens,
            noise,
            sigmas,
            encoder_depth,
            blocks,
        )


@contextmanager
def open_image_generation_session(
    config: ImageConfig,
    index: Path,
    *,
    dtype: torch.dtype,
    pinned_cap_bytes: int,
    group_size: int = 1,
    slots: int = 2,
    chunk_count: int = 2,
    reader_method: str = "pread",
    device: Union[str, torch.device] = "cuda",
) -> Generator[_ImageGenerationSession]:
    """Open transformer_blocks.0 through transformer_blocks.N-1 from a DiT index."""
    if config.num_layers < 1:
        raise ValueError("The full denoiser config must declare at least one layer")
    names = (f"transformer_blocks.{i}" for i in range(config.num_layers))
    prefixes = {name: name for name in names}
    indexed_layers = {
        ".".join(key.split(".", 2)[:2])
        for key in json.loads(index.read_text())["weight_map"]
        if key.startswith("transformer_blocks.")
    }
    if indexed_layers != prefixes.keys():
        raise ValueError(
            "Indexed transformer blocks differ from the full denoiser config"
        )
    with open_block_session(
        config,
        index,
        prefixes,
        dtype=dtype,
        pinned_cap_bytes=pinned_cap_bytes,
        group_size=group_size,
        slots=slots,
        chunk_count=chunk_count,
        reader_method=reader_method,
        device=device,
    ) as blocks:
        session = _ImageGenerationSession(config, blocks)
        try:
            yield session
        finally:
            session._blocks = None


@torch.inference_mode()
def _generate_image(
    encoder: QwenTextEncoder,
    denoiser: ImageDenoiser,
    codec: ImageCodec,
    tokens: Tensor,
    noise: Tensor,
    sigmas: Sequence[float],
    encoder_depth: int,
    blocks: Optional[StreamingSession],
) -> Tensor:
    latents = _sample_latents(
        encoder, denoiser, tokens, noise, sigmas, encoder_depth, blocks
    )

    return decode_image_latents(codec, latents)


@torch.inference_mode()
def decode_image_latents(codec: ImageCodec, latents: Tensor) -> Tensor:
    """Restore the codec's latent units and convert its decoder output to RGB."""

    return decoder_output_to_rgb(decode_raw_image_latents(codec, latents))


def _image_channels(values: Sequence[float], like: Tensor) -> Tensor:
    return torch.tensor(values, device=like.device, dtype=torch.float32).view(
        1, -1, 1, 1
    )


@torch.inference_mode()
def decode_raw_image_latents(codec: ImageCodec, latents: Tensor) -> Tensor:
    """Restore latent units and decode to FP32 decoder-space pixels."""
    if codec.config.latents_std is not None:
        latents = latents * _image_channels(codec.config.latents_std, latents)
    if codec.config.latents_mean is not None:
        latents = latents + _image_channels(codec.config.latents_mean, latents)
    return codec.decode(latents.to(next(codec.parameters()).dtype)).float()


@torch.inference_mode()
def decoder_output_to_rgb(decoded: Tensor) -> Tensor:
    """Convert FP32 decoder-space pixels to RGB using a fresh product tensor."""
    pixels = decoded * _image_channels((0.229, 0.224, 0.225), decoded)
    return pixels.add_(_image_channels((0.485, 0.456, 0.406), decoded)).clamp_(0, 1)


def _sample_latents(
    encoder: QwenTextEncoder,
    denoiser: ImageDenoiser,
    tokens: Tensor,
    noise: Tensor,
    sigmas: Sequence[float],
    encoder_depth: int,
    blocks: Optional[StreamingSession],
) -> Tensor:
    if (
        tokens.ndim != 2
        or tokens.size(0) != noise.size(0)
        or tokens.device != noise.device
    ):
        raise ValueError(
            "Token IDs and latent noise must share a device and batch size"
        )
    state = _prepare_image_sampling(noise, denoiser.config, tokens.size(1), sigmas)
    text_features = denoiser.project_text(encoder(tokens, depth=encoder_depth))
    cos, sin = denoiser.rope(state.positions)
    embeddings = denoiser.time_embedder(
        denoiser.time_proj(state.times).to(denoiser.time_embedder.linear_1.weight.dtype)
    )

    def velocity(step: int, patches: Tensor) -> Tensor:
        embedding = embeddings[step : step + 1]
        projected = denoiser.proj_in(patches.to(denoiser.proj_in.weight.dtype))
        hidden = torch.cat((text_features, projected.to(text_features.dtype)), dim=1)
        del projected
        if blocks is None:
            for block in denoiser.transformer_blocks:
                hidden = block(hidden, embedding, state.tags, cos, sin)
        else:
            hidden = blocks.run(hidden, (embedding, state.tags, cos, sin)).output
        return denoiser.finish(hidden, embedding, state.indices, state.image, step)

    return state.sample(velocity)


# Boundary tensors are bound once in the caller's velocity closure. The
# internal DiT chain keeps its own single-pass block plan and slot fences.
_DENOISING_BODY = ModelDAG(
    nodes=(
        GraphNode("projection", ("patches", "conditioning"), ("hidden",)),
        GraphNode("modulation", ("step", "conditioning"), ("embedding",)),
        GraphNode(
            "block_chain", ("hidden", "embedding", "conditioning"), ("residual",)
        ),
        GraphNode("pdd", ("residual", "step", "conditioning"), ("velocity",)),
        GraphNode(
            "update", ("patches", "step", "schedule", "velocity"), ("next_patches",)
        ),
    ),
    inputs=("patches", "step", "conditioning", "schedule"),
    tensor_dependencies=(
        TensorDependency(None, "patches", "projection", "patches"),
        TensorDependency(None, "conditioning", "projection", "conditioning"),
        TensorDependency(None, "step", "modulation", "step"),
        TensorDependency(None, "conditioning", "modulation", "conditioning"),
        TensorDependency("projection", "hidden", "block_chain", "hidden"),
        TensorDependency("modulation", "embedding", "block_chain", "embedding"),
        TensorDependency(None, "conditioning", "block_chain", "conditioning"),
        TensorDependency("block_chain", "residual", "pdd", "residual"),
        TensorDependency(None, "step", "pdd", "step"),
        TensorDependency(None, "conditioning", "pdd", "conditioning"),
        TensorDependency(None, "patches", "update", "patches"),
        TensorDependency(None, "step", "update", "step"),
        TensorDependency(None, "schedule", "update", "schedule"),
        TensorDependency("pdd", "velocity", "update", "velocity"),
    ),
)


def h3_denoising_loop(iterations: int) -> LoopRegion:
    """Describe one request's repeated H3 velocity and packed solver update."""
    return LoopRegion(
        _DENOISING_BODY, iterations, "patches", ("update", "next_patches"), "step"
    )


@dataclass
class _ImageSampling:
    patches: Tensor
    positions: Tensor
    tags: Tensor
    indices: Tensor
    image: Tensor
    schedule: Tensor
    times: Tensor
    grid: tuple[int, int]
    patch_size: tuple[int, int]
    channels: int

    def sample(
        self,
        velocity: Callable[[int, Tensor], Tensor],
        on_step: Optional[Callable[[int, Tensor], None]] = None,
    ) -> Tensor:
        region = h3_denoising_loop(len(self.times))

        def execute_step(step: int, patches: Tensor) -> Tensor:
            time = self.times[step]
            clean = patches + (1 - time) * velocity(step, patches).float()
            ratio = self.schedule[step + 1] / self.schedule[step]
            patches = ratio * patches + (1 - ratio) * clean
            if on_step is not None:
                on_step(step, self._unpack(patches))
            return patches

        return self._unpack(region.run(self.patches, execute_step))

    def _unpack(self, patches: Tensor) -> Tensor:
        gh, gw = self.grid
        ph, pw = self.patch_size
        return (
            patches.reshape(-1, gh, gw, self.channels, ph, pw)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(-1, self.channels, gh * ph, gw * pw)
        )


def _prepare_image_sampling(
    noise: Tensor, config: ImageConfig, length: int, sigmas: Sequence[float]
) -> _ImageSampling:
    batch, channels, height, width = noise.shape
    temporal, ph, pw = config.patch_size
    if temporal != 1 or height % ph or width % pw or channels != config.in_channels:
        raise ValueError("Latent dimensions must match the image patch configuration")
    steps = len(sigmas) - 1
    if (
        not 1 <= steps <= config.num_pdd_heads
        or sigmas[-1] != 0
        or any(not 0 <= right < left <= 1 for left, right in pairwise(sigmas))
    ):
        raise ValueError(
            "Supply decreasing sigmas ending at zero and one head per step"
        )
    grid_h, grid_w = height // ph, width // pw
    patches = (
        noise.reshape(batch, channels, grid_h, ph, grid_w, pw)
        .permute(0, 2, 4, 1, 3, 5)
        .flatten(3)
        .flatten(1, 2)
        .float()
    )
    rows = torch.arange(length + grid_h * grid_w, device=noise.device)
    image = rows[length:]
    positions = torch.zeros(rows.size(0), 3, dtype=torch.float64, device=noise.device)
    positions[:length, 0] = rows[:length]
    positions[length:, 0] = length
    axes = []
    for pixels, count in ((height, grid_h), (width, grid_w)):
        ratio = pixels / sqrt(height * width)
        axis = torch.arange(count, dtype=positions.dtype, device=noise.device)
        axes.append(32 * ((1 - ratio) / 2 + axis * (ratio / count)))
    positions[length:, 1:] = torch.stack(
        torch.meshgrid(*axes, indexing="ij"), -1
    ).reshape(-1, 2)
    tags = (rows < length).long()
    indices = torch.zeros_like(rows)
    times = torch.tensor(
        [1 - sigma for sigma in sigmas], device=noise.device, dtype=torch.float32
    )
    schedule = 1 - times
    return _ImageSampling(
        patches,
        positions,
        tags,
        indices,
        image,
        schedule,
        1 - schedule[:-1],
        (grid_h, grid_w),
        (ph, pw),
        channels,
    )
