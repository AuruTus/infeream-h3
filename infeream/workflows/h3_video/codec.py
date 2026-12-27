"""H3 video decoding and atomic PNG and GIF publication."""

import re
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory, mkdtemp

import torch
from safetensors import SafetensorError, safe_open
from torch import Tensor

from infeream.adapters.h3.video_geometry import VideoGeometry, resolve_video_geometry
from infeream.module.codecs.visual import VideoCodec, VideoCodecConfig, VisualCodec


def _stock_video_parameter(name: str) -> str:
    if name.startswith("encoder.down_blocks."):
        name = name.replace("encoder.down_blocks.", "encoder.down.", 1)
        name = name.replace(".resnets.", ".block.")
        name = name.replace(".downsamplers.0.conv.", ".downsample.conv.")
        return name.replace(".conv_shortcut.", ".nin_shortcut.")
    name = name.replace("decoder.proj_in.", "decoder.x_embedder.")
    name = re.sub(r"\.attn\.to_[qkv]\.", ".attn.to_qkv.", name)
    name = name.replace(".attn.to_out.0.", ".attn.to_out.")
    name = name.replace(".ff.net.0.proj.", ".ff.w1.")
    return name.replace(".ff.net.2.", ".ff.w2.")


@torch.no_grad()
def load_video_vae_decoder(
    checkpoint: Path,
    device: str | torch.device = "cpu",
    *,
    decoder_head_dim: int = 64,
    include_encoder: bool | None = None,
    dtype: torch.dtype = torch.float32,
) -> VideoCodec:
    """Load a stock decoder. By default include the encoder if present.

    True requires encoder weights, False skips them entirely.

    The checkpoint records the hidden width via the input projection. Since Q/K
    gains are non-affine, the head partition is implicit. Use the stock 64-channel
    head width unless the checkpoint was built with a different partition.
    Use the meta device for header-only admission without reading tensor values.
    """
    with _load_stock(
        checkpoint, device, decoder_head_dim, include_encoder, dtype, encoder_only=False
    ) as codec:
        return codec


@torch.no_grad()
def load_video_vae_encoder(
    checkpoint: Path, *, device: str | torch.device = "cpu"
) -> VideoCodec:
    """Materialize only the FP32 encoder and quantization convolution."""
    with _load_stock(
        checkpoint, device, 64, True, torch.float32, encoder_only=True
    ) as codec:
        return codec


def streamed_video_vae_bytes(codec: VideoCodec) -> int:
    """Count decoder boundaries, RoPE and one block at loaded (or meta) precision."""
    decoder = codec.decoder
    return sum(
        tensor.nbytes
        for module in (codec.post_quant_conv, decoder)
        for name, tensor in (*module.named_parameters(), *module.named_buffers())
        if not name.startswith("transformer_blocks.")
        or name.startswith("transformer_blocks.0.")
    )


@torch.inference_mode()
def decode_video_latents_streamed(
    checkpoint: Path,
    latents: Tensor,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    frames: int | None = None,
    decoder_head_dim: int = 64,
) -> Tensor:
    """Decode to CPU FP32 RGB with a single request-local block slot."""
    with _load_stock(
        checkpoint,
        device,
        decoder_head_dim,
        False,
        dtype,
        encoder_only=False,
        streaming=True,
    ) as codec:
        return decode_video_latents(codec, latents, frames=frames)


def _tile_budget(device: torch.device) -> int:
    """Limit extra tile state to 512 MiB and leave 2 GiB for decode scratch."""
    free, total = torch.cuda.mem_get_info(device)
    limit = int(total * torch.cuda.get_per_process_memory_fraction(device))
    available = min(free, limit - torch.cuda.memory_reserved(device))
    return max(0, min(512 << 20, available - (2 << 30)))


def _stock_config(
    source: safe_open,
    decoder_head_dim: int,
    include_encoder: bool | None,
    inspect_only: bool,
) -> tuple[VideoCodecConfig, bool, set[str]]:
    """Resolve the shared decoder layout and the keys selected for loading."""
    keys = set(source.keys())

    def shape(name: str) -> list[int]:
        if name not in keys:
            raise ValueError(f"Missing stock video VAE parameter: {name}")
        return source.get_slice(name).get_shape()

    blocks = {
        int(match[1])
        for key in keys
        if (match := re.fullmatch(r"decoder\.transformer_blocks\.(\d+)\.scale1", key))
    }
    if not blocks or blocks != set(range(len(blocks))):
        raise ValueError("Stock video VAE requires contiguous decoder scale1 keys")
    if (source.metadata() or {}).get("h3_t1_direct") == "true":
        raise ValueError("Stock video VAE loader requires repeated-clip still decoding")

    input_shape = shape("decoder.x_embedder.weight")
    if len(input_shape) != 2:
        raise ValueError("Invalid stock video VAE input projection shape")
    width = input_shape[0]
    if decoder_head_dim <= 0 or width <= 0 or width % decoder_head_dim:
        raise ValueError("Stock video VAE hidden width must divide into whole heads")

    defaults = VideoCodecConfig()
    has_encoder = any(key.startswith(("encoder.", "quant_conv.")) for key in keys)
    if include_encoder and not has_encoder:
        raise ValueError("Keyframe requires a stock video VAE encoder")
    if include_encoder is False:
        keys = {key for key in keys if not key.startswith(("encoder.", "quant_conv."))}
        has_encoder = False
    encoder_widths = defaults.block_out_channels
    if has_encoder:
        norm_shapes = [
            shape(f"encoder.down.{i}.block.0.norm2.weight")
            for i in range(len(encoder_widths))
        ]
        if any(len(dims) != 1 or dims[0] <= 0 for dims in norm_shapes):
            raise ValueError("Invalid stock video VAE encoder widths")
        encoder_widths = tuple(dims[0] for dims in norm_shapes)

    mean, std = defaults.latents_mean, defaults.latents_std
    stat_keys = {"latents_mean", "latents_std"}
    if keys & stat_keys:
        stats = []
        for key in sorted(stat_keys):
            if shape(key) != [defaults.latent_channels]:
                raise ValueError(f"Invalid stock video VAE statistics: {key}")
            if source.get_slice(key).get_dtype() not in ("F16", "F32"):
                raise ValueError(f"Invalid stock video VAE statistics: {key}")
            if inspect_only:
                continue
            value = source.get_tensor(key)
            if not value.isfinite().all():
                raise ValueError(f"Invalid stock video VAE statistics: {key}")
            stats.append(tuple(value.tolist()))
        if stats:
            mean, std = stats
        if min(std) <= 0:
            raise ValueError(
                "Stock video VAE latent standard deviations must be positive"
            )

    config = VideoCodecConfig(
        decoder_num_layers=len(blocks),
        decoder_num_attention_heads=width // decoder_head_dim,
        decoder_attention_head_dim=decoder_head_dim,
        block_out_channels=encoder_widths,
        latents_mean=mean,
        latents_std=std,
    )
    return config, has_encoder, keys - stat_keys


@contextmanager
def _load_stock(
    checkpoint: Path,
    device: str | torch.device,
    decoder_head_dim: int,
    include_encoder: bool | None,
    dtype: torch.dtype,
    *,
    encoder_only: bool,
    streaming: bool = False,
) -> Generator[VideoCodec]:
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Unsupported video VAE dtype")
    inspect_only = torch.device(device).type == "meta"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Expected a video VAE checkpoint file: {checkpoint}")
    try:
        handle = safe_open(
            checkpoint,
            framework="pt",
            device="cpu",
            backend="pread" if streaming else "mmap",
        )
    except SafetensorError as exc:
        raise ValueError(f"Invalid video VAE Safetensors header: {checkpoint}") from exc
    with handle as source:
        config, has_encoder, keys = _stock_config(
            source, decoder_head_dim, include_encoder, inspect_only
        )
        # Allocate directly at compute precision, without a temporary FP32 model.
        with torch.device("meta"):
            layout = replace(config, decoder_num_layers=1) if streaming else config
            codec = VideoCodec(layout, decode_only=not has_encoder).to(dtype=dtype)
        if not encoder_only:
            # RMSNorm consumes FP32 residuals. Keep its gains and RoPE in FP32.
            for block in codec.decoder.transformer_blocks:
                block.norm1.float()
                block.norm2.float()
            codec.decoder.freq = codec.decoder.freq.float()
        if encoder_only:
            del codec.decoder, codec.post_quant_conv
            keys = {
                key
                for key in keys
                if not key.startswith(("decoder.", "post_quant_conv."))
            }
        if not inspect_only:
            codec.to_empty(device=device)
            if not encoder_only:
                codec.decoder.freq = codec.decoder.rotary_frequencies(config, 3).to(
                    device
                )
        codec.eval()
        targets: dict[str, list[tuple[str, Tensor]]] = {}

        def register(name: str, param: Tensor) -> None:
            targets.setdefault(_stock_video_parameter(name), []).append((name, param))

        if streaming:
            # Each layer's header is validated against the same physical parameters.
            slot = codec.decoder.transformer_blocks.pop(0)
            for i in range(config.decoder_num_layers):
                for name, param in slot.named_parameters():
                    register(f"decoder.transformer_blocks.{i}.{name}", param)
        for name, param in codec.named_parameters():
            register(name, param)
        missing = targets.keys() - keys
        unexpected = keys - targets.keys() - {"decoder.mask_token"}
        if missing or unexpected:
            raise ValueError(
                f"Stock video VAE key mismatch (missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)})"
            )

        for key, params in targets.items():
            header = source.get_slice(key)
            expected = params[0][1].shape
            if len(params) == 3:
                expected = (3 * expected[0], *expected[1:])
            if tuple(header.get_shape()) != expected or header.get_dtype() != "F16":
                raise ValueError(f"Incompatible stock FP16 video VAE parameter: {key}")

        def prepared(key: str) -> Iterator[Tensor]:
            params = targets[key]
            value = source.get_tensor(key)
            if len(params) == 3:
                parts = value.unflatten(
                    0, (config.decoder_num_attention_heads, 3, decoder_head_dim)
                ).unbind(1)
                projections = dict(zip(("to_q", "to_k", "to_v"), parts, strict=True))
                for name, _ in params:
                    yield projections[name.split(".")[-2]].flatten(0, 1)
            elif ".ff.w1." in key:
                gate, up = value.chunk(2)
                yield torch.cat((up, gate))
            else:
                yield value

        def copy_weight(key: str) -> None:
            for (_, param), value in zip(targets[key], prepared(key), strict=True):
                param.copy_(value)

        layers: list[list[str]] = [[] for _ in range(config.decoder_num_layers)]
        if not inspect_only:
            for key in targets:
                if streaming and key.startswith("decoder.transformer_blocks."):
                    layers[int(key.split(".")[2])].append(key)
                else:
                    copy_weight(key)

        if streaming:

            def load_layers() -> Generator[None]:
                if torch.device(device).type != "cuda":
                    for layer in layers:
                        for key in layer:
                            copy_weight(key)
                        yield
                    return
                params = [param for key in layers[0] for _, param in targets[key]]
                buffers = [
                    [
                        torch.empty_like(param, device="cpu", pin_memory=True)
                        for param in params
                    ]
                    for _ in range(2)
                ]
                copied = [torch.cuda.Event() for _ in buffers]

                @torch.inference_mode()
                def fill(index: int) -> None:
                    values = (v for key in layers[index] for v in prepared(key))
                    for buf, value in zip(buffers[index % 2], values, strict=True):
                        buf.copy_(value)

                # A single reader owns the source until join. Only return a
                # pinned slot to it after its last DMA. Current stream order
                # protects the device weights through all tile forwards.
                with ThreadPoolExecutor(max_workers=1) as reader:
                    pending = reader.submit(fill, 0)
                    for index in range(len(layers)):
                        pending.result()
                        slot_id = index % 2
                        if index + 1 < len(layers):
                            if index:
                                copied[1 - slot_id].synchronize()
                            pending = reader.submit(fill, index + 1)
                        for param, buf in zip(params, buffers[slot_id], strict=True):
                            param.copy_(buf, non_blocking=True)
                        copied[slot_id].record(torch.cuda.current_stream(device))
                        yield

            def run_tiles(tiles: list[Tensor]) -> Iterator[Tensor]:
                # The generator owns all states until projection. The current
                # stream orders prepare, block updates and projection. RoPE
                # depends only on the grid within this decoder invocation.
                target = codec.post_quant_conv.weight.device
                budget = (
                    _tile_budget(target)
                    if target.type == "cuda" and len(tiles) > 1
                    else 0
                )
                rotations: dict[tuple[int, ...], tuple[Tensor, Tensor]] = {}
                states = []
                for tile in tiles:
                    hidden, cos, sin, count, grid = codec.decoder.prepare_tokens(
                        codec.post_quant_conv(tile)
                    )
                    if grid not in rotations:
                        cost = cos.nbytes + sin.nbytes
                        if len(tiles) == 1 or cost <= budget:
                            rotations[grid] = cos, sin
                            budget -= cost
                        else:
                            rotations[grid] = cos.cpu(), sin.cpu()
                    cos, sin = rotations[grid]
                    if len(tiles) > 1 and hidden.nbytes > budget:
                        hidden = hidden.cpu()
                    else:
                        budget -= hidden.nbytes
                    states.append((hidden, cos, sin, count, grid))
                    del hidden, cos, sin
                with closing(load_layers()) as weights:
                    for _ in weights:
                        for i, (hidden, cos, sin, count, grid) in enumerate(states):
                            storage = hidden.device
                            hidden = slot(
                                hidden.to(device), cos.to(device), sin.to(device)
                            )
                            states[i] = (hidden.to(storage), cos, sin, count, grid)
                            del hidden
                for hidden, cos, sin, count, grid in states:
                    yield codec.decoder.project_pixels(hidden.to(device), count, grid)

            codec.tile_runner = run_tiles
        try:
            yield codec
        finally:
            if streaming:
                codec.tile_runner = None


def _validate_video_latents(latents: Tensor, frames: int | None) -> VideoGeometry:
    if (
        latents.ndim != 5
        or latents.shape[:2] != (1, 24)
        or not latents.is_floating_point()
    ):
        raise ValueError("Expected floating video latents [1,24,T,H,W]")
    t, h, w = latents.shape[2:]
    grid = resolve_video_geometry(w * 16, h * 16, latent_t=t)
    if frames is not None and frames != grid.frames:
        raise ValueError("Requested frame count disagrees with latent length")
    if not torch.isfinite(latents).all():
        raise ValueError("Non-finite video latents")
    return grid


@torch.inference_mode()
def decode_video_latents_streamed_to_frames(
    checkpoint: Path,
    latents: Tensor,
    output_dir: Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    frames: int | None = None,
    decoder_head_dim: int = 64,
) -> list[str]:
    """Publish finalized RGB chunks as PNGs and return hashes in frame order."""
    grid = _validate_video_latents(latents, frames)
    hashes: list[str] = []

    def publish(start: int, chunk: Tensor) -> None:
        _validate_rgb(chunk)
        if (
            start != len(hashes)
            or start + chunk.size(2) > grid.frames
            or chunk.shape[-2:] != (grid.height, grid.width)
        ):
            raise ValueError("Decoded RGB chunk disagrees with video geometry")
        hashes.extend(_publish_frames(chunk, destination, start))

    with (
        _load_stock(
            checkpoint,
            device,
            decoder_head_dim,
            False,
            dtype,
            encoder_only=False,
            streaming=True,
        ) as codec,
        _frame_sequence(output_dir, streaming=True) as destination,
    ):
        codec.decode_normalized(
            latents.to(device=device, dtype=torch.float32), frame_sink=publish
        )
        if len(hashes) != grid.frames:
            raise ValueError("Published frame count disagrees with video geometry")
    return hashes


@torch.inference_mode()
def decode_video_latents(
    codec: VisualCodec, latents: Tensor, *, frames: int | None = None
) -> Tensor:
    """Undo reference normalization and return CPU FP32 RGB [1,3,F,H,W]."""
    if not isinstance(codec, VideoCodec):
        raise TypeError("Expected a video codec with reference statistics")
    grid = _validate_video_latents(latents, frames)
    rgb = codec.decode_normalized(
        latents.to(device=codec.post_quant_conv.weight.device, dtype=torch.float32)
    )
    if rgb.shape != (1, 3, grid.frames, grid.height, grid.width):
        raise ValueError("Decoded RGB shape disagrees with video geometry")
    _validate_rgb(rgb)
    return rgb


def _validate_rgb(rgb: Tensor) -> None:
    if (
        rgb.ndim != 5
        or rgb.shape[:2] != (1, 3)
        or min(rgb.shape) < 1
        or not rgb.is_floating_point()
    ):
        raise ValueError("Expected floating RGB [1,3,F,H,W]")
    low, high = torch.aminmax(rgb)
    if not (0 <= low and high <= 1):
        raise ValueError("Expected finite RGB in [0,1]")


def is_video_frame(path: Path) -> bool:
    """Match exactly the zero-padded names emitted by the video writer."""
    return (
        re.fullmatch(r"frame_(?:[0-9]{6}|[1-9][0-9]{6,})\.png", path.name) is not None
    )


def _previous_frames(directory: Path) -> list[Path]:
    frames = [path for path in directory.iterdir() if is_video_frame(path)]
    frames.sort(key=lambda path: int(path.stem[6:]))
    for index, path in enumerate(frames):
        if (
            path.name != f"frame_{index:06d}.png"
            or path.is_symlink()
            or not path.is_file()
        ):
            raise FileExistsError(f"Not a replaceable frame sequence: {path}")
        with path.open("rb") as source:
            if source.read(8) != b"\x89PNG\r\n\x1a\n":
                raise FileExistsError(f"Refusing to replace a non-PNG file: {path}")
    return frames


def _install_frames(staged: Path, directory: Path, previous: list[Path]) -> None:
    # Move old frames out first so even during installation there are never
    # two runs visible together. Keep the backup if recovery itself fails.
    backup = Path(mkdtemp(dir=directory))
    installed: list[Path] = []
    try:
        for path in previous:
            path.replace(backup / path.name)
        for path in sorted(staged.iterdir()):
            installed.append(path.replace(directory / path.name))
    except BaseException as exc:
        try:
            for path in installed:
                path.unlink()
            for path in backup.iterdir():
                path.rename(directory / path.name)
            backup.rmdir()
        except OSError as recovery:
            exc.add_note(f"Frame recovery failed, check {backup}: {recovery}")
        raise
    for path in backup.iterdir():
        path.unlink()
    backup.rmdir()


@contextmanager
def _frame_sequence(directory: Path, *, streaming: bool = False) -> Generator[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    previous = _previous_frames(directory)
    if streaming and not previous:
        # A fresh streamed decode exposes each finalized chunk immediately.
        yield directory
        return
    with TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp)
        yield staged
        _install_frames(staged, directory, previous)


def _write_png(pixels: Tensor, staged: Path, destination: Path) -> str:
    from PIL import Image

    buffer = BytesIO()
    Image.fromarray(pixels.numpy()).save(buffer, format="PNG")
    data = buffer.getvalue()
    staged.write_bytes(data)
    staged.replace(destination)
    return sha256(data).hexdigest()


def _publish_frames(rgb: Tensor, output_dir: Path, start: int) -> list[str]:
    # Quantize on the caller's stream. Bound pending CPU pixel buffers and
    # join every writer before removing the shared staging directory.
    workers = min(6, rgb.size(2))
    hashes = []
    with (
        TemporaryDirectory(dir=output_dir) as temp,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for batch in rgb[0].split(workers, dim=1):
            pending = []
            for i, frame in enumerate(batch.unbind(1), start + len(hashes)):
                pixels = frame.detach().permute(1, 2, 0).mul(255).round().byte().cpu()
                name = f"frame_{i:06d}.png"
                pending.append(
                    pool.submit(
                        _write_png, pixels, Path(temp) / name, output_dir / name
                    )
                )
            hashes.extend(job.result() for job in pending)
    return hashes


def save_video_frames(rgb: Tensor, output_dir: Path) -> list[str]:
    """Publish frame_000000.png onwards. Hash the encoded bytes in time order."""
    _validate_rgb(rgb)
    with _frame_sequence(output_dir) as destination:
        return _publish_frames(rgb, destination, 0)


def validate_gif_destination(path: Path) -> None:
    """Only replace regular GIFs, even when an unrelated asset was supplied."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not S_ISREG(info.st_mode):
        raise ValueError(f"Unsafe GIF destination: {path}")
    with path.open("rb") as existing:
        if existing.read(6) not in (b"GIF87a", b"GIF89a"):
            raise ValueError(f"Refusing to replace a non-GIF file: {path}")


def save_video_gif(rgb: Tensor, path: Path, *, fps: int = 24) -> Path:
    """Publish a looping GIF from floating RGB [1,3,F,H,W] in [0,1]."""
    from PIL import Image

    _validate_rgb(rgb)
    if type(fps) is not int or fps <= 0:
        raise ValueError("Expected a positive integer GIF frame rate")
    validate_gif_destination(path)
    frames = []
    for frame in rgb[0].unbind(1):
        pixels = frame.detach().permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        frames.append(Image.fromarray(pixels))
    # GIF delays have centisecond precision. Round timestamps to preserve cadence.
    centiseconds = max(1, 100 / fps)
    delays = [
        10 * (round((i + 1) * centiseconds) - round(i * centiseconds))
        for i in range(len(frames))
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "preview.gif"
        frames[0].save(
            staged,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=delays,
            loop=0,
        )
        staged.replace(path)
    return path
