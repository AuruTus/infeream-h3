"""H3 image and video codecs in native latent units."""

from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from itertools import accumulate
from math import ceil, pi, prod

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from infeream.module.codecs.vae import GaussianPosterior


@dataclass(frozen=True)
class ImageCodecConfig:
    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 24
    block_out_channels: tuple[int, ...] = (128, 256, 256, 512, 512, 1024)
    layers_per_block: int = 2
    spatial_downsample_factors: tuple[int, ...] = (2, 2, 2, 2, 1, 1)
    temporal_downsample_factors: tuple[int, ...] = (1, 2, 2, 1, 1, 1)
    norm_num_groups: int = 32
    norm_eps: float = 1e-6
    spatial_padding_mode: str = "reflect"
    decoder_num_layers: int = 24
    decoder_num_attention_heads: int = 16
    decoder_attention_head_dim: int = 64
    decoder_num_register_tokens: int = 4
    decoder_ffn_mult: int = 4
    decoder_rope_theta: float = 100.0
    decoder_rope_dim_ratio: float = 0.5
    decoder_norm_eps: float = 1e-5
    latents_mean: tuple[float, ...] = (0.0,) * 24
    latents_std: tuple[float, ...] = (1.0,) * 24


@dataclass(frozen=True)
class VideoCodecConfig(ImageCodecConfig):
    decoder_num_layers: int = 36
    decoder_num_attention_heads: int = 32
    decoder_rope_dim_ratio: float = 0.75
    clip_length: int = 17
    token_drop: int = 3
    # MiniMax H3 video VAE channel statistics, used only by normalized I/O.
    latents_mean: tuple[float, ...] = (
        0.858090341091156,
        -0.9606591463088989,
        1.0661640167236328,
        -0.5090325474739075,
        -0.2727581858634949,
        -1.3675414323806763,
        -0.2553254961967468,
        -0.26907554268836975,
        -0.5376840829849243,
        -0.0464097298681736,
        0.6657370328903198,
        0.19690127670764923,
        -0.5460608005523682,
        -0.4035342037677765,
        -0.23683024942874908,
        0.25928452610969543,
        -0.30133944749832153,
        0.211341992020607,
        -1.1206848621368408,
        0.3581933379173279,
        -0.04225143790245056,
        0.2604829967021942,
        0.22864092886447906,
        0.7056031823158264,
    )
    latents_std: tuple[float, ...] = (
        1.2223774194717407,
        1.2767263650894165,
        1.6831774711608887,
        1.7549455165863037,
        1.5636216402053833,
        2.194143533706665,
        0.9653137922286987,
        1.0569885969161987,
        0.841948926448822,
        0.7729952931404114,
        1.8955937623977661,
        0.946841835975647,
        0.7996809482574463,
        0.44988900423049927,
        0.7197399735450745,
        0.6936293244361877,
        2.961095094680786,
        2.7694199085235596,
        3.0496184825897217,
        2.1088054180145264,
        3.276226282119751,
        3.1627357006073,
        2.2816812992095947,
        2.6127843856811523,
    )


class FrameNorm(nn.GroupNorm):
    def forward(self, input: Tensor) -> Tensor:
        x = input
        batch, channels, frames, height, width = x.shape
        flat = x.transpose(1, 2).reshape(batch * frames, channels, height, width)
        return (
            super()
            .forward(flat)
            .reshape(batch, frames, channels, height, width)
            .transpose(1, 2)
        )


class CausalConv(nn.Conv3d):
    def __init__(
        self,
        in_width: int,
        out_width: int,
        mode: str,
        stride: tuple[int, int, int] = (1, 1, 1),
        downsample: bool = False,
    ):
        super().__init__(in_width, out_width, 3, stride=stride)
        self.mode = mode
        self.pad_spatial = (
            (0, int(stride[1] == 2), 0, int(stride[2] == 2), 0, 0)
            if downsample
            else (1, 1, 1, 1, 0, 0)
        )

    def forward(self, input: Tensor) -> Tensor:
        x = input
        x = F.pad(x, self.pad_spatial, mode=self.mode)
        return super().forward(F.pad(x, (0, 0, 0, 0, 2, 0)))


class EncoderResidual(nn.Module):
    def __init__(self, in_width: int, width: int, cfg: ImageCodecConfig):
        super().__init__()
        self.norm1 = FrameNorm(cfg.norm_num_groups, in_width, eps=cfg.norm_eps)
        self.norm2 = FrameNorm(cfg.norm_num_groups, width, eps=cfg.norm_eps)
        self.conv1 = CausalConv(in_width, width, cfg.spatial_padding_mode)
        self.conv2 = CausalConv(width, width, cfg.spatial_padding_mode)
        self.conv_shortcut = (
            nn.Identity() if width == in_width else nn.Conv3d(in_width, width, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(x)))
        return self.conv_shortcut(x) + self.conv2(F.silu(self.norm2(hidden)))


class EncoderLevel(nn.Module):
    def __init__(
        self,
        cfg: ImageCodecConfig,
        in_width: int,
        width: int,
        temporal: int,
        spatial: int,
    ):
        super().__init__()
        self.resnets = nn.Sequential(
            *(
                EncoderResidual(in_width if i == 0 else width, width, cfg)
                for i in range(cfg.layers_per_block)
            )
        )
        self.downsamplers = nn.Sequential()
        if temporal * spatial > 1:
            sampler = nn.Sequential()
            sampler.add_module(
                "conv",
                CausalConv(
                    width,
                    width,
                    cfg.spatial_padding_mode,
                    (temporal, spatial, spatial),
                    True,
                ),
            )
            self.downsamplers.append(sampler)

    def forward(self, x: Tensor) -> Tensor:
        return self.downsamplers(self.resnets(x))


class VisualEncoder(nn.Module):
    def __init__(self, cfg: ImageCodecConfig):
        super().__init__()
        width = cfg.block_out_channels[0]
        self.conv_in = CausalConv(cfg.in_channels, width, cfg.spatial_padding_mode)
        self.down_blocks = nn.Sequential()
        for target, t, s in zip(
            cfg.block_out_channels,
            cfg.temporal_downsample_factors,
            cfg.spatial_downsample_factors,
            strict=True,
        ):
            self.down_blocks.append(EncoderLevel(cfg, width, target, t, s))
            width = target
        self.norm_out = FrameNorm(cfg.norm_num_groups, width, eps=cfg.norm_eps)
        self.conv_out = CausalConv(
            width, 2 * cfg.latent_channels, cfg.spatial_padding_mode
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.down_blocks(self.conv_in(x))
        return self.conv_out(F.silu(self.norm_out(x)))


class DecoderAttention(nn.Module):
    def __init__(self, width: int, cfg: ImageCodecConfig):
        super().__init__()
        self.head_width = cfg.decoder_attention_head_dim
        self.eps = cfg.decoder_norm_eps
        self.to_q = nn.Linear(width, width)
        self.to_k = nn.Linear(width, width)
        self.to_v = nn.Linear(width, width)
        self.to_out = nn.Sequential(nn.Linear(width, width))

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        def heads(layer: nn.Linear) -> Tensor:
            return layer(x).unflatten(-1, (-1, self.head_width)).transpose(1, 2)

        def rotate(q: Tensor) -> Tensor:
            q = F.rms_norm(q.float(), (self.head_width,), eps=self.eps).to(q.dtype)
            left, right = q[..., : cos.size(-1)].chunk(2, -1)
            rotated = torch.cat((-right, left), -1) * sin + q[..., : cos.size(-1)] * cos
            return torch.cat((rotated, q[..., cos.size(-1) :]), -1)

        out = F.scaled_dot_product_attention(
            rotate(heads(self.to_q)), rotate(heads(self.to_k)), heads(self.to_v)
        )
        return self.to_out(out.transpose(1, 2).flatten(2))


class GatedProjection(nn.Module):
    def __init__(self, width: int, inner: int):
        super().__init__()
        self.proj = nn.Linear(width, 2 * inner)

    def forward(self, x: Tensor) -> Tensor:
        value, gate = self.proj(x).chunk(2, -1)
        return value * F.silu(gate)


class DecoderMLP(nn.Module):
    def __init__(self, width: int, inner: int):
        super().__init__()
        self.net = nn.Sequential(
            GatedProjection(width, inner), nn.Identity(), nn.Linear(inner, width)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class DecoderBlock(nn.Module):
    def __init__(self, width: int, cfg: ImageCodecConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(width, eps=cfg.decoder_norm_eps)
        self.norm2 = nn.RMSNorm(width, eps=cfg.decoder_norm_eps)
        self.scale1 = nn.Parameter(torch.zeros(width))
        self.scale2 = nn.Parameter(torch.zeros(width))
        self.attn = DecoderAttention(width, cfg)
        self.ff = DecoderMLP(width, cfg.decoder_ffn_mult * width)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        dtype = self.attn.to_q.weight.dtype
        attn = self.attn(self.norm1(x.float()).to(dtype), cos, sin)
        x = x + self.scale1 * attn
        return x + self.scale2 * self.ff(self.norm2(x.float()).to(dtype))


class VisualDecoder(nn.Module):
    def __init__(self, cfg: ImageCodecConfig, patch: tuple[int, ...]):
        super().__init__()
        self.patch = patch
        self.block_runner: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None
        self.channels = cfg.out_channels
        width = cfg.decoder_num_attention_heads * cfg.decoder_attention_head_dim
        freq = self.rotary_frequencies(cfg, len(patch))
        self.register_buffer("freq", freq, persistent=False)
        self.freq: Tensor
        self.proj_in = nn.Linear(cfg.latent_channels, width)
        self.register_tokens = nn.Parameter(
            torch.zeros(1, cfg.decoder_num_register_tokens, width)
        )
        self.transformer_blocks = nn.ModuleList(
            DecoderBlock(width, cfg) for _ in range(cfg.decoder_num_layers)
        )
        self.norm_out = nn.LayerNorm(width, eps=cfg.decoder_norm_eps)
        self.proj_out = nn.Linear(width, self.channels * prod(patch))

    @staticmethod
    def rotary_frequencies(cfg: ImageCodecConfig, axes: int) -> Tensor:
        """Rebuild the non-persistent FP32 buffer after meta initialization."""
        rotary = int(cfg.decoder_attention_head_dim * cfg.decoder_rope_dim_ratio)
        if rotary <= 0 or rotary % (2 * axes):
            raise ValueError(
                "Rotary width must provide sine/cosine pairs for each pixel axis"
            )
        return cfg.decoder_rope_theta ** -torch.arange(
            0, 1, 2 * axes / rotary, dtype=torch.float32
        )

    def forward(self, z: Tensor) -> Tensor:
        hidden, cos, sin, count, grid = self.prepare_tokens(z)
        hidden = self.run_blocks(hidden, cos, sin)
        return self.project_pixels(hidden, count, grid)

    def prepare_tokens(
        self, z: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, int, tuple[int, ...]]:
        """Project a tile and prepare its register rows and shape-specific RoPE."""
        batch, _, *grid = z.shape
        tokens = self.proj_in(z.flatten(2).transpose(1, 2))
        regs = self.register_tokens.expand(batch, -1, -1).to(tokens.dtype)
        hidden = torch.cat((tokens, regs, torch.zeros_like(tokens[:, :1])), 1)
        coords = [
            2 * ((torch.arange(n, device=z.device, dtype=torch.float32) + 0.5) / n) - 1
            for n in grid
        ]
        positions = torch.stack(torch.meshgrid(*coords, indexing="ij"), -1).reshape(
            -1, len(grid)
        )
        positions = F.pad(positions, (0, 0, 0, regs.size(1) + 1))
        phase = (2 * pi * positions.unsqueeze(-1) * self.freq).flatten(1).repeat(1, 2)
        cos, sin = phase.cos().to(tokens.dtype), phase.sin().to(tokens.dtype)
        return hidden, cos, sin, tokens.size(1), tuple(grid)

    def run_blocks(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        if self.block_runner is None:
            for block in self.transformer_blocks:
                hidden = block(hidden, cos, sin)
        else:
            hidden = self.block_runner(hidden, cos, sin)
        return hidden

    def project_pixels(
        self, hidden: Tensor, token_count: int, grid: tuple[int, ...]
    ) -> Tensor:
        """Normalize token rows and unpatchify, excluding register and pad rows."""
        batch = hidden.size(0)
        hidden = self.norm_out(hidden[:, :token_count]).to(self.proj_out.weight.dtype)
        pixels = self.proj_out(hidden).reshape(batch, *grid, self.channels, *self.patch)
        axes = len(grid)
        order = [0, axes + 1]
        for axis in range(axes):
            order.extend((1 + axis, axes + 2 + axis))
        return pixels.permute(order).reshape(
            batch,
            self.channels,
            *(n * p for n, p in zip(grid, self.patch, strict=True)),
        )


def tile_axis(
    length: int, window: int, overlap: int, align: int
) -> tuple[list[int], list[int]]:
    if length <= window:
        return [0], []
    if not 0 < overlap < window or window % align or overlap % align:
        raise ValueError(
            "Tile overlap and size must be aligned and overlap must be smaller than the tile"
        )
    count = ceil((length - window) / (window - overlap))
    steps = (window * (count + 1) - length - overlap * count) // align
    each, extra = divmod(steps, count)
    overlaps = [overlap + align * (each + (i < extra)) for i in range(count)]
    return list(accumulate((window - n for n in overlaps), initial=0)), overlaps


def blend(previous: Tensor, current: Tensor, extent: int, dim: int) -> Tensor:
    n = min(previous.size(dim), current.size(dim), extent)
    if n == 0:
        return current
    shape = [1] * current.ndim
    shape[dim] = n
    ramp = (torch.arange(n, device=current.device, dtype=current.dtype) / n).view(shape)
    start = (
        previous.narrow(dim, previous.size(dim) - n, n) * (1 - ramp)
        + current.narrow(dim, 0, n) * ramp
    )
    return torch.cat((start, current.narrow(dim, n, current.size(dim) - n)), dim)


class VisualCodec(nn.Module):
    def __init__(
        self, cfg: ImageCodecConfig, video: bool, *, decode_only: bool = False
    ):
        super().__init__()
        self.config = cfg
        self.spatial_compression_ratio = prod(cfg.spatial_downsample_factors)
        self.temporal_compression_ratio = prod(cfg.temporal_downsample_factors)
        patch = (self.spatial_compression_ratio,) * 2
        if video:
            patch = (self.temporal_compression_ratio, *patch)
        self.decode_only = decode_only
        if not decode_only:
            self.encoder = VisualEncoder(cfg)
        self.decoder = VisualDecoder(cfg, patch)
        width = cfg.latent_channels
        if not decode_only:
            self.quant_conv = nn.Conv3d(2 * width, 2 * width, 1)
        self.post_quant_conv = (
            nn.Conv3d(width, width, 1) if video else nn.Conv2d(width, width, 1)
        )
        self.tile_size = 256
        self.tile_overlap = 64
        self.preallocate_decode_tiles = False

    def _tile_plan(
        self, x: Tensor, decode: bool
    ) -> tuple[int, int, list[int], list[int], list[int], list[int]]:
        ratio = self.spatial_compression_ratio
        src, dst = (ratio, 1) if decode else (1, ratio)
        height, width = x.shape[-2:]
        ys, oy = tile_axis(height * src, self.tile_size, self.tile_overlap, ratio)
        xs, ox = tile_axis(width * src, self.tile_size, self.tile_overlap, ratio)
        return src, dst, ys, oy, xs, ox

    def _decode_tile_inputs(self, z: Tensor) -> Iterator[Tensor]:
        src, _, ys, _, xs, _ = self._tile_plan(z, True)
        side = self.tile_size // src
        for y in ys:
            for x in xs:
                yield z[..., y // src : y // src + side, x // src : x // src + side]

    def _tiles(self, x: Tensor, op: Callable[[Tensor], Tensor], decode: bool) -> Tensor:
        """Decode against already blended neighbors for ComfyUI-style C0 continuity.

        Pinned Diffusers (e24786a5) blends out of place and reuses raw tiles,
        losing the upper-left contribution at intersections. Encoding uses
        raw neighboring moments in both implementations.
        """
        src, dst, ys, oy, xs, ox = self._tile_plan(x, decode)
        height, width = x.shape[-2:]
        if len(ys) == len(xs) == 1:
            return op(x)
        side = self.tile_size // src
        last: list[Tensor] = []
        strip = None
        result: list[Tensor] = []
        canvas = None
        preallocate = (
            decode
            and self.preallocate_decode_tiles
            and torch.is_inference_mode_enabled()
        )
        for i, y in enumerate(ys):
            bottom = oy[i] // dst if i < len(oy) else 0
            new_strip = None
            left_tail = None
            row: list[Tensor] = []
            pieces = []
            for j, s in enumerate(xs):
                tile = op(
                    x[..., y // src : y // src + side, s // src : s // src + side]
                )
                right = ox[j] // dst if j < len(ox) else 0
                if decode:
                    if strip is not None:
                        above = strip.narrow(-1, s, tile.size(-1))
                        tile = blend(above, tile, strip.size(-2), -2)
                        del above
                    if left_tail is not None:
                        tile = blend(left_tail, tile, left_tail.size(-1), -1)
                    left_tail = tile[..., -right:] if right else None
                else:
                    # The encoder uses ComfyUI's raw-neighbor moment stitching.
                    row.append(tile)
                    if i:
                        tile = blend(last[j], tile, oy[i - 1] // dst, -2)
                    if j:
                        tile = blend(row[j - 1], tile, ox[j - 1] // dst, -1)
                tile = tile[..., : tile.size(-1) - right]
                if decode and bottom:
                    if new_strip is None:
                        new_strip = tile.new_empty(
                            (*tile.shape[:-2], bottom, width * src)
                        )
                    new_strip.narrow(-1, s, tile.size(-1)).copy_(tile[..., -bottom:, :])
                pieces.append(tile[..., : tile.size(-2) - bottom, :])
                del tile
            if preallocate:
                if canvas is None:
                    canvas = pieces[0].new_empty(
                        (*pieces[0].shape[:-2], height * src, width * src)
                    )
                torch.cat(pieces, -1, out=canvas.narrow(-2, y, pieces[0].size(-2)))
            else:
                result.append(torch.cat(pieces, -1))
            del pieces
            strip = new_strip
            last = row
        return canvas if canvas is not None else torch.cat(result, -2)

    def _moments(self, x: Tensor) -> Tensor:
        return self._tiles(x, lambda tile: self.quant_conv(self.encoder(tile)), False)

    def _pixels(self, z: Tensor) -> Tensor:
        return self._tiles(
            z, lambda tile: self.decoder(self.post_quant_conv(tile)), True
        )

    def encode(self, x: Tensor) -> GaussianPosterior:
        raise NotImplementedError

    def decode(self, z: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x).mode())


def posterior(moments: Tensor) -> GaussianPosterior:
    mean, logvar = moments.chunk(2, 1)
    return GaussianPosterior(mean, 0.5 * logvar.clamp(-30, 20))


class ImageCodec(VisualCodec):
    def __init__(self, config: ImageCodecConfig, *, decode_only: bool = False):
        super().__init__(config, False, decode_only=decode_only)

    def encode(self, x: Tensor) -> GaussianPosterior:
        if self.decode_only:
            raise RuntimeError("Image codec was opened for decoding only")
        moments = self._moments(x.to(self.encoder.conv_in.weight.dtype).unsqueeze(2))
        return posterior(moments.squeeze(2))

    def decode(self, z: Tensor) -> Tensor:
        return self._pixels(z.to(self.post_quant_conv.weight.dtype))


class VideoCodec(VisualCodec):
    def __init__(self, config: VideoCodecConfig, *, decode_only: bool = False) -> None:
        super().__init__(config, True, decode_only=decode_only)
        self.preallocate_decode_tiles = True
        # Request-local execution policy; module code owns geometry and blending.
        self.tile_runner: Callable[[list[Tensor]], Iterator[Tensor]] | None = None
        self.clip_length = config.clip_length
        self.drop = config.token_drop
        self.chunk = ceil(self.clip_length / self.temporal_compression_ratio)
        self.prepad = (-self.clip_length) % self.temporal_compression_ratio
        self.overlap = (-self.drop) % self.chunk

    def encode(self, x: Tensor) -> GaussianPosterior:
        if self.decode_only:
            raise RuntimeError("Video codec was opened for decoding only")
        x = x.to(self.encoder.conv_in.weight.dtype)
        if x.size(2) == 1:
            return posterior(self._moments(x))
        chunks = []
        for clip in x.split(self.clip_length, 2):
            pad = self.clip_length - clip.size(2)
            if pad:
                clip = torch.cat((clip, clip[:, :, -1:].expand(-1, -1, pad, -1, -1)), 2)
            chunks.append(self._moments(clip))
        moments = torch.cat(chunks, 2)
        return posterior(moments[:, :, : moments.size(2) - self.drop])

    def _latent_stats(self, z: Tensor) -> tuple[Tensor, Tensor]:
        mean = z.new_tensor(self.config.latents_mean).view(1, -1, 1, 1, 1)
        std = z.new_tensor(self.config.latents_std).view_as(mean)
        if mean.size(1) != z.size(1):
            raise ValueError("Video latent statistics must match the channel count")
        return mean, std

    def encode_normalized(self, x: Tensor) -> Tensor:
        """Map RGB [B,3,T,H,W] in [-1,1] to normalized FP32 posterior means."""
        mean, std = _pixel_stats(x)
        z = self.encode(((x + 1) * 0.5 - mean) / std).mode().float()
        center, scale = self._latent_stats(z)
        return (z - center) / scale

    def decode_normalized(
        self, z: Tensor, *, frame_sink: Callable[[int, Tensor], None] | None = None
    ) -> Tensor:
        """Return CPU FP32 RGB [B,3,T,H,W] in [0,1].

        With a sink, synchronously emit (first frame index, RGB chunk) and
        return zero frames. The sink must release each chunk on return.
        """
        center, scale = self._latent_stats(z)
        return self._decode(z * scale + center, finalize=True, frame_sink=frame_sink)

    def decode(self, z: Tensor) -> Tensor:
        """Decode native latent units to raw pixels on the input device."""
        return self._decode(z, finalize=False)

    def _temporal_plan(self, length: int) -> tuple[int, int, int]:
        """Return padding, decode windows and retained frames for a non-still clip."""
        ratio = self.temporal_compression_ratio
        pad = (-(length + self.drop)) % self.chunk
        count = (length + self.drop + pad) // self.chunk - int(self.drop > 0)
        if count < 1:
            pad += self.chunk
            count += 1
        # Each padded window yields a full clip plus an overlap carried into
        # the next window. Only the last overlap contributes extra frames.
        frames = count * self.clip_length + max(0, self.overlap * ratio - self.prepad)
        trim = sum(
            ratio - self.prepad if k % self.chunk == 0 else ratio
            for k in range(length, length + pad)
        )
        return pad, count, frames - trim

    def _decode(
        self,
        z: Tensor,
        *,
        finalize: bool,
        frame_sink: Callable[[int, Tensor], None] | None = None,
    ) -> Tensor:
        z = z.to(self.post_quant_conv.weight.dtype)
        length = z.size(2)
        if length < 1:
            raise ValueError("Video decoding requires at least one latent frame")
        if length == 1:
            # Decode a full repeated clip, keeping its first real frame.
            pad, count, frames = self.chunk - 1, 1, 1
        else:
            pad, count, frames = self._temporal_plan(length)
        if pad:
            z = torch.cat((z, z[:, :, -1:].expand(-1, -1, pad, -1, -1)), 2)
        runner = self.tile_runner
        if runner is None:
            return self._decode_windows(
                z, count, frames, finalize=finalize, frame_sink=frame_sink
            )

        def run_windows() -> Generator[Tensor]:
            # A runner may stage all its tiles on the host. Bound that state
            # to one window for sinks, retaining a single weight pass otherwise.
            tiles = []
            for i in range(count):
                window = z[:, :, i * self.chunk : (i + 1) * self.chunk + self.overlap]
                tiles.extend(self._decode_tile_inputs(window))
                if frame_sink is not None or i == count - 1:
                    yield from runner(tiles)
                    tiles = []

        decoded = run_windows()
        try:
            return self._decode_windows(
                z,
                count,
                frames,
                finalize=finalize,
                decoded=decoded,
                frame_sink=frame_sink,
            )
        finally:
            # Release staged states even if projection or blending raises.
            decoded.close()

    def _decode_windows(
        self,
        z: Tensor,
        count: int,
        frames: int,
        *,
        finalize: bool,
        decoded: Iterator[Tensor] | None = None,
        frame_sink: Callable[[int, Tensor], None] | None = None,
    ) -> Tensor:
        split = self.chunk * self.temporal_compression_ratio
        output = None
        tail = None
        cursor = 0
        for i in range(count):
            start = i * self.chunk
            window = z[:, :, start : start + self.chunk + self.overlap]
            pixels = (
                self._pixels(window)
                if decoded is None
                else self._tiles(window, lambda tile: next(decoded), True)
            )
            first = pixels[:, :, self.prepad : split]
            if tail is not None:
                first = blend(tail, first, tail.size(2), 2)
            if output is None:
                shape = (
                    *pixels.shape[:2],
                    frames if frame_sink is None else 0,
                    *pixels.shape[-2:],
                )
                output = (
                    torch.empty(shape, device="cpu", dtype=torch.float32)
                    if finalize
                    else pixels.new_empty(shape)
                )
            overlap = pixels[:, :, split + self.prepad :]
            for part in (first, overlap) if i == count - 1 else (first,):
                n = min(part.size(2), frames - cursor)
                if n:
                    block = part[:, :, :n]
                    if finalize:
                        mean, std = _pixel_stats(block)
                        block = (block * std + mean).clamp_(0, 1)
                    if frame_sink is None:
                        output.narrow(2, cursor, n).copy_(block)
                    else:
                        frame_sink(cursor, block.to(device="cpu", dtype=torch.float32))
                    cursor += n
                    del block
            # Own just the overlap, even when a slice is already contiguous.
            tail = overlap.clone() if self.drop and i + 1 < count else None
            del pixels, first, overlap, part
        if output is None or cursor != frames:
            raise RuntimeError("Decoder output does not match the temporal plan")
        return output


def _pixel_stats(x: Tensor) -> tuple[Tensor, Tensor]:
    mean = x.new_tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = x.new_tensor((0.229, 0.224, 0.225), dtype=torch.float32).view_as(mean)
    return mean, std
