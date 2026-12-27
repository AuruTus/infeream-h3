"""H3 waveform codec with a DAC encoder and an alias-filtered BigVGAN decoder."""

from dataclasses import dataclass
from math import ceil, pi, prod
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm

from infeream.module.codecs.vae import GaussianPosterior


@dataclass(frozen=True)
class AudioCodecConfig:
    encoder_dim: int = 64
    encoder_rates: tuple[int, ...] = (2, 4, 4, 5, 5)
    latent_dim: int = 2048
    latent_channels: int = 32
    num_attention_heads: int = 8
    decoder_dim: int = 1024
    decoder_rates: tuple[int, ...] = (5, 5, 2, 2, 2, 2, 2)
    decoder_kernel_sizes: tuple[int, ...] = (9, 9, 4, 4, 4, 4, 4)
    resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11)
    resblock_dilation_sizes: tuple[tuple[int, ...], ...] = ((1, 3, 5),) * 3
    sampling_rate: int = 32000
    latents_mean: Optional[tuple[float, ...]] = None
    latents_std: Optional[tuple[float, ...]] = None


class Snake(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        return x + torch.sin(x * self.alpha).square() / (self.alpha + 1e-9)


class EncoderResidual(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.block = nn.Sequential(
            Snake(channels),
            weight_norm(
                nn.Conv1d(
                    channels, channels, 7, dilation=dilation, padding=3 * dilation
                )
            ),
            Snake(channels),
            weight_norm(nn.Conv1d(channels, channels, 1)),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class EncoderStage(nn.Module):
    def __init__(self, channels: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            *(EncoderResidual(channels, d) for d in (1, 3, 9)),
            Snake(channels),
            weight_norm(
                nn.Conv1d(channels, channels * 2, 2 * stride, stride, ceil(stride / 2))
            ),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class WaveformEncoder(nn.Module):
    def __init__(self, cfg: AudioCodecConfig):
        super().__init__()
        width = cfg.encoder_dim
        stages: list[nn.Module] = [weight_norm(nn.Conv1d(1, width, 7, padding=3))]
        for rate in cfg.encoder_rates:
            stages.append(EncoderStage(width, rate))
            width *= 2
        self.block = nn.Sequential(
            *stages,
            Snake(width),
            weight_norm(nn.Conv1d(width, cfg.latent_dim, 3, padding=1)),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class PooledAttention(nn.Module):
    def __init__(self, cfg: AudioCodecConfig):
        super().__init__()
        width = cfg.latent_dim
        self.heads = cfg.num_attention_heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(width))
        self.v_bias = nn.Parameter(torch.zeros(width))
        self.register_buffer("zero_k_bias", torch.zeros(width))
        self.zero_k_bias: Tensor
        self.proj = nn.Linear(cfg.latent_channels, cfg.latent_channels)

    def forward(self, x: Tensor) -> Tensor:
        bias = torch.cat((self.q_bias, self.zero_k_bias, self.v_bias))
        projected = F.linear(x, self.qkv.weight, bias)
        q, k, v = (
            projected.unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4).unbind()
        )
        pooled = F.scaled_dot_product_attention(q, k, v, is_causal=True).mean(1)
        return self.proj(F.adaptive_avg_pool1d(pooled, self.proj.in_features))


class GatedMLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.w0 = nn.Linear(width, 2 * width)
        self.w1 = nn.Linear(width, 2 * width)
        self.w2 = nn.Linear(2 * width, width)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        return self.w2(F.gelu(self.w0(x), approximate="tanh") * self.w1(x))


class LatentProjection(nn.Module):
    def __init__(self, cfg: AudioCodecConfig):
        super().__init__()
        width = cfg.latent_channels
        self.norm1 = nn.LayerNorm(cfg.latent_dim)
        self.norm3 = nn.LayerNorm(cfg.latent_dim)
        self.proj = nn.Linear(cfg.latent_dim, width)
        self.attn = PooledAttention(cfg)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = GatedMLP(width)

    def forward(self, x: Tensor) -> Tensor:
        x = self.attn(self.norm1(x)) + self.proj(self.norm3(x))
        return x + self.mlp(self.norm2(x))


def resample_filter() -> Tensor:
    # The BigVGAN anti-alias stage always resamples by two with a 12-tap filter.
    attenuation = 2.285 * 5 * pi * 1.2 + 7.95
    beta = 0.1102 * (attenuation - 8.7)
    kernel = torch.kaiser_window(12, periodic=False, beta=beta) * torch.sinc(
        (torch.arange(12) - 5.5) * 0.5
    )
    return (kernel / kernel.sum()).reshape(1, 1, -1)


class FilteredUpsample(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("filter", resample_filter())
        self.filter: Tensor

    def forward(self, x: Tensor) -> Tensor:
        channels = x.size(1)
        up = F.conv_transpose1d(
            F.pad(x, (5, 5), mode="replicate"),
            self.filter.expand(channels, 1, -1),
            stride=2,
            groups=channels,
        )
        return 2 * up[..., 15:-15]


class LowPass(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("filter", resample_filter())
        self.filter: Tensor

    def forward(self, x: Tensor) -> Tensor:
        channels = x.size(1)
        return F.conv1d(
            F.pad(x, (5, 6), mode="replicate"),
            self.filter.expand(channels, 1, -1),
            stride=2,
            groups=channels,
        )


class SnakeBeta(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        wave = (x * self.alpha.exp()[:, None]).sin().square()
        return x + wave * (self.beta.exp()[:, None] + 1e-9).reciprocal()


class BandlimitedSnake(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.upsample = FilteredUpsample()
        self.act = SnakeBeta(channels)
        self.downsample = nn.Sequential()
        self.downsample.add_module("lowpass", LowPass())

    def forward(self, x: Tensor) -> Tensor:
        return self.downsample(self.act(self.upsample(x)))


def _decoder_weight(folded: bool, layer: nn.Module) -> nn.Module:
    return layer if folded else weight_norm(layer)


class MultiPeriodBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel: int,
        dilations: tuple[int, ...],
        *,
        folded: bool = False,
    ) -> None:
        super().__init__()

        def convolutions(rates: tuple[int, ...]) -> nn.ModuleList:
            return nn.ModuleList(
                _decoder_weight(
                    folded,
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel,
                        dilation=d,
                        padding=(kernel - 1) * d // 2,
                    ),
                )
                for d in rates
            )

        self.convs1 = convolutions(dilations)
        self.convs2 = convolutions((1,) * len(dilations))
        self.activations = nn.ModuleList(
            BandlimitedSnake(channels) for _ in range(2 * len(dilations))
        )

    def forward(self, x: Tensor) -> Tensor:
        for i, (first, second) in enumerate(zip(self.convs1, self.convs2, strict=True)):
            residual = first(self.activations[2 * i](x))
            x = x + second(self.activations[2 * i + 1](residual))
        return x


class WaveformDecoder(nn.Module):
    def __init__(self, cfg: AudioCodecConfig, *, folded: bool = False) -> None:
        super().__init__()

        width = cfg.decoder_dim
        self.conv_pre = _decoder_weight(
            folded, nn.Conv1d(cfg.latent_dim, width, 7, padding=3)
        )
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        self.bank_size = len(cfg.resblock_kernel_sizes)
        for rate, k in zip(cfg.decoder_rates, cfg.decoder_kernel_sizes, strict=True):
            self.ups.append(
                nn.Sequential(
                    _decoder_weight(
                        folded,
                        nn.ConvTranspose1d(width, width // 2, k, rate, (k - rate) // 2),
                    )
                )
            )
            width //= 2
            for kernel, ds in zip(
                cfg.resblock_kernel_sizes, cfg.resblock_dilation_sizes, strict=True
            ):
                self.resblocks.append(
                    MultiPeriodBlock(width, kernel, ds, folded=folded)
                )
        self.activation_post = BandlimitedSnake(width)
        self.conv_post = _decoder_weight(
            folded, nn.Conv1d(width, 1, 7, padding=3, bias=False)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = up(x)
            start = i * self.bank_size
            total = self.resblocks[start](x)
            for offset in range(1, self.bank_size):
                total = total + self.resblocks[start + offset](x)
            x = total / self.bank_size
        return self.conv_post(self.activation_post(x)).clamp(-1, 1)


class AudioCodec(nn.Module):
    def __init__(self, config: AudioCodecConfig):
        super().__init__()
        self.config = config
        self.hop_length = prod(config.encoder_rates)
        if prod(config.decoder_rates) != self.hop_length:
            raise ValueError("Encoder and decoder hop lengths must agree")
        self.encoder = WaveformEncoder(config)
        self.pre_block = LatentProjection(config)
        width = config.latent_channels
        self.mean_proj = nn.Conv1d(width, width, 1)
        self.logs_proj = nn.Conv1d(width, width, 1)
        self.dec_in_proj = nn.Conv1d(width, config.latent_dim, 1)
        self.decoder = WaveformDecoder(config)

    def encode(self, wave: Tensor) -> GaussianPosterior:
        if wave.ndim != 3 or wave.size(1) != 1:
            raise ValueError("Expected mono waveform with shape [batch, 1, samples]")
        wave = F.pad(wave, (0, (-wave.size(-1)) % self.hop_length))
        features = self.encoder(wave.to(self.mean_proj.weight.dtype))
        latent = self.pre_block(features.transpose(1, 2)).transpose(1, 2)
        return GaussianPosterior(
            self.mean_proj(latent).float(), self.logs_proj(latent).float()
        )

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(
            self.dec_in_proj(z.to(self.dec_in_proj.weight.dtype))
        ).float()

    def forward(self, wave: Tensor) -> Tensor:
        return self.decode(self.encode(wave).mode())


class AudioVAEDecoder(nn.Module):
    """Folded H3 decoder for normalized [B, 32, 2, T] stereo latents."""

    latents_mean: Tensor
    latents_std: Tensor

    def __init__(self, config: AudioCodecConfig = AudioCodecConfig()) -> None:
        super().__init__()
        self.config = config
        self.samples_per_latent = prod(config.decoder_rates)
        self.sample_rate = config.sampling_rate
        if config.latent_dim < 1 or config.decoder_dim < 2 ** len(config.decoder_rates):
            raise ValueError("Invalid audio VAE dimensions")
        self.register_buffer("latents_mean", torch.zeros(config.latent_channels))
        self.register_buffer("latents_std", torch.ones(config.latent_channels))
        self.dec_in_proj = nn.Conv1d(config.latent_channels, config.latent_dim, 1)
        self.decoder = WaveformDecoder(config, folded=True)

    def decode(self, z: Tensor) -> Tensor:
        batch, channels, stereo, length = z.shape
        z = z.permute(0, 2, 1, 3).reshape(batch * stereo, channels, length)
        z = z * self.latents_std.view(1, -1, 1) + self.latents_mean.view(1, -1, 1)
        return self.decoder(self.dec_in_proj(z)).reshape(batch, stereo, -1).float()

    def forward(self, z: Tensor) -> Tensor:
        return self.decode(z)
