"""Native H3 audiovisual flow clocks, time conditioning and output heads."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

TRAINED_VIDEO_SIGMA_SHIFT = 12.0
_VIDEO_SHIFT = TRAINED_VIDEO_SIGMA_SHIFT
_AUDIO_SHIFT = 3.0
_AUDIO_SCALE = _VIDEO_SHIFT / _AUDIO_SHIFT
VISUAL_TIME = 0.999


@dataclass(frozen=True)
class FlowClock:
    """Audio is carried at sigma_v/sigma_a, with the limiting ratio at zero."""

    video: Tensor
    audio: Tensor

    @classmethod
    def at(cls, sigma: float) -> "FlowClock":
        video = torch.tensor(sigma, dtype=torch.float32, device="cpu")
        # Match the model's conversion through the 1000-unit timestep.
        if sigma:
            video = (video * 1000 / 1000).clamp_min(1e-6)
        base = video / (_VIDEO_SHIFT + video * (1 - _VIDEO_SHIFT))
        return cls(video, _AUDIO_SHIFT * base / (1 + (_AUDIO_SHIFT - 1) * base))

    def pack(self, audio: Tensor) -> Tensor:
        return audio * (self.video / self.audio if self.video else _AUDIO_SCALE)

    def unpack(self, audio: Tensor) -> Tensor:
        return audio * (self.audio / self.video if self.video else 1 / _AUDIO_SCALE)

    def derivative(self, audio: Tensor, velocity: Tensor) -> Tensor:
        return (1 - _AUDIO_SCALE) * audio + (1 + (_AUDIO_SCALE - 1) * self.audio).to(
            velocity.dtype
        ) * velocity

    def embedding(self, weights: Mapping[str, Tensor], dtype: torch.dtype) -> Tensor:
        """Return AdaLN inputs for video/text, audio, visual and audio conditions."""
        video = 1 - self.video
        times = torch.stack(
            (
                video,
                1 - self.audio,
                video.clamp_min(VISUAL_TIME),
                torch.ones_like(video),
            )
        ).to(weights["condition_proj.weight"].device)
        if "adaln_t_table" in weights:
            table = weights["adaln_t_table"]
            pos = times.clamp(0, 1) * (len(table) - 1)
            left = pos.long().clamp_max(len(table) - 2)
            return torch.lerp(table[left], table[left + 1], (pos - left)[:, None])
        half = weights["time_embedder.proj_in.weight"].size(1) // 2
        freq = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=times.device, dtype=torch.float32)
            / half
        )
        phase = times[:, None] * freq
        x = torch.cat((phase.cos(), phase.sin()), dim=1)
        for layer in ("time_embedder.proj_in", "time_embedder.proj_out"):
            x = F.linear(x, weights[layer + ".weight"], weights[layer + ".bias"])
            if layer.endswith("proj_in"):
                x = F.silu(x)
        return F.silu(x.to(dtype))


def flow_sigmas(steps: int, shift: float) -> tuple[float, ...]:
    """Apply the discrete flow shift to a descending grid with exact endpoints."""
    interior = (k / steps for k in range(steps - 1, 0, -1))
    return (1.0, *(shift * t / (1 + (shift - 1) * t) for t in interior), 0.0)


def trained_video_sigmas(steps: int) -> tuple[float, ...]:
    """Return the ComfyUI MiniMaxH3 shift-12 video sampling schedule."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("Expected positive integer steps")
    return flow_sigmas(steps, TRAINED_VIDEO_SIGMA_SHIFT)


def _blend(bank: Tensor, start: int, stop: int, grid: tuple[float, ...]) -> Tensor:
    """Head zero is absolute. Later banks are offsets weighted by stream delta."""
    rows = bank.unflatten(0, (len(grid) - 1, -1))
    dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
    factors = bank.new_tensor(dt) / sum(dt)
    first = max(start, 1)
    return rows[0] + torch.einsum(
        "n,n...->...", factors[first - start :], rows[first:stop]
    )


def native_velocity(
    weights: Mapping[str, Tensor],
    hidden: Tensor,
    modulation: Tensor,
    kind: str,
    steps: int,
    clock: FlowClock,
    next_sigma: float,
    dtype: torch.dtype,
) -> Tensor:
    """Apply shared final norm and modulation, then negate the FP32 AV head."""
    gain = weights["final_layer.norm.weight"]
    shift, scale = modulation[int(kind == "audio")].chunk(2)
    x = (F.rms_norm(hidden, gain.shape, gain, 1e-5) * (1 + scale) + shift).float()
    name = f"final_layer.{kind}_out"
    weight, bias = weights[name + ".weight"], weights[name + ".bias"]
    if steps > 1:
        video = flow_sigmas(steps, _VIDEO_SHIFT)

        def nearest(sigma: float) -> int:
            return min(range(steps + 1), key=lambda k: abs(video[k] - sigma))

        start = min(nearest(float(clock.video)), steps - 1)
        stop = max(
            start + 1, nearest(float(torch.tensor(next_sigma, dtype=torch.float32)))
        )
        grid = video if kind == "video" else flow_sigmas(steps, _AUDIO_SHIFT)
        weight = _blend(weight, start, stop, grid)
        bias = _blend(bias, start, stop, grid)
    return -F.linear(x, weight, bias).to(dtype)
