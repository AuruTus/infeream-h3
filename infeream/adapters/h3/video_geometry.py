"""H3 single-sample, 24 fps audiovisual layout. All tensors stay on CPU.

Packing accepts strided tensors and preserves dtype. Reshapes may alias the
input or allocate a copy. No inputs are mutated. Results are ready on return.
"""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor

from infeream.adapters.h3.geometry import validate_target_dimensions


@dataclass(frozen=True)
class VideoGeometry:
    width: int
    height: int
    frames: int
    latent_t: int
    audio_t: int

    @property
    def latent_h(self) -> int:
        return self.height // 16

    @property
    def latent_w(self) -> int:
        return self.width // 16


def resolve_video_geometry(
    width: int, height: int, frames: int | None = None, *, latent_t: int | None = None
) -> VideoGeometry:
    """Accept one exact grid length. The single-frame codec case is special."""
    validate_target_dimensions(width, height)
    if (frames is None) == (latent_t is None):
        raise ValueError("Supply exactly one of frames or latent_t")
    if latent_t is not None:
        if type(latent_t) is not int or (
            latent_t != 1 and (latent_t < 2 or (latent_t - 2) % 5)
        ):
            raise ValueError("Expected 1 or 5k+2 latent frames")
        frames = 1 if latent_t == 1 else 5 + 17 * ((latent_t - 2) // 5)
    if type(frames) is not int or (frames != 1 and (frames < 5 or (frames - 5) % 17)):
        raise ValueError("Expected 1 or 17k+5 video frames")
    t = 1 if frames == 1 else 2 + 5 * ((frames - 5) // 17)
    return VideoGeometry(width, height, frames, t, round(frames / 24 * 40))


def _cpu(x: Tensor) -> None:
    if x.device.type != "cpu":
        raise ValueError("H3 layout requires CPU tensors")


def patchify_video(latent: Tensor) -> Tensor:
    """[1,24,T,H,W] to [T*H*W/4,96], time-major with channel-major patches."""
    _cpu(latent)
    if latent.ndim != 5 or latent.shape[:2] != (1, 24):
        raise ValueError("Expected [1,24,T,H,W] video")
    t, h, w = latent.shape[2:]
    if min(t, h, w) < 1 or h % 2 or w % 2:
        raise ValueError("Expected positive extents and even latent height and width")
    return (
        latent.reshape(24, t, h // 2, 2, w // 2, 2)
        .permute(1, 2, 4, 0, 3, 5)
        .reshape(-1, 96)
    )


def unpatchify_video(rows: Tensor, geometry: VideoGeometry) -> Tensor:
    """Invert target patch rows into [1,24,T,H,W]."""
    _cpu(rows)
    t, h, w = geometry.latent_t, geometry.latent_h, geometry.latent_w
    if rows.shape != (t * h * w // 4, 96):
        raise ValueError("Video rows do not match geometry")
    return (
        rows.reshape(t, h // 2, w // 2, 24, 2, 2)
        .permute(3, 0, 1, 4, 2, 5)
        .reshape(1, 24, t, h, w)
    )


def pack_audio(latent: Tensor) -> Tensor:
    """[1,32,2,A] to [2*A,32], left channel then right."""
    _cpu(latent)
    if latent.ndim != 4 or latent.shape[:3] != (1, 32, 2) or not latent.size(-1):
        raise ValueError("Expected [1,32,2,A] stereo audio")
    return latent[0].flatten(1).T


def unpack_audio(rows: Tensor) -> Tensor:
    """Invert [2*A,32] stereo rows into [1,32,2,A]."""
    _cpu(rows)
    if rows.ndim != 2 or rows.size(1) != 32 or not rows.size(0) or rows.size(0) % 2:
        raise ValueError("Expected [2*A,32] stereo rows")
    return rows.T.reshape(1, 32, 2, -1)


@dataclass(frozen=True)
class Keyframe:
    frame_index: int
    latent_t: int = 1
    audio_t: int = 0


@dataclass(frozen=True)
class Reference:
    """An image occupies one time unit. Audio-only references use the target grid."""

    latent_t: int = 0
    latent_h: int = 0
    latent_w: int = 0
    audio_t: int = 0
    image: bool = False


@dataclass(frozen=True)
class VideoLayout:
    segments: tuple[tuple[int, int, str], ...]
    position_ids: Tensor
    modality_tags: Tensor
    update_mask: Tensor


def _grid(h: int, w: int) -> Tensor:
    if min(h, w) <= 0 or h % 2 or w % 2:
        raise ValueError("Expected positive, even reference latent dimensions")

    def axis(dim: int) -> Tensor:
        ratio = dim / sqrt(h * w)
        n = dim // 2
        return (
            torch.arange(n, dtype=torch.float64, device="cpu") * (ratio / n)
            + (1 - ratio) / 2
        ) * 32

    return torch.cartesian_prod(axis(h), axis(w))


def _spans(count: int) -> list[float]:
    return [5 / 3 * (4 if i % 5 else 1) for i in range(count)]


def build_video_layout(
    geometry: VideoGeometry,
    text_len: int,
    *,
    keyframes: tuple[Keyframe, ...] = (),
    references: tuple[Reference, ...] = (),
    text_tags: Tensor | None = None,
) -> VideoLayout:
    """Generate FP64 [N,3] positions, long tags and target-only bool update mask."""
    if text_len < 0:
        raise ValueError("Invalid text length")
    frame = _grid(geometry.latent_h, geometry.latent_w)
    segments: list[tuple[int, int, str]] = []
    positions: list[Tensor] = []
    tags: list[Tensor] = []

    def append(kind: str, grid: Tensor, tag: int) -> None:
        start = segments[-1][1] if segments else 0
        segments.append((start, start + len(grid), kind))
        positions.append(grid)
        tags.append(torch.full((len(grid),), tag, dtype=torch.long, device="cpu"))

    def audio(kind: str, t: int, origin: float, space: Tensor) -> None:
        if t:
            grid = space.new_zeros((2 * t, 3))
            grid[:, 0] = (
                origin + torch.arange(t, dtype=torch.float64, device="cpu")
            ).repeat(2)
            grid[:t, 2] = space[0, 1]
            grid[t:, 2] = space[-1, 1]
            append(kind, grid, 2)

    def video(kind: str, t: int, origin: float, space: Tensor) -> None:
        if t:
            grid = space.new_empty((t, len(space), 3))
            times = space.new_tensor([0.0, *_spans(t - 1)]).cumsum(0)
            grid[:, :, 0] = origin + times[:, None]
            grid[:, :, 1:] = space
            append(kind, grid.flatten(0, 1), 0)

    text = frame.new_zeros((text_len, 3))
    text[:, 0] = torch.arange(text_len, device="cpu")
    append("text", text, 1)
    if text_tags is not None:
        _cpu(text_tags)
        if (
            text_tags.shape != (text_len,)
            or not ((text_tags == 0) | (text_tags == 1) | (text_tags == 2)).all()
        ):
            raise ValueError("Invalid text modality tags")
        tags[0] = text_tags.long()

    cursor = float(text_len)
    origins = []
    for ref in references:
        if (
            min(ref.latent_t, ref.audio_t) < 0
            or not (ref.latent_t or ref.audio_t)
            or (ref.image and (ref.latent_t, ref.audio_t) != (1, 0))
        ):
            raise ValueError("Invalid reference lengths")
        origins.append(cursor)
        cursor += (
            1.0 if ref.image else max(float(ref.audio_t), sum(_spans(ref.latent_t)))
        )
    for key in keyframes:
        if (
            not 0 <= key.frame_index < geometry.frames
            or min(key.latent_t, key.audio_t) < 0
            or not (key.latent_t or key.audio_t)
        ):
            raise ValueError("Invalid keyframe")
        anchor = cursor + 5 / 3 * key.frame_index
        video("cond", key.latent_t, anchor, frame)
        audio("cond_audio", key.audio_t, anchor, frame)
    for ref, origin in zip(references, origins, strict=True):
        space = _grid(ref.latent_h, ref.latent_w) if ref.latent_t else frame
        audio("ref_audio", ref.audio_t, origin, space)
        video("ref_img", ref.latent_t, origin, space)

    target_start = segments[-1][1]
    audio("audio", geometry.audio_t, cursor, frame)
    video("video", geometry.latent_t, cursor, frame)
    update = torch.arange(segments[-1][1], device="cpu") >= target_start
    return VideoLayout(tuple(segments), torch.cat(positions), torch.cat(tags), update)


def build_video_rotation(positions: Tensor, inv_freq: Tensor) -> tuple[Tensor, Tensor]:
    """ComfyUI split-half cos/sin [N,48] from FP64 positions and FP32 checkpoint frequencies."""
    _cpu(positions)
    _cpu(inv_freq)
    if (
        positions.ndim != 2
        or positions.size(1) != 3
        or positions.dtype != torch.float64
    ):
        raise ValueError("Expected FP64 [N,3] positions")
    if inv_freq.shape != (16,) or inv_freq.dtype != torch.float32:
        raise ValueError("Expected 16 FP32 inverse frequencies")
    phase = (positions.float().unsqueeze(-1) * inv_freq).flatten(1)
    return phase.cos(), phase.sin()
