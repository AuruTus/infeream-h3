"""Native H3 reference sizing and floating-point Lanczos-3 RGB resampling."""

from typing import Union

import numpy as np
import torch
from PIL import Image
from torch import Tensor


def _resize_axis(pixels: np.ndarray, length: int, axis: int) -> np.ndarray:
    # Pixel-center coordinates, replicated edges, and no widened downsample filter.
    source = pixels.shape[axis]
    if source == length:
        return pixels
    center = (np.arange(length, dtype=np.float64) + 0.5) * (source / length) - 0.5
    taps = np.floor(center).astype(np.int64)[:, None] + np.arange(-2, 4)
    delta = center[:, None] - taps
    weights = np.sinc(delta) * np.sinc(delta / 3)
    weights[np.abs(delta) >= 3] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    np.clip(taps, 0, source - 1, out=taps)
    shape = [1] * pixels.ndim
    shape[axis] = length
    result = np.take(pixels, taps[:, 0], axis=axis) * weights[:, 0].reshape(shape)
    for i in range(1, 6):
        result += np.take(pixels, taps[:, i], axis=axis) * weights[:, i].reshape(shape)
    return result


def resize_reference_pixels(
    rgb: Union[Image.Image, Tensor], *, max_short_edge: int
) -> Tensor:
    """Return CPU FP32 NCHW RGB; retain Lanczos overshoot for the VAE."""
    if max_short_edge not in (1024, 2048):
        raise ValueError("H3 reference short-edge maximum must be 1024 or 2048")
    if isinstance(rgb, Image.Image):
        data = np.asarray(rgb.convert("RGB"), dtype=np.float32) / np.float32(255)
        rgb = torch.from_numpy(data.transpose(2, 0, 1)[None])
    if (
        rgb.ndim != 4
        or rgb.shape[:2] != (1, 3)
        or rgb.dtype != torch.float32
        or rgb.device.type != "cpu"
    ):
        raise ValueError("Expected one CPU FP32 RGB image [1,3,H,W]")
    h, w = rgb.shape[-2:]
    if min(h, w) < 1:
        raise ValueError("Empty reference image")
    scale = min(max(min(h, w), 1024), max_short_edge) / min(h, w)
    h2, w2 = (max(32, round(side * scale / 32) * 32) for side in (h, w))
    if (h, w) == (h2, w2):
        return rgb.contiguous()
    values = rgb.detach().numpy()
    values = _resize_axis(values, w2, 3)
    values = _resize_axis(values, h2, 2)
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
