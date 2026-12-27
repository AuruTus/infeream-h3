"""Stage normalized ComfyUI image tensors in their original order."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def rgb8(image: torch.Tensor) -> np.ndarray:
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
        raise ValueError("Expected one RGB reference of shape [1, height, width, 3].")
    if min(image.shape[1:3]) < 1 or not image.is_floating_point():
        raise ValueError("Expected a non-empty floating-point ComfyUI IMAGE.")
    rgb = image[0].detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Reference pixels must be finite values between 0 and 1.")
    return rgb.mul(255).round().to(torch.uint8).numpy()


def write_images(work: Path, *batches: torch.Tensor | None) -> list[Path]:
    paths = []
    for batch in batches:
        if batch is None:
            continue
        if batch.ndim != 4 or not batch.shape[0]:
            raise ValueError("Expected a non-empty IMAGE batch.")
        for image in batch.split(1):
            path = work / f"reference_{len(paths):06d}.png"
            Image.fromarray(rgb8(image)).save(path)
            paths.append(path)
    return paths
