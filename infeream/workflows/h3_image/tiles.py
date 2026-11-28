"""Quintic overlap weights and tile origins for the H3 reference VAE and edit decoder."""

from math import ceil, floor

import torch
from torch import Tensor


def _tile_axis(
    length: int, side: int, *, device: torch.device
) -> list[tuple[int, Tensor]]:
    size = min(length, side)
    if size == length:
        return [(0, torch.ones(size, device=device, dtype=torch.float32))]
    extent = length - size
    target = extent / (0.75 * size)
    lower = ceil(extent / (size - 1))
    upper = max(1, 2 * extent // size)
    count = min(
        (max(lower, min(upper, i)) for i in (floor(target), ceil(target))),
        key=lambda i: abs(1 / i - 1 / target),
    )
    starts = [i * extent // count for i in range(count + 1)]
    spans = []
    for i, start in enumerate(starts):
        ramp = torch.ones(size, device=device, dtype=torch.float32)
        if i:
            n = starts[i - 1] + size - start
            ramp[:n] = torch.arange(n, device=device) / n
        if i + 1 < len(starts):
            n = start + size - starts[i + 1]
            ramp[-n:] = torch.arange(n, 0, -1, device=device) / n
        spans.append((start, ramp * ramp * ramp * (ramp * (6 * ramp - 15) + 10)))
    return spans
