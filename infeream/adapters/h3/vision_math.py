"""Stock H3 image position table interpolation in packed patch order."""

import math

import torch
from torch.nn import functional as F


def packed_offsets(table, height, width, merge_size):
    side = math.isqrt(table.shape[0])
    if side * side != table.shape[0]:
        raise ValueError("Expected square vision position table")
    order = (
        torch.arange(height * width, device=table.device)
        .view(height // merge_size, merge_size, width // merge_size, merge_size)
        .transpose(1, 2)
        .reshape(-1)
    )
    h = (order // width).double() * (side - 1) / max(1, height - 1)
    w = (order % width).double() * (side - 1) / max(1, width - 1)
    row, col = h.long(), w.long()
    dh, dw = h - row, w - col
    result = None
    for oy, ox, wy, wx in (
        (0, 0, 1 - dh, 1 - dw),
        (0, 1, 1 - dh, dw),
        (1, 0, dh, 1 - dw),
        (1, 1, dh, dw),
    ):
        index = (row + oy).clamp_max(side - 1) * side + (col + ox).clamp_max(side - 1)
        corner = table[index] * (wy * wx).float().unsqueeze(-1)
        result = corner if result is None else result + corner
    return result


def _warp_sum(x):
    for width in (16, 8, 4, 2, 1):
        x = x[..., :width] + x[..., width:]
    return x.squeeze(-1)


def _sum_block(x):
    return _warp_sum(_warp_sum(x.unflatten(-1, (32, 32))))


def norm_vision(x, weight, bias, eps):
    cols = x.size(-1)
    tiles = F.pad(x, (0, (-cols) % 1024)).unflatten(-1, (-1, 1024))
    v = tiles[..., 0, :]
    s = v
    sq = v * v
    for t in range(1, tiles.shape[-2]):
        v = tiles[..., t, :]
        s = s + v
        sq = torch.addcmul(sq, v, v)
    mean = _sum_block(s) * (1.0 / cols)
    variance = torch.addcmul(_sum_block(sq) * (1.0 / cols), mean, mean, value=-1)
    inv = (variance + eps).rsqrt()
    return ((x - mean.unsqueeze(-1)) * inv.unsqueeze(-1)) * weight + bias
