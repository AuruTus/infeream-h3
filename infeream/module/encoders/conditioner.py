from itertools import groupby
from typing import Optional
import torch
from torch import Tensor

def media_positions(
    types: Tensor, image_grid: Optional[Tensor], video_grid: Optional[Tensor], merge: int
) -> Tensor:
    images = iter(image_grid.tolist() if image_grid is not None else [])
    # Video presentations insert timestamp text between successive frame token runs.
    videos = iter(
        (1, h, w)
        for t, h, w in (video_grid.tolist() if video_grid is not None else [])
        for _ in range(t)
    )
    grids = {1: images, 2: videos}
    rows: list[Tensor] = []
    for tokens in types.tolist():
        offset = 0
        parts: list[Tensor] = []
        for kind, group in groupby(tokens):
            n = sum(1 for _ in group)
            if kind == 0:
                positions = torch.arange(n, device=types.device).expand(3, -1)
                advance = n
            else:
                grid = next(grids[kind], None)
                if grid is None:
                    raise ValueError("Missing reference grid for vision token run")
                t, h, w = grid
                h, w = h // merge, w // merge
                if t * h * w != n:
                    raise ValueError(
                        "Reference grid does not match the vision token run"
                    )
                positions = torch.stack(
                    torch.meshgrid(
                        torch.arange(t, device=types.device),
                        torch.arange(h, device=types.device),
                        torch.arange(w, device=types.device),
                        indexing="ij",
                    )
                ).flatten(1)
                advance = max(h, w)
            parts.append(positions + offset)
            offset += advance
        rows.append(torch.cat(parts, dim=1))
    if next(images, None) is not None or next(videos, None) is not None:
        raise ValueError("Extra reference grids without vision tokens")
    return torch.stack(rows, dim=1)
