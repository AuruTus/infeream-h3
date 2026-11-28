"""Latent posterior shared by the waveform and visual codecs."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass
class GaussianPosterior:
    mean: Tensor
    log_std: Tensor

    def mode(self) -> Tensor:
        return self.mean

    def sample(self, generator: Optional[torch.Generator] = None) -> Tensor:
        noise = torch.randn(
            self.mean.shape,
            dtype=self.mean.dtype,
            device=self.mean.device,
            generator=generator,
        )
        return torch.addcmul(self.mean, self.log_std.exp(), noise)
