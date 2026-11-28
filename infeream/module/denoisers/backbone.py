from dataclasses import dataclass
from torch import Tensor, nn
from .image_block import BlockConfig, ImageAttention, ImageFeedForward

@dataclass(frozen=True)
class BackboneConfig(BlockConfig):
    num_layers: int = 4
    num_refiner_layers: int = 1
    in_channels: int = 4
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 64
    freq_dim: int = 32
    time_embed_hidden_dim: int = 64
    rope_freq_dim: int = 2
    rope_theta: float = 10000.0
    final_norm_eps: float = 1e-5


class RefinerBlock(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = ImageAttention(config)
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ff = ImageFeedForward(config)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = hidden + self.attn(self.norm1(hidden))
        return hidden + self.ff(self.norm2(hidden))
