from dataclasses import dataclass
from .backbone import BackboneConfig

@dataclass(frozen=True)
class ImageConfig(BackboneConfig):
    num_pdd_heads: int = 2
