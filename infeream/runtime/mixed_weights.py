"""Compatibility exports for infeream.runtime.streaming.slots."""

import sys

from infeream.runtime.streaming import slots
from infeream.runtime.streaming.slots import (
    MixedShardPlan,
    MixedWeightArena,
    MixedWeightLayout,
    MixedWeightPrefetch,
    MixedWeightSlot,
    TensorSchema,
    WeightTransferStats,
)

__all__ = [
    "MixedShardPlan",
    "MixedWeightArena",
    "MixedWeightLayout",
    "MixedWeightPrefetch",
    "MixedWeightSlot",
    "TensorSchema",
    "WeightTransferStats",
]

# Legacy quarantine patches must update the globals used by MixedWeightSlot.
sys.modules["infeream.runtime.mixed_weights"] = slots
