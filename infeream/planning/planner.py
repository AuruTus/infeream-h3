"""Deterministic candidate selection for a contiguous chain of DiT blocks."""

from collections.abc import Iterator
from itertools import pairwise

from infeream.graph import ModelDAG
from infeream.planning.cost import (
    BlockEstimate,
    PartitionPlan,
    ResourceBudget,
    estimate_partition,
)


class InfeasiblePartition(ValueError):
    """Even the serial, one-block schedule exceeds a resource budget."""


def _candidates(
    blocks: tuple[BlockEstimate, ...], budget: ResourceBudget
) -> Iterator[list[tuple[BlockEstimate, ...]]]:
    n = len(blocks)
    if n <= 10:
        # All 2^(n-1) contiguous partitions for small models.
        for mask in range(1 << (n - 1)):
            cuts = [i for i in range(1, n) if mask & (1 << (i - 1))]
            yield [blocks[a:b] for a, b in pairwise([0, *cuts, n])]
        return
    # Try each maximum group width. Cut early for heavy blocks so variable-width
    # groups can fit where equal-width groups would exceed memory.
    for width in range(1, n + 1):
        groups = []
        start = weights = working = 0
        for i, block in enumerate(blocks):
            new_weights = weights + block.weight_bytes
            new_working = max(working, block.activation_bytes + block.workspace_bytes)
            if i > start and (
                i - start >= width
                or budget.reserved_ram_bytes + new_weights > budget.ram_bytes
                or budget.reserved_vram_bytes + new_weights + new_working
                > budget.vram_bytes
            ):
                groups.append(blocks[start:i])
                start, weights, working = i, 0, 0
            weights += block.weight_bytes
            working = max(working, block.activation_bytes + block.workspace_bytes)
        yield [*groups, blocks[start:]]


class PartitionPlanner:
    def plan(
        self,
        graph: ModelDAG,
        estimates: tuple[BlockEstimate, ...],
        budget: ResourceBudget,
        *,
        max_prefetch_depth: int = 1,
    ) -> PartitionPlan:
        if type(max_prefetch_depth) is not int or max_prefetch_depth < 0:
            raise ValueError("max_prefetch_depth must be a nonnegative integer")
        estimates = tuple(estimates)
        by_id = {b.stage_id: b for b in estimates}
        if not estimates or len(by_id) != len(estimates):
            raise ValueError("Supply one estimate per selected block")
        ordered = tuple(
            by_id[name] for name in graph.topological_order() if name in by_id
        )
        if len(ordered) != len(estimates):
            raise ValueError("Estimate refers to a stage outside the model DAG")
        for left, right in pairwise(ordered):
            if graph.successors(left.stage_id) != (right.stage_id,):
                raise ValueError(
                    f"{left.stage_id} must feed only the next selected block {right.stage_id}"
                )
        for b in ordered:
            vram = (
                budget.reserved_vram_bytes
                + b.weight_bytes
                + b.activation_bytes
                + b.workspace_bytes
            )
            ram = budget.reserved_ram_bytes + b.weight_bytes
            if vram > budget.vram_bytes or ram > budget.ram_bytes:
                raise InfeasiblePartition(
                    f"{b.stage_id} needs VRAM {vram}/{budget.vram_bytes} bytes, RAM {ram}/{budget.ram_bytes} bytes"
                )
        best = None
        best_key = None
        for groups in _candidates(ordered, budget):
            for depth in range(min(max_prefetch_depth, len(groups) - 1) + 1):
                plan = estimate_partition(groups, budget, depth)
                if (
                    plan.peak_vram_bytes > budget.vram_bytes
                    or plan.peak_ram_bytes > budget.ram_bytes
                ):
                    continue
                key = (plan.estimated_seconds, len(groups), plan.peak_vram_bytes, depth)
                if best_key is None or key < best_key:
                    best, best_key = plan, key
        # The one-block, depth-zero candidate fits by the per-block check above.
        assert best is not None
        return best
