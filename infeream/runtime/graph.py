"""Execution dependencies for a bounded ring of streamed Transformer groups."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Optional, Self, TypeVar

from infeream.graph import ModelDAG
from infeream.planning import PartitionPlan

_Activation = TypeVar("_Activation")


@dataclass(frozen=True)
class ExecutionStage:
    block_ids: tuple[str, ...]
    slot: int
    load_after_copy: Optional[int]
    copy_after_compute: Optional[int]
    compute_after_compute: Optional[int]


def schedule_ordered_groups(
    groups: tuple[tuple[str, ...], ...], prefetch_depth: int
) -> tuple[ExecutionStage, ...]:
    """Assign slots and fences to an already ordered sequence of block visits.

    Dependencies refer to stage indices. A block may be visited more than once.
    """
    if prefetch_depth not in (0, 1):
        raise ValueError("This backend supports serial or double-buffered plans")
    count = prefetch_depth + 1
    return tuple(
        ExecutionStage(
            group,
            i % count,
            i - 1 if i else None,
            i - count if i >= count else None,
            i - 1 if i else None,
        )
        for i, group in enumerate(groups)
    )


@dataclass(frozen=True)
class ExecutionDAG:
    """Each group has load -> copy -> compute edges plus the cross-group fences."""

    stages: tuple[ExecutionStage, ...]

    @classmethod
    def build(cls, graph: ModelDAG, plan: PartitionPlan) -> Self:
        return cls.from_groups(
            graph, (stage.block_ids for stage in plan.stages), plan.prefetch_depth
        )

    @classmethod
    def from_groups(
        cls, graph: ModelDAG, groups: Iterable[Iterable[str]], prefetch_depth: int
    ) -> Self:
        """Lower a fixed placement or a costed partition into the same stage fences."""
        groups = tuple(tuple(group) for group in groups)
        if any(not group for group in groups):
            raise ValueError("Execution groups cannot be empty")
        names = tuple(name for group in groups for name in group)
        if not names or graph.topological_order() != names:
            raise ValueError(
                "Plan must cover the block DAG exactly in dependency order"
            )
        for left, right in pairwise(names):
            if graph.successors(left) != (right,):
                raise ValueError("Streaming requires a single Transformer chain")
        # The boundary supplies one activation; later blocks receive only the
        # preceding output. Reject graphs that require additional data.
        previous = dict(zip(names, (None, *names[:-1])))
        for node in graph.nodes:
            if len(node.inputs) > 1 or len(node.outputs) > 1:
                raise ValueError("Streaming requires single-input/single-output blocks")
        for edge in graph.tensor_dependencies:
            if edge.producer != previous[edge.consumer]:
                raise ValueError("Tensor binding falls outside the activation chain")
        return cls(schedule_ordered_groups(groups, prefetch_depth))

    def run_single_slot(
        self,
        hidden: _Activation,
        load: Callable[[str], None],
        compute: Callable[[_Activation], _Activation],
    ) -> _Activation:
        """Submit each load and consumer on the caller's single ordered stream."""
        if any(stage.slot != 0 or len(stage.block_ids) != 1 for stage in self.stages):
            raise ValueError(
                "Single-slot execution requires one block per stage in slot zero"
            )
        for stage in self.stages:
            load(stage.block_ids[0])
            hidden = compute(hidden)
        return hidden
