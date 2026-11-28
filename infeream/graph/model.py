"""Logical stage dependencies, independent of model modules and device placement."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Optional


@dataclass(frozen=True)
class GraphNode:
    stage_id: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    optional_inputs: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.stage_id:
            raise ValueError("Empty stage ID")
        for field in ("inputs", "outputs", "optional_inputs"):
            names = tuple(getattr(self, field))
            if any(not name for name in names) or len(set(names)) != len(names):
                raise ValueError(f"Invalid {field} on {self.stage_id}")
            object.__setattr__(self, field, names)
        if not set(self.optional_inputs).issubset(self.inputs):
            raise ValueError(f"Unknown optional input on {self.stage_id}")


@dataclass(frozen=True)
class TensorDependency:
    producer: Optional[str]
    output: str
    consumer: str
    input: str


class Topology:
    """Distinct stage prerequisites in declaration order."""

    def __init__(self, stage_ids: Iterable[str], edges: Iterable[tuple[str, str]]):
        successors = {name: {} for name in stage_ids}
        counts = dict.fromkeys(successors, 0)
        for source, target in edges:
            if source not in successors or target not in successors:
                raise ValueError(
                    f"Unknown stage in dependency {source!r} -> {target!r}"
                )
            if target not in successors[source]:
                successors[source][target] = None
                counts[target] += 1
        self.successors = MappingProxyType({k: tuple(v) for k, v in successors.items()})
        self.counts = MappingProxyType(counts)

    def order(self) -> tuple[str, ...]:
        remaining = dict(self.counts)
        ready = deque(name for name, count in remaining.items() if count == 0)
        ordered = []
        while ready:
            source = ready.popleft()
            ordered.append(source)
            for target in self.successors[source]:
                remaining[target] -= 1
                if remaining[target] == 0:
                    ready.append(target)
        if len(ordered) != len(remaining):
            blocked = [name for name, count in remaining.items() if count]
            raise ValueError(f"Dependency cycle prevents ordering {blocked}")
        return tuple(ordered)


@dataclass(frozen=True)
class ModelDAG:
    _order: tuple[str, ...] = field(init=False, repr=False, compare=False)
    _topology: Topology = field(init=False, repr=False, compare=False)
    nodes: tuple[GraphNode, ...]
    order_edges: tuple[tuple[str, str], ...] = ()
    tensor_dependencies: tuple[TensorDependency, ...] = ()
    inputs: tuple[str, ...] = ()

    def __post_init__(self):
        for field in ("nodes", "tensor_dependencies", "inputs"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        object.__setattr__(
            self, "order_edges", tuple(tuple(e) for e in self.order_edges)
        )
        nodes = {node.stage_id: node for node in self.nodes}
        if len(nodes) != len(self.nodes) or len(set(self.inputs)) != len(self.inputs):
            raise ValueError("Duplicate stage ID or external input")
        bound = set()
        edges = list(self.order_edges)
        for dep in self.tensor_dependencies:
            if dep.consumer not in nodes or dep.input not in nodes[dep.consumer].inputs:
                raise ValueError(f"Unknown consumer port in {dep}")
            if dep.producer is None:
                outputs = self.inputs
            elif dep.producer in nodes:
                outputs = nodes[dep.producer].outputs
                edges.append((dep.producer, dep.consumer))
            else:
                raise ValueError(f"Unknown producer in {dep}")
            if dep.output not in outputs:
                raise ValueError(f"Unknown source port in {dep}")
            key = dep.consumer, dep.input
            if key in bound:
                raise ValueError(f"Multiple producers for {key}")
            bound.add(key)
        for node in self.nodes:
            for port in node.inputs:
                if (
                    port not in node.optional_inputs
                    and (node.stage_id, port) not in bound
                ):
                    raise ValueError(f"Missing producer for {node.stage_id}.{port}")
        topology = Topology(nodes, edges)
        object.__setattr__(self, "_topology", topology)
        object.__setattr__(self, "_order", topology.order())

    def topological_order(self) -> tuple[str, ...]:
        return self._order

    def successors(self, stage_id: str) -> tuple[str, ...]:
        return self._topology.successors[stage_id]

    def prerequisite_count(self, stage_id: str) -> int:
        return self._topology.counts[stage_id]
