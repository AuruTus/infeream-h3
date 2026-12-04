"""Dependency state for one model evaluation, driven by a single coordinator."""

from enum import Enum

from infeream.graph import ModelDAG


class NodeState(str, Enum):
    PENDING = "PENDING"
    READY = "READY"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class DependencyScheduler:
    def __init__(self, graph: ModelDAG):
        self._graph = graph
        self._remaining = {
            n.stage_id: graph.prerequisite_count(n.stage_id) for n in graph.nodes
        }
        self._states = {
            name: NodeState.PENDING if count else NodeState.READY
            for name, count in self._remaining.items()
        }
        self._ready = dict.fromkeys(
            name for name, count in self._remaining.items() if not count
        )

    def ready_nodes(self) -> tuple[str, ...]:
        return tuple(self._ready)

    def state(self, stage_id: str) -> NodeState:
        return self._states[stage_id]

    def remaining_dependencies(self, stage_id: str) -> int:
        return self._remaining[stage_id]

    def _transition(self, stage_id: str, expected: NodeState, target: NodeState):
        current = self.state(stage_id)
        if current != expected:
            raise ValueError(
                f"Cannot transition {stage_id} from {current.value} to {target.value}"
            )
        self._states[stage_id] = target

    def start(self, stage_id: str):
        self._transition(stage_id, NodeState.READY, NodeState.RUNNING)
        del self._ready[stage_id]

    def complete(self, stage_id: str):
        self._transition(stage_id, NodeState.RUNNING, NodeState.COMPLETED)
        for child in self._graph.successors(stage_id):
            self._remaining[child] -= 1
            if self._remaining[child] == 0:
                self._states[child] = NodeState.READY
                self._ready[child] = None

    def fail(self, stage_id: str):
        self._transition(stage_id, NodeState.RUNNING, NodeState.FAILED)
