"""A repeated logical body with one value carried between consecutive invocations."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from infeream.graph.model import ModelDAG

_State = TypeVar("_State")


@dataclass(frozen=True)
class LoopRegion:
    """Bind the final body output to one external input on the next iteration.

    The step index is supplied by the loop. All remaining external inputs belong
    to the request and are captured by the caller's bound body. The body may
    submit work asynchronously on an ordered stream. Resource readiness across
    other streams is the responsibility of the body executor.
    """

    body: ModelDAG
    iterations: int
    carried_input: str
    carried_output: tuple[str, str]
    index_input: str

    def __post_init__(self) -> None:
        if type(self.iterations) is not int or self.iterations < 1:
            raise ValueError("A loop requires a positive integer iteration count")
        if self.carried_input == self.index_input or not {
            self.carried_input,
            self.index_input,
        }.issubset(self.body.inputs):
            raise ValueError("The loop requires distinct carried and index inputs")
        producer, port = self.carried_output
        nodes = {node.stage_id: node for node in self.body.nodes}
        if (
            producer not in nodes
            or port not in nodes[producer].outputs
            or self.body.successors(producer)
        ):
            raise ValueError("The carried output must come from a terminal body node")

    @property
    def invariant_inputs(self) -> tuple[str, ...]:
        return tuple(
            key
            for key in self.body.inputs
            if key not in (self.carried_input, self.index_input)
        )

    def run(
        self, initial: _State, execute_body: Callable[[int, _State], _State]
    ) -> _State:
        """Invoke one bound body in index order and pass its result to the next visit."""
        state = initial
        for index in range(self.iterations):
            state = execute_body(index, state)
        return state
