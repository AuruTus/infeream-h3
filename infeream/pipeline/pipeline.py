"""Manual wiring and static validation of a logical model pipeline."""

from infeream.graph import GraphNode, ModelDAG, TensorDependency
from infeream.graph.model import Topology
from infeream.pipeline.contracts import Stage, TensorSpec


class Pipeline:
    def __init__(self, inputs: tuple[TensorSpec, ...] = ()):
        self._inputs = tuple(inputs)
        if len({p.name for p in self.inputs}) != len(self.inputs):
            raise ValueError("Duplicate pipeline input")
        self._stages: dict[str, Stage] = {}
        self._order_edges: dict[tuple[str, str], None] = {}
        self._bindings: dict[tuple[str, str], TensorDependency] = {}

    @property
    def inputs(self) -> tuple[TensorSpec, ...]:
        return self._inputs

    @property
    def stages(self) -> tuple[Stage, ...]:
        return tuple(self._stages.values())

    @property
    def dependencies(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._order_edges)

    @property
    def tensor_dependencies(self) -> tuple[TensorDependency, ...]:
        return tuple(self._bindings.values())

    def add_stage(self, stage: Stage):
        if stage.stage_id in self._stages:
            raise ValueError(f"Duplicate stage {stage.stage_id}")
        self._stages[stage.stage_id] = stage

    def get_stage(self, stage_id: str) -> Stage:
        return self._stages[stage_id]

    def add_dependency(self, producer: str, consumer: str):
        self.get_stage(producer)
        self.get_stage(consumer)
        self._order_edges[producer, consumer] = None

    def bind_input(self, name: str, consumer: str, input: str):
        self._bind(TensorDependency(None, name, consumer, input), self.inputs)

    def add_tensor_dependency(
        self, producer: str, output: str, consumer: str, input: str
    ):
        self._bind(
            TensorDependency(producer, output, consumer, input),
            self.get_stage(producer).outputs,
        )

    def _bind(self, edge: TensorDependency, source_ports: tuple[TensorSpec, ...]):
        def port(ports: tuple[TensorSpec, ...], name: str) -> TensorSpec:
            for spec in ports:
                if spec.name == name:
                    return spec
            raise ValueError(f"Unknown port {name!r} in {edge}")

        source = port(source_ports, edge.output)
        target = port(self.get_stage(edge.consumer).inputs, edge.input)
        if (
            source.dtype != target.dtype
            or source.shape != target.shape
            or (source.optional and not target.optional)
            or (target.layout is not None and target.layout != source.layout)
        ):
            raise ValueError(f"Incompatible tensor contracts: {source} -> {target}")
        key = edge.consumer, edge.input
        if key in self._bindings:
            raise ValueError(f"Input already bound: {key}")
        self._bindings[key] = edge

    def topological_order(self) -> tuple[str, ...]:
        edges = list(self.dependencies)
        edges.extend(
            (d.producer, d.consumer)
            for d in self.tensor_dependencies
            if d.producer is not None
        )
        return Topology(self._stages, edges).order()

    def to_model_dag(self) -> ModelDAG:
        """Snapshot logical ports and dependencies without retaining model parameters."""
        nodes = tuple(
            GraphNode(
                stage.stage_id,
                tuple(p.name for p in stage.inputs),
                tuple(p.name for p in stage.outputs),
                tuple(p.name for p in stage.inputs if p.optional),
            )
            for stage in self.stages
        )
        return ModelDAG(
            nodes,
            self.dependencies,
            self.tensor_dependencies,
            tuple(p.name for p in self.inputs),
        )

    def validate(self):
        self.to_model_dag()
