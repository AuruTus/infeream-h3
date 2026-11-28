"""Compile a typed pipeline for repeated sequential inference with last-use release."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional

import torch

from infeream.pipeline import Pipeline, Stage
from infeream.pipeline.contracts import check_tensor_value

Port = tuple[Optional[str], str]
Value = Optional[torch.Tensor]


@dataclass(frozen=True)
class _Call:
    stage: Stage
    arguments: tuple[Optional[Port], ...]
    release: tuple[Port, ...]


class CompiledPipeline:
    """Snapshot graph bindings once. Each run owns its intermediate tensors.

    Module calls use the caller's device and stream.
    """

    def __init__(self, pipeline: Pipeline, outputs: tuple[tuple[str, str], ...]):
        graph = pipeline.to_model_dag()
        stages = tuple(pipeline.get_stage(name) for name in graph.topological_order())
        ports = {(s.stage_id, p.name) for s in stages for p in s.outputs}
        if not set(outputs) <= ports:
            raise ValueError("Requested pipeline output is not a declared stage port")
        bindings = {
            (d.consumer, d.input): (d.producer, d.output)
            for d in graph.tensor_dependencies
        }
        release: list[list[Port]] = [[] for _ in stages]
        last_use: dict[Port, int] = {}
        arguments = []
        for i, stage in enumerate(stages):
            sources = tuple(
                bindings.get((stage.stage_id, port.name)) for port in stage.inputs
            )
            arguments.append(sources)
            for source in sources:
                if source is not None:
                    last_use[source] = i
            for port in stage.outputs:
                last_use[(stage.stage_id, port.name)] = i
        for port, index in last_use.items():
            if port not in outputs:
                release[index].append(port)
        self._calls = tuple(
            _Call(s, a, tuple(r))
            for s, a, r in zip(stages, arguments, release, strict=True)
        )
        self._inputs = pipeline.inputs
        self._input_names = frozenset(p.name for p in pipeline.inputs)
        self._outputs = tuple(outputs)

    @torch.inference_mode()
    def run(self, inputs: Mapping[str, Value]) -> tuple[Value, ...]:
        if inputs.keys() - self._input_names:
            raise ValueError("Unexpected external pipeline inputs")
        dimensions: dict[str, int] = {}
        values: dict[Port, Value] = {}
        for spec in self._inputs:
            check_tensor_value(spec, inputs.get(spec.name), dimensions)
            values[(None, spec.name)] = inputs.get(spec.name)
        for call in self._calls:
            self._execute(call, values, dimensions)
            for port in call.release:
                del values[port]
        return tuple(values[port] for port in self._outputs)

    @staticmethod
    def _execute(
        call: _Call,
        values: dict[Port, Value],
        dimensions: dict[str, int],
    ) -> None:
        stage = call.stage
        args = tuple(
            values[source] if source is not None else None for source in call.arguments
        )
        result = stage.module(*args)
        if result is None and not stage.outputs:
            result = ()
        returned = result if isinstance(result, (list, tuple)) else (result,)
        if len(returned) != len(stage.outputs):
            raise ValueError(
                f"{stage.stage_id}: expected {len(stage.outputs)} outputs, got {len(returned)}"
            )
        for port, value in zip(stage.outputs, returned, strict=True):
            check_tensor_value(port, value, dimensions)
            values[(stage.stage_id, port.name)] = value
