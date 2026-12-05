"""Execute a planned, single-input/single-output Transformer chain on one GPU."""

from typing import Union

import torch

from infeream.graph import ModelDAG
from infeream.planning import PartitionPlan, ResourceBudget
from infeream.runtime.cuda import StreamingResult, execute_cuda
from infeream.runtime.graph import ExecutionDAG
from infeream.runtime.weights import CheckpointPaths, WeightLoader


class ExecutionScheduler:
    def __init__(self, template: torch.nn.Module, checkpoints: CheckpointPaths):
        if any(
            t.device.type != "meta"
            for t in (*template.parameters(), *template.buffers())
        ):
            raise ValueError("Construct the block template on the meta device")
        self.template = template
        self.loader = WeightLoader(template, checkpoints)

    def _capacities(self, plan: PartitionPlan, budget: ResourceBudget) -> list[int]:
        slots = min(plan.prefetch_depth + 1, len(plan.stages))
        capacities = [0] * slots
        for i, stage in enumerate(plan.stages):
            if (
                not stage.block_ids
                or stage.weight_bytes != self.loader.block_bytes * len(stage.block_ids)
            ):
                raise ValueError("Plan weight size differs from checkpoint layout")
            if stage.working_bytes < 0 or any(
                n not in self.loader.checkpoints for n in stage.block_ids
            ):
                raise ValueError(
                    "Missing checkpoint or invalid working memory estimate"
                )
            capacities[i % slots] = max(capacities[i % slots], stage.weight_bytes)
        if (
            sum(capacities)
            >= sum(len(s.block_ids) for s in plan.stages) * self.loader.block_bytes
        ):
            raise ValueError(
                "Streaming plan requires full-model weight capacity; reduce group width or prefetch depth"
            )
        gpu = sum(capacities) + max(s.working_bytes for s in plan.stages)
        host = (
            max(capacities) + self.loader.block_bytes
        )  # pinned staging plus one mapped checkpoint
        if (
            gpu + budget.reserved_vram_bytes > budget.vram_bytes
            or host + budget.reserved_ram_bytes > budget.ram_bytes
        ):
            raise ValueError(
                f"Fixed slots require {gpu} device and {host} host bytes before reserves"
            )
        return capacities

    @torch.inference_mode()
    def run(
        self,
        graph: ModelDAG,
        plan: PartitionPlan,
        budget: ResourceBudget,
        hidden: torch.Tensor,
        *,
        shared_inputs: tuple[torch.Tensor, ...] = (),
        device: Union[str, torch.device] = "cuda",
    ) -> StreamingResult:
        execution = ExecutionDAG.build(graph, plan)
        capacities = self._capacities(plan, budget)
        if any(
            stage.working_bytes < hidden.numel() * hidden.element_size()
            for stage in plan.stages
        ):
            raise ValueError(
                "Working memory estimate does not cover the input activation"
            )
        context_bytes = sum(t.numel() * t.element_size() for t in shared_inputs)
        if (
            sum(capacities)
            + max(s.working_bytes for s in plan.stages)
            + budget.reserved_vram_bytes
            + context_bytes
            > budget.vram_bytes
        ):
            raise ValueError("GPU budget cannot accommodate shared block inputs")
        return execute_cuda(
            self.template,
            self.loader,
            execution,
            plan,
            capacities,
            hidden,
            shared_inputs,
            device,
        )
