"""Measure one trained split block per packed size at the requested canvas geometry."""

from collections.abc import Sequence
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING, Union

import torch
from torch import Tensor

from infeream.adapters.h3.image_weights import PrunedImageCheckpoint
from infeream.module.denoisers.image_pruned import interpolate_adaln_curve
from infeream.workflows.generate_image import _prepare_image_sampling
from infeream.workflows.h3_image.sampler import PDD_SIGMAS
from infeream.workflows.h3_image.subblocks import Q4SubblockRunner

if TYPE_CHECKING:
    from infeream.quant.gguf.weights import GGUFWeights


def block_inputs(
    weights: "GGUFWeights",
    device: torch.device,
    width: int,
    height: int,
    token_count: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Use the sampler's positions, tags and trained modulation with seeded activations."""
    checkpoint = PrunedImageCheckpoint(weights, device)
    config = checkpoint.config
    noise = torch.zeros(
        (1, config.in_channels, height // 16, width // 16), device=device
    )
    geometry = _prepare_image_sampling(noise, config, token_count, PDD_SIGMAS)
    phase = (
        geometry.positions.float().unsqueeze(-1) * checkpoint.rotary_frequencies()
    ).flatten(1)
    embedding = interpolate_adaln_curve(
        checkpoint.modulation_curve(), geometry.times[2:3]
    )
    generator = torch.Generator(device=device).manual_seed(2026)
    hidden = torch.randn(
        (1, geometry.tags.numel(), config.hidden_size),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    return (
        hidden,
        embedding,
        geometry.tags,
        phase.cos().repeat(1, 2),
        phase.sin().repeat(1, 2),
    )


def split_runner(
    reader: "GGUFWeights", block_id: int, device: Union[str, torch.device]
) -> Q4SubblockRunner:
    return Q4SubblockRunner(
        reader,
        (block_id,),
        device=device,
        dtype=torch.bfloat16,
        row_chunk=512,
        attention_query_rows=4096,
    )


def _timed_pass(runner, inputs, device):
    torch.cuda.synchronize(device)
    start = perf_counter()
    result = runner.run(*inputs)
    torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    del result
    return seconds


@torch.inference_mode()
def measure_blocks(
    weights: "GGUFWeights",
    groups: Sequence[tuple[int, int]],
    device: torch.device,
    width: int,
    height: int,
    token_count: int,
) -> tuple[dict[tuple[int, int], tuple[float, float, float]], list[dict], int]:
    inputs = block_inputs(weights, device, width, height, token_count)
    samples = {}
    records = []
    baseline_peak = 0
    for block_id, group in enumerate(groups):
        if group in samples:
            continue
        payload, charge = group
        runner = split_runner(weights, block_id, device)
        _timed_pass(runner, inputs, device)  # Compile the kernels and prime file pages.
        torch.cuda.reset_peak_memory_stats(device)
        uncached = [_timed_pass(runner, inputs, device) for _ in range(3)]
        baseline_peak = max(baseline_peak, torch.cuda.max_memory_reserved(device))
        names = [n for n in weights.names if n.startswith(f"blocks.{block_id}.")]
        stats = {}
        with weights.retain_packed(
            [names], device=device, budget=charge, stats=stats
        ) as reader:
            # The slot and input stay identical across the miss, fill and hit runs.
            runner.weights = reader
            fill = _timed_pass(runner, inputs, device)
            hits = [_timed_pass(runner, inputs, device) for _ in range(3)]
        if stats["avoided_transfer_bytes"] != len(hits) * payload:
            raise ValueError(
                "Resident probe did not reuse the expected trained block payload"
            )
        samples[group] = median(uncached), fill, median(hits)
        records.append(
            {
                "block_id": block_id,
                "payload_bytes": payload,
                "charged_bytes": charge,
                "uncached_seconds": uncached,
                "first_fill_seconds": fill,
                "hit_seconds": hits,
            }
        )
        del runner
        torch.cuda.empty_cache()
    return samples, records, baseline_peak
