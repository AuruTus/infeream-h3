"""Private fresh-process device inspection and trained-block residency probe."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from tokenizers import Tokenizer

from infeream.adapters.h3.assets import denoiser_filename
from infeream.planning.q4_auto import budget_mib, choose_candidate, observation_key
from infeream.planning.q4_calibration import (
    MIB,
    layer_sizes,
    local_pack_identity,
    runtime_digest,
)
from infeream.quant.gguf.weights import GGUFWeights
from infeream.runtime.cuda_allocator import NativeAllocatorLimit
from infeream.workflows.h3_image import _validate_request
from infeream.workflows.h3_image.probing.block_probe import measure_blocks


def request_identity(
    pack: Path,
    denoiser: str,
    prompt: str,
    width: int,
    height: int,
    device_uuid: str,
    device_total_bytes: int,
    allocator_config: str,
) -> tuple[dict, list[int]]:
    """Build the same installed model, geometry and device key in independent workers."""
    _validate_request(prompt, width, height)
    tokenizer = Tokenizer.from_file(str(pack / "image/tokenizer/tokenizer.json"))
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids[:4096]
    if not ids:
        raise ValueError("Prompt produced no tokens")
    identity = observation_key(
        runtime_sha256=runtime_digest(),
        pack_stat_sha256=local_pack_identity(pack, denoiser),
        pack_path=str(pack),
        denoiser=denoiser,
        device_uuid=device_uuid,
        device_total_bytes=device_total_bytes,
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        gguf_version=version("gguf"),
        width=width,
        height=height,
        token_count=len(ids),
        allocator_config=allocator_config,
    )
    return identity, ids


def inspect_device(args: argparse.Namespace) -> dict:
    pack = args.pack.resolve()
    if args.measure:
        limit, free = NativeAllocatorLimit.install_auto(args.gpu_budget_mib)
        device, cap = limit.device, limit.requested_mib
    else:
        device = torch.device("cuda", torch.cuda.current_device())
        free, _ = torch.cuda.mem_get_info(device)
    props = torch.cuda.get_device_properties(device)
    if not args.measure:
        cap = budget_mib(free, props.total_memory, args.gpu_budget_mib)
    identity, ids = request_identity(
        pack,
        args.denoiser,
        args.prompt,
        args.width,
        args.height,
        str(props.uuid),
        props.total_memory,
        "expandable_segments:True",
    )
    count = len(ids)
    report = {
        "identity": identity,
        "cap_mib": cap,
        "free_bytes": free,
        "total_bytes": props.total_memory,
        "token_count": count,
    }
    if args.measure:
        start = perf_counter()
        groups = layer_sizes(pack, args.denoiser)
        # The block omits text encoding, VAE decoding and persistent sampler tensors.
        # This cold-start floor is an estimate. The worker enforces the actual limit.
        floor = args.observed_base_bytes
        if floor is not None and floor <= 0:
            raise ValueError("Observed memory baseline must be positive")
        report["baseline_source"] = (
            "full_request_observations" if floor else "cold_start"
        )
        floor = floor or 2048 * MIB
        if cap * MIB < floor + min(charge for _, charge in groups):
            reason = "no complete block fits above the request memory estimate"
        else:
            try:
                weights = GGUFWeights(
                    pack / "dit" / denoiser_filename(args.denoiser),
                    cuda_decode=True,
                    decode_chunk_bytes=8 * MIB,
                    cuda_host_buffers=1,
                )
                samples, records, peak = measure_blocks(
                    weights, groups, device, args.width, args.height, count
                )
            except torch.OutOfMemoryError:
                reason = "trained-block probe exhausted its capped allocator"
            else:
                base = max(floor, peak + 256 * MIB)
                report.update(
                    probe_blocks=records,
                    zero_cache_block_peak_bytes=peak,
                    candidate=choose_candidate(groups, cap, base, samples),
                )
                reason = None
        if reason:
            report["candidate"] = {
                "packed_cache_mib": 0,
                "source": "estimated",
                "estimated_peak_reserved_bytes": floor,
                "estimated_seconds_saved": 0.0,
                "candidates": [],
                "reason": reason,
            }
        report["probe_seconds"] = perf_counter() - start
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--denoiser", choices=("q4", "q8"), required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--gpu-budget-mib", type=int)
    parser.add_argument("--observed-base-bytes", type=int)
    parser.add_argument("--measure", action="store_true")
    print(json.dumps(inspect_device(parser.parse_args())))


if __name__ == "__main__":
    main()
