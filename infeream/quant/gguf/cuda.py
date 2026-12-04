"""Bounded host/device staging for packed GGUF reads, including stream completion."""

from io import FileIO
from typing import Optional

import torch

from infeream.ops.gguf import launch_quantized_chunk

__all__ = ["launch_quantized_chunk", "read_packed_cuda"]


def read_packed_cuda(
    source: Optional[FileIO],
    name: str,
    kind: str,
    block: int,
    size: int,
    offset: int,
    destination: torch.Tensor,
    capacity: int,
    retained: Optional[torch.Tensor] = None,
    host_buffers: int = 1,
) -> None:
    """Decode the requested range from the positioned file or its retained packed copy."""
    first_block, first_lane = divmod(offset, block)
    total = (first_lane + destination.numel() + block - 1) // block
    per_chunk = min(total, capacity // size)
    if not per_chunk:
        raise ValueError(f"Packed CUDA buffer must hold a full {kind} block")
    staging_bytes = per_chunk * size
    slots = min(host_buffers, (total + per_chunk - 1) // per_chunk)
    host = (
        torch.empty(slots * staging_bytes, dtype=torch.uint8, pin_memory=True)
        if source is not None
        else None
    )
    view = memoryview(host.numpy()) if host is not None else None
    device = destination.device
    staging = (
        torch.empty(staging_bytes, dtype=torch.uint8, device=device)
        if retained is None
        else retained
    )
    output = destination.view(-1)
    stream = torch.cuda.current_stream(device)
    copied = [torch.cuda.Event() for _ in range(slots)] if host is not None else []
    # The retained arena and output may have been allocated on a different stream.
    # Register their use before submission, including when a later drain fails.
    destination.record_stream(stream)
    if retained is not None:
        retained.record_stream(stream)
    packed = None
    with torch.cuda.device(device):
        try:
            for chunk, start in enumerate(range(0, total, per_chunk)):
                count = min(total - start, per_chunk)
                nbytes = count * size
                start_byte = start * size if retained is not None else 0
                packed = staging.narrow(0, start_byte, nbytes)
                if source is not None and host is not None and view is not None:
                    slot = chunk % slots
                    if chunk >= slots:
                        copied[slot].synchronize()
                    host_start = slot * staging_bytes
                    if (
                        source.readinto(view[host_start : host_start + nbytes])
                        != nbytes
                    ):
                        raise EOFError(f"Short GGUF tensor read for {name}")
                    # Only this slot's preceding DMA owns its host bytes. The next slot
                    # can accept a file read while the current transfer is in flight.
                    packed.copy_(host.narrow(0, host_start, nbytes), non_blocking=True)
                    copied[slot].record(stream)
                base = (first_block + start) * block
                left = max(0, offset - base)
                right = min(count * block, offset + output.numel() - base)
                target = output[base + left - offset : base + right - offset]
                if kind in ("Q4_K", "Q6_K", "Q8_0"):
                    launch_quantized_chunk(kind, packed, target, left, right)
                else:
                    dtype = {
                        "F32": torch.float32,
                        "BF16": torch.bfloat16,
                        "F16": torch.float16,
                    }[kind]
                    target.copy_(packed.view(dtype)[left:right])
            stream.synchronize()
        except BaseException as failure:
            try:
                stream.synchronize()
            except BaseException as drain:
                failure.__dict__["_gguf_drain_failed"] = True
                failure.add_note(f"GGUF stream drain failed: {drain}")
                raise failure from drain
            raise
        finally:
            del packed, staging, retained, view, host
