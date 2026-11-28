"""Drain partial stream submissions."""
import torch

def drain_stage_streams(
    failure: BaseException, loader: torch.cuda.Stream, compute: torch.cuda.Stream
) -> bool:
    """Attempt both lanes after partial submission, preserving the originating exception."""
    drained = True
    for name, stream in (("loader", loader), ("compute", compute)):
        try:
            stream.synchronize()
        except BaseException as error:  # noqa: BLE001 - attempt both drains and preserve the original failure
            failure.add_note(f"{name} stream drain failed: {error}")
            drained = False
    return drained
