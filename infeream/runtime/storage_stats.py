"""Linux storage counters used during inference and streaming benchmarks."""

import os
from pathlib import Path
from typing import Optional, Union


def device_read_bytes(directory: Union[str, Path]) -> int:
    """Guest block-device counter, including concurrent reads from other processes."""
    device = os.stat(directory).st_dev
    stat = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}/stat")
    return int(stat.read_text().split()[2]) * 512


def process_read_bytes() -> Optional[int]:
    """Bytes the Linux guest attributes to this process reading from storage."""
    try:
        lines = Path("/proc/self/io").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return None
