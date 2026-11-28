"""Device headroom arithmetic for single-reference edit admission."""

from typing import Optional

MIB = 1 << 20


def _integer(value, minimum=1):
    return type(value) is int and value >= minimum


def budget_mib(
    free_bytes: int, total_bytes: int, user_cap_mib: Optional[int] = None
) -> int:
    """Leave 10% of total VRAM or 512 MiB outside the native allocator."""
    if (
        not _integer(total_bytes)
        or not _integer(free_bytes, 0)
        or free_bytes > total_bytes
    ):
        raise ValueError("Invalid free/total device bytes")
    if user_cap_mib is not None and not _integer(user_cap_mib):
        raise ValueError("GPU limit must be a positive integer in MiB")
    reserve = max(512 * MIB, (total_bytes + 9) // 10)
    cap = (free_bytes - reserve) // MIB
    if cap <= 0:
        raise ValueError("No usable VRAM remains after device headroom")
    return min(cap, user_cap_mib) if user_cap_mib is not None else cap
