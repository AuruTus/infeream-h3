"""Select complete H3 DiT blocks for reuse throughout the six-step sampler."""

from collections.abc import Sequence


def select_packed_blocks(
    layers: Sequence[tuple[int, int]], budget: int
) -> tuple[int, ...]:
    """Maximize reusable payload bytes for (payload, aligned charge) layer pairs."""
    states = _block_states(layers, budget)
    _, selected = max(states.values(), key=lambda state: state[0])
    return tuple(i for i in range(len(layers)) if (selected >> i) & 1)


def packed_budget_options(layers: Sequence[tuple[int, int]], budget_mib: int):
    """Yield the minimum whole-MiB limit for each distinct runtime selection."""
    unit = 1 << 20
    states = _block_states(layers, budget_mib * unit)
    # In equal-payload ties the runtime keeps the first state in insertion order.
    by_cap = {}
    for order, (charge, (saved, mask)) in enumerate(states.items()):
        cap = (charge + unit - 1) // unit
        rank = (saved, -order)
        if cap not in by_cap or rank > by_cap[cap][0]:
            by_cap[cap] = (rank, mask)
    best = (-1, 0)
    for cap, (rank, mask) in sorted(by_cap.items()):
        if rank > best:
            yield cap, tuple(i for i in range(len(layers)) if (mask >> i) & 1)
            best = rank


def _block_states(layers, budget):
    if budget < 0:
        raise ValueError("Packed cache budget must be nonnegative")
    # The released Q4_K_M DiT has two distinct layer sizes. Equal-size sums collapse
    # to the same state, yielding at most (24+1)*(26+1) states for its 50 layers.
    states = {0: (0, 0)}
    for i, (payload, charge) in enumerate(layers):
        if not 0 < payload <= charge:
            raise ValueError(
                "Packed layers must have positive sizes within their charge"
            )
        for used, (saved, mask) in tuple(states.items()):
            cost = used + charge
            if cost <= budget and saved + payload > states.get(cost, (-1, 0))[0]:
                states[cost] = (saved + payload, mask | (1 << i))
    return states
