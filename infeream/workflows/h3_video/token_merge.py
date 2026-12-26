"""Motion-ranked adjacent frame pairs for the H3 sampler's interior blocks."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

_Runs = tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class TokenMergePolicy:
    """Fraction of disjoint temporal pairs to merge on eligible steps."""

    ratio: float = 0.0
    start_step: int = 2
    boundary_blocks: int = 1
    motion_threshold: float = 0.0

    def __post_init__(self) -> None:
        if type(self.ratio) not in (int, float) or not 0 <= self.ratio <= 0.75:
            raise ValueError("Token merge ratio must be in [0, 0.75]")
        _validate_motion_threshold(self.motion_threshold)
        for name in ("start_step", "boundary_blocks"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"Token merge {name} must be a nonnegative integer")


def _validate_motion_threshold(value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Token merge motion_threshold must be finite and nonnegative")


DEFAULT_TOKEN_MERGE_POLICY = TokenMergePolicy()


@dataclass(frozen=True)
class TemporalMergePlan:
    """Device row indices. Each selected even row represents its pair in kept order."""

    video_span: tuple[int, int]
    kept_orig_indices: Tensor
    pair_even: Tensor
    pair_odd: Tensor
    merged_indices: Tensor

    @property
    def merged_pairs(self) -> int:
        return self.pair_even.numel()


def _motion_scores(video: Tensor) -> Tensor:
    pairs = video.shape[0] // 2
    scores = video.new_empty((pairs, video.shape[1]), dtype=torch.float32)
    # Bound hidden-width temporaries to four pairs regardless of clip duration.
    for first in range(0, pairs, 4):
        end = min(first + 4, pairs)
        even = video[2 * first : 2 * end : 2]
        odd = video[2 * first + 1 : 2 * end : 2]
        diff = (odd - even).abs_().mean(dim=-1, dtype=torch.float32)
        scale = even.abs().mean(dim=-1, dtype=torch.float32)
        scale.add_(odd.abs().mean(dim=-1, dtype=torch.float32))
        scores[first:end] = diff / (0.5 * scale.clamp_min_(1e-6))
    return scores.flatten()


@torch.no_grad()
def plan_temporal_merge(
    hidden: Tensor,
    video_span: tuple[int, int],
    grid_t: int,
    ratio: float,
    motion_threshold: float = 0.0,
    grid_hw: tuple[int, int] | None = None,
    brick: tuple[int, int, int] | None = None,
) -> TemporalMergePlan | None:
    """Select low relative-L1 pairs and optionally group surviving video rows by brick."""
    _validate_motion_threshold(motion_threshold)
    for name, shape, length in (("grid_hw", grid_hw, 2), ("brick", brick, 3)):
        if shape is not None and (
            not isinstance(shape, tuple)
            or len(shape) != length
            or any(type(d) is not int or d <= 0 for d in shape)
        ):
            raise ValueError(f"Expected {name} to contain {length} positive integers")
    if ratio <= 0 or grid_t < 2:
        return None
    start, stop = video_span
    spatial, remainder = divmod(stop - start, grid_t)
    if not 0 <= start <= stop <= len(hidden) or remainder:
        raise ValueError("Expected a video span containing whole latent frames")
    if grid_hw is not None and math.prod(grid_hw) != spatial:
        raise ValueError("grid_hw must match the spatial token count")
    count = int((grid_t // 2) * spatial * ratio)
    if not count:
        return None

    video = hidden[start:stop].reshape(grid_t, spatial, -1)
    scores = _motion_scores(video)
    if motion_threshold > 0:
        count = min(count, int((scores <= motion_threshold).sum().item()))
        if not count:
            return None
    return _make_plan(hidden, video_span, spatial, count, scores, grid_hw, brick)


def _make_plan(
    hidden: Tensor,
    video_span: tuple[int, int],
    spatial: int,
    count: int,
    scores: Tensor,
    grid_hw: tuple[int, int] | None,
    brick: tuple[int, int, int] | None,
) -> TemporalMergePlan:
    start, stop = video_span
    selected = scores.topk(count, largest=False, sorted=False).indices
    even = start + selected + (selected // spatial) * spatial
    odd = even + spatial

    # Partition rows into kept and discarded positions without a CUDA nonzero sync.
    rows = torch.arange(len(hidden), device=hidden.device)
    dropped = torch.zeros_like(rows)
    dropped.index_fill_(0, odd, 1)
    positions = rows - dropped.cumsum(0)
    positions.index_copy_(0, odd, rows[-count:])
    kept = torch.empty_like(rows).scatter_(0, positions, rows)
    kept = kept[:-count]
    if grid_hw is not None and brick is not None:
        height, width = grid_hw
        bt, bh, bw = brick
        nh, nw = (height + bh - 1) // bh, (width + bw - 1) // bw
        interior = kept[start : stop - count]
        offsets = interior - start
        ti = offsets // spatial
        hi = (offsets % spatial) // width
        wi = offsets % width
        ids = (ti // bt) * (nh * nw) + (hi // bh) * nw + wi // bw
        interior.copy_(interior.index_select(0, ids.argsort(stable=True)))
        # Invert the final permutation for pair means and shared residuals.
        positions.scatter_(0, interior, rows[start : stop - count])
    return TemporalMergePlan(
        video_span, kept, even, odd, positions.index_select(0, even)
    )


def apply_temporal_merge(
    hidden: Tensor, cos: Tensor, sin: Tensor, runs: _Runs, plan: TemporalMergePlan
) -> tuple[Tensor, Tensor, Tensor, _Runs]:
    """Compress [N,H] rows in order, retaining the even token's rotation and AdaLN group."""
    kept = plan.kept_orig_indices
    merged = hidden.index_select(0, kept)
    means = hidden.index_select(0, plan.pair_even)
    means.add_(hidden.index_select(0, plan.pair_odd)).mul_(0.5)
    merged.index_copy_(0, plan.merged_indices, means)
    # Target video has a single AdaLN group. Shift its end and all later runs.
    stop = plan.video_span[1]

    def shift(index: int) -> int:
        return index - plan.merged_pairs if index >= stop else index

    shortened = tuple((shift(a), shift(b), group) for a, b, group in runs)
    return merged, cos.index_select(0, kept), sin.index_select(0, kept), shortened


def unmerge_temporal_residual(
    hidden_orig: Tensor,
    hidden_m_in: Tensor,
    hidden_m_out: Tensor,
    plan: TemporalMergePlan,
) -> Tensor:
    """Update [N,H] in place on the current stream, sharing only the pair's change."""
    # Negate the reverse difference so identity yields -0 and preserves signed zeros.
    delta = (hidden_m_in - hidden_m_out).neg_()
    hidden_orig.index_add_(0, plan.kept_orig_indices, delta)
    hidden_orig.index_add_(0, plan.pair_odd, delta.index_select(0, plan.merged_indices))
    return hidden_orig


@dataclass(frozen=True)
class AdaptiveSchedule:
    """Inclusive block windows and per-step fractions of all target video rows."""

    windows: tuple[tuple[int, int], ...]
    reductions: tuple[float, ...]
    matching: Literal["input", "residual", "hybrid"] = "hybrid"
    threshold: float | None = None

    def __post_init__(self) -> None:
        if not self.reductions or any(
            type(x) not in (float, int) or not 0 <= x <= 0.5 for x in self.reductions
        ):
            raise ValueError("Expected video reductions in [0, 0.5]")
        if self.matching not in ("input", "residual", "hybrid"):
            raise ValueError("Invalid matching method")
        if self.threshold is not None:
            _validate_motion_threshold(self.threshold)
        if not self.windows:
            raise ValueError("Missing windows")
        previous = -2
        for first, last in self.windows:
            if (
                type(first) is not int
                or type(last) is not int
                or first <= previous + 1
                or first > last
            ):
                raise ValueError("Expected ordered windows separated by dense blocks")
            previous = last

    def validate(self, steps: int, blocks: int) -> None:
        if steps != len(self.reductions) or self.windows[-1][1] >= blocks:
            raise ValueError("Adaptive schedule does not fit model or step count")

    def capture(self, step: int) -> bool:
        return (
            self.matching != "input"
            and step + 1 < len(self.reductions)
            and self.reductions[step + 1] > 0
        )

    def start(self, step: int, idx: int) -> int | None:
        """Return the inclusive last block, including dense history warmup."""
        if self.reductions[step] or self.capture(step):
            for first, last in self.windows:
                if first == idx:
                    return last
        return None


def _percentiles(values: Tensor, count: int) -> Tensor:
    """Midranks. Missing residuals are +inf and excluded by count."""
    ordered = values.sort().values
    left = torch.searchsorted(ordered, values)
    right = torch.searchsorted(ordered, values, right=True)
    return (left + right) / (2 * max(1, count))


class ResidualHistory:
    """One request, current stream. Store one FP32 percentile per pair/window.

    Only unmerged pairs have observable residual disagreement. Use input L1
    percentiles for censored pairs, the first step, and after skipped steps.
    No host-side tensor copies. A threshold adds one scalar count read.
    """

    def __init__(self) -> None:
        self._previous: dict[int, tuple[int, Tensor]] = {}

    @property
    def nbytes(self) -> int:
        return sum(x.nbytes for _, x in self._previous.values())

    @torch.no_grad()
    def observe(
        self,
        step: int,
        idx: int,
        before: Tensor,
        after: Tensor,
        video_span: tuple[int, int],
        grid_t: int,
        plan: TemporalMergePlan | None,
    ) -> None:
        """Consume dense or compressed [sequence, hidden] snapshots before restoration."""
        start, stop = video_span
        spatial = (stop - start) // grid_t
        count = spatial * (grid_t // 2)
        pairs = torch.arange(count, device=before.device)
        even = start + pairs + (pairs // spatial) * spatial
        odd = even + spatial
        observed = count
        if plan is not None:
            inverse = torch.full(
                (len(before) + plan.merged_pairs,),
                -1,
                device=before.device,
                dtype=torch.long,
            )
            inverse.scatter_(
                0,
                plan.kept_orig_indices,
                torch.arange(len(before), device=before.device),
            )
            even, odd = inverse[even], inverse[odd]
            observed -= plan.merged_pairs
        errors = before.new_empty(count, dtype=torch.float32)
        # Bound FP32 scratch even for long clips. Dropped rows are masked below.
        for a, b, dst in zip(
            even.split(1024), odd.split(1024), errors.split(1024), strict=True
        ):
            b = b.clamp_min(0)
            diff = after.index_select(0, a).float().sub_(before.index_select(0, a))
            delta = after.index_select(0, b).float().sub_(before.index_select(0, b))
            dst.copy_(diff.sub_(delta).square_().sum(-1))
        missing = odd < 0
        errors.masked_fill_(missing, math.inf)
        ranks = _percentiles(errors, observed).masked_fill_(missing, math.inf)
        self._previous[idx] = (step, ranks)

    @torch.no_grad()
    def plan(
        self,
        schedule: AdaptiveSchedule,
        step: int,
        idx: int,
        hidden: Tensor,
        video_span: tuple[int, int],
        grid_t: int,
        grid_hw: tuple[int, int] | None = None,
        brick: tuple[int, int, int] | None = None,
    ) -> TemporalMergePlan | None:
        """Cap by available adjacent pairs and optional absolute input L1 gate."""
        previous = self._previous.pop(idx, None)
        start, stop = video_span
        if (
            grid_t < 1
            or not 0 <= start < stop <= len(hidden)
            or (stop - start) % grid_t
        ):
            raise ValueError("Invalid video geometry")
        spatial = (stop - start) // grid_t
        if grid_hw is not None and math.prod(grid_hw) != spatial:
            raise ValueError("Invalid spatial geometry")
        count = min(
            (grid_t // 2) * spatial, round(schedule.reductions[step] * (stop - start))
        )
        if not count:
            return None
        motion = _motion_scores(hidden[start:stop].reshape(grid_t, spatial, -1))
        scores = motion
        if (
            schedule.matching != "input"
            and previous is not None
            and previous[0] == step - 1
        ):
            current = _percentiles(motion, len(motion))
            past = previous[1]
            scores = torch.where(past.isfinite(), past, current)
            if schedule.matching == "hybrid":
                scores = (current + scores) * 0.5
        if schedule.threshold is not None:
            eligible = motion <= schedule.threshold
            count = min(count, int(eligible.sum().item()))
            if not count:
                return None
            scores = scores.masked_fill(~eligible, math.inf)
        return _make_plan(hidden, video_span, spatial, count, scores, grid_hw, brick)
