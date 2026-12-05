"""Host-only estimates for the release's measured, single-slot H3 image profiles."""

from dataclasses import dataclass
from math import ceil

from infeream.adapters.h3.geometry import H3_ALIGNMENT


@dataclass(frozen=True)
class GeometryEstimate:
    profile: str
    target_tokens: int
    reference_tokens: int
    vision_patch_tokens: int
    reference_latent_height: int
    reference_latent_width: int
    joint_sequence_upper_bound: int
    dense_activation_bytes: int
    decoder_tile_rows: int
    decoder_tile_columns: int
    estimated_peak_bytes: int
    pinned_staging_bytes: int
    measured_pinned_reservation_bytes: int
    source_rgb_and_tensor_bytes: int | None


def estimate_geometry(
    width: int,
    height: int,
    prompt: str,
    *,
    reference_canvas: tuple[int, int] | None = None,
    source_size: tuple[int, int] | None = None,
) -> GeometryEstimate:
    """Estimate the standard capped BF16 generation or FP32 edit profile.

    The reference bounds charge one merged Vision row and one VAE patch per
    aligned cell. Source RGB8 and NCHW FP32 are pageable host storage. Their
    combined size excludes resampling and file decoder scratch.

    The 512-square baselines are 1614 MiB (generation) and 2112 MiB (edit)
    reserved on the 8 GiB RTX 4060 Ti. The largest observed edit slope was
    226 MiB per 768 additional target tokens at 1024 square. Charge at least
    that slope for new joint rows, plus output canvas and raw tile surfaces.
    See the H3 installed-wheel 512/1024/2048 edit qualification. The measured
    host pool includes transfers beyond the explicit 8 MiB staging slot.
    """
    target = (width // H3_ALIGNMENT) * (height // H3_ALIGNMENT)
    ref_w, ref_h = reference_canvas or (0, 0)
    ref = (ref_w // H3_ALIGNMENT) * (ref_h // H3_ALIGNMENT)
    edit = reference_canvas is not None
    # UTF-8 byte length bounds ordinary tokens. The edit prefix adds markers
    # and "Picture 1: ". T2I truncates the encoded prompt to 4096 tokens.
    text_bytes = len(prompt.encode("utf-8"))
    text = text_bytes + 16 if edit else min(text_bytes, 4096)
    joint = target + 2 * ref + text
    hidden_bytes = 5376 * (4 if edit else 2)

    # The native decoder uses 256px tiles at 64px overlap. Retain the two raw
    # tile rows plus the current row's blended pieces during canvas assembly.
    rows = 1 + max(0, ceil((height - 256) / 192))
    cols = 1 + max(0, ceil((width - 256) / 192))
    tile_row_bytes = cols * min(256, width) * min(256, height) * 3 * 4
    baseline_tile_row = 3 * 256**2 * 3 * 4
    incremental_tile_bytes = max(0, tile_row_bytes - baseline_tile_row) * 3

    extra_rows = max(0, joint - (2304 if edit else 256))
    row_charge = ceil((226 << 20) / 768) if edit else 8 * hidden_bytes
    estimate = (
        ((2112 if edit else 1614) << 20)
        + extra_rows * row_charge
        + max(0, width * height - 512**2) * 3 * 4
        + incremental_tile_bytes
    )
    return GeometryEstimate(
        profile="fp32_single_slot_edit" if edit else "bf16_split_slot_generation",
        target_tokens=target,
        reference_tokens=ref,
        vision_patch_tokens=4 * ref,
        reference_latent_height=ref_h // 16,
        reference_latent_width=ref_w // 16,
        joint_sequence_upper_bound=joint,
        dense_activation_bytes=joint * hidden_bytes,
        decoder_tile_rows=rows,
        decoder_tile_columns=cols,
        estimated_peak_bytes=estimate,
        pinned_staging_bytes=8 << 20,
        measured_pinned_reservation_bytes=15_069_505 if edit else 15_061_313,
        source_rgb_and_tensor_bytes=(
            None if source_size is None else source_size[0] * source_size[1] * 15
        ),
    )
