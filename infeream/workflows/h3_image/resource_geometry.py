"""Host-only estimates for the release's measured, single-slot H3 image profiles."""

from dataclasses import dataclass
from math import ceil

from infeream.adapters.h3.geometry import H3_ALIGNMENT, validate_target_dimensions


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
    measured_pinned_reservation_bytes: int | None
    source_rgb_and_tensor_bytes: int | None
    packed_denoiser_file_bytes: int
    packed_device_staging_bytes: int
    dense_block_bytes: int | None
    recommended_cap_mib: int


def estimate_geometry(
    width: int,
    height: int,
    prompt: str,
    *,
    reference_canvas: tuple[int, int] | None = None,
    source_size: tuple[int, int] | None = None,
    denoiser: str = "q4",
    decoder: str = "native",
    fc1_precision: str = "fp32_highest",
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
    validate_target_dimensions(width, height)
    if denoiser not in ("q4", "q8"):
        raise ValueError("Unknown denoiser for H3 geometry estimation")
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
    # The released GGUFs have identical 528 tensor shapes. Both materialize one
    # 1,544,934,400-byte FP32 block. Q8 changes file traffic (411,200,000 packed
    # bytes for block 0 vs 268,198,400), but reads into the same capped slot.
    # Charge another complete device staging slot as an allocator allowance.
    q8_edit = edit and denoiser == "q8"
    if q8_edit:
        estimate += 8 << 20
    if decoder == "quintic-v2":
        # Separable FP32 normalization retains per-axis spans and a transient
        # axis sum. Their outer product materializes at most one tile of weights.
        tile_h, tile_w = min(height, 256), min(width, 256)
        estimate += 4 * (
            height + width + rows * tile_h + cols * tile_w + tile_h * tile_w
        )
    if q8_edit:
        # Reserve 25% allocator headroom and round up to whole 256 MiB budgets.
        # This is a conservative recommendation for an unmeasured profile.
        recommended_cap_mib = ceil(estimate * 5 / (4 * (256 << 20))) * 256
        profile = "q8_fp32_single_slot_edit"
    elif edit:
        recommended_cap_mib = (
            5120
            if (width, height) == (512, 512) and fc1_precision == "tf32_first_five"
            else 6144
        )
        profile = "fp32_single_slot_edit"
    else:
        recommended_cap_mib = 2048 if (width, height) == (512, 512) else 4096
        profile = "bf16_split_slot_generation"
    return GeometryEstimate(
        profile=profile,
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
        measured_pinned_reservation_bytes=None
        if q8_edit
        else (15_069_505 if edit else 15_061_313),
        packed_denoiser_file_bytes=22_026_760_928
        if denoiser == "q8"
        else 12_721_119_968,
        packed_device_staging_bytes=8 << 20,
        dense_block_bytes=1_544_934_400 if edit else None,
        recommended_cap_mib=recommended_cap_mib,
        source_rgb_and_tensor_bytes=(
            None if source_size is None else source_size[0] * source_size[1] * 15
        ),
    )
