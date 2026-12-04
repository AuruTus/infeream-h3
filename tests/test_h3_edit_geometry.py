"""Native target geometry for capped, square H3 single-reference edits."""

import pytest
import torch

from infeream.module.codecs.visual import ImageCodec, ImageCodecConfig
from infeream.module.denoisers.image import ImageConfig
from infeream.workflows.generate_image import _prepare_image_sampling
from infeream.workflows.h3_image.sampler import (
    PDD_SIGMAS,
    ImageReference,
    _joint_image_rows,
)


@pytest.mark.parametrize(
    ("pixels", "target_rows", "joint_rows"),
    [(512, 256, 2332), (1024, 1024, 3100), (2048, 4096, 6172)],
)
def test_teapot_edit_target_and_fixed_reference_geometry(
    pixels: int, target_rows: int, joint_rows: int
) -> None:
    # The frozen prompt and reference have 1052 conditioning rows at every size.
    conditioning_rows = 1052
    config = ImageConfig(in_channels=24, patch_size=(1, 2, 2), num_pdd_heads=6)
    with torch.device("meta"):
        # Transformer depth does not affect native pixel unpacking or tile assembly.
        codec = ImageCodec(ImageCodecConfig(decoder_num_layers=0), decode_only=True)
    latent_edge = pixels // codec.spatial_compression_ratio
    target = torch.zeros(1, 24, latent_edge, latent_edge)
    state = _prepare_image_sampling(target, config, conditioning_rows, PDD_SIGMAS)
    assert target.shape == (1, 24, pixels // 16, pixels // 16)
    assert state.patches.shape == (1, target_rows, 96)
    assert state._unpack(state.patches).shape == target.shape

    mask = torch.arange(conditioning_rows).unsqueeze(0) < 1026
    reference = ImageReference(torch.zeros(1, 24, 64, 64), mask)
    ref_patches, positions, tags, target_indices = _joint_image_rows(
        state, config, reference, conditioning_rows
    )
    target_start = conditioning_rows + 1024
    assert ref_patches.shape == (1, 1024, 96)
    assert positions.shape == (joint_rows, 3)
    assert torch.equal(tags[:conditioning_rows], (~mask[0]).long())
    assert torch.all(tags[conditioning_rows:target_start] == 3)
    assert torch.all(tags[target_start:] == 0)
    assert torch.all(positions[conditioning_rows:target_start, 0] == conditioning_rows)
    assert torch.all(positions[target_start:, 0] == conditioning_rows + 1)
    assert torch.equal(target_indices, torch.arange(target_start, joint_rows))

    with torch.inference_mode():
        assert codec.decode(target.to("meta")).shape == (1, 3, pixels, pixels)
