import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from infeream.adapters.h3.reference_encoder import load_reference_encoder
from infeream.adapters.h3.reference_pixels import resize_reference_pixels
from infeream.module.codecs.visual import ImageCodec, ImageCodecConfig
from infeream.workflows.h3_image.reference_vae import (
    _tile_axis,
    encode_reference_latent,
    reference_moments,
)


def fixture(path: Path):
    cfg = ImageCodecConfig(
        latent_channels=4,
        block_out_channels=(4, 8),
        layers_per_block=1,
        spatial_downsample_factors=(2, 1),
        temporal_downsample_factors=(2, 1),
        norm_num_groups=2,
        decoder_num_layers=1,
        decoder_num_attention_heads=1,
        decoder_attention_head_dim=8,
        latents_mean=(0.1, 0.2, 0.3, 0.4),
        latents_std=(0.5, 0.7, 0.9, 1.3),
    )
    model = ImageCodec(cfg).eval()
    weights = {}
    for k, v in model.state_dict().items():
        if k.startswith(("encoder.", "quant_conv.")):
            key = (
                k.replace("encoder.down_blocks.", "encoder.down.")
                .replace(".resnets.", ".block.")
                .replace(".conv_shortcut.", ".nin_shortcut.")
                .replace(".downsamplers.0.conv.", ".downsample.conv.")
            )
            weights[key] = v
    (path / "vae").mkdir()
    (path / "vae_diffusers").mkdir()
    (path / "vae_diffusers/config.json").write_text(json.dumps(asdict(cfg)))
    save_file(weights, path / "vae/diffusion_pytorch_model.safetensors")
    return model


@torch.inference_mode()
def test_native_reference_moments_and_noise_replay(tmp_path):
    full = fixture(tmp_path)
    encoder = load_reference_encoder(tmp_path, "cpu")
    pixels = torch.rand(1, 3, 16, 24)
    norm = (
        pixels - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    ) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    expected = full.quant_conv(full.encoder(norm.unsqueeze(2))).squeeze(2)
    actual = reference_moments(encoder, pixels)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    observed = {}
    result = encode_reference_latent(
        tmp_path, pixels, device="cpu", seed=100, observe=observed.__setitem__
    )
    mean, logvar = actual.chunk(2, dim=1)
    n = observed["posterior_noise"]
    z = observed["ref_noise"]
    assert torch.equal(
        n, torch.randn(n.shape, generator=torch.Generator().manual_seed(42))
    )
    patches = torch.randn(4, 6, 4, 2, 2, generator=torch.Generator().manual_seed(100))
    assert torch.equal(z.reshape(1, 4, 4, 2, 6, 2)[0].permute(1, 3, 0, 2, 4), patches)
    sampled = mean + torch.exp(0.5 * logvar.clamp(-30, 20)) * n
    clean = (
        sampled - torch.tensor(full.config.latents_mean).view(1, 4, 1, 1)
    ) / torch.tensor(full.config.latents_std).view(1, 4, 1, 1)
    torch.testing.assert_close(observed["posterior_sample"], sampled)
    torch.testing.assert_close(observed["ref_latent_clean"], clean)
    signal = torch.tensor(0.999)
    torch.testing.assert_close(result, clean * signal + z * (1 - signal))
    replay = encode_reference_latent(
        tmp_path, pixels, device="cpu", seed=9, posterior_noise=n, augmentation_noise=z
    )
    assert torch.equal(result, replay)
    with pytest.raises(ValueError, match="noise"):
        encode_reference_latent(
            tmp_path, pixels, device="cpu", seed=9, posterior_noise=n.flatten()
        )


def test_reference_tiling_overlaps_and_lanczos_resize():
    spans = _tile_axis(64, 16, device=torch.device("cpu"))
    assert [x for x, _ in spans] == [0, 12, 24, 36, 48]
    torch.testing.assert_close(
        spans[1][1][:4], torch.tensor([0.0, 0.103515625, 0.5, 0.896484375])
    )
    total = torch.zeros(64)
    for start, weights in spans:
        total[start : start + 16] += weights
    torch.testing.assert_close(total, torch.ones(64))
    rgb = Image.new("RGB", (256, 512), color=(255, 128, 0))
    first = resize_reference_pixels(rgb, max_short_edge=1024)
    assert first.shape == (1, 3, 2048, 1024)
    torch.testing.assert_close(first[:, :, 0, 0], torch.tensor([[1.0, 128 / 255, 0.0]]))
    assert torch.equal(first, resize_reference_pixels(first, max_short_edge=2048))
