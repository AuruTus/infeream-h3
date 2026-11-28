from pathlib import Path

import pytest

from infeream.adapters.h3.assets import denoiser_filename
from infeream.planning.q4_calibration import local_pack_identity


def test_pack_identity_binds_only_the_selected_denoiser(tmp_path):
    q4 = Path("dit/minimax_h3_image_pruned-Q4_K_M.gguf")
    q8 = Path("dit/minimax_h3_image_pruned-Q8_0.gguf")
    for relative in (
        q8,
        Path("text/qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
        Path("image/vae/diffusion_pytorch_model.safetensors"),
        Path("image/tokenizer/tokenizer.json"),
        Path("image/text_encoder/config.json"),
        Path("image/vae_diffusers/config.json"),
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    q8_id = local_pack_identity(tmp_path, "q8")
    with pytest.raises(FileNotFoundError):
        local_pack_identity(tmp_path)
    (tmp_path / q4).touch()
    assert local_pack_identity(tmp_path, "q8") == q8_id
    assert local_pack_identity(tmp_path) == local_pack_identity(tmp_path, "q4") != q8_id


def test_unknown_denoiser_is_rejected():
    with pytest.raises(ValueError, match="q4 or q8"):
        denoiser_filename("q6")
