"""Optional device checks. Trained smoke uses an already installed wheel and local pack."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from PIL import Image


@pytest.mark.cuda
@pytest.mark.skipif(os.getenv("H3_TEST_CUDA") != "1", reason="set H3_TEST_CUDA=1")
def test_interpolated_curve_cuda():
    from infeream.module.denoisers.image_pruned import interpolate_adaln_curve

    table = torch.tensor([[0.0, 2.0], [2.0, 4.0]], device="cuda")
    out = interpolate_adaln_curve(table, torch.tensor([0.5], device="cuda"))
    torch.testing.assert_close(out.cpu(), torch.tensor([[1.0, 3.0]]))


@pytest.mark.trained
@pytest.mark.skipif(
    not os.getenv("H3_TEST_PACK"), reason="set H3_TEST_PACK to a local trained pack"
)
def test_installed_generate_and_edit(tmp_path):
    commands = [
        (
            "A small red boat on a quiet lake.",
            31001,
            [],
            2048,
            "5ebcb1c47342995ebc1cf97260caf1c8d11197e1fda0dae3c7d157265df0a7ac",
        ),
        (
            "Make this a black-and-white photograph. Keep the boat, person, lake and trees in place.",
            2026,
            ["--reference-image", str(tmp_path / "0.png")],
            6144,
            "911468f4b134835cbbcebdef148abeef9d0997e3345b77c3f8e78ccaa29c932e",
        ),
        (
            "Make this a black-and-white photograph. Keep the boat, person, lake and trees in place.",
            2026,
            [
                "--reference-image",
                str(tmp_path / "0.png"),
                "--edit-decoder",
                "quintic-v1",
            ],
            6144,
            "f0b2f7242e5ba6299d96f2475451ca36abe395f61fc500422131dcd007cbc334",
        ),
    ]
    for index, (prompt, seed, extra, cap, expected) in enumerate(commands):
        image = tmp_path / f"{index}.png"
        cli = Path(sys.executable).parent / "infeream-q4"
        worker = subprocess.run(
            [
                str(cli),
                "--pack",
                os.environ["H3_TEST_PACK"],
                "--prompt",
                prompt,
                "--seed",
                str(seed),
                "--output",
                str(image),
                *extra,
            ],
            cwd=tmp_path,
            text=True,
            check=True,
            capture_output=True,
        )
        receipt = json.loads(worker.stdout)
        assert receipt["allocator_limit"]["outcome"] == "completed"
        assert receipt["allocator_limit"]["requested_mib"] == cap
        if index:
            assert receipt["edit_decoder"] == (
                "quintic-v1" if index == 2 else "legacy-v1"
            )
        else:
            assert "edit_decoder" not in receipt
        with Image.open(image) as result:
            assert result.mode == "RGB" and result.size == (512, 512)
            assert hashlib.sha256(result.tobytes()).hexdigest() == expected


@pytest.mark.cuda
@pytest.mark.skipif(os.getenv("H3_TEST_CUDA") != "1", reason="set H3_TEST_CUDA=1")
def test_q4_k_packed_cuda_reads_through_one_block_buffer(tmp_path):
    import gguf
    import numpy as np
    from infeream.quant.gguf.weights import GGUFWeights

    kind = gguf.GGMLQuantizationType.Q4_K
    elements, size = gguf.GGML_QUANT_SIZES[kind]
    rng = np.random.default_rng(2026)
    packed = rng.integers(0, 256, size=(3, size), dtype=np.uint8)
    packed[:, :4] = np.array([0.03125, 0.5], dtype="<f2").view(np.uint8)
    path = tmp_path / "tiny.gguf"
    writer = gguf.GGUFWriter(path, "h3")
    writer.add_tensor("weights", packed, raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reader = GGUFWeights(path, decode_chunk_bytes=size, cuda_decode=True)
    destination = torch.empty(2 * elements + 7, device="cuda")
    reader.read_into("weights", 13, destination)
    expected = torch.from_numpy(gguf.dequantize(packed, kind).reshape(-1))
    assert torch.equal(destination.cpu(), expected[13 : 13 + destination.numel()])


@pytest.mark.trained
@pytest.mark.skipif(
    not os.getenv("H3_TEST_Q8_PACK"), reason="set H3_TEST_Q8_PACK to a local Q8 pack"
)
def test_installed_q8_text_to_image(tmp_path):
    image = tmp_path / "teapot.png"
    worker = subprocess.run(
        [
            str(Path(sys.executable).parent / "infeream-h3"),
            "image",
            "--denoiser",
            "q8",
            "--pack",
            os.environ["H3_TEST_Q8_PACK"],
            "--prompt",
            "A red teapot on a wooden table.",
            "--seed",
            "2026",
            "--output",
            str(image),
        ],
        cwd=tmp_path,
        text=True,
        check=True,
        capture_output=True,
    )
    receipt = json.loads(worker.stdout)
    assert receipt["denoiser"] == "q8"
    assert receipt["denoiser_file"] == "minimax_h3_image_pruned-Q8_0.gguf"
    assert receipt["allocator_limit"]["outcome"] == "completed"
    assert receipt["allocator_limit"]["requested_mib"] == 2048
    with Image.open(image) as result:
        assert result.mode == "RGB" and result.size == (512, 512)
        assert hashlib.sha256(result.tobytes()).hexdigest() == (
            "accd5999a2549799c6057c49648c7bf5596aa4f493f2c415f847f441fb3fbd68"
        )
