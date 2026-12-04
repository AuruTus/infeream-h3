"""The reference has two consumers and the target is the only decoder input."""

from pathlib import Path

import pytest
import torch

from infeream.workflows.h3_image.capped_request import render_capped
from infeream.workflows.h3_image.phase_graph import run_edit_phase_dag


def test_independent_reference_branches_join_before_sampling():
    source = torch.zeros(1, 3, 32, 32)
    noise = torch.ones(1, 24, 2, 2)
    visited = []

    def condition(image):
        assert image is source
        visited.append("condition")
        return torch.ones(1, 4, 8), torch.tensor([[False, True, True, False]])

    def encode(image):
        assert image is source
        visited.append("ref")
        return torch.full((1, 24, 4, 4), 3.0)

    def sample(features, target, reference, visual):
        assert set(visited) == {"condition", "ref"}
        visited.append("sample")
        assert features.shape[1] == visual.shape[1] == 4
        assert target is noise
        return target + reference.mean()

    def decode(latent):
        assert visited[-1] == "sample"
        assert torch.equal(latent, noise + 3)
        return torch.zeros(1, 3, 32, 32)

    result, _ = run_edit_phase_dag(source, noise, condition, encode, sample, decode)
    assert torch.equal(result, noise + 3)


def test_capped_edit_preserves_input_before_staging(tmp_path: Path):
    source = tmp_path / "input.png"
    source.write_bytes(b"existing")
    target = tmp_path / "alias.png"
    target.symlink_to(source)
    arguments = {
        "prompt": "edit",
        "width": 512,
        "height": 512,
        "reference_image": source,
        "output": target,
    }
    with pytest.raises(ValueError, match="separate output"):
        render_capped(None, arguments, 6144)
    assert source.read_bytes() == b"existing"


def test_capped_edit_records_admission_and_accepts_witnessed_first_allocation_oom(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace
    from infeream.workflows.h3_image import capped_request

    from PIL import Image
    from infeream.workflows.h3_image import edit_conditioning

    Image.new("RGB", (512, 512)).save(tmp_path / "in.png")
    monkeypatch.setattr(
        edit_conditioning, "verify_edit_processor", lambda _path: "fixture"
    )

    def assess(report, *, raised_oom, allow_unmapped_oom):
        assert report is None and raised_oom and allow_unmapped_oom
        return {"outcome": "cuda_oom"}

    def fail(**options):
        raise torch.OutOfMemoryError("allocation failed")

    limit = SimpleNamespace(requested_mib=384, device="cuda:0", assess=assess)
    monkeypatch.setattr(
        capped_request.NativeAllocatorLimit,
        "install_auto",
        lambda cap: (limit, 1 << 30),
    )
    monkeypatch.setattr(
        capped_request, "local_pack_identity", lambda pack, denoiser: "test-pack"
    )
    receipt = render_capped(
        fail,
        dict(
            pack=tmp_path,
            diagnostics=None,
            prompt="edit",
            width=512,
            height=512,
            output=tmp_path / "out.png",
            reference_image=tmp_path / "in.png",
        ),
        512,
    )
    assert receipt["allocator_limit"]["outcome"] == "cuda_oom"
    assert not (tmp_path / "out.png").exists()
    assert receipt["edit_budget"] == {
        "user_ceiling_mib": 512,
        "enforced_mib": 384,
        "free_device_bytes_before_install": 1 << 30,
    }


@pytest.mark.parametrize(
    "fault", ["wrong-tag-type", "shifted-tags", "returned-reference"]
)
def test_edit_contract_rejects_invalid_join_or_target_before_decode(fault):
    source = torch.zeros(1, 3, 32, 32)
    noise = torch.ones(1, 24, 2, 2)
    visited = []

    def condition(_):
        mask = torch.ones(1, 2 if fault == "shifted-tags" else 3, dtype=torch.bool)
        if fault == "wrong-tag-type":
            mask = mask.float()
        return torch.zeros(1, 3, 12), mask

    def sample(features, initial, reference, tags):
        visited.append("sample")
        return reference if fault == "returned-reference" else initial

    def decode(_):
        pytest.fail("An invalid join or target reached the decoder")

    with pytest.raises(
        ValueError,
        match="latents" if fault == "returned-reference" else "visual_tokens",
    ):
        run_edit_phase_dag(
            source, noise, condition, lambda _: torch.zeros(1, 24, 4, 4), sample, decode
        )
    assert visited == (["sample"] if fault == "returned-reference" else [])
