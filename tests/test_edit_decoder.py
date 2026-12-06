"""Public edit selection, four-tile color arithmetic, and staged failure recovery."""

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from infeream.api import ExecutionPolicy, RequestSpec, ResourceBudget, execute, plan
from infeream.workflows.h3_image.edit_decoder import decode_edit_quintic_v1
from infeream.workflows.h3_image.session import Q4ImageSession


def fixture_codec(decode):
    projection = torch.nn.Identity()
    projection.register_buffer("weight", torch.empty(()))
    return SimpleNamespace(
        decoder=decode,
        post_quant_conv=projection,
        spatial_compression_ratio=16,
        tile_size=256,
        config=SimpleNamespace(latents_mean=None, latents_std=None),
    )


def test_quintic_tile_crossing_and_color_order():
    visits = []

    def decode(tile):
        visits.append(int(tile[0, 0, 0, 0]))
        # Saturation before merging: only the upper-left tile is white.
        return torch.full((1, 3, 256, 256), 10.0 if len(visits) == 1 else -10.0)

    latent = torch.arange(32 * 32).float().view(1, 1, 32, 32).expand(1, 24, 32, 32)
    canvas = decode_edit_quintic_v1(fixture_codec(decode), latent)
    assert visits == [y * 32 + x for y in (0, 8, 16) for x in (0, 8, 16)]
    assert torch.equal(canvas[0, :, 192, 192], torch.full((3,), 0.25))
    assert canvas[0, 0, 128, 128] == 1
    assert canvas[0, 0, 256, 256] == 0
    assert canvas[0, 0, 160, 160] == (1 - 0.103515625) ** 2


@pytest.mark.parametrize("choice", ["quintic-v1", "quintic-v2", "legacy-v1"])
def test_text_rejects_explicit_edit_decoder_before_device_access(tmp_path, choice):
    output = tmp_path / "prior.png"
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match="requires a reference"):
        plan(
            RequestSpec(pack=tmp_path, prompt="boat", output=output),
            ExecutionPolicy(decoder=choice),
        )
    assert output.read_bytes() == b"previous"


def test_session_rejects_nonfinite_tile_and_can_retry(tmp_path, monkeypatch):
    session = object.__new__(Q4ImageSession)
    session._lock = threading.Lock()
    session._device = torch.device("cpu")
    session._pack = SimpleNamespace(encoder=SimpleNamespace(placement="projection"))
    session._dtype = torch.float32
    session._denoiser = "q4"
    session._execution = "dag"
    session._unpack = "cuda"
    session._cache_limit = 0
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda _: 0.75)
    visits = 0

    def decoder(_):
        nonlocal visits
        visits += 1
        tile = torch.zeros(1, 3, 256, 256)
        if visits == 5:
            tile[0, 0, 0, :2] = torch.tensor([float("-inf"), float("inf")])
        return tile

    # Only exercise the public session's staging, actual decoder, and rollback
    # on CPU. Trained conditioning/sampling and CUDA are separate controls.
    def run(
        pack,
        prompt,
        width,
        height,
        seed,
        image,
        bundle,
        started,
        publish,
        *,
        reference_image,
        edit_decoder,
        fc1_precision,
        edit_details,
    ):
        assert edit_decoder == "quintic-v1"
        canvas = decode_edit_quintic_v1(
            fixture_codec(decoder), torch.zeros(1, 24, 32, 32)
        )
        Image.fromarray((canvas[0].permute(1, 2, 0) * 255).round().byte().numpy()).save(
            image
        )
        (bundle / "complete").touch()
        publish()
        return {}

    monkeypatch.setattr(session, "_run", run)
    path = tmp_path / "prior.png"
    Image.new("RGB", (512, 512), "blue").save(path)
    before = path.read_bytes()
    options = {
        "reference_image": tmp_path / "source.png",
        "diagnostics": tmp_path / "diag",
        "edit_decoder": "quintic-v1",
    }
    with pytest.raises(RuntimeError, match="nonfinite raw decoder tile"):
        session.run_request("edit", 512, 512, 42, path, **options)
    assert visits == 9 and path.read_bytes() == before
    assert not options["diagnostics"].exists()
    session.run_request("edit", 512, 512, 42, path, **options)
    assert visits == 18 and (options["diagnostics"] / "complete").is_file()
    with Image.open(path) as image:
        assert image.getpixel((0, 0)) == (124, 116, 104)


@pytest.mark.parametrize(
    "choice,expected",
    [
        (None, "legacy-v1"),
        ("legacy-v1", "legacy-v1"),
        ("quintic-v1", "quintic-v1"),
        ("quintic-v2", "quintic-v2"),
    ],
)
def test_render_forwards_concrete_decoder_to_capped_request_and_session(
    tmp_path, monkeypatch, choice, expected
):
    from infeream.workflows.h3_image import capped_request

    source = tmp_path / "source.png"
    Image.new("RGB", (512, 512)).save(source)

    def capped(generate, arguments, cap):
        assert cap == 6144 and arguments["edit_decoder"] == expected
        return generate(device="cpu", **arguments)

    class FakeSession:
        def __init__(self, path, **options):
            assert options["dit_dtype"] == "fp32" and options["execution"] == "dag"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run_request(self, *args, **options):
            assert options["reference_image"] == source
            return {
                "edit_decoder": options["edit_decoder"],
                "allocator_limit": {"outcome": "completed"},
            }

    monkeypatch.setattr(capped_request, "render_capped", capped)
    monkeypatch.setattr(
        "infeream.workflows.h3_image.session.Q4ImageSession", FakeSession
    )
    planned = plan(
        RequestSpec(
            pack=tmp_path,
            prompt="edit",
            output=tmp_path / "out.png",
            reference_image=source,
            width=512,
            height=512,
        ),
        ExecutionPolicy(block_row_chunk=256, decoder=choice or "native"),
        ResourceBudget(allocator_cap_mib=6144),
    )
    result = execute(planned)
    assert result.exit_code == 0 and result.report["edit_decoder"] == expected


def test_quintic_v1_preserves_shape_but_accepts_tf32(tmp_path):
    from dataclasses import replace

    req = RequestSpec(
        pack=tmp_path,
        prompt="edit",
        output=tmp_path / "out.png",
        reference_image=tmp_path / "source.png",
    )
    policy = ExecutionPolicy(
        decoder="quintic-v1",
        dit_dtype="fp32",
        fc1_precision="tf32_first_five",
        block_row_chunk=256,
    )
    assert (
        plan(
            req, policy, ResourceBudget(allocator_cap_mib=5120)
        ).selected_policy.fc1_precision
        == "tf32_first_five"
    )
    with pytest.raises(ValueError, match="512x512"):
        plan(
            replace(req, width=1024, height=1024),
            policy,
            ResourceBudget(allocator_cap_mib=6144),
        )


def test_publication_identity_covers_community_decoder_bytes(tmp_path, monkeypatch):
    # Reproduce the installed source layout in a disposable directory.

    from infeream.planning import q4_calibration
    from infeream.workflows.h3_image import capped_request, edit_decoder

    root = Path(q4_calibration.__file__).resolve().parents[2]
    relocated = tmp_path / Path(edit_decoder.__file__).relative_to(root)
    relocated.parent.mkdir(parents=True)
    relocated.write_bytes(b"original source")
    monkeypatch.setattr(
        q4_calibration,
        "__file__",
        str(tmp_path / "infeream/planning/q4_calibration.py"),
    )
    monkeypatch.setattr(capped_request, "local_pack_identity", lambda *args: "pack")
    args = {"pack": tmp_path, "edit_decoder": "quintic-v1"}
    before = capped_request._render_identity(args)
    relocated.write_bytes(b"changed during rendering")
    assert (
        capped_request._render_identity(args)["runtime_sha256"]
        != before["runtime_sha256"]
    )
