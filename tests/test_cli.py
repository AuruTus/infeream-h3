import json
import sys

import pytest
from PIL import Image

from infeream.q4 import main, render


def test_invalid_reference_preserves_existing_image(tmp_path):
    source, output = tmp_path / "reference.png", tmp_path / "out.png"
    Image.new("L", (512, 512)).save(source)
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match="512-square RGB"):
        render(tmp_path, "edit", output, reference_image=source)
    assert output.read_bytes() == b"previous"


def test_cli_receipt(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["infeream-q4", "--pack", "weights", "--output", "out.png", "--prompt", "lake"],
    )
    monkeypatch.setattr(
        "infeream.cli.render", lambda **_: {"allocator_limit": {"outcome": "completed"}}
    )
    main()
    assert (
        json.loads(capsys.readouterr().out)["allocator_limit"]["outcome"] == "completed"
    )


def test_reject_unsupported_profile(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infeream-q4",
            "--pack",
            "weights",
            "--output",
            "out.png",
            "--prompt",
            "lake",
            "--width",
            "1024",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_repeated_reference_is_refused_before_device_access(
    tmp_path, monkeypatch, capsys
):
    output = tmp_path / "out.png"
    output.write_bytes(b"previous")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infeream-q4",
            "--pack",
            "absent",
            "--output",
            str(output),
            "--prompt",
            "lake",
            "--reference-image",
            "one.png",
            "--reference-image",
            "two.png",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "exactly one" in capsys.readouterr().err
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize(
    "selection,expected", [([], "q4"), (["--denoiser", "q8"], "q8")]
)
def test_family_image_selects_denoiser(monkeypatch, capsys, selection, expected):
    from infeream import cli

    def observe(**options):
        return {
            "denoiser": options["denoiser"],
            "allocator_limit": {"outcome": "completed"},
        }

    monkeypatch.setattr(cli, "render", observe)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infeream-h3",
            "image",
            "--pack",
            "pack",
            "--output",
            "out.png",
            "--prompt",
            "lake",
            *selection,
        ],
    )
    cli.main()
    assert json.loads(capsys.readouterr().out)["denoiser"] == expected


def test_q8_edit_preserves_previous_output(tmp_path):
    output = tmp_path / "out.png"
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match="requires the q4 denoiser"):
        render(
            tmp_path,
            "edit",
            output,
            reference_image=tmp_path / "input.png",
            denoiser="q8",
        )
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("denoiser", ["q4", "q8"])
def test_missing_pack_reports_selected_asset_before_cuda(
    denoiser, tmp_path, monkeypatch, capsys
):
    from infeream import cli
    from infeream.adapters.h3.assets import denoiser_filename
    from infeream.runtime.cuda_allocator import NativeAllocatorLimit

    output = tmp_path / "out.png"
    output.write_bytes(b"previous")
    monkeypatch.setattr(
        NativeAllocatorLimit, "install", lambda *_: pytest.fail("CUDA setup attempted")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infeream-h3",
            "image",
            "--denoiser",
            denoiser,
            "--pack",
            str(tmp_path / "missing"),
            "--prompt",
            "lake",
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    captured = capsys.readouterr()
    assert exc.value.code == 2 and captured.out == ""
    assert denoiser_filename(denoiser) in captured.err
    assert output.read_bytes() == b"previous"
