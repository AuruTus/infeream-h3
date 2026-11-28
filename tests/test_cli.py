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
        "infeream.q4.render", lambda **_: {"allocator_limit": {"outcome": "completed"}}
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
