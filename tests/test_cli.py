import json
import sys

import pytest
from PIL import Image

from infeream.api import RunResult
from infeream.q4 import main, render
from infeream_h3 import cli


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
        cli,
        "execute",
        lambda selected: RunResult(
            0, '{"allocator_limit": {"outcome": "completed"}}', selected
        ),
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

    def observe(selected):
        assert selected.budget.allocator_cap_mib == 2048
        policy = selected.selected_policy
        assert policy.dit_dtype == "bf16" and policy.dit_partition == "attention-ffn"
        assert policy.block_row_chunk == 512 and policy.attention_query_rows == 4096
        assert policy.qwen_placement == "projection"
        return RunResult(
            0, json.dumps({"denoiser": selected.request.denoiser}), selected
        )

    monkeypatch.setattr(cli, "execute", observe)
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
    with pytest.raises(ValueError, match="explicit capped Q4"):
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


@pytest.mark.parametrize("size", [512, 1024, 2048])
@pytest.mark.parametrize("precision", ["fp32_highest", "tf32_first_five"])
def test_edit_profile_uses_public_plan(tmp_path, monkeypatch, size, precision):
    plans = []

    def capture(selected):
        plans.append(selected)
        return RunResult(0, "{}", selected)

    monkeypatch.setattr(cli, "execute", capture)
    cli.main(
        [
            "image",
            "--prompt",
            "blue",
            "--pack",
            str(tmp_path),
            "--output",
            str(tmp_path / "blue.png"),
            "--reference-image",
            str(tmp_path / "source.png"),
            "--size",
            str(size),
            "--fc1-precision",
            precision,
        ]
    )
    (selected,) = plans
    assert selected.request.width == selected.request.height == size
    assert selected.budget.allocator_cap_mib == (
        5120 if size == 512 and precision == "tf32_first_five" else 6144
    )
    policy = selected.selected_policy
    assert policy.dit_dtype == "fp32" and policy.fc1_precision == precision
    assert policy.dit_slots == 1 and policy.block_row_chunk == 256
    assert policy.dit_partition == "block" and policy.attention_query_rows == 0


@pytest.mark.parametrize("code", [1, 3, 4])
def test_worker_exit_code_and_raw_receipt(monkeypatch, capsys, code):
    receipt = {"error": "test failure", "allocator_limit": None}
    monkeypatch.setattr(
        cli, "execute", lambda selected: RunResult(code, json.dumps(receipt), selected)
    )
    with pytest.raises(SystemExit) as exc:
        cli.q4_main(["--pack", "pack", "--prompt", "boat", "--output", "out.png"])
    assert exc.value.code == code
    assert json.loads(capsys.readouterr().out) == receipt


def test_config_plan_is_static_in_fresh_process(tmp_path):
    import subprocess

    manifest = tmp_path / "request.toml"
    manifest.write_text(
        'version=1\n[request]\npack="absent"\nprompt="edit"\noutput="result.png"\n'
        'reference_image="teapot.png"\nwidth=2048\nheight=2048\n'
        "[policy]\nblock_row_chunk=256\n[budget]\nallocator_cap_mib=6144\n"
    )
    command = (
        "import sys; from infeream_h3.cli import main; "
        "main(['plan','--config',sys.argv[1]]); assert 'torch' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", command, str(manifest)],
        check=True,
        text=True,
        capture_output=True,
    )
    report = json.loads(completed.stdout)
    assert report["request"]["output"] == str(tmp_path / "result.png")
    assert report["selected_policy"]["fc1_precision"] == "fp32_highest"


def test_q4_python_exports_use_the_community_profile():
    from infeream.cli import render as family_render
    from infeream.q4 import render as q4_render

    assert family_render is q4_render is cli.render


def test_private_worker_module_still_accepts_runtime_flags():
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-m", "infeream.cli.legacy", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--allocator-cap-mib" in proc.stdout
