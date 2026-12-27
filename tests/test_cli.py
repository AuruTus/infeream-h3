"""The installed H3 command uses the upstream TOML request lifecycle."""

import json
import subprocess
import sys
from dataclasses import asdict
from importlib.util import find_spec

import pytest
from PIL import Image

from infeream import api, cli


def manifest(
    tmp_path,
    *,
    size=512,
    height=None,
    denoiser="q4",
    edit=False,
    precision=None,
    generation_cap=2048,
):
    config = tmp_path / "case.toml"
    content = (
        'version=1\n[request]\npack="pack"\nprompt="blue"\noutput="out.png"\n'
        f'denoiser="{denoiser}"\nwidth={size}\nheight={size if height is None else height}\nseed=2026\n'
    )
    if edit:
        content += 'reference_image="reference.png"\n'
    content += "[policy]\n"
    if edit:
        content += "block_row_chunk=256\n"
    else:
        content += (
            'dit_dtype="bf16"\nblock_row_chunk=512\nattention_query_rows=4096\n'
            'dit_partition="attention-ffn"\nqwen_placement="projection"\n'
        )
    if precision:
        content += f'fc1_precision="{precision}"\n'
    cap = (
        (5120 if precision == "tf32_first_five" and size == 512 else 6144)
        if edit
        else generation_cap
    )
    config.write_text(content + f"[budget]\nallocator_cap_mib={cap}\n")
    return config


@pytest.mark.parametrize("size", [512, 1024, 2048])
@pytest.mark.parametrize("precision", [None, "tf32_first_five"])
def test_edit_plan_matches_api(tmp_path, capsys, size, precision):
    config = manifest(tmp_path, size=size, edit=True, precision=precision)
    expected = api.plan(*api.load_config(config))
    cli.main(["plan", "--config", str(config), "--json"])
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["request"] == json.loads(
        json.dumps(asdict(expected.request), default=str)
    )
    assert receipt["selected_policy"] == json.loads(
        json.dumps(asdict(expected.selected_policy))
    )
    assert receipt["selected_policy"]["fc1_precision"] == (precision or "fp32_highest")
    assert receipt["selected_policy"]["dit_slots"] == 1
    assert receipt["selected_policy"]["block_row_chunk"] == 256
    assert receipt["budget"]["allocator_cap_mib"] == expected.budget.allocator_cap_mib
    assert receipt["assessment"]["admission"] == "runtime_check_pending"


@pytest.mark.parametrize("denoiser", ["q4", "q8"])
def test_text_run_uses_public_execute(tmp_path, monkeypatch, capsys, denoiser):
    config = manifest(tmp_path, denoiser=denoiser)
    expected = api.plan(*api.load_config(config))

    def capture(selected):
        assert selected == expected
        assert selected.request.denoiser == denoiser
        assert selected.selected_policy.dit_partition == "attention-ffn"
        assert selected.selected_policy.attention_query_rows == 4096
        assert selected.budget.allocator_cap_mib == 2048
        return api.RunResult(0, '{"allocator_limit":{"outcome":"completed"}}', selected)

    monkeypatch.setattr(api, "execute", capture)
    cli.main(["run", "--config", str(config), "--json"])
    assert json.loads(capsys.readouterr().out) == {
        "allocator_limit": {"outcome": "completed"}
    }


@pytest.mark.parametrize("code", [1, 3, 4])
def test_worker_exit_and_receipt_preserved(tmp_path, monkeypatch, capsys, code):
    config = manifest(tmp_path)
    receipt = {"error": "fixture failure", "allocator_limit": None}
    monkeypatch.setattr(
        api,
        "execute",
        lambda selected: api.RunResult(code, json.dumps(receipt), selected),
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--config", str(config), "--json"])
    assert exc.value.code == code
    assert json.loads(capsys.readouterr().out) == receipt


@pytest.mark.parametrize("size,denoiser", [(767, "q4"), (767, "q8")])
def test_invalid_edit_is_refused_before_execute(tmp_path, monkeypatch, size, denoiser):
    config = manifest(tmp_path, size=size, edit=True, denoiser=denoiser)
    output = tmp_path / "out.png"
    output.write_bytes(b"previous")
    monkeypatch.setattr(api, "execute", lambda _: pytest.fail("invalid edit admitted"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--config", str(config)])
    assert exc.value.code == 2
    assert output.read_bytes() == b"previous"


def test_invalid_reference_preserves_output(tmp_path):
    config = manifest(tmp_path, edit=True)
    Image.new("L", (512, 512)).save(tmp_path / "reference.png")
    output = tmp_path / "out.png"
    output.write_bytes(b"previous")
    with pytest.raises(api.RequestError, match="RGB"):
        api.execute(api.plan(*api.load_config(config)))
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("denoiser", ["q4", "q8"])
def test_missing_pack_reports_selected_asset_before_cuda(
    tmp_path, capsys, monkeypatch, denoiser
):
    from infeream.adapters.h3.assets import denoiser_filename
    from infeream.runtime.cuda_allocator import NativeAllocatorLimit

    config = manifest(tmp_path, denoiser=denoiser)
    monkeypatch.setattr(
        NativeAllocatorLimit, "install", lambda *_: pytest.fail("CUDA initialized")
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--config", str(config)])
    assert exc.value.code == api.AssetError.exit_code
    assert denoiser_filename(denoiser) in capsys.readouterr().err


def test_static_commands_leave_torch_unloaded(tmp_path):
    config = manifest(tmp_path, edit=True, size=2048)
    program = (
        "import sys; from infeream.cli import main; "
        "main(['plan','--config',sys.argv[1],'--json','--fc1-precision','tf32_first_five']); "
        "assert 'torch' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(config)],
        capture_output=True,
        check=True,
        text=True,
    )
    assert (
        json.loads(result.stdout)["selected_policy"]["fc1_precision"]
        == "tf32_first_five"
    )


def test_release_commands_and_worker_entry(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert set(help_text.split("{", 1)[1].split("}", 1)[0].split(",")) == {
        "run",
        "plan",
        "inspect",
        "capabilities",
        "video",
    }
    for module in (
        "infeream.allocator_evidence",
        "infeream.cli.legacy",
        "infeream.q4",
        "infeream.stream",
        "infeream.__main__",
        "infeream.cli.__main__",
    ):
        assert find_spec(module) is None
    for command in ("image", "q4", "bench", "policy", "research"):
        with pytest.raises(SystemExit) as rejected:
            cli.main([command, "--help"])
        assert rejected.value.code == 2
    from infeream.workflows.h3_image.probing.recommended import _worker

    code, report = _worker({"pack": "absent", "prompt": "test"})
    assert code == 2
    assert "rendering requires --output" in report["stderr"]


def test_public_session_and_request_exports():
    from infeream.application.service import legacy_request
    from infeream.workflows.h3_image.session import Q4ImageSession

    assert api.run_request is legacy_request
    assert api.Q4ImageSession is Q4ImageSession


@pytest.mark.parametrize(
    "size,edit,precision",
    [
        (512, False, None),
        (512, True, None),
        (512, True, "tf32_first_five"),
        (1024, True, None),
        (2048, True, "tf32_first_five"),
    ],
)
def test_direct_flags_match_manifest(tmp_path, capsys, size, edit, precision):
    config = manifest(tmp_path, size=size, edit=edit, precision=precision)
    direct = [
        "plan",
        "--pack",
        str(tmp_path / "pack"),
        "--prompt",
        "blue",
        "--output",
        str(tmp_path / "out.png"),
        "--size",
        str(size),
        "--json",
    ]
    if edit:
        direct += ["--reference-image", str(tmp_path / "reference.png")]
    if precision:
        direct += ["--fc1-precision", precision]
    cli.main(direct)
    receipt = json.loads(capsys.readouterr().out)
    cli.main(["plan", "--config", str(config), "--json"])
    manifest_receipt = json.loads(capsys.readouterr().out)
    for key in ("request", "selected_policy", "budget", "assessment"):
        assert receipt[key] == manifest_receipt[key]


def test_manifest_cannot_discard_direct_flags(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["plan", "--config", str(manifest(tmp_path)), "--prompt", "ignored"])
    assert exc.value.code == 2


@pytest.mark.parametrize("edit", [True, False])
@pytest.mark.parametrize(
    "width,height,megapixels,tokens",
    [(1280, 960, 1.2288, 1200), (1920, 1440, 2.76, 2700)],
)
def test_rectangular_plan(tmp_path, capsys, edit, width, height, megapixels, tokens):
    args = [
        "plan",
        "--json",
        "--pack",
        str(tmp_path / "pack"),
        "--prompt",
        "boat",
        "--output",
        str(tmp_path / "boat.png"),
    ]
    if edit:
        source = tmp_path / "source.png"
        Image.new("RGB", (200, 150)).save(source)
        args += ["--reference-image", str(source)]
    cli.main([*args, "--width", str(width), "--height", str(height)])
    explicit = json.loads(capsys.readouterr().out)
    cli.main(
        [
            *args,
            "--megapixels",
            str(megapixels),
            *([] if edit else ["--aspect-ratio", "1.333333"]),
        ]
    )
    mp = json.loads(capsys.readouterr().out)
    assert explicit["request"] == mp["request"]
    assert mp["geometry_estimate"]["target_tokens"] == tokens
    assert mp["budget"]["allocator_cap_mib"] == (6144 if edit else 4096)
    assert mp["resolution_selection"]["actual_megapixels"] == width * height / 1_000_000


@pytest.mark.parametrize("edit", [False, True])
@pytest.mark.parametrize(
    "width,height,valid",
    [
        (512, 512, True),
        (1280, 960, True),
        (1920, 1440, True),
        (2048, 2048, True),
        (3072, 3072, False),
        (4096, 4096, False),
        (4096, 1024, True),
        (4128, 32, False),
        (1279, 960, False),
    ],
)
def test_exact_geometry_across_request_paths(
    tmp_path, capsys, width, height, valid, edit
):
    config = manifest(
        tmp_path, size=width, height=height, edit=edit, generation_cap=4096
    )
    direct = [
        "--pack",
        str(tmp_path / "pack"),
        "--prompt",
        "blue",
        "--width",
        str(width),
        "--height",
        str(height),
        "--output",
        str(tmp_path / "out.png"),
    ]
    if edit:
        direct.extend(["--reference-image", str(tmp_path / "reference.png")])
    request = api.load_config(config)
    if valid:
        selected = api.plan(*request).request
        assert (selected.width, selected.height) == (width, height)
    else:
        with pytest.raises(api.RequestError):
            api.plan(*request)
    for arguments in (direct, ["--config", str(config)]):
        if valid:
            cli.main(["plan", "--json", *arguments])
            planned = json.loads(capsys.readouterr().out)["request"]
            assert (planned["width"], planned["height"]) == (width, height)
        else:
            with pytest.raises(SystemExit) as rejected:
                cli.main(["run", *arguments])
            assert rejected.value.code == api.RequestError.exit_code


def test_catalog_exposes_task_specific_assemblies(capsys):
    cli.main(["capabilities", "--json"])
    tasks = json.loads(capsys.readouterr().out)["tasks"]
    assert set(tasks["text_to_image"]["decoders"]) == {"native"}
    for task in ("text_to_image", "reference_edit"):
        assert set(tasks[task]["denoisers"]) == {
            "q4",
            "q8",
            "pruned-int8",
            "pruned-bf16",
        }
        for precision in ("int8", "bf16"):
            assert tasks[task]["profiles"][f"pruned-{precision}"] == {
                "precisions": [precision],
                "decoders": ["native"],
            }
    assert tasks["reference_edit"]["profiles"]["q8"]["precisions"] == ["fp32_highest"]
    assert {"native", "legacy-v1", "quintic-v1", "quintic-v2"} == set(
        tasks["reference_edit"]["decoders"]
    )


@pytest.mark.parametrize(
    "denoiser,precision,decoder",
    [
        ("q8", "fp32_highest", "native"),
        ("q4", "tf32_first_five", "native"),
        ("q4", "fp32_highest", "quintic-v2"),
    ],
)
def test_direct_rectangle_uses_backend_capability(
    tmp_path, capsys, denoiser, precision, decoder
):
    source = tmp_path / "reference.png"
    Image.new("RGB", (160, 120)).save(source)
    cli.main(
        [
            "plan",
            "--pack",
            str(tmp_path),
            "--prompt",
            "boat",
            "--output",
            str(tmp_path / "result.png"),
            "--reference-image",
            str(source),
            "--width",
            "1280",
            "--height",
            "960",
            "--denoiser",
            denoiser,
            "--fc1-precision",
            precision,
            "--decoder",
            decoder,
            "--json",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["capability"]["supported"]
    assert plan["capability"]["admission"] == "eligible"
    assert plan["capability"]["device_availability"] == "not_evaluated"
    assert plan["selected_policy"]["fc1_precision"] == precision
    assert plan["selected_policy"]["decoder"] == decoder
