import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

NODE = Path(__file__).resolve().parents[1] / "comfyui" / "ComfyUI-Infeream"
pytestmark = pytest.mark.skipif(
    not NODE.exists(), reason="custom node lives in the H3 checkout"
)


@pytest.fixture(autouse=True)
def isolate_registration(monkeypatch):
    for name in sys.modules.copy():
        if name.split(".", 1)[0] == "comfyui_infeream":
            monkeypatch.delitem(sys.modules, name)
    yield
    for name in sys.modules.copy():
        if name.split(".", 1)[0] == "comfyui_infeream":
            sys.modules.pop(name)


def load_node(path: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py")
    assert spec and spec.loader
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, package)
    spec.loader.exec_module(package)
    return package


def test_loader_reuses_same_physical_node_and_refuses_foreign_install(
    tmp_path, monkeypatch
):
    link = tmp_path / "node-renamed.by-user"
    link.symlink_to(NODE, target_is_directory=True)
    first = load_node(NODE, "/custom nodes/arbitrary-key", monkeypatch)
    linked = load_node(link, str(link), monkeypatch)
    assert first.NODE_CLASS_MAPPINGS == linked.NODE_CLASS_MAPPINGS
    assert sys.modules["comfyui_infeream.nodes"].InfereamH3 is linked.InfereamH3

    other = tmp_path / "different-copy"
    shutil.copytree(NODE, other, ignore=shutil.ignore_patterns("__pycache__"))
    with pytest.raises(ImportError, match="already registered"):
        load_node(other, str(other), monkeypatch)
    assert first.InfereamH3 is sys.modules["comfyui_infeream.nodes"].InfereamH3


def test_failed_registration_releases_its_modules(tmp_path, monkeypatch):
    failed = tmp_path / "incomplete"
    failed.mkdir()
    shutil.copy(NODE / "__init__.py", failed)
    (failed / "config.py").write_text("version = 1")
    (failed / "nodes.py").write_text(
        "from comfyui_infeream.config import version\n"
        "raise ModuleNotFoundError('missing host dependency')"
    )
    with pytest.raises(ModuleNotFoundError, match="missing host dependency"):
        load_node(failed, str(failed), monkeypatch)
    assert not any(key.split(".", 1)[0] == "comfyui_infeream" for key in sys.modules)
    assert load_node(NODE, "comfy_test_retry", monkeypatch).InfereamH3


def test_loader_refuses_reserved_package_name_collision(monkeypatch):
    other = ModuleType("comfyui_infeream")
    monkeypatch.setitem(sys.modules, "comfyui_infeream", other)
    with pytest.raises(ImportError, match="already registered"):
        load_node(NODE, "comfy_test_shadow", monkeypatch)
    assert sys.modules["comfyui_infeream"] is other


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    package = load_node(NODE, "comfy_infeream_test", monkeypatch)
    cli = tmp_path / "fake cli"
    cli.write_text(
        f"#!{sys.executable}\n"
        """import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["CALL_LOG"], "a") as log:
    print(json.dumps([os.getcwd(), args]), file=log)
if os.getenv("TIMEOUT"):
    time.sleep(20)
if os.getenv("FAIL") == args[0]:
    print(json.dumps({"error": "insufficient memory"}))
    sys.exit(5)
if os.getenv("BAD_JSON"):
    print("bad")
    sys.exit()
if args[0] == "plan":
    print(json.dumps({"request": {"width": 64, "height": 32}}))
else:
    from PIL import Image
    def arg(name):
        return args[args.index(name) + 1]
    rgb = (255, 0, 0)
    if "--reference-image" in args:
        with Image.open(arg("--reference-image")) as ref:
            assert ref.mode == "RGB" and ref.size == (7, 5)
            rgb = ref.getpixel((1, 1))
    size = (32, 32) if os.getenv("BAD_SIZE") else (64, 32)
    Image.new("RGB", size, rgb).save(arg("--output"))
    print(json.dumps({"width": 64, "height": 32, "seed": 123}))
"""
    )
    cli.chmod(0o755)
    monkeypatch.setenv("INFEREAM_H3_CLI", str(cli))
    monkeypatch.setenv("INFEREAM_H3_PACK", str(tmp_path))
    monkeypatch.setenv("CALL_LOG", str(tmp_path / "calls"))
    return package.NODE_CLASS_MAPPINGS["InfereamH3GenerateEdit"]()


def render(adapter, **changes):
    args = {
        "prompt": '--quiet; "on shell"',
        "seed": 123,
        "width": 64,
        "height": 32,
        "megapixels": 0.002,
        "aspect_ratio": 2.0,
        "resolution_mode": "explicit",
        "denoiser": "q4",
    }
    return adapter.render(**(args | changes))


def calls():
    return [
        json.loads(line)
        for line in Path(os.environ["CALL_LOG"]).read_text().splitlines()
    ]


@pytest.mark.parametrize(
    "mode,edit", [("explicit", False), ("megapixels", False), ("megapixels", True)]
)
def test_round_trip_and_geometry(adapter, mode, edit):
    reference = torch.full((1, 5, 7, 3), 0.5) if edit else None
    image, text = render(
        adapter,
        reference_image=reference,
        resolution_mode=mode,
        denoiser="q4" if edit else "q8",
    )
    (directory, plan), (other, run) = calls()
    assert directory == other and not Path(directory).exists()
    assert plan[0] == "plan" and run[0] == "run"
    assert '--prompt=--quiet; "on shell"' in run
    assert ("--reference-image" in run) == edit
    assert ("--megapixels" in plan) == (mode == "megapixels")
    assert ("--aspect-ratio" in plan) == (mode == "megapixels" and not edit)
    assert "--width" in run and "--height" in run and "--megapixels" not in run
    assert tuple(image.shape) == (1, 32, 64, 3)
    assert image.dtype == torch.float32 and image[0, 0, 0, 0].item() == pytest.approx(
        128 / 255 if edit else 1
    )
    assert json.loads(text)["seed"] == 123


@pytest.mark.parametrize(
    "variable,value,message",
    [
        ("FAIL", "plan", "status 5.*insufficient memory"),
        ("FAIL", "run", "status 5.*insufficient memory"),
        ("BAD_JSON", "1", "invalid JSON"),
        ("BAD_SIZE", "1", "Expected an RGB PNG"),
        ("TIMEOUT", "1", "timed out"),
    ],
)
def test_failures_cleanup(adapter, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    if variable == "TIMEOUT":
        monkeypatch.setenv("INFEREAM_H3_TIMEOUT_SECONDS", "1.0")
    with pytest.raises(
        TimeoutError if variable == "TIMEOUT" else RuntimeError, match=message
    ):
        render(adapter)
    assert all(not Path(directory).exists() for directory, _ in calls())


def test_validation_before_cli(adapter):
    with pytest.raises(ValueError, match="one RGB"):
        render(adapter, reference_image=torch.zeros(2, 8, 8, 3))
    with pytest.raises(ValueError, match="requires the Q4"):
        render(adapter, reference_image=torch.zeros(1, 8, 8, 3), denoiser="q8")
    assert not Path(os.environ["CALL_LOG"]).exists()


def test_runtime_config_requires_absolute_paths(adapter, monkeypatch):
    monkeypatch.setenv("INFEREAM_H3_CLI", "infeream")
    with pytest.raises(ValueError, match="absolute path"):
        render(adapter)
