import fcntl
import importlib.util
import json
import os
import shutil
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

NODE = Path(__file__).resolve().parents[1] / "comfyui" / "comfyui_infeream"
if not NODE.is_dir() or NODE.is_symlink():
    raise pytest.UsageError(f"Expected the ComfyUI package directory at {NODE}")
for source in (
    "__init__.py",
    "config.py",
    "nodes.py",
    "process.py",
    "settings.py",
    "references.py",
    "video.py",
    "media.py",
):
    if not (NODE / source).is_file():
        raise pytest.UsageError(f"Missing ComfyUI source file {NODE / source}")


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


@pytest.mark.parametrize("host_first", [True, False])
def test_host_and_python_imports_share_node_classes(
    monkeypatch: pytest.MonkeyPatch, host_first: bool
) -> None:
    monkeypatch.syspath_prepend(str(NODE.parent))
    if host_first:
        host = load_node(NODE, "/custom nodes/arbitrary-key", monkeypatch)
    import comfyui_infeream

    if not host_first:
        host = load_node(NODE, "/custom nodes/arbitrary-key", monkeypatch)

    assert host.NODE_CLASS_MAPPINGS == comfyui_infeream.NODE_CLASS_MAPPINGS
    assert host.NODE_CLASS_MAPPINGS == {
        "InfereamH3GenerateEdit": host.InfereamH3,
        "InfereamH3Generate": host.InfereamH3Generate,
        "InfereamH3Edit": host.InfereamH3Edit,
        "InfereamH3RuntimeSettings": host.InfereamH3RuntimeSettings,
        "InfereamH3VideoGenerate": host.InfereamH3VideoGenerate,
    }
    for node in (host.InfereamH3, host.InfereamH3Edit, host.InfereamH3Generate):
        assert node.RETURN_TYPES == ("IMAGE", "STRING")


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
def fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = tmp_path / "fake cli"
    cli.write_text(
        f"#!{sys.executable}\n"
        """import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["CALL_LOG"], "a") as log:
    print(json.dumps([os.getcwd(), args]), file=log)
if os.getenv("CRASH") == args[0]:
    os.kill(os.getpid(), 9)
if os.getenv("TIMEOUT"):
    import fcntl, subprocess
    with open(os.environ["CALL_LOG"] + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            pass_fds=(lock.fileno(),), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        time.sleep(20)
if os.getenv("FAIL") == args[0]:
    print(json.dumps({"error": "insufficient memory"}))
    sys.exit(5)
if os.getenv("BAD_JSON"):
    print("bad")
    sys.exit()
if os.getenv("NON_OBJECT"):
    print("[]")
    sys.exit()
if args[0] == "capabilities" and "--qualification-receipt" in args:
    passed = not os.getenv("RECEIPT_MISMATCH")
    print(json.dumps({"qualified": passed, "supported": True, "admission":"eligible",
                      "qualification_receipt": args[args.index("--qualification-receipt")+1] if passed else None,
                      "missing_qualification": [] if passed else ["Qualification identity differs in seed."]}))
elif args[0] == "capabilities":
    print(json.dumps({"tasks": {
        "text_to_image": {"denoisers": ["q8"], "precisions": ["bf16"], "decoders": ["native"]},
        "reference_edit": {"denoisers": ["q8"], "precisions": ["fp32_highest"],
                           "decoders": ["quintic-v2", "legacy-v1"]}}}))
elif args[0] == "plan":
    def get(key, default=None):
        return args[args.index(key)+1] if key in args else default
    request = {"width":64, "height":32,"prompt": next(a[9:] for a in args if a.startswith("--prompt=")),
               "pack":get("--pack"), "seed":int(get("--seed")), "denoiser":get("--denoiser"),
               "reference_image":get("--reference-image")}
    policy = {"decoder":get("--decoder","native"),"fc1_precision":get("--fc1-precision","fp32_highest"),
              "dit_dtype":"fp32" if request["reference_image"] else "bf16","device":"cuda"}
    print(json.dumps({"request":request,"selected_policy":policy,"capability":({"supported":False,"reasons":["ineligible"]} if os.getenv("REJECT") else {"qualified":False}),
                      "budget":{"allocator_cap_mib":3072}}))
else:
    from PIL import Image
    def arg(name):
        return args[args.index(name) + 1]
    rgb = (255, 0, 0)
    if "--reference-image" in args:
        with Image.open(arg("--reference-image")) as ref:
            assert ref.mode == "RGB" and ref.size == (7, 5)
            rgb = ref.getpixel((1, 1))
    if os.getenv("CHECK_REFERENCES"):
        colors = []
        for i, name in enumerate(args):
            if name == "--reference-image":
                with Image.open(args[i+1]) as image:
                    colors.append(image.getpixel((0,0))[0])
        assert colors == json.loads(os.environ["CHECK_REFERENCES"]), colors
    size = (32, 32) if os.getenv("BAD_SIZE") else (64, 32)
    image = Image.new("RGB", size, rgb).convert(os.getenv("PNG_MODE", "RGB"))
    image.save(arg("--output"), format=os.getenv("IMAGE_FORMAT", "PNG"))
    print(json.dumps({"width": 64, "height": 32, "seed": 123}))
"""
    )
    cli.chmod(0o755)
    monkeypatch.setenv("INFEREAM_H3_CLI", str(cli))
    monkeypatch.setenv("INFEREAM_H3_PACK", str(tmp_path))
    monkeypatch.setenv("CALL_LOG", str(tmp_path / "calls"))


@pytest.fixture
def adapter(fake_cli: None, monkeypatch: pytest.MonkeyPatch) -> Any:
    package = load_node(NODE, "comfy_infeream_test", monkeypatch)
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
        ("PNG_MODE", "RGBA", "Expected an RGB PNG"),
        ("IMAGE_FORMAT", "BMP", "Expected an RGB PNG"),
        ("NON_OBJECT", "1", "Expected a JSON object"),
        ("TIMEOUT", "1", "timed out"),
    ],
)
def test_failures_cleanup(adapter, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    if variable == "TIMEOUT":
        monkeypatch.setenv("INFEREAM_H3_TIMEOUT_SECONDS", "1.0")
    error = {"TIMEOUT": TimeoutError, "NON_OBJECT": TypeError}.get(
        variable, RuntimeError
    )
    with pytest.raises(error, match=message):
        render(adapter)
    assert all(not Path(directory).exists() for directory, _ in calls())
    if variable == "TIMEOUT":
        # The fake CLI and its worker share this lock. Both must have exited.
        with Path(os.environ["CALL_LOG"]).with_suffix(".lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_validation_before_cli(adapter):
    with pytest.raises(ValueError, match="non-empty IMAGE"):
        render(adapter, reference_image=torch.zeros(0, 8, 8, 3))
    assert not Path(os.environ["CALL_LOG"]).exists()


def test_runtime_config_requires_absolute_paths(adapter, monkeypatch):
    monkeypatch.setenv("INFEREAM_H3_CLI", "infeream")
    with pytest.raises(ValueError, match="absolute path"):
        render(adapter)


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (torch.zeros(1, 8, 8, 4), "one RGB"),
        (torch.zeros(1, 0, 8, 3), "non-empty floating-point"),
        (torch.zeros(1, 8, 8, 3, dtype=torch.uint8), "non-empty floating-point"),
        (torch.full((1, 1, 1, 3), float("nan")), "finite values"),
        (torch.full((1, 1, 1, 3), 1.1), "finite values"),
    ],
)
def test_invalid_reference_pixels_do_not_start_cli(
    adapter: Any, image: torch.Tensor, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        render(adapter, reference_image=image)
    assert not Path(os.environ["CALL_LOG"]).exists()


def test_load_and_render_without_host_runtime_import(
    fake_cli: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[str] = []

    class RejectRuntime(MetaPathFinder):
        def find_spec(
            self, fullname: str, path: object = None, target: object = None
        ) -> ModuleSpec | None:
            if fullname.split(".")[0] == "infeream":
                attempts.append(fullname)
                raise ImportError(f"Unexpected in-process runtime import: {fullname}")
            return None

    for name in sys.modules.copy():
        if name.split(".")[0] == "infeream":
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [RejectRuntime(), *sys.meta_path])
    package = load_node(NODE, "comfy_isolation_test", monkeypatch)
    render(package.InfereamH3(), reference_image=torch.zeros(1, 5, 7, 3))
    assert [args[0] for _, args in calls()] == ["plan", "run"]
    assert not attempts
    assert not any(name.split(".")[0] == "infeream" for name in sys.modules)


def test_split_schemas_match_runtime_catalog_and_preserve_legacy_order(
    fake_cli, monkeypatch
):
    package = load_node(NODE, "split_schema", monkeypatch)
    generate = package.InfereamH3Generate.INPUT_TYPES()["required"]
    geometry = [
        "prompt",
        "seed",
        "resolution_mode",
        "width",
        "height",
        "megapixels",
    ]
    assert list(generate) == [*geometry, "aspect_ratio", "denoiser"]
    assert generate["denoiser"][0] == ["q8"]
    edit = package.InfereamH3Edit.INPUT_TYPES()["required"]
    assert list(edit) == [
        "reference_image",
        *geometry,
        "denoiser",
        "fc1_precision",
        "decoder",
    ]
    assert edit["decoder"][0] == ["quintic-v2", "legacy-v1"]
    assert edit["fc1_precision"][0] == ["fp32_highest"]
    legacy = package.InfereamH3.INPUT_TYPES()
    assert list(legacy["required"]) == list(generate)
    assert list(legacy["optional"]) == [
        "reference_image",
        "fc1_precision",
        "decoder",
        "additional_references",
        "loras",
        "runtime_settings",
    ]
    assert [args for _, args in calls()] == [["capabilities", "--json"]]


@pytest.mark.parametrize("editing", [True, False])
def test_split_render_plans_and_forwards_report(fake_cli, monkeypatch, editing):
    package = load_node(NODE, "split_render", monkeypatch)
    options = {
        "prompt": "test",
        "seed": 32,
        "resolution_mode": "megapixels",
        "width": 64,
        "height": 32,
        "megapixels": 0.002,
        "denoiser": "q8",
    }
    if editing:
        image, report = package.InfereamH3Edit().render(
            **options,
            reference_image=torch.zeros(1, 5, 7, 3),
            fc1_precision="fp32_highest",
            decoder="quintic-v2",
        )
    else:
        image, report = package.InfereamH3Generate().render(**options, aspect_ratio=2)
    assert image.shape == (1, 32, 64, 3) and json.loads(report)["capability"] == {
        "qualified": False
    }
    for _, args in calls():
        assert ("--reference-image" in args) == editing
        assert ("--decoder" in args) == editing
        assert ("--fc1-precision" in args) == editing


def test_split_nodes_with_installed_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = shutil.which(os.getenv("H3_TEST_INSTALLED_CLI", "infeream"))
    assert cli, "Install infeream-h3 or set H3_TEST_INSTALLED_CLI to its executable"
    monkeypatch.setenv("INFEREAM_H3_CLI", str(Path(cli).absolute()))
    monkeypatch.setenv("INFEREAM_H3_PACK", str(tmp_path))
    package = load_node(NODE, "installed_h3", monkeypatch)
    assert package.InfereamH3Generate.INPUT_TYPES()["required"]["denoiser"][0] == [
        "q4",
        "q8",
        "pruned-int8",
        "pruned-bf16",
    ]
    edit = package.InfereamH3Edit()
    inputs = edit.INPUT_TYPES()["required"]
    assert inputs["denoiser"][0] == ["q4", "q8", "pruned-int8", "pruned-bf16"]
    assert inputs["fc1_precision"][0] == ["fp32_highest", "tf32_first_five"]
    # An invalid geometry exercises the installed CLI's CPU planner, using
    # the same ComfyUI entry point and temporary reference as a real render.
    with pytest.raises(RuntimeError, match="multiples of 32"):
        edit.render(
            reference_image=torch.ones(1, 64, 64, 3),
            prompt="test",
            seed=42,
            resolution_mode="explicit",
            width=511,
            height=512,
            megapixels=1,
            denoiser=inputs["denoiser"][0][0],
            fc1_precision=inputs["fc1_precision"][0][0],
            decoder=inputs["decoder"][0][0],
        )

    # A valid plan with an empty model directory reaches the installed run
    # command's asset check on CPU. GPU admission is tested separately.
    generate = package.InfereamH3Generate()
    with pytest.raises(
        RuntimeError, match=r"(?s)Infeream run exited with status.*gguf"
    ):
        generate.render(
            prompt="test",
            seed=42,
            resolution_mode="explicit",
            width=512,
            height=512,
            megapixels=1,
            aspect_ratio=1,
            denoiser="q4",
        )


@pytest.mark.parametrize("editing,match", [(False, True), (True, False)])
def test_optional_receipt_checks_exact_plan_and_reports_evidence(
    adapter, monkeypatch, tmp_path, editing, match
):
    receipt = tmp_path / "reviewed.json"
    receipt.write_text("{}")
    monkeypatch.setenv("INFEREAM_H3_QUALIFICATION_RECEIPT", str(receipt))
    monkeypatch.setenv("INFEREAM_H3_DEVICE_PROFILE", "fixture profile")
    if not match:
        monkeypatch.setenv("RECEIPT_MISMATCH", "1")
    _, result = render(
        adapter,
        reference_image=torch.zeros(1, 5, 7, 3) if editing else None,
        resolution_mode="megapixels",
    )
    (_, plan), (_, check), (_, run) = calls()
    assert [plan[0], check[0], run[0]] == ["plan", "capabilities", "run"]
    assert "--width" not in plan and check[check.index("--width") + 1] == "64"
    assert check[check.index("--precision") + 1] == (
        "fp32_highest" if editing else "bf16"
    )
    assert check[check.index("--task") + 1] == (
        "reference_edit" if editing else "text_to_image"
    )
    assert ("--reference-image" in check) == editing
    assert (
        '--prompt=--quiet; "on shell"' in check
        and check[check.index("--seed") + 1] == "123"
    )
    assert "--device-profile=fixture profile" in check
    assert check[check.index("--allocator-cap-mib") + 1] == "3072"
    capability = json.loads(result)["capability"]
    assert capability["qualified"] == match
    assert capability["qualification_receipt"] == (str(receipt) if match else None)
    assert bool(capability["missing_qualification"]) != match


def test_receipt_requires_device_profile(adapter, tmp_path, monkeypatch):
    monkeypatch.setenv(
        "INFEREAM_H3_QUALIFICATION_RECEIPT", str(tmp_path / "receipt.json")
    )
    with pytest.raises(ValueError, match="Set both"):
        render(adapter)
    assert not Path(os.environ["CALL_LOG"]).exists()


@pytest.mark.parametrize(
    "env,value",
    [
        ("INFEREAM_H3_CLI", ""),
        ("INFEREAM_H3_CLI", "/missing/infeream"),
        ("INFEREAM_H3_PACK", "relative"),
        ("INFEREAM_H3_PACK", "/missing/pack"),
        ("INFEREAM_H3_TIMEOUT_SECONDS", "nan"),
        ("INFEREAM_H3_TIMEOUT_SECONDS", "bad"),
        ("INFEREAM_H3_TIMEOUT_SECONDS", "0"),
    ],
)
def test_bad_environment(adapter, monkeypatch, env, value):
    monkeypatch.setenv(env, value)
    with pytest.raises(ValueError, match=env):
        render(adapter)
    assert not Path(os.environ["CALL_LOG"]).exists()


def test_non_executable_cli(adapter):
    Path(os.environ["INFEREAM_H3_CLI"]).chmod(0o644)
    with pytest.raises(ValueError, match="INFEREAM_H3_CLI"):
        render(adapter)


def test_crash_recovery_and_repeated_use(adapter, monkeypatch):
    monkeypatch.setenv("CRASH", "run")
    with pytest.raises(RuntimeError, match="status -9"):
        render(adapter)
    monkeypatch.delenv("CRASH")
    first, _ = render(adapter)
    second, _ = render(adapter)
    second.zero_()
    assert first[0, 0, 0, 0] == 1
    work = {directory for directory, _ in calls()}
    assert len(work) == 3 and all(not Path(path).exists() for path in work)


def test_comfy_interrupt_stops_worker_group(adapter, monkeypatch):
    lock = Path(os.environ["CALL_LOG"] + ".lock")

    class Cancelled(Exception):
        pass

    def interrupt():
        if lock.exists():
            raise Cancelled()

    host = ModuleType("comfy.model_management")
    host.throw_exception_if_processing_interrupted = interrupt
    monkeypatch.setitem(sys.modules, host.__name__, host)
    monkeypatch.setenv("TIMEOUT", "1")
    monkeypatch.setenv("INFEREAM_H3_TIMEOUT_SECONDS", "5")
    with pytest.raises(Cancelled):
        render(adapter)
    with lock.open() as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not Path(calls()[0][0]).exists()


def values(args, flag):
    return [args[i + 1] for i, arg in enumerate(args) if arg == flag]


@pytest.mark.parametrize("denoiser", ["pruned-int8", "pruned-bf16"])
@pytest.mark.parametrize("count", [0, 1, 3])
def test_pruned_cli_order_and_settings(adapter, tmp_path, monkeypatch, denoiser, count):
    package = sys.modules["comfyui_infeream"]
    settings_node = package.InfereamH3RuntimeSettings()
    for node in (
        package.InfereamH3,
        package.InfereamH3Edit,
        package.InfereamH3Generate,
    ):
        assert (
            node.INPUT_TYPES()["optional"]["runtime_settings"]
            == settings_node.RETURN_TYPES
        )
    (settings,) = settings_node.configure(4096, 32, 8192, "1", "stream_kv")
    monkeypatch.setenv("CHECK_REFERENCES", json.dumps([0, 128, 255][:count]))
    monkeypatch.setenv(
        "INFEREAM_H3_QUALIFICATION_RECEIPT", os.environ["INFEREAM_H3_CLI"]
    )
    monkeypatch.setenv("INFEREAM_H3_DEVICE_PROFILE", "GGUF")
    render(
        adapter,
        denoiser=denoiser,
        reference_image=torch.zeros(1, 5, 7, 3) if count else None,
        additional_references=torch.stack(
            [torch.full((6, 5, 3), 0.5), torch.ones(6, 5, 3)]
        )
        if count == 3
        else None,
        fc1_precision="tf32_first_five",
        decoder="quintic-v2",
        resolution_mode="megapixels",
        loras="one adapter.safetensors:0.25\n\n/other.safetensors",
        runtime_settings=settings,
    )
    (_, catalog), (work, plan), (_, run) = calls()
    assert catalog == ["capabilities", "--json"]
    assert ("--aspect-ratio" in plan) == (count == 0)
    for args in (plan, run):
        assert values(args, "--denoiser") == [denoiser]
        assert values(args, "--reference-image") == [
            str(Path(work) / f"reference_{i:06d}.png") for i in range(count)
        ]
        assert values(args, "--lora") == [
            str(tmp_path / "one adapter.safetensors:0.25"),
            "/other.safetensors",
        ]
        assert values(args, "--allocator-cap-mib") == ["4096"]
        assert values(args, "--host-budget-mib") == ["8192"]
        assert values(args, "--pinned-budget-mib") == ["32"]
        assert values(args, "--dit-slots") == ["1"]
        assert values(args, "--attention-mode") == ["stream_kv"]
        assert "--fc1-precision" not in args and "--decoder" not in args
    assert not Path(work).exists()


def test_installed_planner_rejects_invalid_profiles(tmp_path, monkeypatch):
    cli = shutil.which(os.getenv("H3_TEST_INSTALLED_CLI", "infeream"))
    assert cli
    monkeypatch.setenv("INFEREAM_H3_CLI", str(Path(cli).absolute()))
    monkeypatch.setenv("INFEREAM_H3_PACK", str(tmp_path))
    node = load_node(NODE, "planner", monkeypatch).InfereamH3()
    for changes, match in [
        ({"denoiser": "unsupported"}, "invalid choice"),
        (
            {"reference_image": torch.zeros(1, 32, 64, 3), "fc1_precision": "bad"},
            "invalid choice",
        ),
        ({"reference_image": torch.zeros(2, 32, 64, 3)}, "one reference"),
        (
            {
                "reference_image": torch.zeros(1, 64, 64, 3),
                "denoiser": "pruned-int8",
                "width": 1024,
                "height": 512,
            },
            "aspect ratio",
        ),
        ({"denoiser": "pruned-bf16", "loras": "missing.safetensors"}, "safetensors"),
    ]:
        with pytest.raises(RuntimeError, match=match):
            render(node, **changes)


class FileVideo:
    def __init__(self, path):
        self.path = path

    def get_components(self):
        pytest.fail("Video output must stay file-backed")


class Clip:
    def __init__(self, count):
        self.count = count

    def get_frame_rate(self):
        return 24

    def get_duration(self):
        return self.count / 24

    def as_trimmed(self, start_time, duration, strict_duration):
        assert start_time == 0 and not strict_duration
        assert duration == min(22, self.count) / 24
        return Clip(round(duration * 24))

    def get_components(self):
        assert self.count <= 22
        images = (
            torch.arange(self.count).float()[:, None, None, None].expand(-1, 32, 64, 3)
            / 255
        )
        return SimpleNamespace(images=images)


@pytest.fixture
def video_node(fake_cli, monkeypatch, tmp_path):
    cli = Path(os.environ["INFEREAM_H3_CLI"])
    cli.write_text(
        f"#!{sys.executable}\n"
        + Path(__file__).with_name("comfy_video_cli.py").read_text()
    )
    for name in ("model", "visual", "sound"):
        (tmp_path / name).touch()
    paths = ModuleType("folder_paths")
    paths.get_temp_directory = lambda: str(tmp_path / "temp")
    paths.get_output_directory = lambda: str(tmp_path / "output")
    latest = ModuleType("comfy_api.latest")
    latest.InputImpl = SimpleNamespace(
        VideoFromFile=FileVideo, VideoFromComponents=type("Components", (), {})
    )
    monkeypatch.setitem(sys.modules, "folder_paths", paths)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", latest)
    package = load_node(NODE, "video_host", monkeypatch)
    node = package.InfereamH3VideoGenerate()
    assert node.RETURN_TYPES == ("VIDEO", "AUDIO", "STRING")
    inputs = node.INPUT_TYPES()
    assert inputs["required"]["precision"][0] == ["pruned-int8", "pruned-bf16"]
    assert (
        inputs["optional"]["runtime_settings"]
        == package.InfereamH3RuntimeSettings.RETURN_TYPES
    )
    return node


def video_render(node, **changes):
    return node.render(
        **(
            {
                "prompt": "--clouds",
                "seed": 101,
                "checkpoint": "model",
                "precision": "pruned-int8",
                "compute_dtype": "bfloat16",
                "vae_checkpoint": "visual",
                "vae_device": "cpu",
                "vae_precision": "fp32",
                "vae_streaming": True,
                "width": 64,
                "height": 32,
                "frames": 5,
                "steps": 4,
                "sigma_shift": 12.0,
                "generate_audio": True,
                "audio_vae_checkpoint": "sound",
                "save_media": True,
            }
            | changes
        )
    )


@pytest.mark.parametrize("precision", ["pruned-int8", "pruned-bf16"])
def test_audio_video_and_settings(video_node, precision, tmp_path):
    package = sys.modules["comfyui_infeream"]
    (settings,) = package.InfereamH3RuntimeSettings().configure(
        4096, 128, 8192, "2", "stream_kv"
    )
    video, audio, text = video_render(
        video_node,
        precision=precision,
        runtime_settings=settings,
        first_frame=torch.zeros(1, 10, 10, 3),
        last_frame=torch.ones(1, 10, 10, 3),
        loras="test:0.8",
    )
    report = json.loads(text)
    assert report["colors"] == [0, 255]
    (work, plan), (other, run) = calls()
    assert work == other and not Path(work).exists()
    assert plan[:-2] == run[:-1] and plan[-2:] == ["--plan-only", "--json"]
    assert run[0] == "video" and run[-1] == "--json" and "--prompt=--clouds" in run
    for key, value in {
        "checkpoint": tmp_path / "model",
        "precision": precision,
        "dtype": "bfloat16",
        "vae-device": "cpu",
        "vae-dtype": "fp32",
        "vae-checkpoint": tmp_path / "visual",
        "audio-vae-checkpoint": tmp_path / "sound",
        "frames": 5,
        "steps": 4,
        "seed": 101,
        "sigma-shift": 12.0,
        "text-encoder-pack": tmp_path,
        "device-bytes": 4096 << 20,
        "host-bytes": 8192 << 20,
        "pinned-bytes": 128 << 20,
        "host-weight-slots": 2,
        "attention-mode": "stream_kv",
        "lora": tmp_path / "test:0.8",
    }.items():
        assert values(run, "--" + key) == [str(value)]
    assert "--vae-streaming" in run
    assert isinstance(video, FileVideo) and video.path == report["media"]["mp4"]
    assert Path(video.path).is_relative_to(tmp_path / "output")
    assert all(Path(path).is_file() for path in report["media"].values())
    assert audio["sample_rate"] == 32000
    waveform = audio["waveform"]
    assert waveform.is_contiguous() and waveform.dtype == torch.float32
    assert waveform.shape == (1, 2, 6400) and waveform.device.type == "cpu"
    assert waveform[0, :, 0].tolist() == [-1.0, 0.5]


@pytest.mark.parametrize("count", [1, 5, 30])
def test_video_ordered_references_and_silent_output(video_node, count, tmp_path):
    video, audio, text = video_render(
        video_node,
        generate_audio=False,
        save_media=False,
        reference_images=torch.stack([torch.ones(5, 8, 3), torch.zeros(5, 8, 3)]),
        reference_video=Clip(count),
        additional_video=Clip(3),
    )
    report = json.loads(text)
    assert report["clips"] == [list(range(min(22, count))), [0, 1, 2]]
    assert report["colors"] == [255, 0]
    assert audio is None and report["media"]["wav"] is None
    assert (
        Path(video.path).is_relative_to(tmp_path / "temp")
        and Path(video.path).is_file()
    )
    for work, args in calls():
        assert not Path(work).exists()
        assert "--audio-vae-checkpoint" not in args and "--output-wav" not in args


@pytest.mark.parametrize(
    "fault,match",
    [
        ("hash", "SHA-256"),
        ("wav", "SHA-256"),
        ("pcm", "stereo"),
        ("shape", "Invalid video frame"),
        ("rate", "MP4 geometry"),
        ("missing", "frame count"),
        ("crash", "status 5"),
        ("plan", "differs"),
        ("run", "differs"),
    ],
)
def test_video_failure_has_no_publication(
    video_node, tmp_path, monkeypatch, fault, match
):
    monkeypatch.setenv("VIDEO_FAULT", fault)
    with pytest.raises(RuntimeError, match=match):
        video_render(video_node)
    assert all(not Path(work).exists() for work, _ in calls())
    assert not list((tmp_path / "output" / "infeream").iterdir())
    if fault == "plan":
        assert len(calls()) == 1


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"checkpoint": "missing"}, "Missing video"),
        ({"vae_checkpoint": ""}, "Missing video VAE"),
        ({"audio_vae_checkpoint": "missing"}, "Missing audio VAE"),
        ({"frames": 10**8}, "ten minutes"),
        ({"last_frame": torch.ones(2, 3, 3, 3)}, "one RGB"),
    ],
)
def test_video_missing_assets_and_invalid_inputs(video_node, changes, match):
    with pytest.raises(ValueError, match=match):
        video_render(video_node, **changes)
    assert not Path(os.environ["CALL_LOG"]).exists()


def test_text_video_after_incompatible_conditioning(video_node):
    frame = torch.zeros(1, 32, 32, 3)
    with pytest.raises(RuntimeError, match="incompatible references"):
        video_render(video_node, first_frame=frame, reference_images=frame)
    first, _, _ = video_render(video_node, generate_audio=False)
    second, _, _ = video_render(video_node, generate_audio=False)
    assert first.path != second.path
    assert Path(first.path).exists() and Path(second.path).exists()
    assert all(not Path(work).exists() for work, _ in calls())


def test_plan_refusal_stops_before_render(adapter, monkeypatch):
    monkeypatch.setenv("REJECT", "1")
    with pytest.raises(ValueError, match="ineligible"):
        render(adapter)
    assert [args[0] for _, args in calls()] == ["plan"]


def test_settings_defaults_and_gguf_scope(adapter):
    settings = sys.modules["comfyui_infeream"].InfereamH3RuntimeSettings()
    (default,) = settings.configure(0, 0, 0, "auto", "auto")
    assert default.arguments(video=False) == default.arguments(video=True) == []
    (overrides,) = settings.configure(4096, 16, 8192, "1", "stream_kv")
    render(adapter, runtime_settings=overrides)
    for _, args in calls():
        assert values(args, "--allocator-cap-mib") == ["4096"]
        assert not {
            "--host-budget-mib",
            "--pinned-budget-mib",
            "--dit-slots",
            "--attention-mode",
        }.intersection(args)
    for params in [
        (-1, 0, 0, "auto", "auto"),
        (0, 0, 0, "3", "auto"),
        (0, 0, 0, "1", "unknown"),
    ]:
        with pytest.raises(ValueError):
            settings.configure(*params)


def test_installed_video_planner_rejects_before_execution(
    video_node, monkeypatch, tmp_path
):
    cli = shutil.which(os.getenv("H3_TEST_INSTALLED_CLI", "infeream"))
    assert cli
    monkeypatch.setenv("INFEREAM_H3_CLI", str(Path(cli).absolute()))
    for changes, match in [
        ({"precision": "unsupported"}, "invalid choice"),
        ({"frames": 4}, "video frames"),
        ({"height": 33}, "multiples of 32"),
        ({"checkpoint": "model"}, "Safetensors header"),
    ]:
        with pytest.raises(RuntimeError, match=match):
            video_render(video_node, **changes)
    assert not list((tmp_path / "output" / "infeream").iterdir())
