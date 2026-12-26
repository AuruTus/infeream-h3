"""First-party import rules and product-layer enforcement."""

import subprocess
import tomllib
from pathlib import Path

import pytest

from scripts.check_architecture import NODE_ROOT, first_party_python_files, violations


def test_product_boundaries_and_relative_imports(tmp_path):
    assert not violations(Path(__file__).resolve().parents[1])
    ops = tmp_path / "infeream/ops"
    ops.mkdir(parents=True)
    (ops / "bad.py").write_text("from .. import workflows\nfrom research import test\n")
    findings = violations(tmp_path)
    assert len(findings) == 3
    assert any("ops -> workflows forbidden" in finding for finding in findings)
    assert any("imports forbidden research.test" in finding for finding in findings)
    assert any("relative import" in finding for finding in findings)


@pytest.mark.parametrize(
    ("body", "line"),
    [
        ("from . import child", 1),
        ("from .child import value", 1),
        ("from ..parent import value", 1),
        ("from ...outer import value", 1),
        ("def f():\n    from .child import value", 2),
        (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .model import Type",
            3,
        ),
        ("class Example:\n    if True:\n        from .child import value", 3),
        ("from . import child  # noqa: TID252", 1),
        (
            "import importlib as lib\nlib.import_module('.child', package=__package__)",
            2,
        ),
        (
            "from importlib import import_module as load\nf = load\nf(name='.' + 'child', package=__package__)",
            3,
        ),
        ("import builtins as b\nf = b.__import__\nf('child', {}, {}, (), 1)", 3),
        ("__import__('child', level=2)", 1),
    ],
)
def test_relative_imports_fail_in_future_first_party_packages(tmp_path, body, line):
    path = tmp_path / "future_package" / "fixture.py"
    path.parent.mkdir()
    path.write_text(body)
    findings = violations(tmp_path)
    assert len(findings) == 1
    assert findings[0].startswith(f"future_package/fixture.py:{line}:")


def test_absolute_imports_and_quoted_examples_pass(tmp_path):
    path = tmp_path / "future_package" / "fixture.py"
    path.parent.mkdir()
    path.write_text(
        '"""Example: from . import child"""\n'
        "from future_package import child\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n    from future_package.model import Type\n"
        "import importlib as lib\n"
        "lib.import_module('future_package.child', package='future_package')\n"
        "__import__('future_package.child', level=0)\n"
    )
    assert not violations(tmp_path)


def test_beyond_parent_error_preserves_other_layer_checks(tmp_path):
    ops = tmp_path / "infeream" / "ops"
    ops.mkdir(parents=True)
    (ops / "bad.py").write_text(
        "from ....outside import thing\nfrom infeream import workflows\n"
    )
    findings = violations(tmp_path)
    assert any("bad.py:1: relative import" in finding for finding in findings)
    assert any(
        "bad.py:2: ops -> workflows forbidden" in finding for finding in findings
    )


def test_source_scope_includes_tracked_and_nonignored_working_tree_files(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "tracked.py").write_text("from . import tracked")
    subprocess.run(["git", "add", "tracked.py"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("tracked.py\nbuild/\nignored.py\n")
    (tmp_path / "new_plugin").mkdir()
    (tmp_path / "new_plugin" / "interface.pyi").write_text("from . import interfaces")
    ops = tmp_path / "infeream" / "ops"
    ops.mkdir(parents=True)
    (ops / "ignored.py").write_text("from infeream import workflows")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "generated.py").write_text("from . import generated")
    assert {finding.split(":")[0] for finding in violations(tmp_path)} == {
        "tracked.py",
        "new_plugin/interface.pyi",
        "infeream/ops/ignored.py",
    }


def test_comfyui_package_is_checked() -> None:
    root = Path(__file__).resolve().parents[1]
    node = root / "comfyui/comfyui_infeream"
    assert root / NODE_ROOT == node
    assert node.is_dir() and not node.is_symlink()
    assert node / "__init__.py" in first_party_python_files(root)


def test_reviewed_ruff_config_bans_all_relative_imports():
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as stream:
        lint = tomllib.load(stream)["tool"]["ruff"]["lint"]
    assert "TID252" in lint["extend-select"]
    assert lint["flake8-tidy-imports"]["ban-relative-imports"] == "all"


@pytest.mark.parametrize(
    ("code", "diagnostic"),
    [
        ("import infeream", "ComfyUI node imports forbidden infeream"),
        (
            "from infeream.api import plan",
            "ComfyUI node imports forbidden infeream.api.plan",
        ),
        ("def lazy():\n    import infeream.runtime", "forbidden infeream.runtime"),
        ("import gguf", "forbidden gguf"),
        ("import comfy_kitchen", "forbidden comfy_kitchen"),
        ("from torch.cuda import memory", "forbidden torch.cuda.memory"),
        ("from .nodes import InfereamH3", "relative import"),
        (
            "from importlib import import_module as load\nload('infeream.' + 'workflows')",
            "forbidden infeream.workflows",
        ),
        (
            "import builtins as b\nb.__import__('infeream.adapters.h3')",
            "forbidden infeream.adapters.h3",
        ),
        (
            "from importlib import import_module\nimport_module('.config', __package__)",
            "relative import_module",
        ),
        (
            "from importlib import import_module\nimport_module(unknown)",
            "unresolved dynamic import",
        ),
    ],
)
def test_comfyui_node_rejects_in_process_runtime_imports(
    tmp_path: Path, code: str, diagnostic: str
) -> None:
    path = tmp_path / "comfyui/comfyui_infeream/nested/adapter.py"
    path.parent.mkdir(parents=True)
    path.write_text(code)
    assert any(
        f"{path.relative_to(tmp_path)}:{len(code.splitlines())}:" in finding
        and diagnostic in finding
        for finding in violations(tmp_path)
    )


def test_comfyui_node_can_use_host_images_and_invoke_cli(tmp_path: Path) -> None:
    path = tmp_path / "comfyui/comfyui_infeream/nodes.py"
    path.parent.mkdir(parents=True)
    path.write_text(
        "from comfyui_infeream.config import RuntimeConfig\n"
        "from torch import Tensor\nfrom PIL import Image\nimport numpy\n"
        "from subprocess import run\nrun(['infeream', '--help'], shell=False)\n"
        "from importlib import import_module\nimport_module('comfyui_infeream.process')"
    )
    assert not violations(tmp_path)


@pytest.mark.parametrize(
    "path,body,diagnostic",
    [
        (
            "workflows/h3_image/edit_worker.py",
            "import sys",
            "invalid probing compatibility alias",
        ),
        (
            "workflows/h3_image/probing/single_worker.py",
            "def _main() -> None: pass",
            "invalid private worker entry",
        ),
        (
            "workflows/h3_image/probing/auto_worker.py",
            "import infeream.cli",
            "probing -> cli forbidden",
        ),
        (
            "runtime/streaming/ring.py",
            "import infeream.runtime.weights",
            "forbidden streaming dependency",
        ),
        ("runtime/two_slot.py", "import sys", "compatibility facade"),
        (
            "workflows/h3_video/conditioning.py",
            "import infeream.workflows.h3_video.sampler",
            "forbidden video conditioning",
        ),
        (
            "cli/commands/video.py",
            "import infeream.application.contracts",
            "must use the public API",
        ),
        (
            "application/service.py",
            "def plan_video(request): pass",
            "untyped public plan_video",
        ),
        ("api/benchmark.py", "", "checkout-only module"),
        (
            "cli/router.py",
            "from infeream.cli.commands import research",
            "imports forbidden",
        ),
        ("api/__init__.py", "import comfyui_infeream", "imports forbidden"),
    ],
)
def test_runtime_boundaries(tmp_path, path, body, diagnostic):
    source = tmp_path / "infeream" / path
    source.parent.mkdir(parents=True)
    source.write_text(body)
    assert any(diagnostic in error for error in violations(tmp_path))


def test_wheel_checks_installed_paths_and_bytes(tmp_path):
    from zipfile import ZipFile

    from scripts.check_architecture import wheel_violations

    wheel = tmp_path / "bad.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("infeream/api/__init__.py", "modified")
        archive.writestr("package.data/data/share/infeream-h3/UPSTREAM.lock", "stale")
        for name in (
            "package.data/purelib/infeream/api/benchmark.py",
            "package.data/platlib/comfyui_infeream/__init__.py",
            "infeream/model.safetensors",
        ):
            archive.writestr(name, "")
    findings = "\n".join(wheel_violations(wheel))
    for problem in (
        "benchmark.py",
        "comfyui_infeream",
        "model.safetensors",
        "modified runtime file",
        "missing runtime files",
        "mismatched UPSTREAM.lock",
    ):
        assert problem in findings
