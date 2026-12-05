"""First-party import rules and product-layer enforcement."""

import subprocess
import tomllib
from pathlib import Path

import pytest

from scripts.check_architecture import violations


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


def test_reviewed_ruff_config_bans_all_relative_imports():
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as stream:
        lint = tomllib.load(stream)["tool"]["ruff"]["lint"]
    assert "TID252" in lint["extend-select"]
    assert lint["flake8-tidy-imports"]["ban-relative-imports"] == "all"
