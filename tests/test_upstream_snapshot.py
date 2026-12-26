"""Offline drift checks and an independent pinned-Git replay using a small fixture."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "sync_upstream", PROJECT / "scripts/sync_upstream.py"
)
assert spec and spec.loader
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


def test_runtime_matches_lock() -> None:
    lock = json.loads((PROJECT / "UPSTREAM.lock").read_text())
    sync.verify_local(PROJECT, lock)
    paths = {p: (PROJECT / p).read_bytes() for p in lock["files"] | lock["additions"]}
    assert set(sync.closure(paths)) == set(paths)
    assert lock["roots"] == list(sync.ROOTS)


@pytest.mark.parametrize("kind", ["edited", "added", "removed"])
def test_reject_local_runtime_drift(tmp_path: Path, kind: str) -> None:
    module = tmp_path / "infeream/__init__.py"
    module.parent.mkdir()
    module.write_bytes(b"")
    lock = {
        "files": {"infeream/__init__.py": sync.digest(b"")},
        "deviations": {},
        "additions": {},
    }
    if kind == "added":
        module.with_name("other.py").touch()
    elif kind == "removed":
        module.unlink()
    elif kind == "edited":
        module.write_text("changed")
    with pytest.raises(ValueError):
        sync.verify_local(tmp_path, lock)


def test_pin_uses_committed_bytes_and_dependency_closure(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "upstream"
    package = source / "infeream"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "cli.py").write_text('from . import model\nworker = "infeream.worker"\n')
    for name in ("model", "worker", "unrelated"):
        (package / f"{name}.py").write_text("version = 1\n")

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(source), *args], text=True
        ).strip()

    git("init", "--quiet")
    git("add", "infeream")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-qm",
        "fixture",
    )
    pin = git("rev-parse", "HEAD")
    (package / "model.py").write_text("version = 2\n")
    monkeypatch.setattr(sync, "ROOTS", ("infeream.cli",))
    empty = {"files": {}, "deviations": {}, "additions": {}}
    lock, files = sync.snapshot(source, pin, tmp_path, empty)
    assert sorted(files) == [
        "infeream/__init__.py",
        "infeream/cli.py",
        "infeream/model.py",
        "infeream/worker.py",
    ]
    assert files["infeream/model.py"] == b"version = 1\n"
    assert lock["commit"] == pin
    with pytest.raises(ValueError, match="full upstream commit"):
        sync.snapshot(source, "HEAD", tmp_path, empty)

    # Export reads reviewed release files directly and gets every other module from Git.
    product = tmp_path / "product"
    package = product / "infeream"
    package.mkdir(parents=True)
    model = package / "model.py"
    model.write_text("from . import extension\nversion = 3\n")
    extension = package / "extension.py"
    extension.write_text("version = 7\n")
    lock["deviations"]["infeream/model.py"] = sync.digest(model.read_bytes())
    lock["additions"]["infeream/extension.py"] = sync.digest(extension.read_bytes())
    lock, files = sync.snapshot(source, pin, product, lock)
    (product / "UPSTREAM.lock").write_text(json.dumps(lock))
    exported = tmp_path / "rebuilt"
    monkeypatch.setattr(sync, "ROOT", product)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sync_upstream.py",
            "export",
            "--source",
            str(source),
            "--output",
            str(exported),
        ],
    )
    sync.main()
    assert (exported / "infeream/model.py").read_bytes() == model.read_bytes()
    assert (exported / "infeream/extension.py").read_bytes() == extension.read_bytes()
    assert not (exported / "infeream/unrelated.py").exists()
    # All overlays are retained if upstream changes a file under local ownership.
    git("add", "infeream/model.py")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-qm",
        "change base",
    )
    with pytest.raises(ValueError, match="reconcile infeream/model.py"):
        sync.snapshot(source, git("rev-parse", "HEAD"), product, lock)
    (source / "infeream/model.py").write_text("version = 1\n")
    (source / "infeream/extension.py").touch()
    git("add", "infeream")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-qm",
        "add colliding path",
    )
    with pytest.raises(ValueError, match="owns a release addition"):
        sync.snapshot(source, git("rev-parse", "HEAD"), product, lock)
    model.write_text("local change\n")
    with pytest.raises(ValueError, match="Local release-source drift"):
        sync.main()
    assert model.read_text() == "local change\n"


@pytest.mark.parametrize(
    "target",
    [
        "infeream.cli.commands.research",
        "infeream.workflows.h3_video.scheduler",
        "infeream.api.benchmark",
        "infeream.workflows.h3_image.measured_policy",
        "infeream.adapters.h3.image_int8_convert",
    ],
)
def test_checkout_only_import_aborts_snapshot(monkeypatch, target):
    monkeypatch.setattr(sync, "ROOTS", ("infeream.cli",))
    with pytest.raises(ValueError, match="Checkout-only"):
        sync.closure({"infeream/cli.py": f"import {target}".encode()})


def test_reject_unreachable_locked_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "ROOTS", ("infeream",))
    files = {"infeream/__init__.py": b"", "infeream/unused.py": b""}
    sync.write_sources(tmp_path, files)
    with pytest.raises(ValueError, match="Unreachable"):
        sync.verify_local(
            tmp_path,
            {
                "roots": list(sync.ROOTS),
                "files": {p: sync.digest(b) for p, b in files.items()},
                "deviations": {},
                "additions": {},
            },
        )


def test_community_ownership_and_runtime_entrypoints() -> None:
    lock = json.loads((PROJECT / "UPSTREAM.lock").read_text())
    assert not lock["additions"]
    assert set(lock["deviations"]) == {
        "infeream/cli/router.py",
        "infeream/workflows/h3_image/probing/recommended.py",
        "infeream/application/contracts.py",
        "infeream/application/service.py",
        "infeream/workflows/h3_video/request.py",
        "infeream/workflows/h3_video/sampler.py",
        "infeream/cli/commands/request.py",
        "infeream/cli/commands/video.py",
        "infeream/application/inspection.py",
        "infeream/cli/commands/inspect.py",
        "infeream/cli/commands/capabilities.py",
    }
    assert all(
        lock["files"][path] != digest for path, digest in lock["deviations"].items()
    )
    assert {
        "infeream/application/service.py",
        "infeream/cli/commands/request.py",
        "infeream/workflows/h3_image/request.py",
        "infeream/workflows/h3_image/session.py",
        "infeream/workflows/h3_image/edit_decoder.py",
        "infeream/workflows/h3_image/bf16_request.py",
        "infeream/workflows/h3_video/audio.py",
        "infeream/runtime/streaming/ring.py",
        *(
            f"infeream/workflows/h3_image/{name}.py"
            for name in ("auto_probe", "auto_worker", "edit_worker", "single_worker")
        ),
    } <= lock["files"].keys()
