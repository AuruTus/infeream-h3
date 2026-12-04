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
    paths = {p: (PROJECT / p).read_bytes() for p in lock["files"]}
    assert set(sync.closure(paths)) == set(paths)
    assert lock["roots"] == list(sync.ROOTS)


@pytest.mark.parametrize("kind", ["edited", "added", "removed", "patch"])
def test_reject_local_runtime_drift(tmp_path: Path, kind: str) -> None:
    module = tmp_path / "infeream/__init__.py"
    module.parent.mkdir()
    module.write_bytes(b"")
    lock = {
        "files": {"infeream/__init__.py": sync.digest(b"")},
        "patched_files": {},
        "patches": {},
    }
    if kind == "added":
        module.with_name("other.py").touch()
    elif kind == "removed":
        module.unlink()
    elif kind == "edited":
        module.write_text("changed")
    else:
        (tmp_path / "patches").mkdir()
        (tmp_path / "patches/unknown.patch").touch()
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
    lock, files = sync.snapshot(source, pin, tmp_path)
    assert sorted(files) == [
        "infeream/__init__.py",
        "infeream/cli.py",
        "infeream/model.py",
        "infeream/worker.py",
    ]
    assert files["infeream/model.py"] == b"version = 1\n"
    assert lock["commit"] == pin
    with pytest.raises(ValueError, match="full upstream commit"):
        sync.snapshot(source, "HEAD", tmp_path)

    # Export uses only the lock, patches and upstream commit in an otherwise empty product tree.
    product = tmp_path / "product"
    product.mkdir()
    (product / "patches").mkdir()
    patch = product / "patches/test.patch"
    patch.write_text(
        "--- a/infeream/model.py\n+++ b/infeream/model.py\n@@ -1 +1 @@\n-version = 1\n+version = 3\n"
    )
    lock, files = sync.snapshot(source, pin, product)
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
    assert (exported / "infeream/model.py").read_bytes() == b"version = 3\n"
    assert not (exported / "infeream/unrelated.py").exists()
    # Incorrect provenance hashes are detected even when installed bytes are correct.
    lock["files"]["infeream/model.py"] = lock["patched_files"]["infeream/model.py"]
    (product / "UPSTREAM.lock").write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="do not reproduce"):
        sync.main()
