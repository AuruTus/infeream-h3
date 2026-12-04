"""Verify or reproduce the community runtime from a reviewed upstream Git commit."""

import argparse
import ast
import hashlib
import json
import re
import subprocess
from importlib.util import resolve_name
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
# Entry points reachable externally, including python -m and the isolated edit worker.
ROOTS = (
    "infeream.api",
    "infeream.__main__",
    "infeream.cli.__main__",
    "infeream.q4",
    "infeream.pipeline",
    "infeream.scheduling",
    "infeream.workflows.h3_image.edit_worker",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def module_name(path: str) -> str:
    return path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def closure(files: dict[str, bytes]) -> list[str]:
    """Include parent initializers, relative and lazy imports, and literal worker targets."""
    modules = {module_name(path): path for path in files}
    pending = list(ROOTS)
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        if name not in modules:
            raise ValueError(f"Missing internal dependency: {name}")
        seen.add(name)
        path = modules[name]
        parent = name.rpartition(".")[0]
        package = name if path.endswith("/__init__.py") else parent
        dependencies = [parent]
        for node in ast.walk(ast.parse(files[path], filename=path)):
            if isinstance(node, ast.Import):
                dependencies.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                dependencies.append(base)
                dependencies.extend(
                    base + "." + a.name
                    for a in node.names
                    if base + "." + a.name in modules
                )
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in modules
            ):
                dependencies.append(node.value)
        pending.extend(
            n for n in dependencies if n == "infeream" or n.startswith("infeream.")
        )
    return sorted(modules[n] for n in seen)


def git(source: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(source), *args])


def snapshot(source: Path, commit: str, root: Path) -> tuple[dict, dict[str, bytes]]:
    if (
        not re.fullmatch("[0-9a-f]{40}", commit)
        or git(source, "cat-file", "-t", commit).strip() != b"commit"
    ):
        raise ValueError("Supply the full upstream commit SHA")
    paths = (
        git(source, "ls-tree", "-r", "--name-only", commit, "--", "infeream")
        .decode()
        .splitlines()
    )
    original = {
        p: git(source, "show", f"{commit}:{p}") for p in paths if p.endswith(".py")
    }
    patches = sorted((root / "patches").glob("*.patch"))
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for p, data in original.items():
            target = stage / p
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        for patch in patches:
            subprocess.run(
                ["git", "apply", "--whitespace=error", str(patch.resolve())],
                cwd=stage,
                check=True,
            )
        if {
            p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()
        } != original.keys():
            raise ValueError("Keep local additions outside upstream-owned files")
        materialized = {p: (stage / p).read_bytes() for p in original}
    selected = {p: materialized[p] for p in closure(materialized)}
    if any(materialized[p] != original[p] for p in original.keys() - selected.keys()):
        raise ValueError("Patch modifies source outside the H3 dependency closure")
    lock = {
        "repository": "AuruTus/infeream",
        "commit": commit,
        "roots": list(ROOTS),
        "patches": {
            p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in patches
        },
        "files": {p: digest(original[p]) for p in selected},
        "patched_files": {
            p: digest(data) for p, data in selected.items() if data != original[p]
        },
    }
    return lock, selected


def verify_local(root: Path, lock: dict, *, check_patches: bool = True) -> None:
    expected = lock["files"] | lock["patched_files"]
    paths = {p.relative_to(root).as_posix() for p in (root / "infeream").rglob("*.py")}
    if paths != expected.keys():
        raise ValueError(
            f"Unexpected or missing runtime files: {sorted(paths ^ expected.keys())}"
        )
    for p, checksum in expected.items():
        target = root / p
        if target.resolve() != target or digest(target.read_bytes()) != checksum:
            raise ValueError(f"Local upstream-source drift: {p}")
    if check_patches:
        actual = {
            p.relative_to(root).as_posix(): digest(p.read_bytes())
            for p in (root / "patches").glob("*.patch")
        }
        if actual != lock["patches"]:
            raise ValueError("Local patch set differs from UPSTREAM.lock")


def write_sources(destination: Path, sources: dict[str, bytes]) -> None:
    for path, data in sources.items():
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() != target:
            raise ValueError(f"Refusing symlink in snapshot path: {target}")
        target.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "sync", "export"))
    parser.add_argument("--source", type=Path, help="local upstream Git repository")
    parser.add_argument("--commit", help="full upstream commit for synchronization")
    parser.add_argument(
        "--output", type=Path, help="new directory for a clean-room export"
    )
    args = parser.parse_args()
    lock_path = ROOT / "UPSTREAM.lock"
    old = json.loads(lock_path.read_text())
    updating = args.action == "sync"
    if args.action == "export":
        if not args.source or not args.output or args.commit:
            parser.error(
                "export requires --source and --output and uses the locked commit"
            )
    else:
        if args.output:
            parser.error("--output applies only to export")
        verify_local(ROOT, old, check_patches=not updating)
    if updating and (not args.source or not args.commit):
        parser.error("sync requires --source and --commit")
    if not updating and args.commit:
        parser.error("check uses the commit already in UPSTREAM.lock")
    if args.source:
        new, sources = snapshot(args.source, args.commit or old["commit"], ROOT)
        if updating:
            write_sources(ROOT, sources)
            for path in old["files"].keys() - sources.keys():
                (ROOT / path).unlink()
            lock_path.write_text(json.dumps(new, indent=2) + "\n")
            verify_local(ROOT, new)
            old = new
        elif new != old:
            raise ValueError(
                "Pinned Git tree and patch set do not reproduce UPSTREAM.lock"
            )
        elif args.action == "export":
            # A new directory ensures existing or locally modified files are never replaced.
            args.output.mkdir()
            write_sources(args.output.resolve(), sources)
    print(f"Verified {len(old['files'])} runtime modules from {old['commit']}")


if __name__ == "__main__":
    main()
