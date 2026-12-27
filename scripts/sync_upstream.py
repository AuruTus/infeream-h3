"""Verify or reproduce the community runtime from a reviewed upstream Git commit."""

import argparse
import ast
import hashlib
import json
import re
import subprocess
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Entry points reachable externally, including python -m and the isolated edit worker.
ROOTS = (
    "infeream.api",
    "infeream.cli",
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
        # The upstream joint scheduler is only used for video ablations.
        if name == "infeream.workflows.h3_video.scheduler":
            raise ValueError(f"Checkout-only runtime dependency: {name}")
        if set(name.split(".")) & {
            "research",
            "benchmarks",
            "benchmark",
            "policy",
            "measured_policy",
            "validation",
            "image_int8_convert",
        }:
            raise ValueError(f"Checkout-only runtime dependency: {name}")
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


def release_sources(root: Path, lock: dict) -> dict[str, bytes]:
    """Read only the reviewed community sources needed to reproduce this release."""
    if not lock["deviations"].keys() <= lock["files"].keys() or (
        lock["additions"].keys() & lock["files"].keys()
    ):
        raise ValueError("Invalid ownership in upstream lock")
    sources = {}
    for path, checksum in (lock["deviations"] | lock["additions"]).items():
        target = root / path
        if not target.is_relative_to(root / "infeream") or target.resolve() != target:
            raise ValueError(f"Invalid release path: {path}")
        if not target.is_file() or digest(data := target.read_bytes()) != checksum:
            raise ValueError(f"Local release-source drift: {path}")
        sources[path] = data
    return sources


def snapshot(
    source: Path, commit: str, root: Path, old: dict
) -> tuple[dict, dict[str, bytes]]:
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
    release = release_sources(root, old)
    for path in old["deviations"]:
        if path not in original or digest(original[path]) != old["files"][path]:
            raise ValueError(
                f"Upstream changed the base of a release deviation; reconcile {path}"
            )
    if collisions := old["additions"].keys() & original.keys():
        raise ValueError(f"Upstream now owns a release addition: {sorted(collisions)}")
    materialized = original | release
    selected = {p: materialized[p] for p in closure(materialized)}
    if unreachable := release.keys() - selected.keys():
        raise ValueError(
            f"Review release files outside the new dependency closure: {sorted(unreachable)}"
        )
    lock = {
        "repository": "AuruTus/infeream",
        "commit": commit,
        "roots": list(ROOTS),
        "files": {p: digest(original[p]) for p in selected if p in original},
        "deviations": old["deviations"],
        "additions": old["additions"],
    }
    return lock, selected


def verify_local(root: Path, lock: dict) -> None:
    release_sources(root, lock)
    expected = lock["files"] | lock["deviations"] | lock["additions"]
    paths = {p.relative_to(root).as_posix() for p in (root / "infeream").rglob("*.py")}
    if paths != expected.keys():
        raise ValueError(
            f"Unexpected or missing runtime files: {sorted(paths ^ expected.keys())}"
        )
    sources = {}
    for p, checksum in expected.items():
        target = root / p
        if (
            target.resolve() != target
            or digest(data := target.read_bytes()) != checksum
        ):
            raise ValueError(f"Local upstream-source drift: {p}")
        sources[p] = data
    if lock["roots"] != list(ROOTS):
        raise ValueError("Unexpected community runtime roots")
    if extra := paths - set(closure(sources)):
        raise ValueError(f"Unreachable runtime files: {sorted(extra)}")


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
        verify_local(ROOT, old)
    if updating and (not args.source or not args.commit):
        parser.error("sync requires --source and --commit")
    if not updating and args.commit:
        parser.error("check uses the commit already in UPSTREAM.lock")
    if args.source:
        new, sources = snapshot(args.source, args.commit or old["commit"], ROOT, old)
        if updating:
            write_sources(ROOT, sources)
            for path in old["files"].keys() - sources.keys():
                (ROOT / path).unlink()
            lock_path.write_text(json.dumps(new, indent=2) + "\n")
            verify_local(ROOT, new)
            old = new
        elif new != old:
            raise ValueError(
                "Pinned Git tree and release sources do not reproduce UPSTREAM.lock"
            )
        elif args.action == "export":
            # A new directory ensures existing or locally modified files are never replaced.
            args.output.mkdir()
            write_sources(args.output.resolve(), sources)
    print(
        f"Verified {len(old['files'])} upstream modules ({len(old['deviations'])} deviations) and {len(old['additions'])} local additions at {old['commit']}"
    )


if __name__ == "__main__":
    main()
