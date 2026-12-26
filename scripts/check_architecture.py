"""Check first-party absolute imports and the product dependency graph with ASTs.

Edges include imports in functions, type-only branches, literal module-loader
calls and package initializers. Arbitrary reflection, computed file paths,
native extensions and runtime modification of import machinery are outside
this AST model. A recognized module loader with an unknown target fails closed.
"""

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import tomllib
from collections import defaultdict, deque
from configparser import ConfigParser
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path, PurePosixPath
from typing import Optional
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
TOOLS = {"comfyui", "benchmarks", "research", "scripts", "tests"}
NODE_ROOT = Path("comfyui/comfyui_infeream")
NODE_PACKAGE = "comfyui_infeream"
CHECKOUT_ONLY = (
    "infeream.api.benchmark",
    "infeream.cli.commands.benchmark",
    "infeream.cli.commands.policy",
    "infeream.cli.commands.research",
    "infeream.workflows.h3_image.measured_policy",
    "infeream.adapters.h3.image_int8_convert",
    "infeream.validation",
)
CONSOLE_SCRIPTS = {"infeream": "infeream.cli:main"}
RETIRED_MODULES = {
    "infeream/__main__.py",
    "infeream/allocator_evidence.py",
    "infeream/q4.py",
    "infeream/cli/__main__.py",
    "infeream/cli/legacy.py",
    "infeream/benchmark.py",
    "infeream/stream.py",
}
# New top-level product packages and modules need an explicit contract.
ALLOWED = {
    "root": set(),
    "worker_entry": {"application", "cli"},
    "api": {"application"},
    "application": {"planning", "workflows", "probing", "adapter_metadata"},
    "cli": {"api", "application"},
    "planning": {"allocator_evidence", "graph", "quant", "adapter_metadata"},
    "workflows": {
        "adapters",
        "allocator_evidence",
        "graph",
        "module",
        "pipeline",
        "planning",
        "quant",
        "runtime",
        "adapter_metadata",
    },
    "runtime": {"allocator_evidence", "graph", "pipeline", "planning"},
    "module": set(),
    "adapters": {"module", "ops", "planning", "quant", "adapter_metadata"},
    "adapter_metadata": set(),
    "quant": {"ops"},
    "ops": set(),
    "graph": set(),
    "pipeline": {"graph"},
    "validation": {"pipeline"},
    "scheduling": {"graph"},
    "allocator_evidence": set(),
    "compat": {"module", "adapters", "quant"},
}
ALLOWED["probing"] = ALLOWED["workflows"] | {"workflows"}
# Importing either of these declarations also executes its namespace initializers.
METADATA = {
    "infeream.adapters.h3.geometry",
    "infeream.adapters.h3.reference_geometry",
    "infeream.adapters",
    "infeream.adapters.h3",
    "infeream.adapters.h3.assets",
    "infeream.adapters.h3.request_phases",
}
# Streaming shares the runtime role. Limit its internal imports to the
# dependencies needed for shard layout and Q4 stream ordering.
STREAMING_EDGES = {
    "infeream.runtime.streaming": {
        "infeream.runtime.streaming." + name
        for name in ("ring", "shards", "slots", "two_slot")
    },
    "infeream.runtime.streaming.shards": {"infeream.runtime.weights"},
    "infeream.runtime.streaming.slots": {"infeream.runtime.streaming.shards"},
    "infeream.runtime.streaming.ring": set(),
    "infeream.runtime.streaming.two_slot": {
        "infeream.runtime.cuda",
        "infeream.runtime.graph",
    },
}
STREAMING_FACADES = {
    "infeream.runtime.mixed_weights": {
        "infeream.runtime.streaming.slots": {
            "MixedWeightPrefetch",
            "WeightTransferStats",
            "TensorSchema",
            "MixedShardPlan",
            "MixedWeightArena",
            "MixedWeightSlot",
            "MixedWeightLayout",
        }
    },
    "infeream.runtime.two_slot": {
        "infeream.runtime.streaming.two_slot": {"TwoSlotBlockRunner"}
    },
}

# These public aliases must remain import-only and may expose only these names.
FACADES = {
    "infeream.module.checkpoints": {
        "infeream.adapters.checkpoints": {"load_component"}
    },
    "infeream.runtime.gguf_cuda": {"infeream.quant.gguf.cuda": {"read_packed_cuda"}},
    "infeream.runtime.gguf_weights": {"infeream.quant.gguf.weights": {"GGUFWeights"}},
    "infeream.module.denoisers.image_quantized": {
        "infeream.adapters.h3.image_weights": {
            "load_adaln_curve",
            "load_packed_layer_into",
            "load_pruned_image_block",
            "packed_image_config",
            "packed_layer_reads",
        },
        "infeream.module.denoisers.image_pruned": {
            "_CurveModulation",
            "chunked_gated_ffn",
            "chunked_modulated_attention",
            "empty_pruned_image_block",
            "interpolate_adaln_curve",
            "run_pruned_block_chunked",
            "validate_attention_query_rows",
        },
    },
}
# Apply reachability to concrete modules. E.g. runtime may use planning.cost,
# but must not reach an H3 adapter through a re-export in planning.__init__.
UNREACHABLE = {
    "runtime": {
        "adapters",
        "adapter_metadata",
        "workflows",
        "probing",
        "module",
        "cli",
        "application",
        "api",
        "compat",
    },
    "planning": {
        "adapters",
        "workflows",
        "probing",
        "runtime",
        "module",
        "ops",
        "application",
        "cli",
    },
    "quant": {
        "adapters",
        "module",
        "planning",
        "runtime",
        "workflows",
        "probing",
        "application",
        "cli",
    },
    "module": {
        "adapters",
        "adapter_metadata",
        "planning",
        "quant",
        "runtime",
        "workflows",
        "probing",
        "cli",
    },
}
HEAVY = {"torch", "triton", "safetensors", "gguf", "transformers", "diffusers"}
NODE_FORBIDDEN = (
    TOOLS
    | (HEAVY - {"torch"})
    | {"infeream", "comfy_kitchen", "tokenizers", "huggingface_hub"}
)
LOADERS = {
    "importlib.import_module",
    "__import__",
    "builtins.__import__",
    "runpy.run_module",
}
H3_IMAGE = "infeream.workflows.h3_image"
PROBING = f"{H3_IMAGE}.probing"
PROBING_ALIASES = {
    f"{H3_IMAGE}.{name}": (f"{PROBING}.{name}", entry)
    for name, entry in {
        "auto_probe": "_implementation.main()",
        "auto_worker": "_implementation.main()",
        "edit_worker": "raise SystemExit(_implementation._main())",
        "single_worker": "_implementation._main()",
    }.items()
}
WORKER = f"{PROBING}.single_worker"
WORKER_ENTRY = ast.dump(
    ast.parse(
        "def _main() -> None:\n"
        " from infeream.application.service import legacy_request\n"
        " from infeream.cli.commands.q4 import main\n"
        " main(legacy_request, _single_child=True)"
    ).body[0]
)


def _role(module: str) -> str:
    if module.split(".", 1)[0] == NODE_PACKAGE:
        return "comfyui_node"
    if module == "infeream.planning.allocator_evidence":
        return "allocator_evidence"
    if module in STREAMING_EDGES or module in STREAMING_FACADES:
        return "runtime"
    if module in FACADES:
        return "compat"
    if module in METADATA:
        return "adapter_metadata"
    if (
        module in PROBING_ALIASES
        or module == PROBING
        or module.startswith(PROBING + ".")
    ):
        return "probing"
    if "." not in module:
        return "root"
    physical = module.split(".")[1]
    if physical in {
        "root",
        "compat",
        "adapter_metadata",
        "worker_entry",
        "allocator_evidence",
        "probing",
    }:
        return f"unclassified({physical})"
    return physical


FILE_LOADERS = {
    "runpy.run_path",
    "importlib.util.spec_from_file_location",
    "importlib.machinery.SourceFileLoader",
    "importlib.machinery.SourcelessFileLoader",
}
# Only track names with an import or file-operation meaning. A may-alias set
# keeps an unrelated local rebinding from hiding a loader in another function.
TRACKED = (
    LOADERS
    | FILE_LOADERS
    | {
        "sys.modules",
        "open",
        "builtins.open",
        "torch.load",
        "torch.save",
        "getattr",
        "builtins.getattr",
    }
)
PREFIXES = {name.rpartition(".")[0] for name in TRACKED} | TRACKED


def _names(node: ast.expr, aliases: dict[str, set[str]]) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id, *aliases.get(node.id, ())}
    if isinstance(node, ast.Attribute):
        return {f"{base}.{node.attr}" for base in _names(node.value, aliases)}
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Name, ast.Attribute))
        and _names(node.func, aliases) & {"getattr", "builtins.getattr"}
        and len(node.args) >= 2
        and (attribute := _literal(node.args[1])) is not None
    ):
        return {f"{base}.{attribute}" for base in _names(node.args[0], aliases)}
    return set()


def _aliases(tree: ast.Module) -> dict[str, set[str]]:
    bindings: dict[str, set[str]] = defaultdict(set)
    assignments = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    bindings[alias.asname].add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            for alias in node.names:
                bindings[alias.asname or alias.name].add(f"{node.module}.{alias.name}")
        elif isinstance(node, ast.Assign):
            assignments.extend(
                (t.id, node.value) for t in node.targets if isinstance(t, ast.Name)
            )
        elif (
            isinstance(node, (ast.AnnAssign, ast.NamedExpr))
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            assignments.append((node.target.id, node.value))
    changed = True
    while changed:
        changed = False
        for name, value in assignments:
            additions = (_names(value, bindings) & PREFIXES) - bindings[name]
            if additions:
                bindings[name].update(additions)
                changed = True
    return bindings


def _literal(node: Optional[ast.expr]) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal(node.left), _literal(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _facade_valid(tree: ast.Module, permitted: dict[str, set[str]]) -> bool:
    public = set().union(*permitted.values())
    found = set()
    for item in tree.body:
        if isinstance(item, ast.Expr) and _literal(item.value) is not None:
            continue
        if (
            isinstance(item, ast.Assign)
            and len(item.targets) == 1
            and ast.unparse(item.targets[0]) == "__all__"
            and isinstance(item.value, (ast.List, ast.Tuple))
            and all(_literal(v) in public for v in item.value.elts)
        ):
            continue
        if (
            not isinstance(item, ast.ImportFrom)
            or item.level
            or item.module not in permitted
        ):
            return False
        for alias in item.names:
            if alias.name not in permitted[item.module] or alias.asname not in (
                None,
                alias.name,
            ):
                return False
            found.add(alias.name)
    return found == public


def _streaming_facade_valid(module: str, tree: ast.Module) -> bool:
    permitted = STREAMING_FACADES[module]
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    if module == "infeream.runtime.mixed_weights":
        # Only this mutable quarantine owner needs module identity.
        alias = ast.parse(
            "import sys\nfrom infeream.runtime.streaming import slots\n"
            'sys.modules["infeream.runtime.mixed_weights"] = slots'
        )
        actual = ast.Module(body=[*body[:2], *body[-1:]], type_ignores=[])
        if ast.dump(actual) != ast.dump(alias):
            return False
        body = body[2:-1]
    if not body or not isinstance(body[-1], ast.Assign):
        return False
    exports = body[-1].value
    if not isinstance(exports, (ast.List, ast.Tuple)) or {
        _literal(item) for item in exports.elts
    } != set().union(*permitted.values()):
        return False
    return _facade_valid(ast.Module(body=body, type_ignores=[]), permitted)


def _loader_targets(node: ast.Call, name: str, package: str) -> list[str]:
    args = {kw.arg: kw.value for kw in node.keywords}
    target = _literal(
        node.args[0] if node.args else args.get("name", args.get("mod_name"))
    )
    if target is None:
        raise ValueError("unresolved dynamic import")
    if name.endswith("__import__"):
        level = node.args[4] if len(node.args) > 4 else args.get("level")
        if level is not None:
            if (
                not isinstance(level, ast.Constant)
                or type(level.value) is not int
                or level.value < 0
            ):
                raise ValueError("unresolved dynamic import level")
            target = "." * level.value + target
        target = resolve_name(target, package)
        names = node.args[3] if len(node.args) > 3 else args.get("fromlist")
        if names is None:
            return [target]
        if not isinstance(names, (ast.Tuple, ast.List)) or any(
            _literal(v) is None for v in names.elts
        ):
            raise ValueError("unresolved dynamic import fromlist")
        return [target, *(f"{target}.{_literal(v)}" for v in names.elts)]
    if target.startswith("."):
        argument = node.args[1] if len(node.args) > 1 else args.get("package")
        base = (
            package
            if isinstance(argument, ast.Name) and argument.id == "__package__"
            else _literal(argument)
        )
        if not base:
            raise ValueError("unresolved dynamic import package")
        target = resolve_name(target, base)
    return [target]


def _targets(tree: ast.Module, package: str, module: str) -> list[tuple[int, str, str]]:
    """Return (line, owner, target), resolving common local spelling aliases."""
    aliases = _aliases(tree)
    edges = []
    owner = _role(module)
    # This historical python -m launcher runs only as its own process. Exact
    # syntax keeps imports added to worker functions subject to workflow rules.
    entry = {
        id(n)
        for item in tree.body
        if module == WORKER and ast.dump(item) == WORKER_ENTRY
        for n in ast.walk(item)
    }
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            try:
                base = resolve_name("." * node.level + (node.module or ""), package)
            except ImportError as exc:
                names = [f"!invalid relative import: {exc}"]
            else:
                names = [
                    f"{base}.{a.name}" if a.name != "*" else "!unbounded star import"
                    for a in node.names
                ]
        elif isinstance(node, ast.Subscript) and "sys.modules" in _names(
            node.value, aliases
        ):
            if (
                module == NODE_PACKAGE
                and isinstance(node.slice, ast.Name)
                and node.slice.id == "__name__"
            ):
                # ComfyUI registers this package under the installation path.
                names = [module]
            else:
                names = [_literal(node.slice) or "!unresolved module lookup"]
        elif isinstance(node, ast.Call):
            called = _names(node.func, aliases)
            if called & FILE_LOADERS:
                names.append("!untracked file-based module loading")
            for loader in called & LOADERS:
                try:
                    names.extend(_loader_targets(node, loader, package))
                except (ValueError, ImportError) as exc:
                    names.append(f"!{exc}")
            if owner in {"ops", "module"} and (
                called & {"open", "builtins.open", "torch.load", "torch.save"}
                or isinstance(node.func, ast.Attribute)
                and node.func.attr == "open"
            ):
                names.append("!file access inside " + owner)
        for target in names:
            edges.append(
                (
                    getattr(node, "lineno", 1),
                    "worker_entry" if id(node) in entry else owner,
                    target,
                )
            )
    return edges


def _probing_alias_valid(tree: ast.Module, target: str, entry: Optional[str]) -> bool:
    # The registered alias must share the canonical module's globals, including
    # when callers replace a binding through the legacy path.
    source = f"import sys\nimport {target} as _implementation\n"
    if entry:
        source += (
            f"from {PROBING} import _allow_legacy_runpy\n"
            f'if __name__ == "__main__":\n    {entry}\n'
            "else:\n    _allow_legacy_runpy(_implementation, __name__)\n    "
        )
    expected = ast.parse(source + "sys.modules[__name__] = _implementation")
    items = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    return ast.dump(ast.Module(body=items, type_ignores=[])) == ast.dump(expected)


def _reachable(
    source: str, graph: dict[str, set[str]], forbidden: set[str]
) -> Optional[str]:
    pending = deque([(source, source)])
    seen = {source}
    while pending:
        node, route = pending.popleft()
        for nxt in sorted(graph.get(node, ())):
            if nxt in seen:
                continue
            through = route + " -> " + nxt
            if _role(nxt) in forbidden:
                return through
            seen.add(nxt)
            pending.append((nxt, through))
    return None


def first_party_python_files(root: Path) -> list[Path]:
    """Discover Python sources and stubs, including new files in future packages."""
    if (root / ".git").exists():
        paths = subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                "*.py",
                "*.pyi",
            ],
            cwd=root,
        )
        candidates = {root / os.fsdecode(name) for name in paths.split(b"\0") if name}
        # Wheel discovery can include ignored modules under the product package.
        # Preserve the dependency check for every product source on disk.
        candidates.update((root / "infeream").rglob("*.py"))
        candidates.update((root / NODE_ROOT).rglob("*.py"))
        return sorted(path for path in candidates if path.is_file())
    return sorted(
        path
        for path in root.rglob("*")
        if path.suffix in {".py", ".pyi"} and path.is_file()
    )


def _relative_imports(tree: ast.Module) -> list[tuple[int, str]]:
    """Inspect executable syntax in all scopes, including literal dynamic imports."""
    aliases = _aliases(tree)
    findings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            findings.append(
                (node.lineno, "relative import; use an absolute module name")
            )
        elif isinstance(node, ast.Call):
            called = _names(node.func, aliases)
            keywords = {kw.arg: kw.value for kw in node.keywords}
            if "importlib.import_module" in called:
                target = _literal(node.args[0] if node.args else keywords.get("name"))
                if target is not None and target.startswith("."):
                    findings.append((node.lineno, "relative import_module target"))
            if called & {"__import__", "builtins.__import__"}:
                level = node.args[4] if len(node.args) > 4 else keywords.get("level")
                if level is not None and not (
                    isinstance(level, ast.Constant)
                    and type(level.value) is int
                    and level.value == 0
                ):
                    findings.append(
                        (
                            node.lineno,
                            "__import__ requires an absolute import level of zero",
                        )
                    )
    return findings


def _checkout_only(name: str) -> bool:
    return any(
        name == prefix or name.startswith(prefix + ".") for prefix in CHECKOUT_ONLY
    )


def violations(root: Path) -> list[str]:
    modules = {}
    errors = []
    for path in first_party_python_files(root):
        rel = path.relative_to(root)
        try:
            tree = ast.parse(path.read_bytes(), filename=str(rel))
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno}: invalid Python syntax: {exc.msg}")
            continue
        errors.extend(
            f"{rel}:{line}: {issue}" for line, issue in _relative_imports(tree)
        )
        if rel.is_relative_to(NODE_ROOT):
            parts = rel.relative_to(NODE_ROOT).with_suffix("").parts
            package = ".".join((NODE_PACKAGE, *parts[:-1]))
            module = package if parts[-1] == "__init__" else f"{package}.{parts[-1]}"
            for line, _, target in _targets(tree, package, module):
                if target.startswith("!"):
                    errors.append(f"{rel}:{line}: {target[1:]}")
                elif (
                    target.split(".")[0] in NODE_FORBIDDEN
                    or target == "torch.cuda"
                    or target.startswith("torch.cuda.")
                ):
                    errors.append(
                        f"{rel}:{line}: ComfyUI node imports forbidden {target}"
                    )
        if rel.parts[0] == "infeream" and path.suffix == ".py":
            parts = rel.with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            modules[module] = (path, tree)
    graph: dict[str, set[str]] = defaultdict(set)
    layers: dict[str, set[str]] = defaultdict(set)
    for module, (path, tree) in modules.items():
        rel = path.relative_to(root)
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        owner = _role(module)
        if _checkout_only(module):
            errors.append(f"{rel}: checkout-only module")
        if (
            module == WORKER
            and sum(ast.dump(node) == WORKER_ENTRY for node in tree.body) != 1
        ):
            errors.append(f"{rel}: invalid private worker entry")
        if owner not in ALLOWED:
            errors.append(f"{rel}: unclassified production package {owner}")
            continue
        if (module in FACADES and not _facade_valid(tree, FACADES[module])) or (
            module in STREAMING_FACADES and not _streaming_facade_valid(module, tree)
        ):
            errors.append(
                f"{rel}: compatibility facade must re-export its exact public names"
            )
        for node in tree.body:
            if (
                isinstance(node, ast.FunctionDef)
                and not node.name.startswith("_")
                and (
                    owner in {"api", "ops"}
                    or node.name
                    in {"execute", "plan", "execute_video", "plan_video", "load_config"}
                )
            ):
                params = [
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                ]
                if any(p.annotation is None for p in params) or node.returns is None:
                    errors.append(
                        f"{rel}:{node.lineno}: untyped public {node.name} signature"
                    )
        try:
            if module in PROBING_ALIASES:
                target, entry = PROBING_ALIASES[module]
                if not _probing_alias_valid(tree, target, entry):
                    errors.append(f"{rel}: invalid probing compatibility alias")
                    continue
                imports = [(1, owner, target)]
            else:
                imports = _targets(tree, package, module)
        except ImportError as exc:
            errors.append(f"{rel}: invalid relative import: {exc}")
            continue
        for line, source, target in imports:
            where = f"{rel}:{line}"
            top = target.split(".")[0]
            if target.startswith("!"):
                errors.append(f"{where}: {target[1:]}")
            elif (
                top in TOOLS
                or top == NODE_PACKAGE
                or _checkout_only(target)
                or (source in {"cli", "planning", "adapter_metadata"} and top in HEAVY)
                or (source in {"ops", "module"} and top in {"gguf", "safetensors"})
                or (source == "ops" and top == "pathlib")
            ):
                errors.append(f"{where}: {source} imports forbidden {target}")
            elif top == "infeream":
                parts = target.split(".")
                ancestors = [".".join(parts[:i]) for i in range(1, len(parts) + 1)]
                imported = [s for s in ancestors if s in modules]
                # Unresolved target packages are still checked in partial source trees.
                dep = (
                    imported[-1]
                    if imported and (len(parts) == 1 or imported[-1] != "infeream")
                    else ".".join(parts[:2])
                )
                dest = _role(target) if _role(target) == "probing" else _role(dep)
                if module in STREAMING_EDGES and dep not in STREAMING_EDGES[module]:
                    errors.append(f"{where}: forbidden streaming dependency {target}")
                if (
                    module == "infeream.workflows.h3_video.conditioning"
                    and dest == "workflows"
                    and dep
                    not in {f"{H3_IMAGE}.text", "infeream.workflows.h3_video.codec"}
                ):
                    errors.append(
                        f"{where}: forbidden video conditioning dependency {target}"
                    )
                if module == "infeream.cli.commands.video" and dest not in {
                    "root",
                    "cli",
                    "api",
                }:
                    errors.append(
                        f"{where}: video command must use the public API ({target})"
                    )
                if module == "infeream.cli.router" and dest not in {"root", "cli"}:
                    errors.append(
                        f"{where}: forbidden router dependency {target}; delegate to a command module"
                    )
                if (
                    source == "cli"
                    and module != "infeream.cli.commands.q4"
                    and target.startswith("infeream.application.service")
                ):
                    errors.append(
                        f"{where}: forbidden application service dependency {target}; use the public API"
                    )
                if source != dest and dest != "root":
                    layers[source].add(dest)
                    session_export = (
                        module == "infeream.api"
                        and target
                        == "infeream.workflows.h3_image.session.Q4ImageSession"
                    )
                    if dest not in ALLOWED[source] and not session_export:
                        errors.append(
                            f"{where}: {source} -> {dest} forbidden ({target})"
                        )
                if source == owner:
                    graph[module].update(imported)
                    graph[module].add(dep)
    try:
        TopologicalSorter(layers).prepare()
    except CycleError as exc:
        errors.append("architectural cycle: " + " -> ".join(exc.args[1]))
    for module in modules:
        forbidden = UNREACHABLE.get(_role(module))
        if forbidden and (route := _reachable(module, graph, forbidden)):
            errors.append(f"forbidden transitive dependency: {route}")
    return sorted(set(errors))


def cli_violations(root: Path) -> list[str]:
    with (root / "pyproject.toml").open("rb") as config:
        project = tomllib.load(config)["project"]
    errors = []
    if project.get("scripts") != CONSOLE_SCRIPTS or project.get("gui-scripts"):
        errors.append("pyproject.toml: expected only infeream = infeream.cli:main")
    for path in sorted(RETIRED_MODULES):
        if (root / path).exists():
            errors.append(f"{path}: retired product module")
    return errors


def wheel_violations(wheel: Path) -> list[str]:
    lock_bytes = (ROOT / "UPSTREAM.lock").read_bytes()
    lock = json.loads(lock_bytes)
    expected = lock["files"] | lock["deviations"] | lock["additions"]
    with ZipFile(wheel) as archive:
        paths = archive.namelist()
        metadata = set()
        errors = []
        seen = set()
        locks = 0
        for path in sorted(paths):
            if path.endswith("/"):
                continue
            parts = PurePosixPath(path).parts
            if parts[0].endswith(".dist-info"):
                metadata.add(parts[0])
                continue
            if len(parts) > 2 and parts[0].endswith(".data"):
                if parts[1:] == ("data", "share", "infeream-h3", "UPSTREAM.lock"):
                    locks += 1
                    if archive.read(path) != lock_bytes:
                        errors.append(f"{wheel.name}: mismatched UPSTREAM.lock")
                    continue
                if parts[1] == "scripts":
                    errors.append(f"{wheel.name}: extra executable {path}")
                if parts[1] in {"purelib", "platlib"}:
                    parts = parts[2:]
            installed = "/".join(parts)
            if (
                installed not in expected
                or installed in RETIRED_MODULES
                or _checkout_only(installed.removesuffix(".py").replace("/", "."))
            ):
                errors.append(f"{wheel.name}: unexpected wheel file {path}")
            elif (
                installed in seen
                or hashlib.sha256(archive.read(path)).hexdigest() != expected[installed]
            ):
                errors.append(
                    f"{wheel.name}: duplicate or modified runtime file {path}"
                )
            seen.add(installed)
        if missing := expected.keys() - seen:
            errors.append(f"{wheel.name}: missing runtime files {sorted(missing)}")
        if locks != 1:
            errors.append(f"{wheel.name}: expected one installed UPSTREAM.lock")
        if len(metadata) != 1:
            return [*errors, f"{wheel.name}: expected one .dist-info directory"]
        entries = f"{metadata.pop()}/entry_points.txt"
        groups = ConfigParser(interpolation=None)
        groups.optionxform = lambda optionstr: optionstr
        if entries in paths:
            groups.read_string(archive.read(entries).decode())
        if (
            "console_scripts" not in groups
            or dict(groups["console_scripts"]) != CONSOLE_SCRIPTS
            or groups.has_section("gui_scripts")
        ):
            errors.append(f"{wheel.name}: expected only infeream = infeream.cli:main")
        return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="Also inspect the built wheel")
    args = parser.parse_args()
    findings = violations(ROOT) + cli_violations(ROOT)
    if args.wheel:
        findings.extend(wheel_violations(args.wheel))
    print("\n".join(findings) if findings else "Product architecture checks passed.")
    sys.exit(bool(findings))
