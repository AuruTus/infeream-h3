"""Check architectural imports without executing product code.

Edges include imports in functions, type-only branches, literal module-loader
calls and package initializers. Arbitrary reflection, computed file paths,
native extensions and runtime modification of import machinery are outside
this AST model. A recognized module loader with an unknown target fails closed.
"""

import ast
import sys
from collections import defaultdict, deque
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
TOOLS = {"benchmarks", "research", "scripts", "tests"}
# New top-level product packages and modules need an explicit contract.
ALLOWED = {
    "root": set(),
    "__main__": {"cli", "q4"},
    "api": {"application"},
    "application": {"planning", "workflows", "adapter_metadata"},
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
    "benchmark": {"module", "planning", "runtime", "workflows"},
    "graph": set(),
    "pipeline": {"graph"},
    "validation": {"pipeline"},
    "scheduling": {"graph"},
    "allocator_evidence": set(),
    "q4": {"application", "cli", "workflows"},
    "stream": {"module", "runtime", "workflows"},
    "compat": {"module", "adapters", "quant"},
}
# Importing either of these declarations also executes its namespace initializers.
METADATA = {
    "infeream.adapters",
    "infeream.adapters.h3",
    "infeream.adapters.h3.assets",
    "infeream.adapters.h3.request_phases",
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
        "module",
        "cli",
        "application",
        "api",
        "benchmark",
        "q4",
        "compat",
    },
    "planning": {
        "adapters",
        "workflows",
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
        "cli",
    },
}
HEAVY = {"torch", "triton", "safetensors", "gguf", "transformers", "diffusers"}
LOADERS = {
    "importlib.import_module",
    "__import__",
    "builtins.__import__",
    "runpy.run_module",
}
WORKER = "infeream.workflows.h3_image.single_worker"
WORKER_ENTRY = ast.dump(
    ast.parse(
        'if __name__ == "__main__":\n from infeream.q4 import main\n main(_single_child=True)'
    ).body[0]
)


def _role(module: str) -> str:
    if module in FACADES:
        return "compat"
    if module in METADATA:
        return "adapter_metadata"
    if "." not in module:
        return "root"
    physical = module.split(".")[1]
    if physical in {"root", "compat", "adapter_metadata"}:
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
            base = resolve_name("." * node.level + (node.module or ""), package)
            names = [
                f"{base}.{a.name}" if a.name != "*" else "!unbounded star import"
                for a in node.names
            ]
        elif isinstance(node, ast.Subscript) and "sys.modules" in _names(
            node.value, aliases
        ):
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
                    "__main__" if id(node) in entry else owner,
                    target,
                )
            )
    return edges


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


def violations(root: Path) -> list[str]:
    modules = {}
    for path in sorted((root / "infeream").rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        modules[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    errors = []
    # The community adapter translates product flags; only the API executes requests.
    adapter = root / "infeream_h3" / "cli.py"
    tree = ast.parse(adapter.read_bytes())
    for line, _, target in _targets(tree, "infeream_h3", "infeream_h3.cli"):
        if target.startswith("infeream.") and not (
            target == "infeream.api"
            or target.startswith(
                ("infeream.api.", "infeream.workflows.h3_image.edit_policy.")
            )
            or target == "infeream.workflows.h3_image.edit_policy"
        ):
            errors.append(
                f"{adapter.name}:{line}: community CLI bypasses application API: {target}"
            )
    graph: dict[str, set[str]] = defaultdict(set)
    layers: dict[str, set[str]] = defaultdict(set)
    for module, path in modules.items():
        rel = path.relative_to(root)
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        owner = _role(module)
        if owner not in ALLOWED:
            errors.append(f"{rel}: unclassified production package {owner}")
            continue
        tree = ast.parse(path.read_text(), filename=str(rel))
        if module in FACADES and not _facade_valid(tree, FACADES[module]):
            errors.append(
                f"{rel}: compatibility facade must re-export its exact public names"
            )
        for node in tree.body:
            if (
                isinstance(node, ast.FunctionDef)
                and not node.name.startswith("_")
                and (
                    owner in {"api", "ops"}
                    or node.name in {"execute", "plan", "load_config"}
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
                dest = _role(dep)
                if source != dest and dest != "root":
                    layers[source].add(dest)
                    if dest not in ALLOWED[source]:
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


if __name__ == "__main__":
    findings = violations(ROOT)
    print("\n".join(findings) if findings else "Product import boundaries passed.")
    sys.exit(bool(findings))
