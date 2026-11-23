"""Digest of the explainer source (E01).

The explainer is not only `mlops_factory/explain/`: its numbers also come from the factory modules it
imports (`evaluation/bootstrap.py` draws every resample and permutation, `evaluation/metrics.py` computes
the metric, `canonical.py` the digests, `serving/loader.py` and `interfaces/predictor.py` load the
candidate, ...). `explainer_files()` therefore starts from every module of `mlops_factory.explain` and
follows its `import` / `from ... import` statements (anywhere in the module, function-level imports
included) transitively through `mlops_factory`, with the parent packages' `__init__.py`. Excluded:

- `mlops_factory.cases.*`: the agent-side case adapters, identified by the candidate digest (their code
  is reached only through the Predictor that `serving.loader` returns, never imported statically);
- third-party packages (numpy, scipy, pandas, ...): pinned by `uv.lock`, whose digest the candidate records.

An imported `mlops_factory` module whose file cannot be found is an error, never skipped, so a new
import cannot leave code silently uncovered. Imports made from strings at run time (`importlib`) are not
seen; the explainer has none (checked by its tests).

`explainer_digest()` is the SHA-256 of canonical JSON `{"layout": ..., "files": {path: file digest}}` with
paths relative to the source root (e.g. `mlops_factory/evaluation/bootstrap.py`). Every report and local
explanation records it, so a changed explainer shows up as a new version; earlier reports are never
rewritten. Like the evaluator digest (G02), it covers files, not code already loaded in a process.
"""

from __future__ import annotations

import ast
from pathlib import Path

from mlops_factory.canonical import digest_file, digest_json

LAYOUT = "factory.explainer-source/v2"
TOP = "mlops_factory"
ROOT_MODULE = "mlops_factory.explain"
EXCLUDED = ("mlops_factory.cases",)
SOURCE_ROOT = Path(__file__).resolve().parents[2]  # the directory that holds the `mlops_factory` package
PACKAGE_DIR = Path(__file__).resolve().parent


class ExplainerSourceError(RuntimeError):
    """The explainer's source closure cannot be determined (a factory module file is missing)."""


def _excluded(name: str) -> bool:
    return any(name == e or name.startswith(e + ".") for e in EXCLUDED)


def _module_file(root: Path, name: str) -> Path | None:
    base = root.joinpath(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file() and not candidate.is_symlink():
            return candidate
    return None


def _is_package(path: Path) -> bool:
    return path.name == "__init__.py"


def _in_factory(name: str) -> bool:
    return name == TOP or name.startswith(TOP + ".")


def _imported(path: Path, module: str) -> tuple[set[str], set[str]]:
    """(modules a file imports, names that may be submodules) within `mlops_factory`; relative imports
    are resolved. `from pkg import x` makes `pkg` a module and `pkg.x` a possible submodule."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = module if _is_package(path) else module.rpartition(".")[0]
    modules: set[str] = set()
    maybe: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - (node.level - 1)])
                mod = f"{base}.{node.module}" if node.module else base
            else:
                mod = node.module or ""
            modules.add(mod)
            maybe.update(f"{mod}.{a.name}" for a in node.names if a.name != "*")
    return {n for n in modules if _in_factory(n)}, {n for n in maybe if _in_factory(n)}


def explainer_files(source_root: Path | None = None) -> dict[str, Path]:
    """Every file of the explainer's source closure, keyed by its path relative to `source_root`."""
    root = (source_root or SOURCE_ROOT).resolve()
    start_dir = root.joinpath(*ROOT_MODULE.split("."))
    if not (start_dir / "__init__.py").is_file():
        raise ExplainerSourceError(f"{start_dir} is not the explainer package")
    required = [
        ".".join(p.relative_to(root).with_suffix("").parts).removesuffix(".__init__")
        for p in sorted(start_dir.rglob("*.py"))
        if "__pycache__" not in p.parts
    ]
    optional: list[str] = []
    seen: dict[str, Path] = {}
    while required or optional:
        must = bool(required)
        name = required.pop() if required else optional.pop()
        if name in seen or _excluded(name):
            continue
        path = _module_file(root, name)
        if path is None:
            if must:
                raise ExplainerSourceError(f"the explainer imports {name}, whose source file is missing")
            continue  # `from package import name` naming an attribute, not a submodule
        seen[name] = path
        parts = name.split(".")
        required.extend(".".join(parts[:i]) for i in range(1, len(parts)))  # parent packages run on import
        modules, maybe = _imported(path, name)
        required.extend(sorted(modules))
        optional.extend(sorted(maybe))
    return {seen[n].relative_to(root).as_posix(): seen[n] for n in sorted(seen)}


def explainer_digest(source_root: Path | None = None) -> str:
    files = explainer_files(source_root)
    return digest_json({"layout": LAYOUT, "files": {name: digest_file(p) for name, p in files.items()}})
