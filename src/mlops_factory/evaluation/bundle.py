"""Content-addressed bundle of the acceptance evaluator's source (G02, ADR-0024; version 2: V11).

The evaluator is the code that turns a frozen candidate's predictions into an EvaluationReport. Two
versions of its file set exist; the live source is always the current one (`LAYOUT`):

- `factory.evaluator-bundle/v2` (V11, the current version): every module in
  `mlops_factory/evaluation/*.py` (metrics, bootstrap, gate, thresholds, acceptance, intake, report,
  the case adapters, the trusted request builders, the saved-prediction store `saved`, the
  independent check `recheck` and this bundle module itself), `interfaces/evaluation.py` and
  `interfaces/cases.py` (G04: the request/response contract and the history rules the trusted
  builders implement, ADR-0035). That is what computes the evaluation: the requests, the labels,
  the metrics from the saved predictions, the gate, the report and the intake rules.
- `factory.evaluator-bundle/v1` (G02 to M17): the same files plus the candidate loading path,
  `serving/loader.py` and `interfaces/predictor.py` (with its pinned `LOADERS` table).

Version 2 separates the evaluator from serving: the loading path (`LOADING_MEMBERS`) runs the
candidate, so it is candidate-side code. It is no longer in the evaluator digest; it is verified
against each candidate's frozen source snapshot (`acceptance.candidate_code_problems`, with the case
package), recorded per evaluation at admission (a change afterwards refuses the run and makes its
report stale) and, in the running process, given the same loaded-code checks as the evaluator
(`loading_modules`). A change to serving or to the loaders table therefore needs candidates frozen
with that code, not a re-pin of every holdout.

A new file set, or a change to any member, is a new evaluator version: a holdout pinned to an
earlier version refuses it until the evaluation_owner re-pins (`acceptance.repin_evaluator`); the
earlier bundle and the reports made under it are never rewritten (`verify_bundle` re-hashes a stored
bundle of either version with its own members; `bundle_layout` names its version).

    evaluator_digest()            digest of the live source, computed without copying
    export_bundle(paths)          copy the source into the object store; returns the same digest
    verify_bundle(paths, digest)  re-hash a stored bundle of either version (members, meta, required modules)
    bundle_layout(paths, digest)  the version of a stored bundle (None: not a verifiable evaluator bundle)
    require_live(digest)          refuse (`EvaluatorChanged`) when the live source differs
    loaded_code_problems(names)   the *loaded* modules are the code in their files (no monkeypatch)
    namespace_problems(modules)   the loaded modules' state equals their hashed source re-executed

The digest is the object-store digest (`objects.put`): canonical JSON of {member: file digest} and
a fixed meta, so the live digest and the stored bundle's digest are the same number and the bundle
can be found from it. `EvaluationReport.evaluator` is this digest. The intake pins it per holdout
at the first admission (and registers it per request); an evaluation or admission whose live digest
differs is refused, which detects an evaluator changed during a trial (X19).

File digests say nothing about code already loaded in the process. `loaded_code_problems` parses
each loaded module's own source file and checks that every top-level function, every method of its
classes and every `from ... import` binding is still the object its file defines (or imports), so a
function replaced at runtime by code from another file (an edited, unhashed module patching the
evaluator) is detected. It cannot detect code objects forged to name the right file.

`namespace_problems` (G04 review) closes what those identity checks do not see: it executes each
hashed source again in a fresh module object and compares the loaded module's namespace with it,
structurally: the same names (an extra global, e.g. a shadowed builtin, is a change), equal data
(constants, tables, compiled patterns, instances), and for every class of the module the same class
dictionary, so an inherited method or a class attribute added to or changed on a subclass is
detected too; functions compare by their code objects and defaults. It detects a change that is
still in place when it runs; a change made and undone between two checks is not seen (the
acceptance run additionally compares every request with the one built before any candidate code
ran, `acceptance._request_digest`).

Limits: modules outside these files (canonical, contracts, lineage, numpy...) are not part of the
digest; their integrity rests on the source snapshot, uv.lock and the protected-path hooks. The
loading path is checked against a candidate's snapshot only when the snapshot lists it (a project
snapshot always does; a fixture project may not). In the native profile the same OS user can change
the files and the object store; the digest detects a change, it does not prevent one.
"""

from __future__ import annotations

import ast
import math
import os
import re
import sys
import types
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

import mlops_factory
from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.objects import ObjectError, object_dir, put, read_meta, verify
from mlops_factory.paths import FactoryPaths

LAYOUT_V1 = "factory.evaluator-bundle/v1"
LAYOUT = "factory.evaluator-bundle/v2"
BUNDLE_META: dict[str, object] = {"kind": "evaluator_bundle", "layout": LAYOUT}
BUNDLE_META_V1: dict[str, object] = {"kind": "evaluator_bundle", "layout": LAYOUT_V1}
INTERFACE_MEMBER = "interfaces/evaluation.py"
CASE_INTERFACE_MEMBER = "interfaces/cases.py"
# the candidate loading path: a member of version 1 only (candidate-side code since version 2)
LOADING_MEMBERS: tuple[str, ...] = ("serving/loader.py", "interfaces/predictor.py")
REQUIRED_MEMBERS: tuple[str, ...] = (
    "evaluation/__init__.py",
    "evaluation/acceptance.py",
    "evaluation/bootstrap.py",
    "evaluation/builders.py",
    "evaluation/bundle.py",
    "evaluation/case_adapters.py",
    "evaluation/cases.py",
    "evaluation/gate.py",
    "evaluation/intake.py",
    "evaluation/metrics.py",
    "evaluation/recheck.py",
    "evaluation/report.py",
    "evaluation/saved.py",
    "evaluation/thresholds.py",
    INTERFACE_MEMBER,
    CASE_INTERFACE_MEMBER,
)
# what a stored bundle of version 1 must hold (its evaluation modules, the interfaces, the loading path)
REQUIRED_MEMBERS_V1: tuple[str, ...] = (
    *(m for m in REQUIRED_MEMBERS if m not in ("evaluation/recheck.py", "evaluation/saved.py")),
    *LOADING_MEMBERS,
)
LAYOUTS: dict[str, tuple[dict[str, object], tuple[str, ...]]] = {
    LAYOUT_V1: (BUNDLE_META_V1, REQUIRED_MEMBERS_V1),
    LAYOUT: (BUNDLE_META, REQUIRED_MEMBERS),
}
_PLAIN_DECORATORS = frozenset({"staticmethod", "classmethod", "property"})


class EvaluatorBundleError(RuntimeError):
    """The evaluator source or a stored bundle is incomplete or does not verify."""


class EvaluatorChanged(EvaluatorBundleError):
    """The live evaluator source differs from the bundle registered for this evaluation."""

    def __init__(self, registered: str, live: str, changed: tuple[str, ...]) -> None:
        names = ", ".join(changed) if changed else "unknown members"
        super().__init__(f"evaluator source {live} differs from the registered bundle {registered} ({names})")
        self.registered = registered
        self.live = live
        self.changed = changed


def package_root() -> Path:
    """The directory of the imported `mlops_factory` package: the code that actually runs."""
    return Path(mlops_factory.__file__).resolve().parent


def evaluator_files(root: Path | None = None) -> dict[str, Path]:
    """{member name: path} of the current evaluator version's source below `root` (default: the running
    package). The loading path is not a member (see `loading_files`)."""
    base = (root or package_root()).resolve()
    files: dict[str, Path] = {}
    for p in sorted((base / "evaluation").glob("*.py")):
        files[f"evaluation/{p.name}"] = p
    files[INTERFACE_MEMBER] = base / "interfaces" / "evaluation.py"
    files[CASE_INTERFACE_MEMBER] = base / "interfaces" / "cases.py"
    problems = []
    for name, p in files.items():
        if p.is_symlink():
            problems.append(f"{name} is a symlink")
        elif not p.is_file():
            problems.append(f"{name} is missing")
    problems += [f"{m} is missing" for m in REQUIRED_MEMBERS if m not in files]
    if problems:
        raise EvaluatorBundleError("evaluator source is incomplete: " + "; ".join(problems))
    return files


def loading_files(root: Path | None = None) -> dict[str, Path]:
    """{member name: path} of the candidate loading path (`serving/loader.py`, `interfaces/predictor.py`).

    Not part of the evaluator digest since version 2; callers that protect or stage the code acceptance
    runs (a development loop's pins, a project copy) take these files together with `evaluator_files`."""
    base = (root or package_root()).resolve()
    return {rel: base / rel for rel in LOADING_MEMBERS}


def member_digests(root: Path | None = None) -> dict[str, str]:
    return {name: digest_file(p) for name, p in evaluator_files(root).items()}


def bundle_digest(members: dict[str, str]) -> str:
    """The object digest `objects.put` gives a bundle with these member digests."""
    return digest_json({"files": dict(members), "meta": BUNDLE_META})


def evaluator_digest(root: Path | None = None) -> str:
    return bundle_digest(member_digests(root))


def export_bundle(paths: FactoryPaths, root: Path | None = None) -> str:
    """Store the live evaluator source as an immutable object; returns its digest (idempotent)."""
    files = evaluator_files(root)
    want = bundle_digest({name: digest_file(p) for name, p in files.items()})
    if object_dir(paths.objects, want).is_dir():
        verify_bundle(paths, want)  # already exported: re-hash instead of copying again
        return want
    try:
        got = put(paths.objects, files, meta=BUNDLE_META)
    except (ObjectError, OSError) as exc:
        # a concurrent export of the same content may have published first
        if not object_dir(paths.objects, want).is_dir():
            raise EvaluatorBundleError(f"cannot store the evaluator bundle: {exc}") from exc
        got = want
    if got != want:
        raise EvaluatorBundleError(f"evaluator source changed while it was exported ({got} != {want})")
    verify_bundle(paths, got)
    return got


def verify_bundle(paths: FactoryPaths, digest: str) -> dict[str, str]:
    """Re-hash a stored evaluator bundle of either version. Returns {member: digest}."""
    try:
        members = verify(paths.objects, digest)
        meta = read_meta(paths.objects, digest)
    except (ObjectError, OSError, ValueError) as exc:
        raise EvaluatorBundleError(f"evaluator bundle {digest} does not verify: {exc}") from exc
    layout = next((name for name, (want, _req) in LAYOUTS.items() if meta == want), None)
    if layout is None:
        raise EvaluatorBundleError(f"object {digest} is not an evaluator bundle")
    missing = [m for m in LAYOUTS[layout][1] if m not in members]
    if missing:
        raise EvaluatorBundleError(f"evaluator bundle {digest} lacks {missing}")
    return members


def bundle_layout(paths: FactoryPaths, digest: str) -> str | None:
    """The version (`LAYOUT_V1`, `LAYOUT`) of the stored evaluator bundle `digest`, after re-hashing it;
    None when the object is missing or is not a verifiable evaluator bundle."""
    try:
        verify_bundle(paths, digest)
        meta = read_meta(paths.objects, digest)
    except (EvaluatorBundleError, ObjectError, OSError, ValueError, KeyError):
        return None
    layout = meta.get("layout")
    return layout if isinstance(layout, str) and layout in LAYOUTS else None


def changed_members(registered: dict[str, str], live: dict[str, str]) -> tuple[str, ...]:
    return tuple(sorted(n for n in registered.keys() | live.keys() if registered.get(n) != live.get(n)))


def require_live(paths: FactoryPaths, registered: str, root: Path | None = None) -> str:
    """The live source must be exactly the registered bundle, and that bundle must still verify."""
    live_members = member_digests(root)
    live = bundle_digest(live_members)
    try:
        stored = verify_bundle(paths, registered)
    except EvaluatorBundleError:
        if live == registered:
            raise
        stored = {}
    if live != registered:
        raise EvaluatorChanged(registered, live, changed_members(stored, live_members) if stored else ())
    return live


def is_default_root(root: Path | None) -> bool:
    """True when `root` is the running package (the only root whose evidence can be current)."""
    return root is None or Path(root).resolve() == package_root()


def module_name(member: str) -> str:
    """`evaluation/gate.py` -> `mlops_factory.evaluation.gate` (`__init__.py` -> the package)."""
    parts = member.removesuffix(".py").split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(["mlops_factory", *parts])


def evaluator_modules() -> dict[str, Path]:
    """{module name: hashed source file} of the running evaluator."""
    return {module_name(rel): p.resolve() for rel, p in evaluator_files(None).items()}


def loading_modules() -> dict[str, Path]:
    """{module name: source file} of the running candidate loading path (checked like the evaluator's
    modules at runtime, and against each candidate's snapshot; not part of the digest)."""
    return {module_name(rel): p.resolve() for rel, p in loading_files(None).items()}


# ----------------------------------------------------------------------------- loaded code


def _real(path: str | os.PathLike[str]) -> str:
    return os.path.realpath(os.fspath(path))


def _bound_names(stmts: Iterable[ast.stmt]) -> Counter[str]:
    """How often each name is bound at module (or class) level, including inside if/try/with."""
    counts: Counter[str] = Counter()

    def targets(node: ast.expr) -> Iterable[str]:
        if isinstance(node, ast.Name):
            yield node.id
        elif isinstance(node, ast.Tuple | ast.List):
            for elt in node.elts:
                yield from targets(elt)

    for st in stmts:
        if isinstance(st, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            counts[st.name] += 1
        elif isinstance(st, ast.Import | ast.ImportFrom):
            for a in st.names:
                counts[a.asname or a.name.split(".")[0]] += 1
        elif isinstance(st, ast.Assign):
            for t in st.targets:
                counts.update(targets(t))
        elif isinstance(st, ast.AnnAssign | ast.AugAssign):
            counts.update(targets(st.target))
        elif isinstance(st, ast.If | ast.Try | ast.With | ast.For | ast.While):
            nested: list[ast.stmt] = [*st.body, *getattr(st, "orelse", [])]
            for h in getattr(st, "handlers", []):
                nested += h.body
            nested += getattr(st, "finalbody", [])
            counts.update(_bound_names(nested))
    return counts


def _decorators(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str] | None:
    """Decorator names if all are plain (staticmethod/classmethod/property); None otherwise."""
    names = set()
    for d in node.decorator_list:
        if not isinstance(d, ast.Name) or d.id not in _PLAIN_DECORATORS:
            return None
        names.add(d.id)
    return names


def _own(obj: object, file: str, qualname: str) -> bool:
    if isinstance(obj, staticmethod | classmethod):
        obj = obj.__func__
    elif isinstance(obj, property):
        obj = obj.fget
    return (
        isinstance(obj, types.FunctionType)
        and _real(obj.__code__.co_filename) == file
        and obj.__qualname__ == qualname
    )


def _module_problems(name: str, mod: types.ModuleType) -> list[str]:
    file = getattr(mod, "__file__", None)
    if not file:
        return [f"{name} has no source file"]
    file = _real(file)
    try:
        tree = ast.parse(Path(file).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return [f"{name}: its source file is unreadable"]
    counts = _bound_names(tree.body)
    ns = vars(mod)
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            plain = counts[node.name] == 1 and not node.decorator_list
            if plain and not _own(ns.get(node.name), file, node.name):
                out.append(f"{name}.{node.name} is not the function its file defines")
        elif isinstance(node, ast.ClassDef):
            if counts[node.name] != 1:
                continue
            cls = ns.get(node.name)
            if not isinstance(cls, type) or cls.__module__ != name or cls.__qualname__ != node.name:
                out.append(f"{name}.{node.name} is not the class its file defines")
                continue
            body_counts = _bound_names(node.body)
            for item in node.body:
                if not isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                if body_counts[item.name] != 1 or _decorators(item) is None:
                    continue  # redefined (e.g. a property setter) or wrapped by another decorator
                if not _own(cls.__dict__.get(item.name), file, f"{node.name}.{item.name}"):
                    out.append(f"{name}.{node.name}.{item.name} is not the method its file defines")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            src = sys.modules.get(node.module)
            if src is None:
                continue
            for a in node.names:
                bound = a.asname or a.name
                if a.name == "*" or counts[bound] != 1 or not hasattr(src, a.name):
                    continue
                if ns.get(bound) is not getattr(src, a.name):
                    out.append(f"{name}.{bound} is not {node.module}.{a.name}")
        elif isinstance(node, ast.Import):
            for a in node.names:
                bound = a.asname or a.name.split(".")[0]
                target = sys.modules.get(a.name if a.asname else a.name.split(".")[0])
                if counts[bound] == 1 and target is not None and ns.get(bound) is not target:
                    out.append(f"{name}.{bound} is not the module {a.name}")
    return out


_MODULE_SKIP = frozenset(
    {
        "__builtins__",
        "__cached__",
        "__file__",
        "__loader__",
        "__spec__",
        "__name__",
        "__package__",
        "__path__",
    }
)
_CLASS_SKIP = frozenset({"__dict__", "__weakref__", "_abc_impl"})
_SCALARS = (bool, int, float, complex, str, bytes, type(None))
_MAX_DEPTH = 60


def _slots(tp: type) -> list[str]:
    names: list[str] = []
    for c in tp.__mro__:
        declared = c.__dict__.get("__slots__", ())
        names += [declared] if isinstance(declared, str) else list(declared)
    return names


def _difference(
    live: object, fresh: object, module: str, path: str, seen: set[tuple[int, int]], depth: int
) -> str | None:
    """Where a loaded value differs from the value its hashed source defines (None: equal)."""
    if live is fresh:
        return None
    key = (id(live), id(fresh))
    if key in seen:
        return None
    seen.add(key)
    if depth > _MAX_DEPTH:
        return f"{path} is nested too deeply to compare"
    if isinstance(live, types.ModuleType) or isinstance(fresh, types.ModuleType):
        return f"{path} is another module"
    tl, tf = type(live), type(fresh)
    if (tl.__module__, tl.__qualname__) != (tf.__module__, tf.__qualname__):
        return f"{path} is a {tl.__qualname__}, not a {tf.__qualname__}"
    if isinstance(live, _SCALARS):
        same = live == fresh or (isinstance(live, float) and math.isnan(live) and math.isnan(fresh))  # type: ignore[arg-type]
        return None if same else f"{path} has another value"
    if isinstance(live, tuple | list):
        assert isinstance(fresh, tuple | list)
        if len(live) != len(fresh):
            return f"{path} has another length"
        for i, (a, b) in enumerate(zip(live, fresh, strict=True)):
            if (problem := _difference(a, b, module, f"{path}[{i}]", seen, depth + 1)) is not None:
                return problem
        return None
    if isinstance(live, set | frozenset):
        return None if live == fresh else f"{path} has other members"
    if isinstance(live, dict | types.MappingProxyType):
        assert isinstance(fresh, dict | types.MappingProxyType)
        if list(live) != list(fresh):
            return f"{path} has other keys"
        for k in live:
            if (
                problem := _difference(live[k], fresh[k], module, f"{path}[{k!r}]", seen, depth + 1)
            ) is not None:
                return problem
        return None
    if isinstance(live, re.Pattern):
        assert isinstance(fresh, re.Pattern)
        return (
            None
            if (live.pattern, live.flags) == (fresh.pattern, fresh.flags)
            else f"{path} is another pattern"
        )
    if isinstance(live, types.FunctionType):
        assert isinstance(fresh, types.FunctionType)
        if live.__code__ != fresh.__code__:
            return f"{path} is not the function its file defines"
        for attr in ("__defaults__", "__kwdefaults__"):
            problem = _difference(
                getattr(live, attr), getattr(fresh, attr), module, f"{path}.{attr}", seen, depth + 1
            )
            if problem is not None:
                return problem
        return None
    if isinstance(live, staticmethod | classmethod):
        assert isinstance(fresh, staticmethod | classmethod)
        return _difference(live.__func__, fresh.__func__, module, path, seen, depth + 1)
    if isinstance(live, property):
        assert isinstance(fresh, property)
        for attr in ("fget", "fset", "fdel"):
            problem = _difference(
                getattr(live, attr), getattr(fresh, attr), module, f"{path}.{attr}", seen, depth + 1
            )
            if problem is not None:
                return problem
        return None
    if isinstance(live, type):
        assert isinstance(fresh, type)
        if live.__module__ != module:
            return f"{path} is not the class it imports"  # imported classes must be the same object
        a = {k: v for k, v in vars(live).items() if k not in _CLASS_SKIP}
        b = {k: v for k, v in vars(fresh).items() if k not in _CLASS_SKIP}
        if set(a) != set(b):
            return f"{path} has other attributes {sorted(set(a) ^ set(b))[:6]}"
        for k in a:
            if (problem := _difference(a[k], b[k], module, f"{path}.{k}", seen, depth + 1)) is not None:
                return problem
        return None
    slots = _slots(tl)
    if slots and not hasattr(live, "__dict__"):
        for name in slots:
            problem = _difference(
                getattr(live, name, None),
                getattr(fresh, name, None),
                module,
                f"{path}.{name}",
                seen,
                depth + 1,
            )
            if problem is not None:
                return problem
        return None
    if hasattr(live, "__dict__"):
        return _difference(dict(vars(live)), dict(vars(fresh)), module, f"{path}.__dict__", seen, depth + 1)
    try:
        return None if bool(live == fresh) else f"{path} has another value"
    except Exception:  # noqa: BLE001 - an uncomparable value is reported, never trusted
        return f"{path} cannot be compared with its source"


def namespace_problems(modules: Mapping[str, Path]) -> list[str]:
    """Problems of the loaded modules among `modules` whose state is not their hashed source's.

    Each module's file is executed again in a fresh module object (the evaluator sources have no
    import-time side effects: only imports, definitions and constant assignments) and compared
    with the loaded namespace (see the module docstring). Modules that are not loaded are skipped."""
    problems: list[str] = []
    for name, file in sorted(modules.items()):
        live = sys.modules.get(name)
        if live is None:
            continue
        try:
            source = Path(file).read_text(encoding="utf-8")
            fresh = types.ModuleType(name)
            fresh.__file__ = str(file)
            fresh.__package__ = live.__package__
            if hasattr(live, "__path__"):
                fresh.__path__ = list(live.__path__)
            exec(compile(source, str(file), "exec"), fresh.__dict__)  # noqa: S102 - the hashed evaluator source
        except Exception as exc:  # noqa: BLE001 - a source that does not run again is a problem
            problems.append(f"{name}: its source cannot be executed again ({type(exc).__name__})")
            continue
        submodule = f"{name}."
        a = {
            k: v
            for k, v in vars(live).items()
            if k not in _MODULE_SKIP and not (isinstance(v, types.ModuleType) and v.__name__ == submodule + k)
        }
        b = {k: v for k, v in vars(fresh).items() if k not in _MODULE_SKIP}
        if set(a) != set(b):
            problems.append(f"{name} has other names than its source: {sorted(set(a) ^ set(b))[:6]}")
            continue
        seen: set[tuple[int, int]] = set()
        for k in a:
            if (problem := _difference(a[k], b[k], name, f"{name}.{k}", seen, 0)) is not None:
                problems.append(problem)
    return problems


def loaded_code_problems(
    modules: Iterable[str], *, expected_files: Mapping[str, Path] | None = None
) -> list[str]:
    """Problems with the loaded modules among `modules` (modules not loaded run no code).

    With `expected_files`, a loaded module must also come from that (hashed) file."""
    problems: list[str] = []
    for name in sorted(set(modules)):
        mod = sys.modules.get(name)
        if mod is None:
            continue
        file = getattr(mod, "__file__", None)
        want = (expected_files or {}).get(name)
        if want is not None and (not file or _real(file) != _real(want)):
            problems.append(f"{name} runs from another file than the hashed one")
            continue
        problems += _module_problems(name, mod)
    return problems
