"""pipeline.spec.v1: the declarative stage DAG of one case, and the stage cache key (C03, ADR-0068).

The spec is data: stages, their dependencies, the code they import, the params they read, their
inputs and outputs. A generic workflow interprets it (J02), so adding a stage never adds workflow code.
"Only the stages that changed run again" is decided by `stage_cache_key`:

    key = sha256(canonical({stage, code_digest, params_digest, input_digests}))

- `code_digest`: digest of {path: file digest} over the spec's `common_code_deps` and the stage's own
  `code_deps`; a changed byte in any of them is a new key;
- `params_digest`: digest of {dotted key: value} over exactly the stage's declared `params`;
- `input_digests`: {input ref: digest}; a path input is the digest of the file (or of the sorted
  {relative path: file digest} of a directory), a digest input is itself.

`stage_cache_key` refuses a missing or an undeclared piece, so a key can never silently ignore an
input. The spec itself is validated: acyclic, unique names, known dependencies, project-relative
paths without `..`, no output declared twice, and a stage that reads another stage's output depends
on it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field, model_validator

from mlops_factory.canonical import digest_file, digest_json, is_digest
from mlops_factory.contracts.base import FactoryModel, Identifier, RecordCaseId, RelPath
from mlops_factory.contracts.base import _rel_path as rel_path

_PARAM_KEY = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_\-]*(\.[A-Za-z0-9_][A-Za-z0-9_\-]*)*$")
CACHE_KEY_SCHEMA = "factory.pipeline.stage-key/v1"


class PipelineSpecError(ValueError):
    pass


def _param_key(value: str) -> str:
    if not _PARAM_KEY.match(value):
        raise ValueError(f"params must be dotted keys such as 'train.n_estimators': {value!r}")
    return value


ParamKey = Annotated[str, AfterValidator(_param_key)]


def _input_ref(value: str) -> str:
    if value.startswith("sha256:"):
        if not is_digest(value):
            raise ValueError(f"malformed digest input: {value!r}")
        return value
    return rel_path(value)


InputRef = Annotated[str, AfterValidator(_input_ref)]
"""A project-relative path, or a `sha256:` digest of an input that is pinned rather than produced."""


def _overlap(a: str, b: str) -> bool:
    """True when one path equals or contains the other. Case-insensitive (APFS folds case), and `.`
    is the project root, so it contains everything."""
    pa, pb = PurePosixPath(a.casefold()), PurePosixPath(b.casefold())
    if pa == PurePosixPath(".") or pb == PurePosixPath("."):
        return True
    return pa == pb or pa in pb.parents or pb in pa.parents


def _folded_collisions(paths: Iterable[str]) -> list[str]:
    """Distinct spellings that are the same file on a case-insensitive filesystem."""
    groups: dict[str, set[str]] = {}
    for p in paths:
        groups.setdefault(p.casefold(), set()).add(p)
    return sorted(", ".join(sorted(g)) for g in groups.values() if len(g) > 1)


class PipelineStage(FactoryModel):
    name: Identifier
    depends_on: list[Identifier] = []
    code_deps: Annotated[list[RelPath], Field(min_length=1)]
    params: list[ParamKey] = []
    inputs: list[InputRef] = []
    outputs: Annotated[list[RelPath], Field(min_length=1)]

    @model_validator(mode="after")
    def _no_duplicates(self) -> PipelineStage:
        for label, items in (
            ("depends_on", self.depends_on),
            ("code_deps", self.code_deps),
            ("params", self.params),
            ("inputs", self.inputs),
            ("outputs", self.outputs),
        ):
            if len(set(items)) != len(items):
                raise ValueError(f"stage {self.name!r}: duplicate entries in {label}")
        if self.name in self.depends_on:
            raise ValueError(f"stage {self.name!r} depends on itself")
        return self


class PipelineSpec(FactoryModel):
    schema_version: Literal["factory.pipeline.spec/v1"]
    case: RecordCaseId
    params_file: RelPath
    common_code_deps: list[RelPath] = []
    stages: Annotated[list[PipelineStage], Field(min_length=1)]

    @model_validator(mode="after")
    def _dag(self) -> PipelineSpec:
        names = [s.name for s in self.stages]
        if len(set(names)) != len(names):
            raise ValueError("duplicate stage names")
        known = set(names)
        for s in self.stages:
            unknown = sorted(set(s.depends_on) - known)
            if unknown:
                raise ValueError(f"stage {s.name!r} depends on unknown stage(s) {unknown}")
        cycle = _find_cycle({s.name: list(s.depends_on) for s in self.stages})
        if cycle:
            raise ValueError("stage dependencies are cyclic: " + " -> ".join(cycle))
        self._paths_do_not_collide()
        return self

    def _paths_do_not_collide(self) -> None:
        # code files: two spellings of one path would be two files here and one on APFS
        for st in self.stages:
            clash = _folded_collisions([*self.common_code_deps, *st.code_deps])
            if clash:
                raise ValueError(f"stage {st.name!r}: code_deps collide case-insensitively: {clash}")
        clash = _folded_collisions(o for st in self.stages for o in st.outputs)
        if clash:
            raise ValueError(f"outputs collide case-insensitively: {clash}")
        outs = [(o, st.name) for st in self.stages for o in st.outputs]
        for n, (o1, s1) in enumerate(outs):
            for o2, s2 in outs[n + 1 :]:
                if _overlap(o1, o2):
                    where = f"of {s1!r}" if s1 == s2 else f"of {s1!r} and {s2!r}"
                    raise ValueError(f"outputs {o1!r} and {o2!r} {where}: one overlaps the other")
        code = {p for st in self.stages for p in (*self.common_code_deps, *st.code_deps)} | {self.params_file}
        for o, name in outs:
            for c in sorted(code):
                if _overlap(o, c):
                    raise ValueError(f"output {o!r} of {name!r} overlaps the code or params file {c!r}")
        by_name = {st.name: st for st in self.stages}
        for st in self.stages:
            for ref in st.inputs:
                if ref.startswith("sha256:"):
                    continue
                for o, producer in outs:
                    if not _overlap(ref, o):
                        continue
                    if producer == st.name:
                        raise ValueError(
                            f"stage {st.name!r} reads {ref!r}, which overlaps its own output {o!r}"
                        )
                    if producer not in by_name[st.name].depends_on:
                        raise ValueError(
                            f"stage {st.name!r} reads {ref!r}, which overlaps an output of {producer!r}, "
                            f"but does not depend on it"
                        )

    def stage(self, name: str) -> PipelineStage:
        for s in self.stages:
            if s.name == name:
                return s
        raise PipelineSpecError(f"unknown stage {name!r}")

    def order(self) -> list[str]:
        """A deterministic topological order (declaration order among the ready stages)."""
        done: list[str] = []
        pending = [s.name for s in self.stages]
        while pending:
            ready = [n for n in pending if set(self.stage(n).depends_on) <= set(done)]
            if not ready:  # unreachable for a validated spec
                raise PipelineSpecError("cyclic spec")
            done.append(ready[0])
            pending.remove(ready[0])
        return done

    def code_paths(self, stage: str) -> list[str]:
        return sorted({*self.common_code_deps, *self.stage(stage).code_deps})

    def spec_digest(self) -> str:
        return self.content_digest()


def _find_cycle(graph: Mapping[str, list[str]]) -> list[str] | None:
    state: dict[str, int] = {}

    def visit(node: str, stack: list[str]) -> list[str] | None:
        state[node] = 1
        for nxt in graph.get(node, []):
            if state.get(nxt) == 1:
                cyc = [*stack, node]
                return [*cyc[cyc.index(nxt) :], nxt]
            if state.get(nxt) is None:
                found = visit(nxt, [*stack, node])
                if found:
                    return found
        state[node] = 2
        return None

    for n in graph:
        if state.get(n) is None:
            found = visit(n, [])
            if found:
                return found
    return None


# ----------------------------------------------------------------------------- cache keys


def select_params(params_doc: Mapping[str, Any], keys: list[str]) -> dict[str, Any]:
    """The values at dotted `keys` of a parsed params file (a key may name a whole subtree)."""
    out: dict[str, Any] = {}
    for key in keys:
        cur: Any = params_doc
        for part in key.split("."):
            if not isinstance(cur, Mapping) or part not in cur:
                raise PipelineSpecError(f"params key {key!r} is not in the params file")
            cur = cur[part]
        out[key] = cur
    return out


def code_digest(code_digests: Mapping[str, str]) -> str:
    """Digest of a {path: file digest} mapping (order-independent)."""
    return digest_json({"code": dict(sorted(code_digests.items()))})


def pipeline_code_digest(spec: PipelineSpec, code_digests: Mapping[str, str]) -> str:
    """The code digest of a whole pipeline (the `code_digest` of candidate.v2's provenance)."""
    paths = sorted({p for s in spec.stages for p in spec.code_paths(s.name)})
    return code_digest(_exact(code_digests, paths, "code"))


def _exact(have: Mapping[str, str], want: list[str], what: str) -> dict[str, str]:
    missing = sorted(set(want) - set(have))
    extra = sorted(set(have) - set(want))
    if missing or extra:
        raise PipelineSpecError(
            f"{what} digests do not match the declaration: missing {missing}, undeclared {extra}"
        )
    bad = sorted(k for k, v in have.items() if not is_digest(v))
    if bad:
        raise PipelineSpecError(f"{what} digests are not sha256 digests: {bad}")
    return dict(have)


def stage_cache_key(
    spec: PipelineSpec,
    stage: str,
    *,
    code_digests: Mapping[str, str],
    params: Mapping[str, Any],
    input_digests: Mapping[str, str],
) -> str:
    """The cache key of one stage. Equal keys mean the stage would compute the same outputs."""
    st = spec.stage(stage)
    code = _exact(code_digests, spec.code_paths(stage), "code")
    declared = sorted(st.params)
    if sorted(params) != declared:
        raise PipelineSpecError(
            f"params do not match the declaration of {stage!r}: "
            f"missing {sorted(set(declared) - set(params))}, undeclared {sorted(set(params) - set(declared))}"
        )
    inputs = _exact(input_digests, sorted(st.inputs), "input")
    return digest_json(
        {
            "schema": CACHE_KEY_SCHEMA,
            "stage": stage,
            "code_digest": code_digest(code),
            "params_digest": digest_json({"params": dict(sorted(params.items()))}),
            "input_digests": dict(sorted(inputs.items())),
        }
    )


IGNORED_NAMES: frozenset[str] = frozenset({"__pycache__", ".DS_Store"})
IGNORED_SUFFIXES: tuple[str, ...] = (".pyc",)


def _ignored(name: str) -> bool:
    return name in IGNORED_NAMES or name.endswith(IGNORED_SUFFIXES)


def _reject_symlinks(root: Path, rel: str) -> Path:
    """The path under `root`, after checking that no component of it is a symlink and that it stays
    inside the (resolved) root. A symlink anywhere is refused, so the digest never depends on, or
    reads through, a link."""
    base = root.resolve()
    if PurePosixPath(rel).is_absolute() or ".." in PurePosixPath(rel).parts:
        raise PipelineSpecError(f"{rel} is not inside the project root (outside the project root)")
    cur = root
    for part in PurePosixPath(rel).parts:
        cur = cur / part
        if cur.is_symlink():
            raise PipelineSpecError(f"{rel}: {part!r} is a symlink; symlinks are not hashed")
    target = cur.resolve()
    if target != base and base not in target.parents:
        raise PipelineSpecError(f"{rel} resolves outside the project root")
    return cur


def _walk(directory: Path, prefix: str, files: dict[str, str], empty: list[str]) -> None:
    entries = sorted(e for e in directory.iterdir() if not _ignored(e.name))
    if not entries:
        empty.append(prefix.rstrip("/") or ".")
        return
    for e in entries:
        rel = f"{prefix}{e.name}"
        if e.is_symlink():
            raise PipelineSpecError(f"{rel}: symlink inside a hashed directory; symlinks are not hashed")
        if e.is_dir():
            _walk(e, f"{rel}/", files, empty)
        elif e.is_file():
            files[rel] = digest_file(e)
        else:
            raise PipelineSpecError(f"{rel}: not a regular file or directory")


def digest_path(root: Path, rel: str) -> str:
    """Digest of a file, or of a directory.

    A directory digest covers the sorted {relative path: file digest} and the sorted list of empty
    directories (an empty directory is part of the output, so creating or removing one changes the
    digest). `__pycache__`, `*.pyc` and `.DS_Store` are ignored, so a directory that holds only those
    is empty. A symlink (the path itself, a component of it, or an entry of the directory) is refused,
    and so is a path that resolves outside `root`.
    """
    p = _reject_symlinks(root, rel)
    if p.is_file():
        return digest_file(p)
    if p.is_dir():
        files: dict[str, str] = {}
        empty: list[str] = []
        _walk(p, "", files, empty)
        return digest_json({"directory": files, "empty_dirs": sorted(empty)})
    raise PipelineSpecError(f"{rel} does not exist")


def stage_cache_key_from_files(
    spec: PipelineSpec,
    stage: str,
    root: Path,
    params_doc: Mapping[str, Any],
) -> str:
    """`stage_cache_key` with every piece read from a project tree (code and path inputs hashed)."""
    st = spec.stage(stage)
    return stage_cache_key(
        spec,
        stage,
        code_digests={p: digest_path(root, p) for p in spec.code_paths(stage)},
        params=select_params(params_doc, list(st.params)),
        input_digests={r: (r if r.startswith("sha256:") else digest_path(root, r)) for r in st.inputs},
    )


PIPELINE_MODELS: dict[str, type[FactoryModel]] = {"pipeline_spec": PipelineSpec}

__all__ = [
    "CACHE_KEY_SCHEMA",
    "PIPELINE_MODELS",
    "PipelineSpec",
    "PipelineSpecError",
    "PipelineStage",
    "code_digest",
    "digest_path",
    "pipeline_code_digest",
    "select_params",
    "stage_cache_key",
    "stage_cache_key_from_files",
]
