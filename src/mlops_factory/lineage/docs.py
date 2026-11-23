"""Immutable lineage document store and data-manifest verification (R02).

Documents (data manifests, trial specs, run records, candidates, evaluation reports,
permits, releases, predictions, feedback, contracts) are kept as canonical JSON under
`.factory/lineage/docs/<kind>/<hex>.json`, where `<hex>` is the document's content digest.
The file bytes are exactly the canonical JSON that the digest covers, so every file is
self-verifying (`sha256(file) == name`). A file is created once (hard link from a temporary
file, which fails if the name already exists), made read-only and never rewritten.

`.factory/data/manifests/` holds mutable working copies (a rebuild rewrites them). The store
keeps every manifest a candidate references, so the trace back to raw data survives a
rebuild; whether the data files themselves still match is checked separately by
`verify_data_manifest`, which re-hashes them.
"""

from __future__ import annotations

import os
import stat
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from mlops_factory.canonical import CanonicalError, canonical_bytes, digest_bytes, digest_file, loads_strict
from mlops_factory.contracts.base import FactoryModel
from mlops_factory.contracts.manifests import DataManifest
from mlops_factory.contracts.registry import DocumentError, parse_document
from mlops_factory.paths import FactoryPaths

# Data manifest kinds whose files live in `.factory/data/raw/<asset_id>/` (D01). Models
# fetched by `fetch_model` are raw manifests named `model-<id>` stored in `.factory/models/<id>/`.
RAW_KINDS = ("raw", "synthetic", "fixture")
# Acceptance rows are hashed by the acceptance evaluator (G02), not by freeze/trace.
OPERATOR_PREFIX = "operator/"


class LineageError(RuntimeError):
    """Lineage evidence is missing, inconsistent or has been modified."""


def kind_of(doc: FactoryModel) -> str:
    version = getattr(doc, "schema_version", None)
    if not isinstance(version, str) or not version.startswith("factory."):
        raise LineageError(f"{type(doc).__name__} has no factory schema_version")
    return version.removeprefix("factory.").replace("/", "-")


def doc_bytes(doc: FactoryModel) -> bytes:
    """The exact bytes covered by `doc.content_digest()` (ADR-0004)."""
    return canonical_bytes(doc.model_dump(mode="python", by_alias=True))


def _make_readonly(path: Path) -> None:
    path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def write_once(target: Path, data: bytes) -> bool:
    """Create `target` with `data` unless it exists. Returns True if this call created it.

    An existing file must hold the same bytes; anything else is a conflict and is never
    overwritten.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != data:
            raise LineageError(f"{target.name}: existing immutable file differs; refusing to overwrite")
        return False
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.link(tmp, target)  # fails if a concurrent writer created it first
        created = True
    except FileExistsError:
        created = False
    finally:
        tmp.unlink()
    if not created and target.read_bytes() != data:
        raise LineageError(f"{target.name}: concurrent writer stored different bytes")
    if created:
        _make_readonly(target)
    return created


class DocStore:
    """Content-addressed store of factory documents (append-only)."""

    def __init__(self, lineage_dir: Path) -> None:
        self.dir = lineage_dir / "docs"

    @classmethod
    def for_paths(cls, paths: FactoryPaths) -> DocStore:
        return cls(paths.lineage)

    def _path(self, kind: str, digest: str) -> Path:
        return self.dir / kind / f"{digest.removeprefix('sha256:')}.json"

    def put(self, doc: FactoryModel) -> str:
        digest = doc.content_digest()
        write_once(self._path(kind_of(doc), digest), doc_bytes(doc))
        return digest

    def _load(self, path: Path) -> FactoryModel:
        data = path.read_bytes()
        expected = "sha256:" + path.stem
        if digest_bytes(data) != expected:
            raise LineageError(f"{path.parent.name}/{path.name}: file content does not match its digest")
        try:
            doc = parse_document(loads_strict(data.decode("utf-8")))
        except (DocumentError, CanonicalError, ValueError) as exc:
            raise LineageError(f"{path.parent.name}/{path.name}: unreadable document: {exc}") from exc
        if doc.content_digest() != expected:
            raise LineageError(f"{path.parent.name}/{path.name}: parsed document has another digest")
        return doc

    def find(self, digest: str) -> FactoryModel | None:
        if not self.dir.is_dir():
            return None
        name = f"{digest.removeprefix('sha256:')}.json"
        for kind_dir in sorted(self.dir.iterdir()):
            p = kind_dir / name
            if p.is_file():
                return self._load(p)
        return None

    def get[T: FactoryModel](self, digest: str, model: type[T]) -> T:
        doc = self.find(digest)
        if doc is None:
            raise LineageError(f"{digest} is not in the lineage store")
        if not isinstance(doc, model):
            raise LineageError(f"{digest} is a {type(doc).__name__}, expected {model.__name__}")
        return doc

    def iter(self) -> Iterator[tuple[str, FactoryModel]]:
        if not self.dir.is_dir():
            return
        for kind_dir in sorted(p for p in self.dir.iterdir() if p.is_dir()):
            for p in sorted(kind_dir.glob("*.json")):
                yield "sha256:" + p.stem, self._load(p)


@dataclass
class ManifestIndex:
    """Data manifests by content digest: the lineage store plus the working manifests dir."""

    manifests: dict[str, DataManifest] = field(default_factory=dict)
    origin: dict[str, str] = field(default_factory=dict)  # digest -> "store" | "manifests/<file>"
    problems: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, paths: FactoryPaths, store: DocStore | None = None) -> ManifestIndex:
        idx = cls()
        mdir = paths.data / "manifests"
        if mdir.is_dir():
            for p in sorted(mdir.glob("*.manifest.json")):
                try:
                    man = DataManifest.model_validate_json(p.read_text(encoding="utf-8"))
                except (ValidationError, OSError, UnicodeDecodeError) as exc:
                    idx.problems.append(f"{p.name}: unreadable manifest ({type(exc).__name__})")
                    continue
                d = man.content_digest()
                idx.manifests[d] = man
                idx.origin[d] = f"manifests/{p.name}"
        for d, doc in (store or DocStore.for_paths(paths)).iter():
            if isinstance(doc, DataManifest):
                idx.manifests.setdefault(d, doc)
                idx.origin.setdefault(d, "store")
        return idx

    def get(self, digest: str) -> DataManifest | None:
        return self.manifests.get(digest)


def data_base(paths: FactoryPaths, man: DataManifest) -> Path:
    """Directory that a manifest's relative file paths are resolved against."""
    if man.kind in RAW_KINDS:
        if man.asset_id.startswith("model-") and paths.models.is_dir():
            wanted = man.asset_id.removeprefix("model-")
            for d in sorted(paths.models.iterdir()):
                if d.is_dir() and d.name.lower() == wanted:
                    return d
        return paths.raw / man.asset_id
    return paths.factory


@dataclass(frozen=True)
class DataCheck:
    """Result of re-hashing the files of one data manifest."""

    digest: str
    asset_id: str
    kind: str
    verified: tuple[str, ...]
    skipped: tuple[str, ...]  # not re-hashed here (acceptance rows), with the reason in the ADR
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def verify_data_manifest(
    paths: FactoryPaths, man: DataManifest, *, include_operator: bool = False
) -> DataCheck:
    base = data_base(paths, man)
    verified: list[str] = []
    skipped: list[str] = []
    problems: list[str] = []
    for f in man.files:
        if man.kind not in RAW_KINDS and f.path.startswith(OPERATOR_PREFIX) and not include_operator:
            skipped.append(f.path)
            continue
        p = base / f.path
        if not p.is_file():
            problems.append(f"{man.asset_id}: {f.path} is missing")
        elif digest_file(p) != f.digest:
            problems.append(f"{man.asset_id}: {f.path} digest mismatch")
        else:
            verified.append(f.path)
    return DataCheck(
        digest=man.content_digest(),
        asset_id=man.asset_id,
        kind=man.kind,
        verified=tuple(verified),
        skipped=tuple(skipped),
        problems=tuple(problems),
    )


def data_ancestry(
    digest: str, index: ManifestIndex, store: DocStore
) -> tuple[list[DataManifest], list[str], list[str]]:
    """Walk `parents` from a data manifest.

    Returns (data manifests reached incl. the start, non-data parent digests such as feedback
    events found in the store, unresolved digests).
    """
    seen: set[str] = set()
    manifests: list[DataManifest] = []
    other: list[str] = []
    missing: list[str] = []
    stack = [digest]
    while stack:
        d = stack.pop()
        if d in seen:
            continue
        seen.add(d)
        man = index.get(d)
        if man is not None:
            manifests.append(man)
            stack.extend(reversed(man.parents))
            continue
        if store.find(d) is not None:
            other.append(d)
        else:
            missing.append(d)
    return manifests, other, missing


def verify_data_chain(
    paths: FactoryPaths, digest: str, *, store: DocStore | None = None, include_operator: bool = False
) -> list[DataCheck]:
    """Re-hash the files of a data manifest and all of its ancestors.

    Raises LineageError when any digest in the chain cannot be resolved; returns the checks
    (callers decide whether problems are fatal).
    """
    store = store or DocStore.for_paths(paths)
    index = ManifestIndex.load(paths, store)
    manifests, _other, missing = data_ancestry(digest, index, store)
    if missing:
        raise LineageError(f"unresolved data lineage: {sorted(missing)}")
    return [verify_data_manifest(paths, m, include_operator=include_operator) for m in manifests]
