"""Frozen candidates read from the lineage store (Y02).

A candidate is a canonical JSON document `.factory/lineage/docs/candidate-v1|v2/<hex>.json` whose bytes
hash to its name. Each file is verified by that digest before a field is read (the rule of the
dashboard's `collect.candidate_doc`); a document that does not match is listed by its digest with
`integrity` `digest_mismatch` and every value refused. Only identifiers, the registry model name and
number, the backend record, and the digests of the Model Card file and the explanation reports'
statuses are read: no artifact, input or text of the card.

v1 candidates (M5) record no inference backend: they show `legacy`, the load path they were frozen
for (`contracts.manifests.BACKEND_FORMATS`). A v2 candidate shows its recorded backend.

Size: the true number of documents comes from a directory listing (no file is opened). At most `limit`
(default `MAX_SCANNED`) of them are read, the newest first (by file modification time, ties by name);
when there are more, the result says `truncated` and carries both the true total and the number read.
The scan is cached under a signature of the directories (their modification times and entry counts) and
each document under its own (path, mtime, size), so a request does not hash every document again.
"""

from __future__ import annotations

import json
import os
import re
import stat
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlops_factory.canonical import digest_bytes
from mlops_factory.contracts.base import CASES
from mlops_factory.paths import FactoryPaths

KINDS = ("candidate-v1", "candidate-v2")
EXPLANATION_KIND = "explanation.report-v1"
MAX_SCANNED = 2000
SEVERITY = {"faithful": 0, "inconclusive": 1, "unfaithful": 2}
_HEX = re.compile(r"[0-9a-f]{64}")
_SAFE_NAME = re.compile(r"[A-Za-z0-9._\-]{1,128}")


@dataclass(frozen=True)
class CandidateRecord:
    digest: str
    integrity: str  # verified | digest_mismatch | unreadable
    path: str
    schema: str | None = None
    case: str | None = None
    model_id: str | None = None
    created_at: str | None = None
    registry_name: str | None = None
    registry_version: int | None = None
    backend: dict[str, str] | None = None
    card_digest: str | None = None
    card_path: str | None = None
    explanations: dict[str, int] = field(default_factory=dict)
    mlflow_run: str | None = None  # the tracking run the document names (Y33: its recorded dev metrics)


@dataclass(frozen=True)
class ScanResult:
    records: tuple[CandidateRecord, ...]
    total: int  # the true number of candidate documents (a directory listing)
    scanned: int  # the number read (at most the limit)
    truncated: bool
    explanation_total: int
    explanation_scanned: int
    explanation_truncated: bool


def _rel(paths: FactoryPaths, p: Path) -> str:
    try:
        return p.relative_to(paths.root).as_posix()
    except ValueError:
        return p.name


def _listing(directory: Path) -> list[tuple[str, int]]:
    """(hex name, mtime_ns) of every `<64 hex>.json` file of a directory (none opened)."""
    out: list[tuple[str, int]] = []
    try:
        with os.scandir(directory) as it:
            for e in it:
                stem, ext = os.path.splitext(e.name)
                if ext != ".json" or not _HEX.fullmatch(stem):
                    continue
                try:
                    if e.is_file(follow_symlinks=False):
                        out.append((stem, e.stat(follow_symlinks=False).st_mtime_ns))
                except OSError:
                    continue
    except OSError:
        return []
    return out


@dataclass(frozen=True)
class Access:
    """What of the candidate document directories cannot be read. `scan` itself leaves such a document out
    (or a whole directory), which a reader must not take for "there is no such candidate"."""

    failed: bool = False  # a directory, or an entry of it, cannot be looked at (an operating system error)
    refused: bool = False  # a link or a non-directory is on the way to a directory of documents
    odd: frozenset[str] = frozenset()  # digests whose only entry is not a regular file (a link, a pipe ...)


def access(paths: FactoryPaths) -> Access:
    """Look at the document directories without opening any document and without following a link."""
    docs = paths.lineage / "docs"
    failed = refused = False
    regular: set[str] = set()
    odd: set[str] = set()
    for kind in KINDS:
        directory = docs / kind
        for path in (paths.factory, paths.lineage, docs, directory):
            try:
                mode = path.lstat().st_mode
            except (FileNotFoundError, NotADirectoryError):
                break  # nothing was written here
            except OSError:
                failed = True
                break
            if not stat.S_ISDIR(mode):
                refused = True
                break
        else:
            try:
                with os.scandir(directory) as it:
                    for e in it:
                        stem, ext = os.path.splitext(e.name)
                        if ext != ".json" or not _HEX.fullmatch(stem):
                            continue
                        try:
                            mode = e.stat(follow_symlinks=False).st_mode
                        except OSError:
                            failed = True
                            continue
                        (regular if stat.S_ISREG(mode) else odd).add("sha256:" + stem)
            except OSError:
                failed = True
    return Access(failed, refused, frozenset(odd - regular))


def _newest(listing: list[tuple[str, int]], limit: int) -> list[tuple[str, int]]:
    """The `limit` newest entries: by modification time, ties by name (a total, deterministic order)."""
    return sorted(listing, key=lambda e: (e[1], e[0]), reverse=True)[:limit]


def _dir_mtime(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _load(path: Path) -> tuple[str, dict[str, Any] | None]:
    """(integrity, the parsed document when it verified)."""
    digest = "sha256:" + path.stem
    try:
        data = path.read_bytes()
    except OSError:
        return "unreadable", None
    if digest_bytes(data) != digest:
        return "digest_mismatch", None
    try:
        doc = json.loads(data)
    except ValueError:
        return "unreadable", None
    return ("verified", doc) if isinstance(doc, dict) else ("unreadable", None)


def _card(paths: FactoryPaths, digest: str, case: str, model_id: str) -> tuple[str | None, str | None]:
    """(digest of the Model Card file, its relative path) when the card exists as a regular file."""
    if case not in CASES or not _SAFE_NAME.fullmatch(model_id):
        return None, None
    hexd = digest.removeprefix("sha256:")[:16]
    path = paths.reports / "model-cards" / case / f"{model_id}-{hexd}.md"
    try:
        if path.is_symlink() or not path.is_file():
            return None, None
        return digest_bytes(path.read_bytes()), _rel(paths, path)
    except OSError:
        return None, None


_LOCK = threading.Lock()
_DOCS: dict[tuple[str, int, int], tuple[str, dict[str, Any] | None]] = {}
_EXPL: dict[tuple[str, int], tuple[str, str] | None] = {}
_SCANS: dict[tuple[str, int], tuple[tuple[Any, ...], ScanResult]] = {}
_MAX_REMEMBERED = 8192


def _doc(path: Path, mtime_ns: int) -> tuple[str, dict[str, Any] | None]:
    key = (str(path), mtime_ns, 0)
    with _LOCK:
        hit = _DOCS.get(key)
    if hit is not None:
        return hit
    got = _load(path)
    with _LOCK:
        if len(_DOCS) >= _MAX_REMEMBERED:
            _DOCS.clear()
        _DOCS[key] = got
    return got


def _expl_one(path: Path, mtime_ns: int) -> tuple[str, str] | None:
    """(candidate, status) of a verified explanation report, else None."""
    key = (str(path), mtime_ns)
    with _LOCK:
        if key in _EXPL:
            return _EXPL[key]
    integrity, doc = _load(path)
    found: tuple[str, str] | None = None
    if integrity == "verified" and doc is not None:
        cand, status = doc.get("candidate"), doc.get("status")
        if isinstance(cand, str) and status in SEVERITY:
            found = (cand, str(status))
    with _LOCK:
        if len(_EXPL) >= _MAX_REMEMBERED:
            _EXPL.clear()
        _EXPL[key] = found
    return found


def _record(
    paths: FactoryPaths, path: Path, mtime_ns: int, expl: dict[str, dict[str, int]]
) -> CandidateRecord:
    digest = "sha256:" + path.stem
    integrity, doc = _doc(path, mtime_ns)
    rel = _rel(paths, path)
    if doc is None:
        return CandidateRecord(digest, integrity, rel)
    schema = doc.get("schema_version")
    case, model_id = doc.get("case"), doc.get("model_id")
    raw_run = doc.get("run")
    run: dict[str, Any] = raw_run if isinstance(raw_run, dict) else {}
    version = run.get("mlflow_model_version")
    name = run.get("mlflow_model_name")
    backend: dict[str, str] | None = None
    if schema == "factory.candidate/v1":
        backend = {"kind": "legacy", "format": "legacy"}
    elif isinstance(doc.get("inference_backend"), dict):
        b = doc["inference_backend"]
        backend = {k: str(b[k]) for k in ("kind", "library", "version", "format") if k in b}
    card, card_path = (
        _card(paths, digest, case, model_id)
        if isinstance(case, str) and isinstance(model_id, str)
        else (None, None)
    )
    return CandidateRecord(
        digest=digest,
        integrity="verified",
        path=rel,
        schema=schema if isinstance(schema, str) else None,
        case=case if isinstance(case, str) and case in CASES else None,
        model_id=model_id if isinstance(model_id, str) else None,
        created_at=doc.get("created_at") if isinstance(doc.get("created_at"), str) else None,
        registry_name=name if isinstance(name, str) else None,
        registry_version=version if isinstance(version, int) and not isinstance(version, bool) else None,
        backend=backend,
        card_digest=card,
        card_path=card_path,
        explanations=dict(expl.get(digest, {})),
        mlflow_run=run.get("mlflow_run_id") if isinstance(run.get("mlflow_run_id"), str) else None,
    )


def _signature(paths: FactoryPaths, listings: dict[str, list[tuple[str, int]]]) -> tuple[Any, ...]:
    cards = paths.reports / "model-cards"
    return (
        # every (name, mtime) of every listing: a document changed in place changes the signature
        tuple((k, len(listings[k]), hash(tuple(sorted(listings[k])))) for k in (*KINDS, EXPLANATION_KIND)),
        tuple(_dir_mtime(cards / c) for c in CASES),
    )


def scan(paths: FactoryPaths, limit: int = MAX_SCANNED) -> ScanResult:
    """Every candidate in the store, newest first (by recorded creation time, then digest); at most
    `limit` documents are read (the newest by modification time), and the result says when that is fewer
    than exist. The result is cached until a directory changes."""
    docs = paths.lineage / "docs"
    listings = {k: _listing(docs / k) for k in (*KINDS, EXPLANATION_KIND)}
    sig = _signature(paths, listings)
    key = (str(paths.root), limit)
    with _LOCK:
        cached = _SCANS.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]

    expl_listing = listings[EXPLANATION_KIND]
    expl_read = _newest(expl_listing, limit)
    expl: dict[str, dict[str, int]] = {}
    for stem, mtime in expl_read:
        found = _expl_one(docs / EXPLANATION_KIND / f"{stem}.json", mtime)
        if found is not None:
            counts = expl.setdefault(found[0], {})
            counts[found[1]] = counts.get(found[1], 0) + 1

    pairs = [(k, name, m) for k in KINDS for name, m in listings[k]]
    total = len(pairs)
    chosen = sorted(pairs, key=lambda e: (e[2], e[1]), reverse=True)[:limit]
    records = [_record(paths, docs / k / f"{name}.json", m, expl) for k, name, m in chosen]
    records.sort(key=lambda r: (r.created_at or "", r.digest), reverse=True)
    result = ScanResult(
        records=tuple(records),
        total=total,
        scanned=len(records),
        truncated=total > len(records),
        explanation_total=len(expl_listing),
        explanation_scanned=len(expl_read),
        explanation_truncated=len(expl_listing) > len(expl_read),
    )
    with _LOCK:
        _SCANS[key] = (sig, result)
    return result


def find(paths: FactoryPaths, digest: str, limit: int = MAX_SCANNED) -> CandidateRecord | None:
    """The candidate with this digest (a 64-hex digest), or None when no store holds it."""
    m = re.fullmatch(r"sha256:([0-9a-f]{64})", digest)
    if m is None:
        return None
    for kind in KINDS:
        p = paths.lineage / "docs" / kind / f"{m.group(1)}.json"
        try:
            st = p.stat(follow_symlinks=False)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):  # a link, a pipe or a directory is not a document: never opened
            continue
        # one document: the explanation statuses of its reports are read from the (cached) scan
        result = scan(paths, limit)
        for r in result.records:
            if r.digest == digest:
                return r
        return _record(paths, p, st.st_mtime_ns, {})
    return None
