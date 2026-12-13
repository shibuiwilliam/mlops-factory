"""Frozen candidates read from the lineage store (Y02).

A candidate is a canonical JSON document `.factory/lineage/docs/candidate-v1|v2/<hex>.json` whose bytes
hash to its name. Each file is verified by that digest before a field is read (the rule of the
dashboard's `collect.candidate_doc`); a document that does not match is listed by its digest with
`integrity` `digest_mismatch` and every value refused. Only identifiers, the registry model name and
number, the backend record, and the digests of the Model Card file and the explanation reports'
statuses are read: no artifact, input or text of the card.

v1 candidates (M5) record no inference backend: they show `legacy`, the load path they were frozen
for (`contracts.manifests.BACKEND_FORMATS`). A v2 candidate shows its recorded backend.

Files (Y35, `readmodels.files`): a document, an explanation report and a Model Card is read only when no
directory below the project root on the way to it is a symbolic link and it is a regular file with one name,
no longer than its bound. A refused document is listed as `unreadable`; a refused Model Card is said to be
refused, never absent; while any explanation report is refused, no candidate is said to have none (which
candidate it belongs to is not known; `api` says what stays of a candidate's status). An entry that is no
regular file and a directory that cannot be listed are in no listing: `access` and the scan's `unlisted` find
them, and `incomplete` says whether any document of the store is not read.

Values: a field of a verified document that is not of its type, or outside what is shown, is named in the
record (`invalid`, `explanations_invalid`) and refuses only what rests on it.

Size: the true number of documents comes from a directory listing (no file is opened). At most `limit`
(default `MAX_SCANNED`) of them are read, the newest first (by file modification time, ties by name); when
there are more, the result says `truncated` and carries both the true total and the number read. The scan is
cached under a signature of the directories (what each entry is: name and times, and for the Model Cards its
mode and number of names) and each document under its own (path, mtime, ctime), so a request does not hash
every document again. A refused or failed read is not remembered: a scan that holds one is made again at the
next request (an error that is over changes nothing on disk).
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
from mlops_factory.paths import FactoryPaths

from .files import CARD_LIMIT, directory_state, read_file
from .vocab import CASE_RECORD_NAMES, case_word

KINDS = ("candidate-v1", "candidate-v2")
EXPLANATION_KIND = "explanation.report-v1"
MAX_SCANNED = 2000
# far above what the writers produce (a candidate or explanation document is canonical JSON of some KiB)
DOCUMENT_LIMIT = 16 * 1024 * 1024
SEVERITY = {"faithful": 0, "inconclusive": 1, "unfaithful": 2}
INVALID_STATUS = ""  # (cached for a report of a candidate whose status is no status)
MAX_REGISTRY_VERSION = 10**12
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
    card_refused: bool = False  # a Model Card may be there and is not read: never "no card"
    # the values the document holds and the console does not show (never "not recorded"): `registry_model`,
    # `registry_version`, `inference_backend`, `backend_format`, `mlflow_run`
    invalid: frozenset[str] = frozenset()
    explanations_invalid: int = 0  # reports of this candidate whose status is no status


@dataclass(frozen=True)
class ScanResult:
    records: tuple[CandidateRecord, ...]
    total: int  # the true number of candidate documents (a directory listing)
    scanned: int  # the number read (at most the limit)
    truncated: bool
    explanation_total: int
    explanation_scanned: int
    explanation_truncated: bool
    explanation_refused: bool = False  # a report is not read: which candidate it is of is not known
    unlisted: bool = False  # a directory of candidate documents, or an entry of it, could not be listed


def _rel(paths: FactoryPaths, p: Path) -> str:
    try:
        return p.relative_to(paths.root).as_posix()
    except ValueError:
        return p.name


def _listing(directory: Path) -> tuple[list[tuple[str, int, int]], bool]:
    """((hex name, mtime_ns, ctime_ns) of every `<64 hex>.json` file of a directory (none opened), whether the
    listing failed: then some may be missing from it)."""
    out: list[tuple[str, int, int]] = []
    failed = False
    try:
        with os.scandir(directory) as it:
            for e in it:
                stem, ext = os.path.splitext(e.name)
                if ext != ".json" or not _HEX.fullmatch(stem):
                    continue
                try:
                    if e.is_file(follow_symlinks=False):
                        st = e.stat(follow_symlinks=False)
                        out.append((stem, st.st_mtime_ns, st.st_ctime_ns))
                except OSError:
                    failed = True
    except (FileNotFoundError, NotADirectoryError):
        return [], False  # nothing is there (a file in a directory's place: `access` refuses it)
    except OSError:
        return [], True
    return out, failed


@dataclass(frozen=True)
class Access:
    """What of the candidate document directories cannot be read. `scan` itself leaves such a document out
    (or a whole directory), which a reader must not take for "there is no such candidate"."""

    failed: bool = False  # a directory, or an entry of it, cannot be looked at (an operating system error)
    refused: bool = False  # a link or a non-directory is on the way to a directory of documents
    odd: frozenset[str] = frozenset()  # digests whose only entry is not a regular file (a link, a pipe ...)

    @property
    def omits(self) -> bool:
        """Whether a document may be left out of a scan's listing (so its count is not the store's)."""
        return self.failed or self.refused or bool(self.odd)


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


def omitted(found: Access, result: ScanResult) -> bool:
    """Whether a candidate document may be missing from the scan's records altogether (so their number is not
    the store's): what `access` found, or a listing of the scan that failed."""
    return found.omits or result.unlisted


def incomplete(found: Access, result: ScanResult) -> bool:
    """Whether a candidate document of the store is not read: it is missing from the scan (`omitted`), or it
    is listed and unreadable. Its case and model are then not known, so it may belong to any of them."""
    return omitted(found, result) or any(r.integrity == "unreadable" for r in result.records)


def stored(paths: FactoryPaths) -> bool:
    """Whether a directory of candidate documents is seen. One that cannot be looked at is not seen (and
    never raises): `access` says why."""
    return any(is_directory(paths.lineage / "docs" / k) for k in KINDS)


def is_directory(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _newest(listing: list[tuple[str, int, int]], limit: int) -> list[tuple[str, int, int]]:
    """The `limit` newest entries: by modification time, ties by name (a total, deterministic order)."""
    return sorted(listing, key=lambda e: (e[1], e[0]), reverse=True)[:limit]


def _blocked(paths: FactoryPaths, directory: Path) -> bool:
    """Whether the files of a directory may not be read: a link or a non-directory on the way, or no
    access."""
    return directory_state(paths.root, directory)[0] in ("refused", "unreadable")


def _stamp(directory: Path) -> tuple[Any, ...]:
    """What every entry of a directory is (none opened); `("unlisted",)` when it cannot be listed."""
    try:
        with os.scandir(directory) as it:
            entries = []
            for e in it:
                st = e.stat(follow_symlinks=False)
                entries.append((e.name, st.st_mtime_ns, st.st_ctime_ns, st.st_mode, st.st_nlink))
    except FileNotFoundError:
        return ()
    except OSError:
        return ("unlisted",)
    return tuple(sorted(entries))


def _load(path: Path) -> tuple[str, dict[str, Any] | None]:
    """(integrity, the parsed document when it verified). A file that is refused or too long is
    `unreadable`."""
    digest = "sha256:" + path.stem
    data = read_file(path, DOCUMENT_LIMIT).data
    if data is None:
        return "unreadable", None
    if digest_bytes(data) != digest:
        return "digest_mismatch", None
    try:
        doc = json.loads(data)
    except (ValueError, RecursionError):
        return "unreadable", None
    return ("verified", doc) if isinstance(doc, dict) else ("unreadable", None)


def _card(paths: FactoryPaths, digest: str, case: str, model_id: str) -> tuple[str | None, str | None, bool]:
    """(digest of the Model Card file, its relative path, False) when the card is read; (None, None, False)
    when there is none; (None, None, True) when one may be there and is not read."""
    # (the card lies under the name the document holds, the old or the new)
    if case not in CASE_RECORD_NAMES or not _SAFE_NAME.fullmatch(model_id):
        return None, None, False
    hexd = digest.removeprefix("sha256:")[:16]
    path = paths.reports / "model-cards" / case / f"{model_id}-{hexd}.md"
    state, _problem = directory_state(paths.root, path.parent)
    if state != "present":
        return None, None, state != "missing"
    read = read_file(path, CARD_LIMIT)
    if read.data is None:
        return None, None, read.problem != "missing"
    return digest_bytes(read.data), _rel(paths, path), False


_LOCK = threading.Lock()
_DOCS: dict[tuple[str, int, int], tuple[str, dict[str, Any] | None]] = {}
_EXPL: dict[tuple[str, int, int], tuple[str, str] | None] = {}
_SCANS: dict[tuple[str, int], tuple[tuple[Any, ...], ScanResult]] = {}
_MAX_REMEMBERED = 8192


def _doc(path: Path, mtime_ns: int, ctime_ns: int) -> tuple[str, dict[str, Any] | None]:
    key = (str(path), mtime_ns, ctime_ns)
    with _LOCK:
        hit = _DOCS.get(key)
    if hit is not None:
        return hit
    got = _load(path)
    if got[0] == "unreadable":
        return got
    with _LOCK:
        if len(_DOCS) >= _MAX_REMEMBERED:
            _DOCS.clear()
        _DOCS[key] = got
    return got


def _expl_one(path: Path, mtime_ns: int, ctime_ns: int) -> tuple[bool, tuple[str, str] | None]:
    """(whether the report cannot be read, (candidate, status) of a verified explanation report or None). The
    status is `INVALID_STATUS` when the report names a candidate and holds no status; a report that names no
    candidate belongs to none."""
    key = (str(path), mtime_ns, ctime_ns)
    with _LOCK:
        if key in _EXPL:
            return False, _EXPL[key]
    integrity, doc = _load(path)
    if integrity == "unreadable":
        return True, None
    found: tuple[str, str] | None = None
    if integrity == "verified" and doc is not None:
        cand, status = doc.get("candidate"), doc.get("status")
        if isinstance(cand, str):
            known = isinstance(status, str) and status in SEVERITY
            found = (cand, str(status) if known else INVALID_STATUS)
    with _LOCK:
        if len(_EXPL) >= _MAX_REMEMBERED:
            _EXPL.clear()
        _EXPL[key] = found
    return False, found


def _registry(doc: dict[str, Any]) -> tuple[str | None, int | None, str | None, set[str]]:
    """(registry model name, version, tracking run, the invalid ones) of a document's `run`."""
    run = doc.get("run")
    if run is None:
        return None, None, None, set()
    if not isinstance(run, dict):
        return None, None, None, {"registry_model", "registry_version", "mlflow_run"}
    name = run.get("mlflow_model_name")
    version = run.get("mlflow_model_version")
    mlrun = run.get("mlflow_run_id")
    invalid: set[str] = set()
    if name is not None and not (isinstance(name, str) and name):
        invalid.add("registry_model")
        name = None
    if version is not None and not (
        isinstance(version, int) and not isinstance(version, bool) and 0 <= version <= MAX_REGISTRY_VERSION
    ):
        invalid.add("registry_version")
        version = None
    if mlrun is not None and not isinstance(mlrun, str):
        invalid.add("mlflow_run")
        mlrun = None
    return name, version, mlrun, invalid


def _backend(doc: dict[str, Any]) -> tuple[dict[str, str] | None, set[str]]:
    """(the recorded inference backend, the invalid values of it)."""
    if doc.get("schema_version") == "factory.candidate/v1":
        return {"kind": "legacy", "format": "legacy"}, set()
    raw = doc.get("inference_backend")
    if raw is None:
        return None, set()
    if not isinstance(raw, dict):
        return None, {"inference_backend", "backend_format"}
    invalid = {
        metric
        for key, metric in (("kind", "inference_backend"), ("format", "backend_format"))
        if raw.get(key) is not None and not isinstance(raw[key], str)
    }
    return {
        k: raw[k] for k in ("kind", "library", "version", "format") if isinstance(raw.get(k), str)
    }, invalid


def _record(
    paths: FactoryPaths,
    path: Path,
    mtime_ns: int,
    ctime_ns: int,
    expl: dict[str, dict[str, int]],
) -> CandidateRecord:
    digest = "sha256:" + path.stem
    if _blocked(paths, path.parent):  # listed by its name only: nothing below a refused directory is opened
        return CandidateRecord(digest, "unreadable", _rel(paths, path))
    integrity, doc = _doc(path, mtime_ns, ctime_ns)
    rel = _rel(paths, path)
    if doc is None:
        return CandidateRecord(digest, integrity, rel)
    schema = doc.get("schema_version")
    case, model_id = doc.get("case"), doc.get("model_id")
    name, version, mlrun, invalid_run = _registry(doc)
    backend, invalid_backend = _backend(doc)
    card, card_path, card_refused = (
        _card(paths, digest, case, model_id)
        if isinstance(case, str) and isinstance(model_id, str)
        else (None, None, False)
    )
    counts = expl.get(digest, {})
    return CandidateRecord(
        digest=digest,
        integrity="verified",
        path=rel,
        schema=schema if isinstance(schema, str) else None,
        case=case_word(case),  # (a candidate frozen before the rename holds the old name: the same case)
        model_id=model_id if isinstance(model_id, str) else None,
        created_at=doc.get("created_at") if isinstance(doc.get("created_at"), str) else None,
        registry_name=name,
        registry_version=version,
        backend=backend,
        card_digest=card,
        card_path=card_path,
        explanations={k: n for k, n in counts.items() if k != INVALID_STATUS},
        mlflow_run=mlrun,
        card_refused=card_refused,
        invalid=frozenset(invalid_run | invalid_backend),
        explanations_invalid=counts.get(INVALID_STATUS, 0),
    )


def _signature(paths: FactoryPaths, listings: dict[str, list[tuple[str, int, int]]]) -> tuple[Any, ...]:
    cards = paths.reports / "model-cards"
    docs = paths.lineage / "docs"
    directories = [*(docs / k for k in (*KINDS, EXPLANATION_KIND)), *(cards / c for c in CASE_RECORD_NAMES)]
    return (
        # every (name, times) of every listing: a document changed in place changes the signature
        tuple((k, len(listings[k]), hash(tuple(sorted(listings[k])))) for k in (*KINDS, EXPLANATION_KIND)),
        tuple(_stamp(cards / c) for c in CASE_RECORD_NAMES),
        tuple(directory_state(paths.root, d) for d in directories),
        _stamp(docs / EXPLANATION_KIND),
    )


def _unlisted_reports(directory: Path) -> bool:
    """Whether there are explanation reports that no listing can offer for reading: the directory cannot be
    listed, or an entry with a report's name is not a regular file."""
    try:
        with os.scandir(directory) as it:
            return any(
                e.name.endswith(".json")
                and _HEX.fullmatch(e.name.removesuffix(".json")) is not None
                and not e.is_file(follow_symlinks=False)
                for e in it
            )
    except FileNotFoundError:
        return False
    except OSError:
        return True


def scan(paths: FactoryPaths, limit: int = MAX_SCANNED) -> ScanResult:
    """Every candidate in the store, newest first (by recorded creation time, then digest); at most
    `limit` documents are read (the newest by modification time), and the result says when that is fewer
    than exist. The result is cached until a directory changes."""
    docs = paths.lineage / "docs"
    listed = {k: _listing(docs / k) for k in (*KINDS, EXPLANATION_KIND)}
    listings = {k: entries for k, (entries, _failed) in listed.items()}
    unlisted = any(listed[k][1] for k in KINDS)
    sig = _signature(paths, listings)
    key = (str(paths.root), limit)
    with _LOCK:
        cached = _SCANS.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]

    expl_listing = listings[EXPLANATION_KIND]
    expl_read = _newest(expl_listing, limit)
    expl: dict[str, dict[str, int]] = {}
    blocked = _blocked(paths, docs / EXPLANATION_KIND)  # (asked once: both answers rest on one look)
    refused = blocked or listed[EXPLANATION_KIND][1] or _unlisted_reports(docs / EXPLANATION_KIND)
    if not blocked:
        for stem, mtime, ctime in expl_read:
            failed, found = _expl_one(docs / EXPLANATION_KIND / f"{stem}.json", mtime, ctime)
            refused = refused or failed
            if found is not None:
                counts = expl.setdefault(found[0], {})
                counts[found[1]] = counts.get(found[1], 0) + 1

    pairs = [(k, name, m, c) for k in KINDS for name, m, c in listings[k]]
    total = len(pairs)
    chosen = sorted(pairs, key=lambda e: (e[2], e[1]), reverse=True)[:limit]
    records = [_record(paths, docs / k / f"{name}.json", m, c, expl) for k, name, m, c in chosen]
    records.sort(key=lambda r: (r.created_at or "", r.digest), reverse=True)
    result = ScanResult(
        records=tuple(records),
        total=total,
        scanned=len(records),
        truncated=total > len(records),
        explanation_total=len(expl_listing),
        explanation_scanned=len(expl_read),
        explanation_truncated=len(expl_listing) > len(expl_read),
        explanation_refused=refused,
        unlisted=unlisted,
    )
    # a read that was refused or failed may succeed next time with nothing changed on disk: not remembered
    if not (refused or unlisted or any(r.integrity == "unreadable" or r.card_refused for r in records)):
        with _LOCK:
            _SCANS[key] = (sig, result)
    return result


def find(paths: FactoryPaths, digest: str, limit: int = MAX_SCANNED) -> CandidateRecord | None:
    """The candidate with this digest (a 64-hex digest), or None when no store holds it. When an entry of its
    name is not a regular file, or a directory that may hold it cannot be looked into, it is `unreadable`:
    that it does not exist is not known."""
    m = re.fullmatch(r"sha256:([0-9a-f]{64})", digest)
    if m is None:
        return None
    refused: Path | None = None
    for kind in KINDS:
        p = paths.lineage / "docs" / kind / f"{m.group(1)}.json"
        if _blocked(paths, p.parent):
            refused = refused or p
            continue
        try:
            st = p.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError:
            refused = refused or p
            continue
        if not stat.S_ISREG(st.st_mode):  # a link, a pipe or a directory is not a document: never opened
            refused = refused or p
            continue
        # one document: the explanation statuses of its reports are read from the (cached) scan
        result = scan(paths, limit)
        for r in result.records:
            if r.digest == digest:
                return r
        return _record(paths, p, st.st_mtime_ns, st.st_ctime_ns, {})
    return None if refused is None else CandidateRecord(digest, "unreadable", _rel(paths, refused))
