"""Data manifests, Data and Model Cards and the recorded case runs for the console (Y35, ADR-0077, design 17
section 8.5). View only: nothing here fetches, splits, writes a card, runs a step or writes anything.

What is read, and nothing else:

* `.factory/data/manifests/<asset id>.manifest.json` (`data.fetch.manifest_path`): the manifest documents of
  the fetched, generated and split data. The data files a manifest lists are never opened (so their digests
  are not checked here), their paths are not shown, and of a file recorded below the operator area nothing but
  its number leaves;
* the cards at the places the factory writes them: `docs/user/cards/data/<case>.md` (D02/D03),
  `docs/dev/report/cards/<case>/{data,model}-card.md` (Q04) and
  `.factory/reports/model-cards/<case>/<model>-<16 hex>.md` (R02). A card is free text that anyone who can
  write the file controls: of its content only the section headings the generators write (matched exactly),
  the number of other headings and the candidate digest of its identity line leave;
* the candidate documents of the lineage store, only to say whether a card's candidate exists (Y33's reader);
* the control ledger, read-only: the job records of the operation `report.case_step` and the events of the
  entity `case_step` (`report.casedriver`: `factory report case` and `factory report replay`), only the
  columns of `ALLOWED`. The text of a wait, an approval's note, role and actor, and a step's output log are
  not read into the answer. `factory smoke` and `factory demo` run directly leave no step record.

The operator area (`.factory/operator`), the data bodies (`.factory/data/raw`, `splits`) and the case-run logs
are never opened. Every file is refused (`readmodels.files`) when it or a directory down to it (the project
root included) is a symbolic link, when it is not a regular file, when it has more than one hard link, or when
it is larger than its bound. A record that cannot be read is never reported as absent, not run or 0.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.canonical import digest_bytes, loads_strict
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.contracts.manifests import DataManifest
from mlops_factory.layout import DATA_CARDS_DIR, REPORT_CARDS_DIR
from mlops_factory.paths import FactoryPaths

from . import data_reports_models as dm
from . import vocab
from .build import Sources, marker, measured_value, missing_value, parse_time, utcnow
from .dashboard import ReadModels
from .evaluations import Candidates
from .files import CARD_LIMIT, directory_state, file_problem, read_file
from .models import Measure, ScopeOnlyQuery
from .quick import when
from .scope import global_scope
from .wf_common import as_int, as_number, literal_words

MANIFEST_SUFFIX = ".manifest.json"
MANIFEST_LIMIT = 1024 * 1024  # a manifest file larger than this is refused (real ones are a few KiB)
MANIFEST_WINDOW = 500  # manifest files that can be listed (the first by name)
MAX_SPLITS = 10
MAX_FILES = 50  # files of one manifest listed
LOCAL_PER_CASE = 20  # local Model Cards listed per case (the newest by modification time)
MAX_COUNT = 10**12
MAX_SECONDS = 1e9
MAX_MIB = 1e9
EXIT_RANGE = (-(10**6), 10**6)
MAX_JOBS = 5000  # job records of case steps read at most (the newest)
MAX_EVENTS = 5000  # events of case steps read at most (the newest)
MAX_FIELD_BYTES = 300
MAX_RESULT_BYTES = 8 * 1024
BUSY_MS = 2000
SIDECARS = ("-journal", "-wal", "-shm")

NOTE_MANIFESTS = "data manifest files (read only)"
NOTE_CARDS = "card files (read only)"
NOTE_RUNS = "case run records of the control ledger (read only)"
NOTE_CUT = "more ledger records exist than were read"
NOTE_NOT_READ = "refused or unreadable: not read"
NOTE_UNASSIGNED = "ledger records that cannot be assigned exist: this number is not known"

# the records of `report.casedriver` (a test compares them with the owner)
OPERATION = "report.case_step"
ENTITY = "case_step"
RUN_LABELS: dict[str, str] = {"final": "case_run", "replay": "offline_replay"}
RUN_STEPS: dict[str, tuple[str, ...]] = {
    "case_run": ("setup", "doctor", "fetch", "check", "demo", "acceptance"),
    "offline_replay": ("smoke", "demo"),
}
PROFILES: tuple[str, ...] = ("lite", "standard", "extended")
JOB_STATES = vocab.JOB_STATES
_OPEN_STATES = frozenset({"planned", "reserved", "running"})
_ENTITY_RX = re.compile(r"([^:#]{1,64}):([^:#]{1,64}):([^:#]{1,64}):([^:#]{1,64})")
_KEY_RX = re.compile(_ENTITY_RX.pattern + r"#([1-9][0-9]{0,5})")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
# the table and columns of the ledger this reader may read; nothing else can be (see `_authorize`)
ALLOWED: dict[str, tuple[str, ...]] = {
    "jobs": (
        "job_id",
        "operation",
        "idempotency_key",
        "state",
        "exit_code",
        "failure_class",
        "result_json",
        "created_at",
        "updated_at",
    ),
    "events": ("seq", "entity", "entity_id", "kind"),
}
ALLOWED_FUNCTIONS = frozenset({"count", "length"})

# the headings the card generators write -> the id of the console (a test compares them with the generators)
HEADINGS: dict[str, str] = {
    "## Identity": "identity",
    "## Intended use": "intended_use",
    "## Uses outside the scope": "outside_scope",
    "## Data": "data",
    "### Data limits": "data_limits",
    "## Development metrics": "development_metrics",
    "## Parameter search (not tied to this candidate)": "search_not_tied",
    "## Parameter search (dev values are optimistic)": "search_optimistic",
    "## Acceptance evaluation": "acceptance_evaluation",
    "## Explanations": "explanations",
    "## Thresholds and pending decisions": "thresholds",
    "## Monitoring": "monitoring",
    "## Recovery": "recovery",
    "## Owners": "owners",
    "## Evidence": "evidence",
    "## 採否と現状（Q04）": "decision",
    "## 既知の限界（この検証で確認できないこと）": "report_limits",
    "## Sources and rights": "sources_rights",
    "## Split": "split",
    "## Columns the model must not use": "forbidden_columns",
    "## Time and labels": "time_labels",
    "## EDA (train/dev aggregates)": "eda_report",
    "## Known limits of the data": "data_known_limits",
    "## Facts from the files": "facts",
    "## Known limits": "known_limits",
    "## EDA (train/dev, aggregates)": "eda_split",
}
EXPLANATION_HEADING = re.compile(r"### Explanation report `sha256:[0-9a-f]{64}`")
_CANDIDATE_LINE = re.compile(r"\| candidate \| `(sha256:[0-9a-f]{64})` \|")
_LOCAL_NAME = re.compile(r"(.{1,128})-([0-9a-f]{16})\.md", re.DOTALL)

_KINDS = literal_words(dm.ManifestKind)


def recorded_time(value: object) -> datetime | None:
    """A recorded time that names its time zone (the manifest contract's `UtcDateTime`, the ledger's clock)
    and is plausible; a time without a zone, or a date alone, is not one."""
    if not isinstance(value, str) or len(value) > 40:
        return None
    parsed = parse_time(value)
    return None if parsed is None or parsed.tzinfo is None else when(value)


def _source(src: Sources, directory: str, state: str, note: str) -> str:
    """The source of a directory: said to be present only when it was read."""
    return src.book.file(
        directory,
        None,
        present=state == "present",
        kind="directory",
        note=note if state in ("present", "missing") else NOTE_NOT_READ,
    )


def _word(value: str, words: Sequence[str]) -> tuple[str, int | None]:
    """(the word itself, None) when it is in the vocabulary, else (its marker, its number of characters)."""
    return (value, None) if value in words else (marker(value), len(value))


# ----------------------------------------------------------------------------- the manifests

_HUGE = object()  # an integer too long to be a count
_REPEATED = object()  # a key written twice: neither value is taken


def _parse_int(text: str) -> object:
    return int(text) if len(text) <= 20 else _HUGE


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        out[key] = _REPEATED if key in out else value
    return out


def _json_document(data: bytes) -> object:
    return json.loads(data.decode("utf-8"), parse_int=_parse_int, object_pairs_hook=_pairs)


class _Fields:
    """The values of one manifest, each checked on its own: a value that is not what the contract holds is
    left out and its field named."""

    def __init__(self) -> None:
        self.invalid: list[str] = []

    def reject(self, name: str) -> None:
        if name not in self.invalid:
            self.invalid.append(name)

    def word(self, name: str, value: object, words: Sequence[str]) -> tuple[str | None, int | None]:
        if value is None:
            return None, None
        if not isinstance(value, str) or not value.strip():
            self.reject(name)
            return None, None
        return _word(value, words)

    def whole(self, name: str, value: object) -> int | None:
        if value is None:
            return None
        n = as_int(value, 0, MAX_COUNT)
        if n is None:
            self.reject(name)
        return n

    def time(self, name: str, value: object) -> datetime | None:
        if value is None:
            return None
        t = recorded_time(value)
        if t is None:
            self.reject(name)
        return t

    def length(self, name: str, value: object) -> int | None:
        if value is None:
            return None
        if not isinstance(value, list):
            self.reject(name)
            return None
        return len(value)


def _source_kind(url: str) -> str:
    for scheme in ("https", "derived", "generated", "review", "feedback"):
        if url.startswith(scheme + "://"):
            return scheme
    return "other"


def _split_counts(f: _Fields, value: object) -> tuple[list[dm.ManifestSplitCount] | None, int]:
    if value is None:
        return None, 0
    if not isinstance(value, dict):
        f.reject("split_counts")
        return None, 0
    known = [k for k in dm.SPLIT_NAMES if k in value]
    others = sorted(k for k in value if k not in dm.SPLIT_NAMES)
    out: list[dm.ManifestSplitCount] = []
    for key in value:  # every entry is checked, listed or not
        if as_int(value[key], 0, MAX_COUNT) is None:
            f.reject("split_counts")
    for key in [*known, *others][:MAX_SPLITS]:
        shown, length = _word(key, dm.SPLIT_NAMES)
        out.append(
            dm.ManifestSplitCount(
                split_name=shown, split_name_length=length, row_count=as_int(value[key], 0, MAX_COUNT)
            )
        )
    return out, max(0, len(value) - MAX_SPLITS)


def _exclusions(f: _Fields, value: object) -> tuple[int | None, int | None]:
    """(the number of exclusion entries, the rows they exclude); no sum when one count is not a count."""
    if value is None:
        return None, None
    if not isinstance(value, list):
        f.reject("exclusions")
        return None, None
    counts = [as_int(e.get("count"), 0, MAX_COUNT) if isinstance(e, dict) else None for e in value]
    total = sum(c for c in counts if c is not None)
    if any(c is None for c in counts) or total > MAX_COUNT:
        f.reject("exclusions")
        return len(value), None
    return len(value), total


def _file_area(path: object) -> str:
    if not isinstance(path, str) or not path:
        return "invalid"
    parts = path.replace("\\", "/").split("/")
    if any(p.casefold() == "operator" for p in parts):
        return "operator_area"
    if path.startswith("/") or ".." in parts:
        return "invalid"
    return "listed"


def _files(f: _Fields, value: object) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, list):
        f.reject("files")
        return {}
    areas = [_file_area(e.get("path") if isinstance(e, dict) else None) for e in value]
    items: list[dm.ManifestFileItem] = []
    for index, entry in enumerate(value):
        area = areas[index]
        digest = size = None
        if area == "listed":
            raw = entry.get("digest")
            digest = raw if isinstance(raw, str) and _DIGEST.fullmatch(raw) else None
            size = as_int(entry.get("bytes"), 0, MAX_COUNT)
            if digest is None or size is None:
                area = "invalid"
        if area == "invalid":
            f.reject("files")
        if index < MAX_FILES:
            items.append(dm.ManifestFileItem(file_state=area, file_digest=digest, size_bytes=size))  # ty: ignore[invalid-argument-type]
    return {
        "file_count": len(value),
        "files": items,
        "files_not_listed": max(0, len(value) - MAX_FILES),
        # an entry whose path cannot be judged may lie there: then no number is given, never a smaller one
        "operator_file_count": None if "invalid" in areas else sum(a == "operator_area" for a in areas),
    }


def _contract(data: bytes) -> str | None:
    """The content digest of the document when it is strict JSON (no repeated key, no NaN) and satisfies the
    manifest contract, else None."""
    try:
        loads_strict(data.decode("utf-8"))
        return DataManifest.model_validate_json(data).content_digest()
    except Exception:  # noqa: BLE001 - any document the contract does not accept has no contract digest
        return None


def _manifest_values(data: bytes, doc: dict[str, Any], stem: str) -> dict[str, Any]:
    f = _Fields()
    out: dict[str, Any] = {"manifest_state": "read", "file_digest": digest_bytes(data)}
    digest = _contract(data)
    out["contract_check"] = "invalid" if digest is None else "valid"
    out["manifest_digest"] = digest
    raw_id = doc.get("asset_id")
    out["asset_id"], out["asset_id_length"] = f.word("asset_id", raw_id, dm.ASSET_IDS)
    out["name_matches"] = raw_id == stem if isinstance(raw_id, str) else None
    for name, words in (("kind", _KINDS), ("case", CASES)):
        value = doc.get(name)
        if value is not None and (not isinstance(value, str) or value not in words):
            f.reject(name)
            value = None
        out[name] = value
    source = doc.get("source")
    if source is not None and not isinstance(source, dict):
        f.reject("source")
        source = None
    if source is not None:
        out["publisher"], out["publisher_length"] = f.word(
            "publisher", source.get("publisher"), dm.PUBLISHERS
        )
        out["license_name"], out["license_length"] = f.word(
            "license_name", source.get("license"), dm.LICENSES
        )
        url = source.get("url")
        out["source_url"], out["source_url_length"] = f.word("source_url", url, dm.SOURCE_URLS)
        if out["source_url"] is not None:
            out["source_kind"] = _source_kind(str(url))
        out["retrieved_at"] = f.time("retrieved_at", source.get("retrieved_at"))
    out["created_at"] = f.time("created_at", doc.get("created_at"))
    out["row_count"] = f.whole("row_count", doc.get("row_count"))
    out["split_counts"], out["split_counts_not_listed"] = _split_counts(f, doc.get("split_counts"))
    out["exclusion_count"], out["excluded_row_count"] = _exclusions(f, doc.get("exclusions"))
    out.update(_files(f, doc.get("files")))
    out["parent_count"] = f.length("parents", doc.get("parents"))
    out["note_count"] = f.length("notes", doc.get("notes"))
    out["invalid_fields"] = f.invalid
    return out


def manifest_item(path: Path, name: str, sid: str) -> dm.ManifestItem:
    """One manifest file; whatever is wrong with it refuses it alone (or one field of it)."""
    stem = name.removesuffix(MANIFEST_SUFFIX)
    shown, length = _word(stem, dm.ASSET_IDS)
    base: dict[str, Any] = {"file_asset_id": shown, "file_asset_id_length": length, "source_ids": [sid]}

    def refused(problem: str) -> dm.ManifestItem:
        return dm.ManifestItem(**base, manifest_state="refused", problem=problem, invalid_fields=[])  # ty: ignore[invalid-argument-type]

    read = read_file(path, MANIFEST_LIMIT)
    if read.data is None:  # (a file that disappeared after the listing is not read, not absent)
        return refused("unreadable" if read.problem in (None, "missing") else str(read.problem))
    try:
        doc = _json_document(read.data)
    except (ValueError, RecursionError):  # not UTF-8, not JSON, nested too deeply
        return refused("invalid_json")
    if not isinstance(doc, dict) or doc.get("schema_version") != "factory.manifest.data/v1":
        return refused("not_a_manifest")
    try:
        return dm.ManifestItem(**base, **_manifest_values(read.data, doc, stem))
    except Exception:  # noqa: BLE001 - a manifest that cannot be shown is refused, not the whole list
        return refused("unreadable")


def _manifest_names(directory: Path) -> list[str] | None:
    try:
        with os.scandir(directory) as it:
            return sorted(e.name for e in it if e.name.endswith(MANIFEST_SUFFIX))
    except OSError:
        return None


def manifests(rm: ReadModels, q: dm.ManifestsQuery) -> dm.ManifestsResponse:
    paths = rm.paths
    src = Sources()
    directory = paths.data / "manifests"
    state, problem = directory_state(paths.root, directory)
    names = _manifest_names(directory) if state == "present" else None
    if state == "present" and names is None:
        state, problem = "unreadable", "unreadable"
    sid = _source(src, ".factory/data/manifests", state, NOTE_MANIFESTS)
    src.use([sid])
    common: dict[str, Any] = {"scope": global_scope(q), "offset": q.offset, "limit": q.limit}
    if names is None:
        return dm.ManifestsResponse(
            generated_at=utcnow(),
            sources=src.items(),
            total=missing_value("total", "unavailable", "count", [sid], src),
            refused=missing_value("refused", "unavailable", "count", [sid], src),
            store=state,  # ty: ignore[invalid-argument-type]
            problem=problem,  # ty: ignore[invalid-argument-type]
            items=None,
            **common,
        )
    window = names[:MANIFEST_WINDOW]
    items = [manifest_item(directory / n, n, sid) for n in window[q.offset : q.offset + q.limit]]
    return dm.ManifestsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        total=measured_value("total", len(names), "count", [sid], src),
        refused=measured_value(
            "refused", sum(i.manifest_state == "refused" for i in items), "count", [sid], src
        ),
        store="present",
        items=items,
        not_listed=len(names) - len(window),
        beyond_window=len(names) > len(window) and q.offset >= len(window),
        **common,
    )


# ----------------------------------------------------------------------------- the cards


@dataclass(frozen=True)
class CardContent:
    title_state: str
    model: str | None  # the model the title names (a Model Card with the generated title)
    sections: list[str] | None
    others: int | None
    candidates: list[str]


def _title_pattern(kind: str, place: str, case: str) -> re.Pattern[str]:
    if kind == "model_card":
        return re.compile(rf"# Model Card: {re.escape(case)} / `([^`]{{1,128}})`")
    word = "card" if place == "split_card" else "Card"
    return re.compile(rf"# Data {word}: {re.escape(case)}")


def parse_card(data: bytes, kind: str, place: str, case: str) -> CardContent:
    """What of a card's content may leave: whether its title is the generator's, the headings of the closed
    list, the number of other headings and the candidate digests its identity lines name."""
    try:
        lines = [line.rstrip("\r ") for line in data.decode("utf-8").split("\n")]
    except UnicodeDecodeError:
        return CardContent("not_utf8", None, None, None, [])
    title = _title_pattern(kind, place, case).fullmatch(lines[0] if lines else "")
    sections: list[str] = []
    others = 0
    candidates: list[str] = []  # at most two are kept: none, one or several is all that is said
    for line in lines:
        if line.startswith(("## ", "### ")):
            found = HEADINGS.get(line)
            if found is None and EXPLANATION_HEADING.fullmatch(line):
                found = "explanation_report"
            if found is None:
                others += 1
            elif found not in sections:
                sections.append(found)
        elif (
            (m := _CANDIDATE_LINE.fullmatch(line)) is not None
            and len(candidates) < 2
            and m.group(1) not in candidates
        ):
            candidates.append(m.group(1))
    return CardContent(
        "as_generated" if title else "other",
        title.group(1) if title is not None and kind == "model_card" else None,
        sections,
        others,
        candidates,
    )


class _CandidateLookup:
    """Whether a candidate a card names has a document (read only when a card names one)."""

    def __init__(self, rm: ReadModels) -> None:
        self.rm = rm
        self.found: Candidates | None = None

    def state(self, digest: str) -> str:
        try:
            if self.found is None:
                self.found = Candidates(self.rm)
            return self.found.get(digest)[1]
        except Exception:  # noqa: BLE001 - nothing can be said about it, never that it does not exist
            return "unreadable"


@dataclass(frozen=True)
class _Slot:
    kind: str
    place: str
    case: str
    directory: Path
    name: str
    prefix: str | None = None  # a local card: the 16 hex of its file name
    model: str | None = None  # a local card: the model of its file name


def _modified(mtime: float | None) -> datetime | None:
    if mtime is None:
        return None
    try:
        return when(datetime.fromtimestamp(mtime, UTC).isoformat())
    except (OverflowError, OSError, ValueError):
        return None


def _card_path(paths: FactoryPaths, slot: _Slot) -> str | None:
    """The path of the card, when every part of it is of a closed vocabulary."""
    if slot.model is not None and slot.model not in vocab.ALL_MODELS:
        return None
    return (slot.directory / slot.name).relative_to(paths.root).as_posix()


def card_item(
    paths: FactoryPaths,
    slot: _Slot,
    directory: tuple[str, str | None],
    lookup: _CandidateLookup,
    sid: str,
) -> dm.CardItem:
    base: dict[str, Any] = {
        "card_kind": slot.kind,
        "place": slot.place,
        "case": slot.case,
        "card_path": _card_path(paths, slot),
        "name_digest_prefix": slot.prefix,
        "source_ids": [sid],
    }
    if slot.model is not None:
        base["model_id"], base["model_id_length"] = _word(slot.model, vocab.ALL_MODELS)
    state, problem = directory
    if state == "missing":
        return dm.CardItem(**base, card_state="not_generated")
    if state != "present":
        return dm.CardItem(**base, card_state=state, problem=problem)  # ty: ignore[invalid-argument-type]
    read = read_file(slot.directory / slot.name, CARD_LIMIT)
    if read.data is None:
        if read.problem == "missing" and slot.place != "local_card":
            return dm.CardItem(**base, card_state="not_generated")
        if read.problem in (None, "missing", "unreadable"):
            return dm.CardItem(**base, card_state="unreadable", problem="unreadable")
        return dm.CardItem(**base, card_state="refused", problem=read.problem)  # ty: ignore[invalid-argument-type]
    try:
        content = parse_card(read.data, slot.kind, slot.place, slot.case)
        title = content.title_state
        if slot.place == "local_card" and title == "as_generated" and content.model != slot.model:
            title = "other"  # the title names another model than the file does
        if slot.model is None and content.model is not None:
            base["model_id"], base["model_id_length"] = _word(content.model, vocab.ALL_MODELS)
        values: dict[str, Any] = {
            "card_state": "present",
            "size_bytes": len(read.data),
            "file_digest": digest_bytes(read.data),
            "modified_at": _modified(read.mtime),
            "title_state": title,
            "section_ids": content.sections,
            "other_heading_count": content.others,
        }
        if content.sections is not None:
            n = len(content.candidates)
            values["candidate_line"] = "none" if n == 0 else "one" if n == 1 else "several"
            if n == 1:
                digest = content.candidates[0]
                values["candidate"] = digest
                values["candidate_state"] = lookup.state(digest)
                if slot.prefix is not None:
                    values["name_matches_candidate"] = digest.removeprefix("sha256:")[:16] == slot.prefix
        return dm.CardItem(**base, **values)
    except Exception:  # noqa: BLE001 - a card that cannot be shown is refused, not the whole list
        return dm.CardItem(**base, card_state="unreadable", problem="unreadable")


def _folders(base: Path, case: str) -> list[Path]:
    """The directories of a case under `base`, the new name's first. What was written before the rename lies
    under the old name of the same case: both directories belong to the case, neither hides the other."""
    return [base / n for n in reversed(vocab.case_names(case))]


def _held(base: Path, case: str, filename: str) -> Path:
    """The directory a card file of a case is read from: the one that holds the file (the new name's first),
    else the first directory that is there at all (its state is then what the card says), else the new
    name's."""
    folders = _folders(base, case)
    for folder in folders:
        if os.path.isfile(folder / filename):  # (False, not an error, for what cannot be looked at)
            return folder
    for folder in folders:
        if os.path.lexists(folder):
            return folder
    return folders[0]


def _slots(paths: FactoryPaths) -> list[_Slot]:
    split_dir = paths.root / DATA_CARDS_DIR
    out: list[_Slot] = []
    for case in CASES:
        # a file written before the rename lies under the old name of the case: the same case, one slot,
        # the new name's file when both are there
        split_name = next(
            (f"{n}.md" for n in reversed(vocab.case_names(case)) if os.path.isfile(split_dir / f"{n}.md")),
            f"{case}.md",
        )
        out.append(_Slot("data_card", "split_card", case, split_dir, split_name))
        for kind, name in (("data_card", "data-card.md"), ("model_card", "model-card.md")):
            report_dir = _held(paths.root / REPORT_CARDS_DIR, case, name)
            out.append(_Slot(kind, "report_card", case, report_dir, name))
    return out


def _local_names(directory: Path) -> tuple[list[tuple[int, str, re.Match[str]]], int] | None:
    """((mtime, name, match) of every file with a card's name, the number of other entries); None when the
    directory cannot be listed."""
    cards: list[tuple[int, str, re.Match[str]]] = []
    others = 0
    try:
        with os.scandir(directory) as it:
            for entry in it:
                m = _LOCAL_NAME.fullmatch(entry.name)
                if m is None:
                    others += 1
                    continue
                try:
                    mtime = entry.stat(follow_symlinks=False).st_mtime_ns
                except OSError:
                    mtime = 0
                cards.append((mtime, entry.name, m))
    except OSError:
        return None
    return cards, others


def cards(rm: ReadModels, q: ScopeOnlyQuery) -> dm.CardsResponse:
    paths = rm.paths
    src = Sources()
    lookup = _CandidateLookup(rm)

    def source(directory: Path, state: str) -> str:
        rel = directory.relative_to(paths.root).as_posix()
        sid = _source(src, rel, state, NOTE_CARDS)
        src.use([sid])
        return sid

    slots: list[dm.CardItem] = []
    states: dict[Path, tuple[str, str | None]] = {}
    for slot in _slots(paths):
        if slot.directory not in states:
            states[slot.directory] = directory_state(paths.root, slot.directory)
        directory = states[slot.directory]
        sid = source(slot.directory, directory[0])
        slots.append(card_item(paths, slot, directory, lookup, sid))
    stores: list[dm.LocalCardStoreItem] = []
    local: list[dm.CardItem] = []
    for case in CASES:
        # the cards of a case lie under the new name's directory and the old name's: both are listed and
        # merged (a name in both is the new one's); a directory that cannot be read is said, never left out
        listings: list[
            tuple[Path, str, str | None, tuple[list[tuple[int, str, re.Match[str]]], int] | None]
        ] = []
        for folder in _folders(paths.reports / "model-cards", case):
            state, problem = directory_state(paths.root, folder)
            if state == "missing" and listings:
                continue  # (only the new name's directory is said to be missing)
            listed = _local_names(folder) if state == "present" else None
            if state == "present" and listed is None:
                state, problem = "unreadable", "unreadable"
            listings.append((folder, state, problem, listed))
        sids = {folder: source(folder, state) for folder, state, _p, _l in listings}
        broken = next(((s, pr) for _f, s, pr, _l in listings if s not in ("present", "missing")), None)
        present = [(f, listed) for f, s, _p, listed in listings if s == "present" and listed is not None]
        if broken is not None or not present:
            state, problem = broken if broken is not None else (listings[0][1], listings[0][2])
            stores.append(dm.LocalCardStoreItem(case=case, store=state, problem=problem))  # ty: ignore[invalid-argument-type]
            continue
        by_name: dict[str, tuple[int, str, re.Match[str], Path]] = {}
        others = 0
        for folder, (names, other) in ((f, lst) for f, lst in present if lst is not None):
            others += other
            for mtime, name, m in names:
                by_name.setdefault(name, (mtime, name, m, folder))  # (the new name's directory is first)
        found = list(by_name.values())
        newest = sorted(found, key=lambda e: (e[0], e[1]), reverse=True)[:LOCAL_PER_CASE]
        stores.append(
            dm.LocalCardStoreItem(
                case=case,  # ty: ignore[invalid-argument-type]
                store="present",
                card_count=len(found),
                not_listed=len(found) - len(newest),
                unrecognised_count=others,
            )
        )
        for _mtime, name, m, folder in newest:
            slot = _Slot("model_card", "local_card", case, folder, name, prefix=m.group(2), model=m.group(1))
            local.append(card_item(paths, slot, ("present", None), lookup, sids[folder]))
    return dm.CardsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=global_scope(q),
        slots=slots,
        local_stores=stores,
        local_cards=local,
    )


# ----------------------------------------------------------------------------- the case runs


def ledger_state(paths: FactoryPaths) -> tuple[str, str | None]:
    """Whether the control ledger can be opened: a regular file below real directories, with regular files
    beside it (SQLite opens an existing one: a pipe would block the reader for ever)."""
    db = paths.control_db
    state, problem = directory_state(paths.root, db.parent)
    if state != "present":
        return state, problem
    for path in (db, *(db.with_name(db.name + s) for s in SIDECARS)):
        try:
            st = path.lstat()
        except FileNotFoundError:
            if path == db:
                return "missing", None
            continue
        except OSError:
            return "unreadable", "unreadable"
        if (why := file_problem(st)) is not None:
            return "refused", why
    return "present", None


def _authorize(action: int, first: str | None, second: str | None, _db: str | None, _src: str | None) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and str(second).lower() in ALLOWED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and first in ALLOWED and (not second or second in ALLOWED[str(first)]):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _decode(raw: bytes) -> str | bytes:
    """A stored TEXT value; one that is not UTF-8 stays bytes (and is refused where it is used)."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw


@contextmanager
def open_ledger(paths: FactoryPaths) -> Generator[sqlite3.Connection]:
    """A read-only connection restricted to the allowlisted columns; `sqlite3.Error` when it cannot be."""
    conn = sqlite3.connect(
        paths.control_db.resolve().as_uri() + "?mode=ro",
        uri=True,
        timeout=BUSY_MS / 1000,
        check_same_thread=False,
    )
    try:
        conn.text_factory = _decode
        conn.execute("PRAGMA query_only=1")
        conn.execute(f"PRAGMA busy_timeout={BUSY_MS}")
        for table, columns in ALLOWED.items():
            have = {str(r[1]) for r in conn.execute(f'PRAGMA table_info("{table}")')}
            if not set(columns) <= have:
                raise sqlite3.DatabaseError("the ledger lacks a table or a column")
        conn.execute("BEGIN")  # every query of one answer reads the same state of the ledger
        conn.set_authorizer(_authorize)
        yield conn
    finally:
        with contextlib.suppress(sqlite3.Error):
            conn.close()


def _bounded(column: str, limit: int = MAX_FIELD_BYTES) -> str:
    """A column read only up to `limit` bytes; a longer one reads as a blob (refused)."""
    return f"CASE WHEN length(CAST({column} AS BLOB)) > {limit} THEN X'00' ELSE {column} END"


@dataclass(frozen=True)
class Attempt:
    n: int
    state: object
    failure_class: object
    exit_code: object
    result: object
    updated_at: object


@dataclass(frozen=True)
class Records:
    jobs: list[Sequence[Any]]  # newest first
    job_total: int
    events: list[Sequence[Any]]  # newest first
    event_total: int


def read_records(paths: FactoryPaths) -> Records:
    with open_ledger(paths) as conn:
        jobs = conn.execute(
            f"SELECT {_bounded('idempotency_key')}, {_bounded('state')}, {_bounded('failure_class')},"  # noqa: S608
            f" {_bounded('exit_code')}, {_bounded('result_json', MAX_RESULT_BYTES)}, {_bounded('updated_at')}"
            " FROM jobs WHERE operation = ? ORDER BY created_at DESC, job_id LIMIT ?",
            (OPERATION, MAX_JOBS),
        ).fetchall()
        job_total = conn.execute("SELECT count(*) FROM jobs WHERE operation = ?", (OPERATION,)).fetchone()[0]
        events = conn.execute(
            f"SELECT seq, {_bounded('entity_id')}, {_bounded('kind')} FROM events"  # noqa: S608
            " WHERE entity = ? ORDER BY seq DESC LIMIT ?",
            (ENTITY, MAX_EVENTS),
        ).fetchall()
        event_total = conn.execute("SELECT count(*) FROM events WHERE entity = ?", (ENTITY,)).fetchone()[0]
    return Records(jobs, int(job_total), events, int(event_total))


# a step of a run: (kind of run, case, profile, step)
Cell = tuple[str, str, str, str]


@dataclass
class Folded:
    attempts: dict[Cell, list[Attempt]] = field(default_factory=dict)
    latest: dict[Cell, str] = field(default_factory=dict)  # the newest wait or approval event of a step
    jobs_unattributed: int = 0
    events_unattributed: int = 0
    unlisted: int = 0
    other: set[tuple[str, str]] = field(default_factory=set)  # (kind, case) with records that are not listed
    seen: set[tuple[str, str, str]] = field(default_factory=set)  # (kind, case, profile) with a listed record
    jobs_cut: bool = False
    events_cut: bool = False

    @property
    def unattributed(self) -> int:
        return self.jobs_unattributed + self.events_unattributed

    @property
    def incomplete(self) -> bool:
        """Whether a record may exist that no step shows: not read, or not assignable. Then no absence of a
        record is claimed anywhere."""
        return self.jobs_cut or self.events_cut or self.unattributed > 0


def _cell_of(f: Folded, parts: Sequence[str]) -> Cell | None:
    """The listed step a record names; a record of another label, case, profile or step is only counted."""
    label, case, profile, step = parts
    case = vocab.case_word(case) or case  # (a record from before the rename holds the old name)
    kind = RUN_LABELS.get(label)
    if kind is not None and case in CASES and profile in PROFILES and step in RUN_STEPS[kind]:
        f.seen.add((kind, case, profile))
        return kind, case, profile, step
    f.unlisted += 1
    if kind is not None and case in CASES:
        f.other.add((kind, case))
    return None


def fold(records: Records) -> Folded:
    f = Folded(
        jobs_cut=records.job_total > len(records.jobs),
        events_cut=records.event_total > len(records.events),
    )
    for key, state, failure, exit_code, result, updated in records.jobs:
        m = _KEY_RX.fullmatch(key) if isinstance(key, str) else None
        if m is None:
            f.jobs_unattributed += 1
            continue
        cell = _cell_of(f, m.groups()[:4])
        if cell is not None:
            attempt = Attempt(int(m.group(5)), state, failure, exit_code, result, updated)
            f.attempts.setdefault(cell, []).append(attempt)
    for _seq, entity, kind in records.events:
        m = _ENTITY_RX.fullmatch(entity) if isinstance(entity, str) else None
        if m is None or not isinstance(kind, str):
            f.events_unattributed += 1
            continue
        cell = _cell_of(f, m.groups())
        if cell is not None and kind in ("waiting_human", "approved"):
            f.latest.setdefault(cell, kind)
    return f


def _step_state(f: Folded, cell: Cell, attempts: list[Attempt]) -> tuple[str, Attempt | None]:
    """The state of a step by the owner's rules (`CaseDriver._view`), `unknown` when a record that cannot be
    read may change it. A success is final: it stands whatever else cannot be read."""
    done = [a for a in attempts if a.state == "succeeded"]
    if done:
        return "done", min(done, key=lambda a: a.n)
    if f.jobs_cut or f.jobs_unattributed:
        return "unknown", None
    if any(not isinstance(a.state, str) or a.state not in JOB_STATES for a in attempts):
        return "unknown", None
    events_doubt = bool(f.events_unattributed) or (f.events_cut and cell not in f.latest)
    wait = f.latest.get(cell)
    if not attempts:
        if events_doubt:
            return "unknown", None
        return ("waiting_human" if wait == "waiting_human" else "not_run"), None
    last = max(attempts, key=lambda a: a.n)
    if last.state in _OPEN_STATES:
        return "unfinished", last
    if last.state == "lost":
        return "interrupted", last
    if last.state == "cancelled":
        if isinstance(last.failure_class, bytes):
            return "unknown", None
        if last.failure_class == "waiting_human":
            if events_doubt:
                return "unknown", None
            return ("approved_not_rerun" if wait == "approved" else "waiting_human"), last
    return "failed", last


def _values(attempt: Attempt) -> dict[str, Any]:
    """The recorded values of one attempt, each checked on its own."""
    invalid: list[str] = []
    out: dict[str, Any] = {}
    if attempt.exit_code is not None:
        out["exit_code"] = as_int(attempt.exit_code, *EXIT_RANGE)
        if out["exit_code"] is None:
            invalid.append("exit_code")
    if attempt.updated_at is not None:
        out["updated_at"] = recorded_time(attempt.updated_at)
        if out["updated_at"] is None:
            invalid.append("updated_at")
    raw = attempt.result
    if raw is not None:
        result: object = None
        if isinstance(raw, str):
            with contextlib.suppress(ValueError, RecursionError):
                result = json.loads(raw, parse_int=_parse_int, object_pairs_hook=_pairs)
        if not isinstance(result, dict):
            invalid += ["duration_seconds", "peak_rss_mib", "output_digest"]
        else:
            for name, high in (("duration_seconds", MAX_SECONDS), ("peak_rss_mib", MAX_MIB)):
                value = result.get(name)
                if value is None:
                    continue
                number = as_number(value)
                if number is None or not 0 <= number <= high:
                    invalid.append(name)
                else:
                    out[name] = float(number)
            digest = result.get("output_digest")
            if digest is not None:
                if isinstance(digest, str) and _DIGEST.fullmatch(digest):
                    out["output_digest"] = digest
                else:
                    invalid.append("output_digest")
    out["invalid_fields"] = invalid
    return out


def step_item(f: Folded, cell: Cell, *, unlisted_only: bool) -> dm.CaseStepItem:
    """One step. `unlisted_only`: the case has records of this kind only outside the listed steps."""
    attempts = f.attempts.get(cell, [])
    state, chosen = _step_state(f, cell, attempts)
    if unlisted_only and state == "not_run":
        state = "unknown"
    count = None if state == "unknown" or f.jobs_cut or f.jobs_unattributed else len(attempts)
    values: dict[str, Any] = {"invalid_fields": []} if chosen is None else _values(chosen)
    return dm.CaseStepItem(step=cell[3], step_state=state, attempt_count=count, **values)  # ty: ignore[invalid-argument-type]


def run_items(f: Folded) -> list[dm.CaseRunItem]:
    out: list[dm.CaseRunItem] = []
    for kind, steps in RUN_STEPS.items():
        for case in CASES:
            seen: list[str | None] = [p for p in PROFILES if (kind, case, p) in f.seen]
            # while a record may be missing from view, every listed profile has its row: none disappears
            shown: list[str | None] = list(PROFILES) if f.incomplete else seen or [None]
            for profile in shown:
                if profile in seen:
                    basis = "recorded"
                elif f.incomplete:
                    basis = "not_established"
                else:
                    basis = "only_unlisted" if (kind, case) in f.other else "none"
                items = [
                    step_item(f, (kind, case, profile or "", step), unlisted_only=basis == "only_unlisted")
                    for step in steps
                ]
                found = {i.step_state for i in items}
                if "unknown" in found:
                    summary, done = "unknown", None
                else:
                    done = sum(i.step_state == "done" for i in items)
                    summary = (
                        "all_done" if done == len(items) else "not_run" if found == {"not_run"} else "partial"
                    )
                out.append(
                    dm.CaseRunItem(
                        run_kind=kind,  # ty: ignore[invalid-argument-type]
                        case=case,  # ty: ignore[invalid-argument-type]
                        profile=profile,  # ty: ignore[invalid-argument-type]
                        profile_basis=basis,
                        run_state=summary,
                        done_count=done,
                        step_total=len(items),
                        steps=items,
                    )
                )
    return out


def runs(rm: ReadModels, q: ScopeOnlyQuery) -> dm.RunsResponse:
    paths = rm.paths
    src = Sources()
    state, problem = ledger_state(paths)
    folded: Folded | None = None
    total = 0
    items: list[dm.CaseRunItem] | None = None
    if state == "present":
        try:
            records = read_records(paths)
            folded = fold(records)
            items = run_items(folded)
            total = records.job_total + records.event_total
        except (sqlite3.Error, OverflowError, ValueError, TypeError):
            state, problem, folded, items = "unreadable", "unreadable", None, None
    # a table is said to be present only when it was read
    sids = [
        src.book.rows(table, note=NOTE_RUNS)
        if folded is not None
        else src.book.table(table, present=False, note=NOTE_RUNS if state == "missing" else NOTE_NOT_READ)
        for table in ("jobs", "events")
    ]
    src.use(sids)

    def record_measure(metric: str, value: int, *, unknown: str | None = None) -> Measure:
        if folded is None:
            return missing_value(metric, "unavailable", "count", sids, src)
        if unknown is not None:  # counted among what could be read or assigned: not the number of all
            return missing_value(metric, "unavailable", "count", sids, src, note=unknown)
        return measured_value(metric, value, "count", sids, src)

    cut = folded is not None and (folded.jobs_cut or folded.events_cut)
    unassigned = 0 if folded is None else folded.unattributed
    return dm.RunsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=global_scope(q),
        store=state,  # ty: ignore[invalid-argument-type]
        problem=problem,  # ty: ignore[invalid-argument-type]
        items=items,
        record_count=record_measure("case_record_count", total),
        unattributed=record_measure("unattributed_records", unassigned, unknown=NOTE_CUT if cut else None),
        unlisted=record_measure(
            "unlisted_records",
            0 if folded is None else folded.unlisted,
            unknown=NOTE_CUT if cut else NOTE_UNASSIGNED if unassigned else None,
        ),
        truncated=cut,
        complete=folded is not None and not folded.incomplete,
    )


__all__ = [
    "ALLOWED",
    "HEADINGS",
    "RUN_LABELS",
    "RUN_STEPS",
    "cards",
    "manifests",
    "open_ledger",
    "parse_card",
    "runs",
]
