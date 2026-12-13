"""Evaluation reports, acceptance results and a candidate's recorded dev metrics for the console (Y33,
ADR-0077, design 17 section 8.3). View only: nothing here runs, admits or re-checks an evaluation, issues or
revokes a permit, or writes anything.

What is read, and nothing else:

* the evaluator's published report store, `.factory/reports/evaluation/reports/<hex>.json` (one canonical
  `EvaluationReport` per file, `interfaces.evaluation`). A file is verified as its owner verifies it
  (`load_report`: strict JSON, the report model, and the content digest of the parsed report equals the
  name); a link, another kind of file, an oversized or unreadable one, another schema or another digest
  refuses that report only, with the reason. A link or a non-directory at any directory on the way refuses
  the store;
* the evaluation contracts of the cases (current and history files), to name the interval method and the
  primary metric of the contract a report names by digest (its thresholds are not shown);
* the control ledger, read-only: the intake rows (`evaluation_intake`; the request id, the inputs and the
  outcome are not selected) and the permits that name a report (`release_permits`; no approver, no request);
* the candidate documents of the lineage store (case and model of a report's candidate) and, for a candidate's
  dev metrics, the latest metrics of its run in the tracking store (`tracking.run_dev_metrics`).

The operator area (`.factory/operator`: acceptance rows, labels, stored predictions, pending reports) is never
read. A digest check proves the content of a report file, not who made it. A report is said to hold the
evaluator's computation only when the ledger backs it (`_match`, `_provenance`); that is a comparison of two
records, which a writer with the same operating system user could forge.

Of a report, only what the owner's development view shows (`evaluation.report.development_view`: the
verdict, the reason codes, the overall metric values with their intervals, the slice verdicts, the isolation
mode, the candidates) and the digests of its evidence leave: not the reason texts, not the slice values, not
the digest of the predictions. Whether a report is still current evidence is not checked here.
"""

from __future__ import annotations

import os
import re
import sqlite3
import stat
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from mlops_factory.canonical import loads_strict
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.contracts.manifests import EvaluationReport, MetricResult
from mlops_factory.contracts.registry import load_yaml, parse_document
from mlops_factory.evaluation.report import reason_codes
from mlops_factory.interfaces.evaluation import report_path
from mlops_factory.paths import FactoryPaths

from . import candidates as cand
from . import evaluations_models as em
from . import tracking, vocab
from .build import Sources, marker, measured_value, missing_value, refused_measure, utcnow
from .dashboard import ReadModels, StoreUnreadable
from .ledger import LedgerReader, open_reader
from .models import Measure
from .quick import when
from .scope import Selector, scope_of, select, sql_where
from .wf_common import as_int, as_number, count_of, literal_words

REPORT_LIMIT = 1024 * 1024  # a report file larger than this is refused (real ones are a few KiB)
CONTRACT_LIMIT = 256 * 1024
SCAN_LIMIT = 500  # report files read for the list (the newest by modification time)
MAX_METRICS = 100
MAX_SLICES = 100
MAX_INTAKES = 20
MAX_PERMITS = 20
MAX_HISTORY = 50  # history contract files read per case
MAX_FIELD_BYTES = 200  # a ledger value longer than this is refused, not read
MAX_COUNT = 10**12
CUT = "the list is longer than what was read: only the newest documents were read"
NOTE_REPORT = "evaluation report (G02)"
NOTE_CONTRACT = "contract document"
NOTE_ACCEPTANCE = "acceptance evaluation value: computed by the evaluator on the acceptance split"
NOTE_UNBACKED = "recorded value of a report that no matching ledger row backs: who computed it is not known"
NOTE_HOOK = "recorded value of a report that records a test hook: not current acceptance evidence"
VALUE_NOTES = {"ledger_backed": NOTE_ACCEPTANCE, "not_backed": NOTE_UNBACKED, "test_hook": NOTE_HOOK}
NOTE_NO_VALUE = "the evaluation report holds no value"
NOTE_UNREADABLE = "the table or the ledger cannot be read"

_REPORT_NAME = re.compile(r"([0-9a-f]{64})\.json")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_INTAKE_ID = re.compile(r"eval-[0-9a-f]{16}")
_PERMIT_ID = re.compile(r"permit-[0-9a-f]{16}")
_RUN_ID = re.compile(r"[0-9a-f]{32}")
VERDICTS = literal_words(em.EvaluationVerdict)
REASONS = literal_words(em.EvaluationReasonCode)
REFUSALS = literal_words(em.EvaluationRefusalCode)
INTAKE_STATES = literal_words(em.EvaluationIntakeState)
INTAKE_FIELDS = literal_words(em.EvaluationIntakeField)


# ----------------------------------------------------------------------------- files


def _chain(base: Path, directory: Path) -> tuple[str, str | None]:
    """Whether `directory` and every directory from `base` down to it is a real directory: (`present`, None),
    (`missing`, None), or (`refused` / `unreadable`, the problem). Nothing is followed through a link."""
    chain = [base]
    for part in directory.relative_to(base).parts:
        chain.append(chain[-1] / part)
    for path in chain:
        try:
            st = path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return "missing", None
        except OSError:
            return "unreadable", "unreadable"
        if stat.S_ISLNK(st.st_mode):
            return "refused", "symlink_in_path"
        if not stat.S_ISDIR(st.st_mode):
            return "refused", "not_a_directory"
    return "present", None


def read_bounded(path: Path, limit: int) -> tuple[bytes | None, str | None]:
    """(the bytes of a regular file of at most `limit` bytes, None), or (None, why). A link, a pipe, a
    directory or a device is refused before it is opened (a pipe would block the reader)."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None, "missing"
    except OSError:
        return None, "unreadable"
    if stat.S_ISLNK(st.st_mode):
        return None, "symlink_in_path"
    if not stat.S_ISREG(st.st_mode):
        return None, "not_a_file"
    if st.st_size > limit:
        return None, "too_large"
    try:
        # (no link is followed and nothing blocks, also if the file is swapped after the check above)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                return None, "not_a_file"
            data = fh.read(limit + 1)
    except OSError:
        return None, "unreadable"
    if len(data) > limit:
        return None, "too_large"
    return data, None


def store_dir(paths: FactoryPaths) -> Path:
    """The report store of the owner (`interfaces.evaluation.report_path`)."""
    return report_path(paths, "sha256:" + "0" * 64).parent


def list_reports(paths: FactoryPaths) -> tuple[str, str | None, list[tuple[str, int]]]:
    """(store state, problem, [(64 hex, mtime_ns)] of every entry named like a report, of any kind)."""
    directory = store_dir(paths)
    state, problem = _chain(paths.factory, directory)
    if state != "present":
        return state, problem, []
    out: list[tuple[str, int]] = []
    try:
        with os.scandir(directory) as it:
            for entry in it:
                m = _REPORT_NAME.fullmatch(entry.name)
                if m is None:  # a temporary file of the writer, or something that is not a report
                    continue
                try:
                    mtime = entry.stat(follow_symlinks=False).st_mtime_ns
                except OSError:
                    mtime = 0
                out.append((m.group(1), mtime))
    except OSError:
        return "unreadable", "unreadable", []
    return "present", None, out


@dataclass(frozen=True)
class Loaded:
    """One report of the store: the verified report, or why it is refused (then there is no report)."""

    digest: str
    report: EvaluationReport | None
    problem: str | None = None


def load(paths: FactoryPaths, digest: str) -> Loaded:
    """The report named `digest`, verified as `interfaces.evaluation.load_report` verifies it, read with a
    bound and without following a link."""
    data, why = read_bounded(report_path(paths, digest), REPORT_LIMIT)
    if data is None:
        return Loaded(digest, None, why)
    try:
        doc = loads_strict(data.decode("utf-8"))
    except Exception:  # noqa: BLE001 - not UTF-8, not strict JSON, nested too deeply
        return Loaded(digest, None, "unreadable")
    try:
        report = EvaluationReport.model_validate(doc)
    except ValidationError:
        return Loaded(digest, None, "schema_mismatch")
    except Exception:  # noqa: BLE001 - a value the model cannot even compare (e.g. a time out of range)
        return Loaded(digest, None, "unreadable")
    try:
        actual = report.content_digest()
    except Exception:  # noqa: BLE001 - a content with no canonical form (e.g. a number that is infinite)
        return Loaded(digest, None, "unreadable")
    if actual != digest:
        return Loaded(digest, None, "digest_mismatch")
    return Loaded(digest, report)


# ----------------------------------------------------------------------------- contracts


@dataclass(frozen=True)
class Contracts:
    """The evaluation contracts found, by digest; `complete` is false when a contract file could not be read
    (then a digest that is not found may belong to it)."""

    found: dict[str, tuple[EvaluationContract, str]]  # digest -> (contract, project-relative path)
    complete: bool


def contracts(paths: FactoryPaths) -> Contracts:
    found: dict[str, tuple[EvaluationContract, str]] = {}
    complete = True
    base = paths.root / "contracts"
    for case in CASES:
        directory = base / "cases" / case
        state, _ = _chain(base, directory)
        if state != "present":
            complete = complete and state == "missing"
            continue
        files = [directory / "evaluation.yaml"]
        history = directory / "history"
        hstate, _ = _chain(base, history)
        if hstate == "present":
            try:
                older = sorted(history.glob("evaluation*.yaml"))
            except OSError:
                older, complete = [], False
            complete = complete and len(older) <= MAX_HISTORY
            files += older[:MAX_HISTORY]
        else:
            complete = complete and hstate == "missing"
        for path in files:
            data, why = read_bounded(path, CONTRACT_LIMIT)
            if data is None:
                complete = complete and why == "missing"
                continue
            try:
                doc = parse_document(load_yaml(data.decode("utf-8")), expect=EvaluationContract)
                assert isinstance(doc, EvaluationContract)
                found.setdefault(doc.content_digest(), (doc, path.relative_to(paths.root).as_posix()))
            except Exception:  # noqa: BLE001 - a contract that does not parse is only "not readable"
                complete = False
    return Contracts(found, complete)


def _contract_state(known: Contracts, digest: str) -> str:
    if digest in known.found:
        return "found"
    return "not_found" if known.complete else "unreadable"


def _metric_name(name: str) -> str:
    return name if name in em.METRIC_NAMES else marker(name)


# ----------------------------------------------------------------------------- candidates


class Candidates:
    """The candidate documents (the console's own scan, verified by digest), looked up by digest."""

    def __init__(self, rm: ReadModels) -> None:
        self.rm = rm
        self.records: dict[str, cand.CandidateRecord] = {}
        self.cut, self.failed, self.unlisted = False, True, False
        self.access = cand.access(rm.paths)
        if self.access.refused:  # a link or a non-directory on the way to the documents: none of them is read
            return
        try:
            result = cand.scan(rm.paths, rm.scan_limit)
        except Exception:  # noqa: BLE001 - the documents cannot be scanned: nothing is attributed
            return
        self.records = {r.digest: r for r in result.records}
        self.cut, self.failed, self.unlisted = result.truncated, False, result.unlisted

    def get(self, digest: str) -> tuple[cand.CandidateRecord | None, str]:
        """(the record, its state: verified, digest_mismatch, unreadable, not_found or not_read). A
        document that cannot be read is never said to be absent."""
        record = self.records.get(digest)
        if record is None and self.cut and not self.failed:  # one older document, beyond the scan
            try:
                record = cand.find(self.rm.paths, digest, self.rm.scan_limit)
            except Exception:  # noqa: BLE001
                return None, "not_read"
        if record is not None:
            return record, record.integrity
        if self.access.refused or digest in self.access.odd:
            return None, "not_read"
        if self.access.failed or self.unlisted:  # it may be in the directory that cannot be read
            return None, "unreadable"
        return None, "not_read" if self.failed else "not_found"


def _model(record: cand.CandidateRecord) -> str | None:
    if record.model_id is None:
        return None
    return record.model_id if record.model_id in vocab.ALL_MODELS else marker(record.model_id)


# ----------------------------------------------------------------------------- the ledger


@contextmanager
def _ledger(paths: FactoryPaths, table: str) -> Generator[tuple[str, str | None, LedgerReader | None]]:
    """(state, problem, reader) of the control ledger for `table`: `present` only for a regular file that no
    link leads to, with regular journal files (SQLite would block on a pipe) and the table."""
    db = paths.control_db
    state, problem = _chain(paths.factory, db.parent)
    if state == "present":
        sidecars = [db.with_name(db.name + s) for s in ("-journal", "-wal", "-shm")]
        for path in (db, *sidecars):
            try:
                st = path.lstat()
            except FileNotFoundError:
                if path == db:
                    state, problem = "missing", None
                    break
                continue
            except OSError:
                state, problem = "unreadable", "unreadable"
                break
            if stat.S_ISLNK(st.st_mode):
                state, problem = "refused", "symlink_in_path"
                break
            if not stat.S_ISREG(st.st_mode):
                state, problem = "refused", "not_a_file"
                break
    if state != "present":
        yield state, problem, None
        return
    with open_reader(paths) as led:
        if led.conn is None or not led.has(table):
            yield "unreadable", "unreadable", None
            return
        led.conn.text_factory = _decode
        yield "present", None, led


def _decode(raw: bytes) -> str | bytes:
    """A stored TEXT value; one that is not UTF-8 stays bytes (and is refused where it is used)."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw


def _bounded(column: str) -> str:
    """A column read only up to `MAX_FIELD_BYTES` bytes; a longer one reads as a blob (refused)."""
    return (
        f"CASE WHEN length(CAST({column} AS BLOB)) > {MAX_FIELD_BYTES} THEN X'00' ELSE {column} END"
        f' AS "{column}"'
    )


# ledger column -> the field of the answer
_INTAKE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("intake_id", "intake_id"),
    ("candidate", "candidate"),
    ("case_id", "case"),
    ("state", "intake_state"),
    ("verdict", "verdict"),
    ("refusal", "refusal"),
    ("report", "report"),
    ("baseline_candidate", "baseline"),
    ("evaluator", "evaluator"),
    ("evaluation_contract", "evaluation_contract"),
    ("holdout_seq", "holdout_seq"),
    ("request_seq", "request_seq"),
    ("attempts", "attempts"),
    ("admitted_at", "admitted_at"),
    ("updated_at", "updated_at"),
)
_INTAKE_SELECT = ", ".join(_bounded(column) for column, _field in _INTAKE_COLUMNS)
_SEQ_RANGES = {"holdout_seq": (1, 10), "request_seq": (1, 2), "attempts": (0, 10**6)}


def _digest_or_marker(text: str) -> str:
    return text if _DIGEST.fullmatch(text) else marker(text)


def _field(field: str, value: object) -> tuple[Any, bool]:
    """(the shown value of one stored value, whether it is refused). None stored is None and not refused."""
    if value is None:
        return None, False
    if field in _SEQ_RANGES:
        n = as_int(value, *_SEQ_RANGES[field])
        return n, n is None
    if not isinstance(value, str):
        return None, True
    if field == "intake_id":
        return (value if _INTAKE_ID.fullmatch(value) else marker(value)), False
    if field in ("candidate", "report", "baseline", "evaluator", "evaluation_contract"):
        return _digest_or_marker(value), False
    if field == "case":
        known = vocab.case_word(value)
        return (known, False) if known is not None else (None, True)
    if field == "intake_state":
        return (value if value in INTAKE_STATES else "other"), False
    if field == "verdict":  # only the evaluator's own words are a verdict
        return (value, False) if value in VERDICTS else (None, True)
    if field == "refusal":
        return (value if value in REFUSALS else "other"), False
    time = when(value)
    return time, time is None


def intake_item(row: sqlite3.Row, sid: str) -> em.EvaluationIntakeItem:
    """One intake row; each value is checked on its own, so a bad one is refused alone."""
    values: dict[str, Any] = {}
    refused: list[str] = []
    for column, field in _INTAKE_COLUMNS:
        try:
            shown, bad = _field(field, row[column])
        except Exception:  # noqa: BLE001 - one value that cannot be shown refuses that field only
            shown, bad = None, True
        values[field] = shown
        if bad:
            refused.append(field)
    return em.EvaluationIntakeItem(**values, refused_fields=refused, source_ids=[sid])  # ty: ignore[invalid-argument-type]


def _intakes_of(led: LedgerReader | None, digests: Sequence[str]) -> dict[str, list[sqlite3.Row]] | None:
    """The intake rows that name each of these reports; None when they cannot be read."""
    if led is None:
        return None
    out: dict[str, list[sqlite3.Row]] = {d: [] for d in digests}
    if not digests:
        return out
    marks = ",".join("?" for _ in digests)
    rows = led.query(
        f"SELECT {_INTAKE_SELECT} FROM evaluation_intake"  # noqa: S608 - columns of this module
        f" WHERE evaluation_intake.report IN ({marks})"
        " ORDER BY evaluation_intake.admitted_at DESC, evaluation_intake.intake_id",
        list(digests),
    )
    if rows is None:
        return None
    for row in rows:
        named = row["report"]
        if isinstance(named, str) and named in out:
            out[named].append(row)
    return out


def _match(report: EvaluationReport, rows: list[sqlite3.Row] | None, cases: set[str]) -> str:
    """Whether the ledger says what a verified report says: at least one intake row names it, and EVERY row
    that names it is completed and records the same candidate, verdict, evaluation contract, evaluator and
    baseline, and a case that is the case of the report's candidate and contract wherever those are known.
    Nothing is judged: recorded values are compared."""
    if rows is None:
        return "unavailable"
    if not rows:
        return "not_named"
    said = {
        "state": "completed",
        "verdict": report.verdict,
        "candidate": report.candidate,
        "evaluation_contract": report.evaluation_contract,
        "evaluator": report.evaluator,
        "baseline_candidate": report.baseline_candidate,
    }
    for row in rows:
        if any(row[column] != value for column, value in said.items()):
            return "differs"
        case = vocab.case_word(row["case_id"])  # (an intake row of the old name is of the same case)
        if case is None or any(case != vocab.case_word(known) for known in cases):
            return "differs"
    return "matches"


def _provenance(codes: Sequence[str], match: str) -> str:
    """What stands behind a verified report (`em.EvaluationProvenance`)."""
    if "test_hook" in codes:
        return "test_hook"
    return "ledger_backed" if match == "matches" else "not_backed"


# ----------------------------------------------------------------------------- one report


def _report_source(paths: FactoryPaths, src: Sources, loaded: Loaded) -> str:
    rel = report_path(paths, loaded.digest).relative_to(paths.root).as_posix()
    sid = src.book.file(
        rel, loaded.digest, present=loaded.problem != "missing", kind="document", note=NOTE_REPORT
    )
    src.use([sid])
    return sid


def _number(metric: str, raw: object, note: str, sid: str, src: Sources) -> Measure:
    value = as_number(raw)
    if value is None:
        return missing_value(metric, "not_recorded", "value", [sid], src, note=NOTE_NO_VALUE)
    return measured_value(metric, value, "value", [sid], src, note=note)


def metric_item(
    m: MetricResult, primary: str | None, provenance: str, sid: str, src: Sources
) -> em.EvaluationMetricItem:
    """One recorded metric; the report names a baseline value `<metric>.baseline` and a difference
    `<metric>.delta`. The note of a value says what stands behind its report."""
    note = VALUE_NOTES[provenance]
    name, role = m.name, "candidate"
    for suffix in ("baseline", "delta"):
        if name.endswith("." + suffix):
            name, role = name[: -len(suffix) - 1], suffix
            break
    try:
        return em.EvaluationMetricItem(
            metric_name=_metric_name(name),
            metric_role=role,
            primary=None if primary is None else name == primary,
            estimate=_number("estimate", m.value, note, sid, src),
            lower_bound=_number("lower_bound", m.ci_low, note, sid, src),
            upper_bound=_number("upper_bound", m.ci_high, note, sid, src),
            sample_count=as_int(m.n, 0, MAX_COUNT),
        )
    except Exception:  # noqa: BLE001 - one metric that cannot be shown is refused, not the others
        return em.EvaluationMetricItem(
            metric_name=_metric_name(name),
            metric_role=role,
            primary=None if primary is None else name == primary,
            estimate=refused_measure("estimate", "unreadable", "value", [sid], src=src),
            lower_bound=refused_measure("lower_bound", "unreadable", "value", [sid], src=src),
            upper_bound=refused_measure("upper_bound", "unreadable", "value", [sid], src=src),
        )


def _reasons(report: EvaluationReport) -> list[str]:
    """The codes of the recorded reasons as the owner's development view shows them: each once, in the order
    of its first occurrence (a code off the list is `other`). How often a code occurs is not shown."""
    codes = (code if code in REASONS else "other" for code in reason_codes(report.reasons))
    return list(dict.fromkeys(codes))


def _refused_item(loaded: Loaded, problem: str, sid: str) -> em.EvaluationReportItem:
    return em.EvaluationReportItem(
        report=loaded.digest,
        integrity="refused",
        problem=problem,  # ty: ignore[invalid-argument-type]
        source_ids=[sid],
    )


def report_item(
    loaded: Loaded,
    found: Candidates,
    known: Contracts,
    rows: list[sqlite3.Row] | None,
    sid: str,
    src: Sources,
) -> em.EvaluationReportItem:
    report = loaded.report
    if report is None:
        return _refused_item(loaded, loaded.problem or "unreadable", sid)
    try:
        record, candidate_state = found.get(report.candidate)
        reasons = _reasons(report)
        contract = known.found.get(report.evaluation_contract)
        cases = set() if contract is None else {str(contract[0].case)}
        if record is not None and record.case is not None:
            cases.add(record.case)
        match = _match(report, rows, cases)
        provenance = _provenance(reasons, match)
        primary = None if contract is None else contract[0].primary_metric.name
        value = None
        if primary is not None:
            named = next((m for m in report.metrics if m.name == primary), None)
            if named is not None:
                value = metric_item(named, primary, provenance, sid, src)
        return em.EvaluationReportItem(
            report=loaded.digest,
            integrity="verified",
            candidate=report.candidate,
            candidate_state=candidate_state,  # ty: ignore[invalid-argument-type]
            case=None if record is None else record.case,  # ty: ignore[invalid-argument-type]
            model_id=None if record is None else _model(record),
            baseline=report.baseline_candidate,
            verdict=report.verdict,
            reason_codes=reasons,  # ty: ignore[invalid-argument-type]
            isolation=report.isolation,
            contract_state=_contract_state(known, report.evaluation_contract),  # ty: ignore[invalid-argument-type]
            primary_metric=None if primary is None else _metric_name(primary),
            primary_value=value,
            created_at=when(report.created_at.isoformat()),
            ledger_match=match,  # ty: ignore[invalid-argument-type]
            provenance=provenance,  # ty: ignore[invalid-argument-type]
            source_ids=[sid],
        )
    except Exception:  # noqa: BLE001 - a report that cannot be shown is refused, not the whole list
        return _refused_item(loaded, "unreadable", sid)


# ----------------------------------------------------------------------------- the report list


def _of_selection(loaded: Loaded, found: Candidates, sel: Selector) -> tuple[bool, bool]:
    """(whether the report belongs to the selection, whether it is kept because it cannot be attributed)."""
    if sel.project is None:
        return True, False
    record = None if loaded.report is None else found.get(loaded.report.candidate)[0]
    if record is None or record.case is None:
        return True, True
    if record.case != sel.project:
        return False, False
    if sel.model is not None and record.model_id is None:
        return True, True
    return sel.model is None or record.model_id == sel.model, False


def _created(loaded: Loaded) -> tuple[int, float, str]:
    """The sort key: verified reports by their recorded creation time, newest first; refused ones last."""
    if loaded.report is None:
        return (0, 0.0, loaded.digest)
    shown = when(loaded.report.created_at.isoformat())
    return (1, 0.0 if shown is None else shown.timestamp(), loaded.digest)


def reports(rm: ReadModels, q: em.EvaluationsQuery) -> em.EvaluationReportsResponse:
    paths = rm.paths
    src = Sources()
    # a report is attributed to a case and a model by its candidate's own document, one by one
    sel = Selector(q.selected_project(), q.model)
    state, problem, entries = list_reports(paths)
    tsid = src.book.file(
        ".factory/reports/evaluation/reports", None, present=state != "missing", kind="directory"
    )
    src.use([tsid])
    if state != "present":
        return em.EvaluationReportsResponse(
            generated_at=utcnow(),
            sources=src.items(),
            scope=scope_of(sel),
            total=missing_value("total", "unavailable", "count", [tsid], src),
            offset=q.offset,
            limit=q.limit,
            refused=missing_value("refused", "unavailable", "count", [tsid], src),
            scanned=missing_value("scanned", "unavailable", "count", [tsid], src),
            truncated=False,
            store=state,  # ty: ignore[invalid-argument-type]
            problem=problem,  # ty: ignore[invalid-argument-type]
            items=None,
        )
    newest = sorted(entries, key=lambda e: (e[1], e[0]), reverse=True)[:SCAN_LIMIT]
    truncated = len(entries) > len(newest)
    found = Candidates(rm)
    chosen: list[Loaded] = []
    unattributed = False
    for hexd, _mtime in newest:
        loaded = load(paths, "sha256:" + hexd)
        keep, unknown = _of_selection(loaded, found, sel)
        if keep:
            chosen.append(loaded)
            unattributed = unattributed or unknown
    chosen.sort(key=_created, reverse=True)
    page = chosen[q.offset : q.offset + q.limit]
    known = contracts(paths)
    with _ledger(paths, "evaluation_intake") as (_state, _problem, led):
        rows = _intakes_of(led, [p.digest for p in page])
    items = [
        report_item(
            loaded,
            found,
            known,
            None if rows is None else rows[loaded.digest],
            _report_source(paths, src, loaded),
            src,
        )
        for loaded in page
    ]
    if sel.project is None:
        total = measured_value("total", len(entries), "count", [tsid], src, n=len(entries))
    elif truncated:  # reports of the Project may be among those that were not read: no number
        total = missing_value("total", "unavailable", "count", [tsid], src, note=CUT)
    else:
        total = measured_value("total", len(chosen), "count", [tsid], src, n=len(chosen))
    return em.EvaluationReportsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=scope_of(sel, ["unattributed_candidates"] if unattributed else []),
        total=total,
        offset=q.offset,
        limit=q.limit,
        refused=count_of("refused", sum(i.integrity == "refused" for i in items), tsid, src),
        scanned=measured_value("scanned", len(newest), "count", [tsid], src),
        truncated=truncated,
        truncation_note=CUT if truncated else None,
        store="present",
        items=items,
        not_listed=len(entries) - len(newest),
        beyond_window=truncated and q.offset > 0 and q.offset >= len(chosen),
    )


# ----------------------------------------------------------------------------- the intake list


def intakes(rm: ReadModels, q: em.EvaluationsQuery) -> em.EvaluationIntakesResponse:
    src = Sources()
    sel = select(rm, q)
    tsid = src.book.rows("evaluation_intake")
    src.use([tsid])
    items: list[em.EvaluationIntakeItem] | None = None
    total: int | None = None
    with _ledger(rm.paths, "evaluation_intake") as (state, problem, led):
        if led is not None:
            where, args = sql_where(sel, "case_id", "candidate")
            clause = (" WHERE " + " AND ".join(where)) if where else ""
            total = led.count(f"SELECT count(*) FROM evaluation_intake{clause}", args)  # noqa: S608
            rows = led.query(
                f"SELECT {_INTAKE_SELECT} FROM evaluation_intake{clause}"  # noqa: S608 - this module's SQL
                " ORDER BY evaluation_intake.admitted_at DESC, evaluation_intake.intake_id LIMIT ? OFFSET ?",
                [*args, q.limit, q.offset],
            )
            if total is None or rows is None:
                state, problem, total = "unreadable", "unreadable", None
            else:
                items = [intake_item(r, tsid) for r in rows]
    if items is None:
        total_m = missing_value("total", "unavailable", "count", [tsid], src, note=NOTE_UNREADABLE)
        refused = missing_value("refused", "unavailable", "count", [tsid], src)
    else:
        total_m = (
            measured_value("total", total or 0, "count", [tsid], src)
            if sel.complete
            else missing_value("total", "unavailable", "count", [tsid], src, note=sel.why_incomplete)
        )
        refused = count_of("refused", sum(bool(i.refused_fields) for i in items), tsid, src)
    return em.EvaluationIntakesResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=scope_of(sel),
        total=total_m,
        offset=q.offset,
        limit=q.limit,
        refused=refused,
        store=state,  # ty: ignore[invalid-argument-type]
        problem=problem,  # ty: ignore[invalid-argument-type]
        items=items,
    )


# ----------------------------------------------------------------------------- one report (the detail)


def _permits_of(led: LedgerReader | None, digest: str) -> tuple[list[em.EvaluationPermitRef] | None, bool]:
    if led is None or not led.has("release_permits"):
        return None, False
    rows = led.query(
        f"SELECT {', '.join(_bounded(c) for c in ('permit_id', 'case_id', 'candidate', 'issued_at'))}"  # noqa: S608
        " FROM release_permits WHERE release_permits.evaluation_report = ?"
        " ORDER BY release_permits.issued_at DESC, release_permits.permit_id LIMIT ?",
        [digest, MAX_PERMITS + 1],
    )
    if rows is None:
        return None, False
    return [_permit_ref(r) for r in rows[:MAX_PERMITS]], len(rows) > MAX_PERMITS


def _permit_ref(row: sqlite3.Row) -> em.EvaluationPermitRef:
    """One permit that names a report; a value that cannot be shown is refused alone and named."""
    permit, case, candidate, issued = (row[c] for c in ("permit_id", "case_id", "candidate", "issued_at"))
    refused: list[str] = []
    known = vocab.case_word(case)  # (a permit of the old name is of the same case)
    if case is not None and known is None:
        refused.append("case")
    if candidate is not None and not isinstance(candidate, str):
        refused.append("candidate")
    at = when(issued)
    if issued is not None and at is None:
        refused.append("issued_at")
    return em.EvaluationPermitRef(
        permit_id=permit if isinstance(permit, str) and _PERMIT_ID.fullmatch(permit) else marker(permit),
        case=known,  # ty: ignore[invalid-argument-type]
        candidate=_digest_or_marker(candidate) if isinstance(candidate, str) else None,
        issued_at=at,
        refused_fields=refused,  # ty: ignore[invalid-argument-type]
    )


def report_detail(rm: ReadModels, digest: str) -> em.EvaluationReportResponse | None:
    """One report by its digest. None (404): no file has the name and the ledger names it nowhere. A report
    the ledger names with no file is a refused item (`missing`), never a dead link; when the ledger cannot be
    read and there is no file, nothing can be said (`StoreUnreadable`, 503)."""
    paths = rm.paths
    if _DIGEST.fullmatch(digest) is None:
        return None
    src = Sources()
    state, problem = _chain(paths.factory, store_dir(paths))
    if state == "present":
        loaded = load(paths, digest)
    else:  # the store itself cannot be read: this report is refused for the same reason
        loaded = Loaded(digest, None, "missing" if state == "missing" else problem_of_store(problem))
    with _ledger(paths, "evaluation_intake") as (ledger_state, _problem, led):
        named = _intakes_of(led, [digest])
        rows = None if named is None else named[digest]
        permits, permits_more = _permits_of(led, digest)
    if loaded.problem == "missing" and not rows and not permits:
        if ledger_state != "missing" and (rows is None or permits is None):
            raise StoreUnreadable("whether the ledger names this report cannot be read")
        return None
    sid = _report_source(paths, src, loaded)
    lsid = src.book.rows("evaluation_intake", {})
    src.use([lsid])
    found = Candidates(rm)
    known = contracts(paths)
    item = report_item(loaded, found, known, rows, sid, src)
    report = loaded.report if item.integrity == "verified" else None
    extra: dict[str, Any] = {}
    if report is not None:
        digest_of = report.evaluation_contract
        doc = known.found.get(digest_of)
        if doc is not None:
            csid = src.book.file(doc[1], digest_of, kind="document", note=NOTE_CONTRACT)
            src.use([csid])
        primary = None if doc is None else doc[0].primary_metric.name
        extra = {
            "contract": em.EvaluationContractRef(
                contract_digest=digest_of,
                contract_state=_contract_state(known, digest_of),  # ty: ignore[invalid-argument-type]
                contract_version=None if doc is None else doc[0].version,
                ci_method=None if doc is None else doc[0].ci.method,
                primary_metric=None if primary is None else _metric_name(primary),
            ),
            "evaluator": report.evaluator,
            "data_manifest_digest": report.data_manifest,
            "metrics": [
                metric_item(m, primary, str(item.provenance), sid, src) for m in report.metrics[:MAX_METRICS]
            ],
            "metrics_more": len(report.metrics) > MAX_METRICS,
            "slices": [
                em.EvaluationSliceItem(
                    slice_name=s.name if s.name in em.SLICE_NAMES else marker(s.name), verdict=s.verdict
                )
                for s in report.slices[:MAX_SLICES]
            ],
            "slices_more": len(report.slices) > MAX_SLICES,
        }
    intake_rows = None if rows is None else [intake_item(r, lsid) for r in rows[:MAX_INTAKES]]
    return em.EvaluationReportResponse(
        generated_at=utcnow(),
        sources=src.items(),
        item=item,
        intakes=intake_rows,
        intakes_more=rows is not None and len(rows) > MAX_INTAKES,
        permits=permits,
        permits_more=permits_more,
        **extra,
    )


def problem_of_store(problem: str | None) -> str:
    """The report problem that says why the store above it cannot be read."""
    return problem if problem in ("symlink_in_path", "unreadable") else "unreadable"


# ----------------------------------------------------------------------------- a candidate's dev metrics


def candidate_dev_metrics(rm: ReadModels, digest: str) -> em.CandidateDevMetricsResponse | None:
    """The dev metrics recorded for the tracking run a candidate names. None (404): no candidate document has
    this digest. Only a verified document names a run. When the document, or a directory that may hold it,
    cannot be read, nothing can be said (`StoreUnreadable`, 503), never "no such candidate"."""
    paths = rm.paths
    if _DIGEST.fullmatch(digest) is None:
        return None
    record, state = Candidates(rm).get(digest)
    if record is None:
        if state in ("not_read", "unreadable"):
            raise StoreUnreadable("the candidate documents cannot be read")
        return None
    if record.integrity == "unreadable":
        raise StoreUnreadable("the candidate document cannot be read")
    src = Sources()
    ok = record.integrity == "verified"
    csid = src.book.file(
        record.path,
        record.digest,
        kind="document",
        present=record.integrity != "unreadable",
        note=None if ok else "the document is listed by its digest only: no field of it is shown",
    )
    src.use([csid])
    run = record.mlflow_run
    reason = "candidate_not_verified" if not ok else None
    if ok and run is None:
        reason = "no_run_recorded"
    elif ok and run is not None and _RUN_ID.fullmatch(run) is None:
        reason = "run_id_unusable"
    if ok and "mlflow_run" in record.invalid:  # a run id is recorded and is no text: never "none recorded"
        reason = "run_id_unusable"
    if reason is not None or run is None:
        return em.CandidateDevMetricsResponse(
            generated_at=utcnow(),
            sources=src.items(),
            candidate=digest,
            dev_state=reason or "no_run_recorded",
            items=None,
            items_more=False,
            hidden_metrics=missing_value("hidden_metrics", "unavailable", "count", [csid], src),
        )
    read = tracking.run_dev_metrics(paths, run, src)
    items: list[em.CandidateDevMetricItem] | None = None
    if read.metrics is not None:
        items = [
            em.CandidateDevMetricItem(
                metric_name=m.name,
                recorded=m.recorded,  # ty: ignore[invalid-argument-type]
                reading=m.reading,
            )
            for m in read.metrics
        ]
    hidden = (
        missing_value("hidden_metrics", "unavailable", "count", [read.sid], src)
        if read.hidden is None
        else measured_value("hidden_metrics", read.hidden, "count", [read.sid], src)
    )
    return em.CandidateDevMetricsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        candidate=digest,
        dev_state=read.state,  # ty: ignore[invalid-argument-type]
        problem=read.problem,  # ty: ignore[invalid-argument-type]
        run_id=run,
        run_deleted=read.deleted,
        items=items,
        items_more=read.more,
        hidden_metrics=hidden,
    )


__all__ = [
    "Loaded",
    "candidate_dev_metrics",
    "contracts",
    "intakes",
    "list_reports",
    "load",
    "report_detail",
    "reports",
]
