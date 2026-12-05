"""Quick modeling runs for the console (Y31, ADR-0077 decision 3, design 17 section 8.1).

A run of `factory quick run` (ADR-0076) leaves `.factory/quick/<run id>/` (the run's own directory) and
`.factory/reports/quick/<run id>/` (the report). Exactly two files of them are read here, and no other:

* `manifest.json`: an envelope `{digest, body}`; the digest is recomputed (a body that does not match it, a
  file that does not parse or a body of another run is a corrupt run);
* `summary.json`: the report's own model; only its `facts` are used, each picked by name and checked (a
  number, a word of a closed vocabulary, a digest). Nothing of it is passed on as it is.

`request.json` (it holds the data path and the column names the user typed), `steps/*.json`, the intake copy
of the data (`data/frame.parquet`), the saved models and the study database are never opened: a test records
every file the code opens and compares it with these two. The directory listing needs only names, and a name
is looked at only when it has the run id shape.

A run that cannot be read is a refused item (state `unreadable`, reason `run_corrupt`) and never hides the
others. A run that is still running has a manifest and no summary: its values are `not_measured`, never 0.
The audit events come from the control ledger (`events` of entity `quick_run`), opened read-only. A detail
also asks the Tracking reader (`tracking.find_experiment_id`, the MLflow database, read-only) for the id
of the experiment `quick/<run id>`, to link to its screen; when it is not found or the store cannot be
read, the answer says so and holds no id.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.canonical import CanonicalError, digest_bytes, digest_json, loads_strict
from mlops_factory.paths import FactoryPaths

from . import tracking, vocab
from .build import Sources, marker, measured_value, missing_value, parse_time, refused_measure, utcnow
from .dashboard import ReadModels, StoreUnreadable
from .files import directory_state
from .ledger import open_reader
from .models import Measure, Reason
from .quick_models import (
    QUICK_FAMILY_MAX,
    QUICK_FAMILY_PATTERN,
    RUN_ID_PATTERN,
    QuickAuditKind,
    QuickBaseline,
    QuickClassItem,
    QuickCommand,
    QuickComparison,
    QuickCountName,
    QuickEventCount,
    QuickEventItem,
    QuickFamilyItem,
    QuickImportanceItem,
    QuickImportanceModel,
    QuickIntervalItem,
    QuickIntervalMethod,
    QuickMetric,
    QuickReason,
    QuickRunDetailResponse,
    QuickRunItem,
    QuickRunsQuery,
    QuickRunsResponse,
    QuickState,
    QuickStepItem,
    QuickStepName,
    QuickStrategy,
    QuickTask,
    QuickVerdict,
    QuickWarningCode,
    QuickWarningItem,
)
from .scope import global_scope
from .wf_common import (
    as_int,
    as_number,
    count_of,
    json_object,
    literal_words,
    read_regular_file,
    word_or,
    word_or_none,
)

ENTITY = "quick_run"
RUN_RX = re.compile(RUN_ID_PATTERN)
SCAN_LIMIT = 500  # run directories whose manifest is read for the list (the newest by id)
MAX_EVENTS = 100
MANIFEST_LIMIT = 256 * 1024
SUMMARY_LIMIT = 4 * 1024 * 1024
MAX_IMPORTANCES = 50
MAX_FAMILIES = 8
MAX_WARNINGS = 100
MAX_CLASSES = 20  # design 18 section 5.4.2
MAX_CLASS_CHARS = 40
SUMMARY_SCHEMA = "factory.quick.report/v1"
CUT = "the list is longer than what was read: only the newest documents were read"
UNREADABLE_NOTE = "the table or the ledger cannot be read"
NOTE_MANIFEST = "quick run manifest"
NOTE_SUMMARY = "quick run report summary"
NOTE_OPTIMISTIC = "quick modeling: valid value of a search-stage model, optimistic after selection"
NOTE_TEST = "quick modeling: dev result, the test split was used once"
NOTE_UNDEFINED = "metric undefined on these labels"

STATES = literal_words(QuickState)[:-1]  # the manifest's own states (not `unreadable`)
STEPS = literal_words(QuickStepName)
TASKS = literal_words(QuickTask)
METRICS = literal_words(QuickMetric)
VERDICTS = literal_words(QuickVerdict)
FAMILY_RX = re.compile(QUICK_FAMILY_PATTERN)  # V05: any family by its shape, not a closed list
BASELINES = literal_words(QuickBaseline)
STRATEGIES = literal_words(QuickStrategy)
METHODS = literal_words(QuickIntervalMethod)
WARNINGS = literal_words(QuickWarningCode)
REASONS = literal_words(QuickReason)
KINDS = literal_words(QuickAuditKind)
COUNT_NAMES = frozenset(literal_words(QuickCountName))
IMPORTANCE_MODELS = literal_words(QuickImportanceModel)
PROFILES = ("lite", "standard", "extended")
DIGEST_RX = re.compile(r"sha256:[0-9a-f]{64}")
SAFE_NAME_RX = re.compile(r"[A-Za-z0-9_.\- ]{1,80}")  # `quick.errors.SAFE_NAME_RE` (a test compares them)
SAFE_LABEL_RX = re.compile(r"[A-Za-z0-9_.\- ]+")  # `quick.errors.SAFE_LABEL_RE`


# ----------------------------------------------------------------------------- the directories


def quick_dir(paths: FactoryPaths, run_id: str) -> Path:
    return paths.factory / "quick" / run_id


def report_dir(paths: FactoryPaths, run_id: str) -> Path:
    return paths.reports / "quick" / run_id


def _chain_ok(paths: FactoryPaths, directory: Path) -> bool:
    """Whether `.factory` and every directory from it down to the run's directory are real directories: a
    symlink at any of these places (`.factory`, `.factory/reports` included, Y38) is not followed, whatever
    it points to."""
    return directory_state(paths.factory, directory)[0] == "present"


def _names(paths: FactoryPaths, root: Path) -> set[str] | None:
    """The run ids that are plain directories of `root` (a name of another shape is not looked at). A root
    that does not exist has none; one that is reached through a link or cannot be listed is None."""
    state = directory_state(paths.factory, root)[0]
    if state == "missing":
        return set()
    if state != "present":
        return None
    out: set[str] = set()
    try:
        with os.scandir(root) as it:
            for entry in it:
                if RUN_RX.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False):
                    out.add(entry.name)
    except OSError:
        return None
    return out


def run_ids(paths: FactoryPaths) -> set[str] | None:
    """Every run id with a directory under `.factory/quick` or `.factory/reports/quick`; None when a root
    cannot be listed."""
    first = _names(paths, paths.factory / "quick")
    second = _names(paths, paths.reports / "quick")
    if first is None or second is None:
        return None
    return first | second


# ----------------------------------------------------------------------------- the two files


@dataclass(frozen=True)
class Manifest:
    run_id: str
    state: str
    profile: str | None
    attempt: int | None
    steps: dict[str, tuple[str, int | None, str | None]]
    reason: str | None
    test_evaluations: int | None
    created_at: datetime | None
    updated_at: datetime | None
    digest: str


EARLIEST_YEAR, LATEST_YEAR = 1970, 2100


def when(value: object) -> datetime | None:
    """A recorded time as an aware (UTC when it names no zone) datetime, or None when it is not a time or
    not a plausible one (a year outside 1970 to 2100 is a corrupt record, not a date to sort or draw by)."""
    if not isinstance(value, str) or len(value) > 40:
        return None
    parsed = parse_time(value)
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    try:
        year = parsed.astimezone(UTC).year
    except (OverflowError, ValueError):
        return None
    return parsed if EARLIEST_YEAR <= year <= LATEST_YEAR else None


def _flag_count(value: object) -> int | None:
    """0 or 1 as recorded; anything else (absent, 5, "x", true) is not recorded: None, never 0."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value in (0, 1) else None


def _flag(value: object) -> bool | None:
    """A recorded yes or no; absent or not a boolean is None (not recorded), never False."""
    return value if isinstance(value, bool) else None


def _reason(value: object) -> str | None:
    if value is None:
        return None
    return word_or(value, REASONS)


def read_manifest(paths: FactoryPaths, run_id: str) -> Manifest | None:
    """The verified manifest of a run, or None when it is missing, does not parse, does not verify or is of
    another run (the caller calls that `run_corrupt`)."""
    run_dir = quick_dir(paths, run_id)
    if not _chain_ok(paths, run_dir):
        return None
    data = read_regular_file(run_dir / "manifest.json", MANIFEST_LIMIT)
    if data is None:
        return None
    try:
        doc = loads_strict(data.decode("utf-8"))
        if not isinstance(doc, dict) or set(doc) != {"digest", "body"}:
            return None
        body, digest = doc["body"], doc["digest"]
        if not isinstance(body, dict) or not isinstance(digest, str) or digest_json(body) != digest:
            return None
        if body.get("run_id") != run_id:
            return None
        state = body.get("state")
        raw_steps = body.get("steps")
        if state not in STATES or not isinstance(raw_steps, dict) or set(raw_steps) != set(STEPS):
            return None
        steps: dict[str, tuple[str, int | None, str | None]] = {}
        for name in STEPS:
            s = raw_steps[name]
            if not isinstance(s, dict) or s.get("state") not in ("pending", "done", "failed"):
                return None
            steps[name] = (str(s["state"]), as_int(s.get("attempt"), 0, 10**4), _reason(s.get("reason")))
        created, updated = body.get("created_at"), body.get("updated_at")
        return Manifest(
            run_id=run_id,
            state=str(state),
            profile=word_or_none(body.get("profile"), PROFILES),
            attempt=as_int(body.get("attempt"), 1, 10**4),
            steps=steps,
            reason=_reason(body.get("reason")),
            test_evaluations=_flag_count(body.get("test_evaluations")),
            created_at=when(created),
            updated_at=when(updated),
            digest=digest,
        )
    except (UnicodeDecodeError, ValueError, CanonicalError, TypeError, RecursionError):
        return None


@dataclass(frozen=True)
class Summary:
    state: str  # present | absent | unreadable
    facts: dict[str, Any]
    digest: str | None


def read_summary(paths: FactoryPaths, run_id: str) -> Summary:
    """The `facts` of the run's report summary: `absent` when the file does not exist (a run that has not
    reached its report), `unreadable` when it exists and is not a summary of this run."""
    folder = report_dir(paths, run_id)
    state = directory_state(paths.factory, folder)[0]
    if state == "missing":
        return Summary("absent", {}, None)
    if state != "present":  # a link where a directory belongs: refused, not followed
        return Summary("unreadable", {}, None)
    target = folder / "summary.json"
    if not os.path.lexists(target):
        return Summary("absent", {}, None)
    data = read_regular_file(target, SUMMARY_LIMIT)
    if data is None:
        return Summary("unreadable", {}, None)
    try:
        doc = loads_strict(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, CanonicalError, RecursionError):
        return Summary("unreadable", {}, None)
    facts = doc.get("facts") if isinstance(doc, dict) else None
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != SUMMARY_SCHEMA
        or doc.get("run_id") != run_id
        or not isinstance(facts, dict)
        or facts.get("run_id") != run_id
    ):
        return Summary("unreadable", {}, None)
    return Summary("present", facts, digest_bytes(data))


# ----------------------------------------------------------------------------- shown values


def _secret_shaped(text: str) -> bool:
    return vocab.SECRET_SHAPE.search(text) is not None


def shown_column(value: object) -> str:
    """A column name as the console shows it: the report's own safe shape (`SAFE_NAME_RX`), and in addition
    it starts with a letter or `_`, is not digit-heavy (`vocab.digit_heavy`) and is not
    secret-shaped; anything else is the marker of its bytes. KNOWN LIMIT: this is a shape, not a check of
    meaning. A name such as `john smith` has a safe shape and is shown, as the quick report shows it, so a
    column named after a value of the data would be shown if it looks like plain words (design 17, 8.1)."""
    if (
        isinstance(value, str)
        and value.strip()
        and re.match(r"[A-Za-z_]", value)
        and SAFE_NAME_RX.fullmatch(value)
        and not vocab.digit_heavy(value)
        and not _secret_shaped(value)
    ):
        return value
    return marker(value)


def shown_class(value: object, *, published: bool) -> str:
    """A target class label under design 18 section 5.4.2: at most 20 classes (`published`), at most 40
    characters, the label shape, not digit-heavy (`vocab.digit_heavy`); else the marker of its bytes. A label
    may start with a digit (`0` and `1` are the labels of a binary target); a column name may not."""
    if (
        published
        and isinstance(value, str)
        and value.strip() != ""
        and len(value) <= MAX_CLASS_CHARS
        and SAFE_LABEL_RX.fullmatch(value)
        and not vocab.digit_heavy(value)
        and not _secret_shaped(value)
    ):
        return value
    return marker(value)


class _Ctx:
    """How the values of one run's summary are measured: from which source, and why one may be absent."""

    def __init__(self, src: Sources, state: str, summary_state: str, sid: str) -> None:
        self.src, self.state, self.summary_state, self.sid = src, state, summary_state, sid

    def absent_reason(self) -> Reason:
        if self.state == "running":
            return "not_measured"
        if self.state in ("failed", "stopped"):
            return "not_recorded"
        return "unavailable"

    def number(
        self, *, metric: str, raw: object, unit: str = "score", note: str | None = None, n: int | None = None
    ) -> Measure:
        if self.summary_state == "unreadable":
            return refused_measure(metric, "unreadable", unit, [self.sid], src=self.src)
        if self.summary_state == "absent":
            return missing_value(metric, self.absent_reason(), unit, [self.sid], self.src)
        num = as_number(raw)
        if num is None:
            return missing_value(metric, "unknown", unit, [self.sid], self.src, note=NOTE_UNDEFINED)
        return measured_value(metric, num, unit, [self.sid], self.src, note=note, n=n)

    def count(self, *, metric: str, raw: object) -> Measure:
        if self.summary_state == "unreadable":
            return refused_measure(metric, "unreadable", "count", [self.sid], src=self.src)
        if self.summary_state == "absent":
            return missing_value(metric, self.absent_reason(), "count", [self.sid], self.src)
        num = as_int(raw, 0, 10**12)
        if num is None:
            return missing_value(metric, "unknown", "count", [self.sid], self.src)
        return measured_value(metric, num, "count", [self.sid], self.src)


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _verdict(value: object) -> str | None:
    return word_or_none(value, VERDICTS)


# ----------------------------------------------------------------------------- one run's row


def _sources(
    run_id: str, manifest: Manifest | None, summary: Summary | None, src: Sources
) -> tuple[str, str | None]:
    """The source ids of the manifest and of the summary (None when the summary was not consulted)."""
    sid_m = src.book.file(
        f".factory/quick/{run_id}/manifest.json",
        manifest.digest if manifest else None,
        present=manifest is not None,
        kind="document",
        note=NOTE_MANIFEST,
    )
    src.use([sid_m])
    sid_s: str | None = None
    if summary is not None:
        sid_s = src.book.file(
            f".factory/reports/quick/{run_id}/summary.json",
            summary.digest,
            present=summary.state != "absent",
            kind="document",
            note=NOTE_SUMMARY,
        )
        src.use([sid_s])
    return sid_m, sid_s


def _unreadable_item(run_id: str, sid_m: str, src: Sources) -> QuickRunItem:
    return QuickRunItem(
        run_id=run_id,
        integrity="unreadable",
        run_state="unreadable",
        reason="run_corrupt",
        summary_state="unreadable",
        test_value=refused_measure("test_value", "unreadable", "score", [sid_m], src=src),
        source_ids=[sid_m],
    )


def _item(run_id: str, m: Manifest, summary: Summary, sid_m: str, sid_s: str, src: Sources) -> QuickRunItem:
    facts = summary.facts
    ctx = _Ctx(src, m.state, summary.state, sid_s)
    task = word_or_none(facts.get("task"), TASKS)
    return QuickRunItem(
        run_id=run_id,
        run_state=m.state,  # ty: ignore[invalid-argument-type]
        reason=m.reason if m.state in ("failed", "stopped") else None,  # ty: ignore[invalid-argument-type]
        summary_state=summary.state,  # ty: ignore[invalid-argument-type]
        task=task,  # ty: ignore[invalid-argument-type]
        primary_metric=word_or_none(facts.get("primary_metric"), METRICS),  # ty: ignore[invalid-argument-type]
        direction=word_or_none(facts.get("direction"), ("maximize", "minimize")),  # ty: ignore[invalid-argument-type]
        test_value=ctx.number(metric="test_value", raw=facts.get("test_value"), note=NOTE_TEST),
        verdict_vs_dummy=_verdict(facts.get("verdict_vs_dummy")),  # ty: ignore[invalid-argument-type]
        verdict_vs_linear=_verdict(facts.get("verdict_vs_linear")),  # ty: ignore[invalid-argument-type]
        created_at=m.created_at,
        updated_at=m.updated_at,
        source_ids=[sid_m, sid_s],
    )


def _one(paths: FactoryPaths, run_id: str, src: Sources) -> tuple[QuickRunItem, Manifest | None, Summary]:
    """The row of one run. Any failure to build it from a readable manifest and summary makes the summary
    `unreadable`; a manifest that does not verify makes the run `unreadable`."""
    manifest = read_manifest(paths, run_id)
    if manifest is None:
        sid_m, _ = _sources(run_id, None, None, src)
        return _unreadable_item(run_id, sid_m, src), None, Summary("unreadable", {}, None)
    summary = read_summary(paths, run_id)
    sid_m, sid_s = _sources(run_id, manifest, summary, src)
    assert sid_s is not None
    try:
        return _item(run_id, manifest, summary, sid_m, sid_s, src), manifest, summary
    except Exception:  # noqa: BLE001 - a summary that cannot be shown is unreadable, not a crash
        summary = Summary("unreadable", {}, summary.digest)
        return _item(run_id, manifest, summary, sid_m, sid_s, src), manifest, summary


# ----------------------------------------------------------------------------- the list


def quick_runs(rm: ReadModels, q: QuickRunsQuery) -> QuickRunsResponse:
    paths = rm.paths
    src = Sources()
    table_sid = src.book.file(".factory/quick", None, present=True, kind="directory")
    src.use([table_sid])
    ids = run_ids(paths)
    if ids is None:
        unreadable = missing_value("total", "unavailable", "count", [table_sid], src, note=UNREADABLE_NOTE)
        return QuickRunsResponse(
            generated_at=utcnow(),
            sources=src.items(),
            scope=global_scope(q),
            total=unreadable,
            offset=q.offset,
            limit=q.limit,
            refused=missing_value("refused", "unavailable", "count", [table_sid], src),
            scanned=missing_value("scanned", "unavailable", "count", [table_sid], src),
            truncated=False,
            items=None,
        )
    ordered = sorted(ids, reverse=True)  # the date leads the id: the newest days first
    scanned_ids = ordered[:SCAN_LIMIT]
    truncated = len(ordered) > len(scanned_ids)
    # sort by the manifest's own creation time (a run that cannot be read goes last)
    manifests = {rid: read_manifest(paths, rid) for rid in scanned_ids}

    def key(rid: str) -> tuple[int, float, str]:
        m = manifests[rid]
        try:
            stamp = m.created_at.timestamp() if m is not None and m.created_at is not None else 0.0
        except (
            OverflowError,
            OSError,
            ValueError,
        ):  # a time the platform cannot turn into a number sorts last
            stamp = 0.0
        return (1 if m is not None else 0, stamp, rid)

    newest_first = sorted(scanned_ids, key=key, reverse=True)
    page = newest_first[q.offset : q.offset + q.limit]
    items: list[QuickRunItem] = []
    bad = 0
    for rid in page:
        item, manifest, _ = _one(paths, rid, src)
        if manifest is None or item.summary_state == "unreadable":
            bad += 1
        items.append(item)
    total = measured_value("total", len(ids), "count", [table_sid], src, n=len(ids))
    return QuickRunsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=global_scope(q),
        total=total,
        offset=q.offset,
        limit=q.limit,
        refused=count_of("refused", bad, table_sid, src),
        scanned=measured_value("scanned", len(scanned_ids), "count", [table_sid], src),
        truncated=truncated,
        truncation_note=CUT if truncated else None,
        items=items,
    )


# ----------------------------------------------------------------------------- the detail


def _commands(run_id: str, item: QuickRunItem) -> list[QuickCommand]:
    out = [
        QuickCommand(
            kind="run", command="uv run factory quick run --data <path-to-csv-or-parquet> --target <column>"
        )
    ]
    if item.run_state in ("running", "stopped"):
        out.append(QuickCommand(kind="resume", command=f"uv run factory quick run --resume {run_id}"))
    if item.run_state == "succeeded":
        out.append(QuickCommand(kind="report", command=f"uv run factory quick report {run_id}"))
    return out


def _events(rm: ReadModels, run_id: str, src: Sources) -> tuple[list[QuickEventItem] | None, bool]:
    sid = src.book.rows("events", {"entity": ENTITY})
    src.use([sid])
    with open_reader(rm.paths) as led:
        if not led.has("events"):
            return None, False
        rows = led.query(
            "SELECT seq, ts, kind, detail_json FROM events WHERE entity = ? AND entity_id = ?"  # noqa: S608
            f" ORDER BY seq LIMIT {MAX_EVENTS + 1}",
            [ENTITY, run_id],
        )
    if rows is None:
        return None, False
    out: list[QuickEventItem] = []
    for r in rows[:MAX_EVENTS]:
        kind = word_or_none(r["kind"], KINDS)
        if kind is None:
            continue
        d = json_object(r["detail_json"]) or {}
        counts = [
            QuickEventCount(name=k, amount=v)  # ty: ignore[invalid-argument-type]
            for k, v in _dict(d.get("counts")).items()
            if k in COUNT_NAMES and as_int(v, 0, 10**12) is not None
        ]
        test_value = as_number(d.get("test_value"))
        step = word_or_none(d.get("step"), STEPS)
        digest = d.get("result_digest")
        out.append(
            QuickEventItem(
                seq=int(r["seq"]),
                at=when(r["ts"]),
                kind=kind,  # ty: ignore[invalid-argument-type]
                attempt=as_int(d.get("attempt"), 1, 10**4),
                step=step,  # ty: ignore[invalid-argument-type]
                result_digest=digest if isinstance(digest, str) and DIGEST_RX.fullmatch(digest) else None,
                reason=_reason(d.get("reason")),  # ty: ignore[invalid-argument-type]
                counts=counts,
                catch_up=d.get("catch_up") is True,
                primary_metric=word_or_none(d.get("primary_metric"), METRICS),  # ty: ignore[invalid-argument-type]
                test_value=None
                if test_value is None
                else measured_value("test_value", test_value, "score", [sid], src, note=NOTE_TEST),
                verdict_vs_dummy=_verdict(d.get("verdict_vs_dummy")),  # ty: ignore[invalid-argument-type]
                verdict_vs_linear=_verdict(d.get("verdict_vs_linear")),  # ty: ignore[invalid-argument-type]
            )
        )
    return out, len(rows) > MAX_EVENTS


def _family(value: object) -> str | None:
    """A family word of the summary when it has the family shape (`QUICK_FAMILY_PATTERN`), else None."""
    if isinstance(value, str) and len(value) <= QUICK_FAMILY_MAX and FAMILY_RX.fullmatch(value):
        return value
    return None


def _families(facts: dict[str, Any], ctx: _Ctx) -> list[QuickFamilyItem]:
    out: list[QuickFamilyItem] = []
    for f in _list(_dict(facts.get("search")).get("families"))[:MAX_FAMILIES]:
        f = _dict(f)
        family = _family(f.get("family"))
        if family is None:
            continue
        out.append(
            QuickFamilyItem(
                family=family,
                allocated_trials=as_int(f.get("allocated_trials"), 0, 10**6),
                completed_trials=as_int(f.get("completed"), 0, 10**6),
                failed_trials=as_int(f.get("failed"), 0, 10**6),
                skipped_budget=_flag(f.get("skipped_budget")),
                dropped=_flag(f.get("dropped")),
                time_cut=_flag(f.get("time_cut")),
                best_value=ctx.number(metric="best_value", raw=f.get("best_value"), note=NOTE_OPTIMISTIC),
            )
        )
    return out


def _comparisons(facts: dict[str, Any], ctx: _Ctx) -> list[QuickComparison]:
    out: list[QuickComparison] = []
    for d in _list(facts.get("differences")):
        d = _dict(d)
        baseline, verdict = word_or_none(d.get("baseline"), BASELINES), _verdict(d.get("verdict"))
        if baseline is None or verdict is None:
            continue
        out.append(
            QuickComparison(
                baseline=baseline,  # ty: ignore[invalid-argument-type]
                verdict=verdict,  # ty: ignore[invalid-argument-type]
                difference=ctx.number(metric="difference", raw=d.get("diff")),
                interval_low=ctx.number(metric="interval_low", raw=d.get("lo")),
                interval_high=ctx.number(metric="interval_high", raw=d.get("hi")),
            )
        )
    return out


def _interval(facts: dict[str, Any], ctx: _Ctx) -> QuickIntervalItem | None:
    iv = _dict(facts.get("interval"))
    method = word_or_none(iv.get("method"), METHODS)
    if method is None:
        return None
    undefined = iv.get("undefined") is True
    return QuickIntervalItem(
        method=method,  # ty: ignore[invalid-argument-type]
        bootstrap_count=as_int(iv.get("n_boot"), 0, 10**7),
        low=ctx.number(metric="interval_low", raw=None if undefined else iv.get("lo")),
        high=ctx.number(metric="interval_high", raw=None if undefined else iv.get("hi")),
    )


def _warnings(facts: dict[str, Any]) -> list[QuickWarningItem]:
    return [
        QuickWarningItem(
            code=word_or(w.get("code"), WARNINGS),  # ty: ignore[invalid-argument-type]
            step=word_or_none(w.get("step"), STEPS),  # ty: ignore[invalid-argument-type]
            count=as_int(w.get("count"), 0, 10**9),
        )
        for w in (_dict(x) for x in _list(facts.get("warnings"))[:MAX_WARNINGS])
    ]


def _importances(facts: dict[str, Any], ctx: _Ctx) -> list[QuickImportanceItem]:
    out: list[QuickImportanceItem] = []
    for e in _list(facts.get("importances"))[:MAX_IMPORTANCES]:
        e = _dict(e)
        position = as_int(e.get("position"), 0, 10**6)
        if position is None:
            continue
        out.append(
            QuickImportanceItem(
                position=position,
                column_name=shown_column(e.get("name")),
                importance=ctx.number(metric="importance", raw=e.get("importance")),
            )
        )
    return out


def _classes(facts: dict[str, Any]) -> list[QuickClassItem]:
    rows = [_dict(c) for c in _list(facts.get("class_report"))]
    published = len(rows) <= MAX_CLASSES
    out: list[QuickClassItem] = []
    for c in rows[: MAX_CLASSES * 5]:
        index = as_int(c.get("index"), 0, 10**6)
        support, predicted, tp = (
            as_int(c.get(k), 0, 10**9) for k in ("support", "predicted", "true_positive")
        )
        if index is None or support is None or predicted is None or tp is None:
            continue
        out.append(
            QuickClassItem(
                index=index,
                class_name=shown_class(c.get("label"), published=published),
                support=support,
                predicted=predicted,
                true_positive=tp,
            )
        )
    return out


def run_detail(rm: ReadModels, run_id: str) -> QuickRunDetailResponse | None:
    """One run by id. None when neither of its directories exists (the route says 404); a run whose manifest
    cannot be read is an `unreadable` item, never 404."""
    paths = rm.paths
    if RUN_RX.fullmatch(run_id) is None:
        return None
    ids = run_ids(paths)  # the list's own listing: a root that is a link cannot be read, and is not a 404
    if ids is None:
        raise StoreUnreadable("the quick run directories cannot be listed")
    if run_id not in ids:
        return None
    src = Sources()
    item, manifest, summary = _one(paths, run_id, src)
    sid_s = item.source_ids[-1]
    events, more = _events(rm, run_id, src)
    ctx = _Ctx(src, item.run_state, summary.state, sid_s)
    facts = summary.facts
    steps = [
        QuickStepItem(
            step=name,  # ty: ignore[invalid-argument-type]
            step_state=(manifest.steps[name][0] if manifest else "unknown"),  # ty: ignore[invalid-argument-type]
            attempt=manifest.steps[name][1] if manifest else None,
            reason=manifest.steps[name][2] if manifest else None,  # ty: ignore[invalid-argument-type]
        )
        for name in STEPS
    ]
    readable = manifest is not None and summary.state != "unreadable"
    split = _dict(facts.get("split"))
    counts = _dict(split.get("counts"))
    search = _dict(facts.get("search"))
    digests = _dict(facts.get("model_digests"))
    final_digest = digests.get("final")
    best = _family(facts.get("best_family"))
    try:
        families, comparisons = _families(facts, ctx), _comparisons(facts, ctx)
        interval, warnings = _interval(facts, ctx), _warnings(facts)
        importances, classes = _importances(facts, ctx), _classes(facts)
    except Exception:  # noqa: BLE001 - a summary that cannot be shown is unreadable, not a crash
        return _detail_unreadable(paths, run_id, item, manifest, steps, events, more, src)
    where, experiment_id = tracking.find_experiment_id(paths, f"quick/{run_id}", src)
    small = facts.get("small_sample_caution")
    shown_path = f".factory/quick/{run_id}"
    shown_report = f".factory/reports/quick/{run_id}"
    return QuickRunDetailResponse(
        generated_at=utcnow(),
        sources=src.items(),
        item=item,
        profile=manifest.profile if manifest else None,  # ty: ignore[invalid-argument-type]
        attempt=manifest.attempt if manifest else None,
        steps=steps,
        split_strategy=word_or_none(split.get("strategy"), STRATEGIES),  # ty: ignore[invalid-argument-type]
        train_count=ctx.count(metric="train_count", raw=counts.get("n_train")),
        valid_count=ctx.count(metric="valid_count", raw=counts.get("n_valid")),
        test_count=ctx.count(metric="test_count", raw=counts.get("n_test", facts.get("n_test"))),
        feature_count=ctx.count(metric="feature_count", raw=facts.get("n_features")),
        test_split_used_once=(
            _flag(facts.get("test_split_used_once"))
            if summary.state == "present"
            else (
                None
                if manifest is None or manifest.test_evaluations is None
                else manifest.test_evaluations == 1
            )
        ),
        small_sample_caution=small if isinstance(small, bool) else None,
        small_sample_threshold=as_int(facts.get("small_sample_caution_n"), 1, 10**6),
        time_cut=facts.get("time_cut") if isinstance(facts.get("time_cut"), bool) else None,
        trials_requested=ctx.count(metric="trials_requested", raw=search.get("trials_requested")),
        trials_completed=ctx.count(metric="trials_completed", raw=search.get("trials_completed")),
        trials_failed=ctx.count(metric="trials_failed", raw=search.get("trials_failed")),
        families=families,
        best_family=best,
        best_search_value=ctx.number(
            metric="best_search_value", raw=search.get("best_value"), note=NOTE_OPTIMISTIC
        ),
        valid_value=ctx.number(metric="valid_value", raw=facts.get("valid_value"), note=NOTE_OPTIMISTIC),
        dummy_value=ctx.number(metric="dummy_value", raw=facts.get("dummy_value"), note=NOTE_TEST),
        linear_value=ctx.number(metric="linear_value", raw=facts.get("linear_value"), note=NOTE_TEST),
        interval=interval,
        comparisons=comparisons,
        warnings=warnings,
        importance_model=word_or_none(facts.get("importance_model"), IMPORTANCE_MODELS),  # ty: ignore[invalid-argument-type]
        importances=importances,
        classes=classes,
        model_family=best,
        model_digest=final_digest
        if isinstance(final_digest, str) and DIGEST_RX.fullmatch(final_digest)
        else None,
        run_path=shown_path if manifest is not None and vocab.path_ok(shown_path) else None,
        report_path=shown_report
        if manifest is not None and summary.state != "absent" and vocab.path_ok(shown_report)
        else None,
        report_present=summary.state != "absent" and readable,
        experiment=f"quick/{run_id}",
        tracking_state=where,  # ty: ignore[invalid-argument-type]
        tracking_experiment_id=experiment_id,
        events=events,
        events_more=more,
        commands=_commands(run_id, item),
    )


def _detail_unreadable(
    paths: FactoryPaths,
    run_id: str,
    item: QuickRunItem,
    manifest: Manifest | None,
    steps: list[QuickStepItem],
    events: list[QuickEventItem] | None,
    more: bool,
    src: Sources,
) -> QuickRunDetailResponse:
    """The page of a run whose summary could not be shown: the manifest's facts, and refused measures."""
    sid = item.source_ids[-1]
    ctx = _Ctx(src, item.run_state, "unreadable", sid)
    where, experiment_id = tracking.find_experiment_id(paths, f"quick/{run_id}", src)
    bad = QuickRunItem.model_validate(
        {
            **item.model_dump(),
            "summary_state": "unreadable",
            "test_value": refused_measure("test_value", "unreadable", "score", [sid], src=src).model_dump(),
        }
    )
    return QuickRunDetailResponse(
        generated_at=utcnow(),
        sources=src.items(),
        item=bad,
        profile=manifest.profile if manifest else None,  # ty: ignore[invalid-argument-type]
        attempt=manifest.attempt if manifest else None,
        steps=steps,
        train_count=ctx.count(metric="train_count", raw=None),
        valid_count=ctx.count(metric="valid_count", raw=None),
        test_count=ctx.count(metric="test_count", raw=None),
        feature_count=ctx.count(metric="feature_count", raw=None),
        trials_requested=ctx.count(metric="trials_requested", raw=None),
        trials_completed=ctx.count(metric="trials_completed", raw=None),
        trials_failed=ctx.count(metric="trials_failed", raw=None),
        families=[],
        best_search_value=ctx.number(metric="best_search_value", raw=None),
        valid_value=ctx.number(metric="valid_value", raw=None),
        dummy_value=ctx.number(metric="dummy_value", raw=None),
        linear_value=ctx.number(metric="linear_value", raw=None),
        comparisons=[],
        warnings=[],
        importances=[],
        classes=[],
        report_present=False,
        experiment=f"quick/{run_id}",
        tracking_state=where,  # ty: ignore[invalid-argument-type]
        tracking_experiment_id=experiment_id,
        events=events,
        events_more=more,
        commands=_commands(run_id, bad),
    )


__all__ = ["quick_runs", "run_detail", "run_ids"]
