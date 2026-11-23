"""The evidence a reviewer is shown before a release permit, and the digest that binds it (G03).

A review packet is rebuilt from recorded evidence every time, never from what a client sends:
the evaluation report (loaded from the report store, digest re-checked), the frozen candidate
(bundle re-hashed), the Model Card rendered from the evidence, the case contracts and the rollback
target (the release that is current now; none before the first release). Its digest binds the
candidate, the report and its verdict, the Model Card, the rollback target, the target and every
case contract version. A permit request must name the digest of a packet that was presented and
that is still the same when the permit is issued, so a change in any of them needs a new review.

Only aggregates are shown: metrics with their intervals and counts, slice verdicts, the
evaluator's reasons and the Model Card (which itself contains only recorded evidence). No rows,
labels, predictions or raw inputs are loaded.

Explanations (E03, ADR-0045): the packet also carries the candidate's attached explanation reports
(lineage documents), checked once per review by the card source's `ExplanationVerifier` (stored copy,
references, reproduction remembered per process) and passed to R02's card, so the panel and the bound
card show the same set: every valid report (bounded, in a deterministic order), the most severe status
and every warning across them, invalid and unchecked reports by digest. They are never a permit
condition: nothing about them is added to `problems`, and a failure to check them becomes a listed
problem, not an error. The binding is unchanged; R02's Model Card (whose digest is bound) has the same
"Explanations" section, so what the reviewer was shown is still bound (a report attached after the
review changes the card, which already needs a new review under G03's rule). The review page warms
the verifier outside the desk's lock (`warm_explanations`) so the review under the lock finds the
reproductions remembered.

The functions behind `factory explain report` and `factory explain local` are at the end
(`explain_report_command`, `explain_local_command`); `cli/main.py` mounts them.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import stat
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlops_factory.canonical import CanonicalError, digest_bytes, digest_json, is_digest, loads_strict
from mlops_factory.contracts.base import FactoryModel, Operation, blocked_operations
from mlops_factory.contracts.contracts import DeploymentContract
from mlops_factory.contracts.manifests import CandidateManifest, EvaluationReport, ReleaseTarget
from mlops_factory.interfaces.evaluation import ReportStoreError, load_report
from mlops_factory.interfaces.tracking import TrackingStore
from mlops_factory.lineage.freeze import load_candidate, verify_candidate
from mlops_factory.lineage.model_card import (
    SHARED_VERIFIER,
    ExplanationSet,
    ExplanationVerifier,
)
from mlops_factory.paths import FactoryPaths

if TYPE_CHECKING:
    from mlops_factory.explain.contracts import ExplanationReport

ModelCardSource = Callable[[str, EvaluationReport], str]
"""(candidate digest, evaluation report) -> Model Card markdown rendered from recorded evidence."""

REVIEW_SCHEMA = "factory.approval.review/v1"
CANDIDATE_CONTRACTS = ("business", "data", "experiment")
EXPLANATION_BASIS = (
    "dev-sample diagnostics of the frozen candidate: not causal, not an acceptance criterion, not a "
    "permit condition, not a basis for decisions or actions about individuals"
)


def stale_evidence(paths: FactoryPaths, report: str) -> list[str]:
    """G02's `evidence_problems` as permit reasons (each keeps G02's reason code).

    Always against the running package's evaluator: G03 has no evaluator-source hook, and G02
    rejects any report produced or checked with a non-default source (`non_default_evaluator`)."""
    from mlops_factory.evaluation.acceptance import evidence_problems

    return [f"acceptance evidence is not current: {p}" for p in evidence_problems(paths, report)]


class TrackedModelCards:
    """Model Cards rendered by R02 from the lineage store and the tracking run (a `ModelCardSource`).

    `build_review` collects the candidate's explanation reports once with `verifier` and passes the same
    set to the card, so the panel and the bound card show the same checked reports and each report is
    reproduced at most once per process. Called as a plain source, the card collects them itself.
    The tracking store is given, or opened by `opener` at the first card (the runtime opens MLflow late)."""

    def __init__(
        self,
        paths: FactoryPaths,
        tracking: TrackingStore | None = None,
        *,
        opener: Callable[[], TrackingStore] | None = None,
        verifier: ExplanationVerifier | None = None,
    ) -> None:
        if (tracking is None) == (opener is None):
            raise ValueError("give either a tracking store or an opener")
        self.paths = paths
        self._tracking = tracking
        self._opener = opener
        self._lock = threading.Lock()
        self.verifier = verifier or SHARED_VERIFIER

    @property
    def tracking(self) -> TrackingStore:
        with self._lock:
            if self._tracking is None:
                assert self._opener is not None
                self._tracking = self._opener()
            return self._tracking

    def __call__(
        self,
        candidate: str,
        report: EvaluationReport,
        explanations: ExplanationSet | None = None,
    ) -> str:
        from mlops_factory.lineage.model_card import collect_evidence, render_model_card

        return render_model_card(
            collect_evidence(
                self.paths,
                candidate,
                self.tracking,
                evaluation=report,
                explanations=explanations,
                verifier=self.verifier,
            )
        )


def tracked_model_cards(paths: FactoryPaths, tracking: TrackingStore) -> ModelCardSource:
    """Model Cards rendered by R02 from the lineage store and the tracking run."""
    return TrackedModelCards(paths, tracking)


def verifier_of(model_card: ModelCardSource) -> ExplanationVerifier:
    """The explanation verifier a card source uses (the process's for a plain function)."""
    return model_card.verifier if isinstance(model_card, TrackedModelCards) else SHARED_VERIFIER


def warm_explanations(paths: FactoryPaths, model_card: ModelCardSource, candidate: str) -> None:
    """Check (and reproduce) the candidate's attached explanation reports ahead of a review, so the
    review itself, which runs under the desk's lock, finds the reproductions remembered. Never raises."""
    if not is_digest(candidate):
        return
    with contextlib.suppress(Exception):
        verifier_of(model_card).collect(paths, candidate)


def explanation_summary(digest: str, report: ExplanationReport) -> dict[str, Any]:
    """JSON-safe aggregates of one checked explanation report (no rows, labels or payloads)."""
    pi = {u.unit: u.permutation_importance for u in report.importance}
    return {
        "report": digest,
        "candidate": report.candidate,
        "basis": EXPLANATION_BASIS,
        "status": report.status,
        "reasons": list(report.reasons),
        "warnings": list(report.warnings),
        "checks": [
            {
                "name": c.name,
                "status": c.status,
                "value": c.value,
                "threshold": c.threshold,
                "ci_low": c.ci_low,
                "ci_high": c.ci_high,
                "n": c.n,
            }
            for c in report.checks
        ],
        "importance": [
            {
                "unit": u.unit,
                "permutation_importance": pi[u.unit].value,
                "ci_low": pi[u.unit].ci_low,
                "ci_high": pi[u.unit].ci_high,
                "level": pi[u.unit].level,
                "share_of_abs_contribution": u.share_of_abs_contribution,
                "mean_abs_contribution": u.mean_abs_contribution,
            }
            for u in report.importance
        ],
        "metric": report.metric.name,
        "sample": {
            "split": report.sample.split,
            "rows": report.sample.rows,
            "positives": report.sample.positives,
            "negatives": report.sample.negatives,
        },
        "profile": report.profile,
        "seed": report.seed,
        "explainer": report.explainer,
        "unit_set": report.unit_set,
        "limitations": list(report.limitations),
    }


def _explanations(verifier: ExplanationVerifier, paths: FactoryPaths, candidate: str) -> ExplanationSet:
    try:
        return verifier.collect(paths, candidate)
    except Exception as exc:  # noqa: BLE001 - never a permit condition: shown as a problem
        return ExplanationSet(
            candidate, problem=f"explanations cannot be checked: {type(exc).__name__}"[:600]
        )


@dataclass(frozen=True)
class ReviewPacket:
    target: ReleaseTarget
    candidate: str
    evaluation_report: str
    rollback_target: str | None  # the current release; None before the first release
    report: EvaluationReport | None
    manifest: CandidateManifest | None
    model_card: str | None
    contract_digests: dict[str, str] = field(default_factory=dict)
    fallback: str | None = None  # deployment contract: what happens without a release
    blocking_unknowns: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()
    explanations: ExplanationSet | None = None
    """The candidate's attached explanation reports as checked for this review (shown, never a
    condition); the R02 card of this review was rendered from the same set."""

    @property
    def case(self) -> str:
        return self.target.case

    def explanations_shown(self) -> dict[str, Any]:
        """The explanation panel as JSON: every valid report's aggregates (in the set's order), the most
        severe status and every warning across them, and each checked report's validity."""
        found = self.explanations or ExplanationSet(self.candidate)
        return {
            "basis": EXPLANATION_BASIS,
            "pending": found.attached == 0 and found.problem is None,
            "compute_with": f"factory explain report --candidate {self.candidate}",
            "attached": found.attached,
            "bound": found.bound,
            "worst_status": found.worst_status,
            "warnings": [{"report": d, "warning": w} for d, w in found.warnings],
            "valid": [explanation_summary(e.digest, e.report) for e in found.valid if e.report is not None],
            "reports": [
                {
                    "report": e.digest,
                    "valid": e.report is not None,
                    "status": e.report.status if e.report is not None else None,
                    "problems": list(e.problems),
                }
                for e in found.entries
            ],
            "unchecked": list(found.unchecked),
            "problem": found.problem,
        }

    @property
    def verdict(self) -> str | None:
        return self.report.verdict if self.report else None

    @property
    def model_card_digest(self) -> str | None:
        return None if self.model_card is None else digest_bytes(self.model_card.encode("utf-8"))

    @property
    def weak_slices(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.report.slices if s.verdict != "pass") if self.report else ()

    def binding(self) -> dict[str, Any]:
        return {
            "schema_version": REVIEW_SCHEMA,
            "target": self.target,
            "candidate": self.candidate,
            "evaluation_report": self.evaluation_report,
            "verdict": self.verdict,
            "model_card": self.model_card_digest,
            "rollback_target": self.rollback_target,
            "contracts": dict(sorted(self.contract_digests.items())),
        }

    @property
    def digest(self) -> str:
        return digest_json(self.binding())

    def summary(self) -> dict[str, Any]:
        """JSON-safe aggregates for the API/CLI (the Model Card is named by its digest)."""
        r, m = self.report, self.manifest
        return {
            "review": self.digest,
            "target": self.target.model_dump(mode="json"),
            "candidate": self.candidate,
            "model_id": m.model_id if m else None,
            "model_version": m.run.mlflow_model_version if m else None,
            "evaluation_report": self.evaluation_report,
            "verdict": self.verdict,
            "metrics": [x.model_dump(mode="json") for x in r.metrics] if r else [],
            "slices": [s.model_dump(mode="json") for s in r.slices] if r else [],
            "known_weaknesses": list(self.weak_slices),
            "reasons": list(r.reasons) if r else [],
            "isolation": r.isolation if r else None,
            "evaluation_contract": r.evaluation_contract if r else None,
            "baseline_candidate": r.baseline_candidate if r else None,
            "model_card": self.model_card_digest,
            "rollback_target": self.rollback_target,
            "fallback_without_release": self.fallback if self.rollback_target is None else None,
            "contracts": dict(sorted(self.contract_digests.items())),
            "blocking_unknowns": list(self.blocking_unknowns),
            "problems": list(self.problems),
            "explanations": self.explanations_shown(),
        }


def build_review(
    paths: FactoryPaths,
    *,
    candidate: str,
    evaluation_report: str,
    target: ReleaseTarget,
    rollback_target: str | None,
    contracts: Mapping[str, FactoryModel] | None,
    model_card: ModelCardSource,
) -> ReviewPacket:
    """Rebuild the review from evidence. Everything that would stop a permit is in `problems`."""
    problems: list[str] = []
    report: EvaluationReport | None = None
    try:
        report = load_report(paths, evaluation_report)
    except ReportStoreError as exc:
        problems.append(f"evaluation report cannot be loaded: {exc}")
    if report is not None:
        if report.verdict != "pass":
            problems.append(f"evaluation verdict is {report.verdict}, not pass")
        if report.candidate != candidate:
            problems.append(f"evaluation report {evaluation_report} evaluates another candidate")

    manifest: CandidateManifest | None = None
    check = verify_candidate(paths, candidate)
    if not check.ok:
        problems.append("candidate failed verification: " + "; ".join(check.problems))
    else:
        manifest = load_candidate(paths, candidate)
        if manifest.case != target.case:
            problems.append(f"candidate is for case {manifest.case}, the target is {target.case}")

    digests: dict[str, str] = {}
    unknowns: list[str] = []
    fallback: str | None = None
    if contracts is None:
        problems.append(f"the {target.case} contracts cannot be loaded")
    else:
        for kind, doc in sorted(contracts.items()):
            digests[kind] = doc.content_digest()
            unknowns += [f"{kind}{p[1:]}" for p in blocked_operations(doc).get(Operation.approve_release, [])]
        if unknowns:
            problems.append("blocked by unknown contract values: " + ", ".join(unknowns))
        if manifest is not None:
            for kind in CANDIDATE_CONTRACTS:
                if manifest.contracts.get(kind) != digests.get(kind):  # type: ignore[call-overload]
                    problems.append(f"the {kind} contract changed after the candidate was frozen")
        if report is not None and report.evaluation_contract != digests.get("evaluation"):
            problems.append("the evaluation contract changed after the evaluation; re-evaluate")
        dep = contracts.get("deployment")
        fallback = dep.fallback if isinstance(dep, DeploymentContract) else None

    # shown next to the evaluation, never a condition: nothing here adds to `problems`
    # (once per review; the R02 card gets the same set, so the panel and the bound card agree)
    explanations = (
        _explanations(verifier_of(model_card), paths, candidate)
        if manifest is not None
        else ExplanationSet(candidate)
    )
    card: str | None = None
    if report is not None and manifest is not None and report.candidate == candidate:
        try:
            if isinstance(model_card, TrackedModelCards):  # the same checked set, checked once
                card = model_card(candidate, report, explanations)
            else:
                card = model_card(candidate, report)
        except Exception as exc:  # noqa: BLE001 - any failure means the reviewer cannot see the card
            problems.append(f"model card unavailable: {type(exc).__name__}: {exc}"[:600])
    else:
        problems.append("model card unavailable: it needs an intact candidate and its evaluation report")
    # the report must be current acceptance evidence: the recorded outcome of the G02 intake under
    # the live evaluator and the current contract, with intact bundles (a stored file proves nothing)
    problems += stale_evidence(paths, evaluation_report)

    return ReviewPacket(
        target=target,
        candidate=candidate,
        evaluation_report=evaluation_report,
        rollback_target=rollback_target,
        report=report,
        manifest=manifest,
        model_card=card,
        contract_digests=digests,
        fallback=fallback,
        blocking_unknowns=tuple(unknowns),
        problems=tuple(problems),
        explanations=explanations,
    )


# ----------------------------------------------------------------------------- `factory explain` (E03)

PROFILES = ("lite", "standard", "extended")
INPUT_SUFFIXES = (".json", ".parquet")
MAX_INPUT_BYTES = 4 * 1024 * 1024
"""Largest input file read (`--input`)."""
MAX_DECODED_BYTES = 8 * 1024 * 1024
"""Largest decoded input: the parquet pages as declared uncompressed, and the decoded strings."""
MAX_FIELD_BYTES = 1024 * 1024
"""Largest single decoded string value."""
MAX_FIELDS = 256
"""Most fields (columns / keys) per record."""
MAX_JSON_VALUES = 1_000_000
"""Most JSON values (scalars and containers) in one input."""
# InvalidInput text -> code (first match), as the batch runner does: the text is the candidate's and may
# repeat input keys or values, so only the record position and the code are reported.
INPUT_ERROR_CODES: tuple[tuple[str, str], ...] = (
    ("unexpected field", "unexpected_field"),
    ("missing field", "missing_field"),
    ("missing value", "missing_value"),
    ("unknown category", "unknown_category"),
    ("must be an object", "not_an_object"),
    ("finite", "not_finite_number"),
    ("must be a", "wrong_type"),
)
PARQUET_TYPES = "bool, integer, floating point, string or null columns"


class ExplainCommandError(Exception):
    """A refused `factory explain` command. `code`: usage | invalid_input | budget_exceeded |
    candidate_refused | explanation_refused. Nothing was stored when this is raised. The message never
    repeats a key or value of the input (positions, counts and codes only)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = " ".join(message.split())[:1200]

    def as_dict(self) -> dict[str, str]:
        return {"refused": self.code, "detail": self.message}


def _require_digest(candidate: str) -> None:
    if not is_digest(candidate):
        raise ExplainCommandError(
            "usage", "the candidate must be a digest (sha256:<64 hex>); aliases are not resolved"
        )


def input_rejections(exc: Exception) -> str:
    """The candidate's `InvalidInput` as record positions and codes (its text is never repeated)."""
    errors = getattr(exc, "errors", None)
    if not isinstance(errors, list) or not errors:
        return "the candidate's input checks rejected the records (code rejected)"
    parts = []
    for e in errors[:20]:
        text = str(e.get("error", "")).casefold() if isinstance(e, Mapping) else ""
        index = e.get("index") if isinstance(e, Mapping) else None
        where = f"record {index}" if isinstance(index, int) and not isinstance(index, bool) else "a record"
        parts.append(f"{where}: {next((c for k, c in INPUT_ERROR_CODES if k in text), 'rejected')}")
    more = f" (and {len(errors) - 20} more)" if len(errors) > 20 else ""
    return f"the candidate's input checks rejected {len(errors)} value(s): " + "; ".join(parts) + more


def explain_report_command(
    paths: FactoryPaths, candidate: str, *, profile: str = "lite", seed: int = 0
) -> dict[str, Any]:
    """`factory explain report --candidate <digest>`: build the global explanation report of a frozen
    candidate on its dev sample and attach it (E01 `explain_candidate`: the bundle is re-hashed, every
    reference is checked, the report is stored once and recorded as a lineage document; the candidate
    digest does not change). This process remembers that the report reproduces (it has just built it).

    Refused (`ExplainCommandError`, nothing stored): a malformed digest, a digest that is not an intact
    frozen candidate (unknown, another kind of document, a changed bundle), a case without explanation
    units, a budget or input-check refusal."""
    from mlops_factory.explain.report import explain_candidate
    from mlops_factory.explain.scoring import BudgetExceeded, ExplanationError
    from mlops_factory.explain.units import UnitError
    from mlops_factory.interfaces.predictor import InvalidInput, PredictorLoadError

    _require_digest(candidate)
    if profile not in PROFILES:
        raise ExplainCommandError("usage", f"unknown profile; choose from {list(PROFILES)}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ExplainCommandError("usage", "seed must be a non-negative integer")
    try:
        report, attachment = explain_candidate(paths, candidate, profile=profile, seed=seed)
    except PredictorLoadError as exc:
        raise ExplainCommandError("candidate_refused", str(exc)) from exc
    except BudgetExceeded as exc:
        raise ExplainCommandError("budget_exceeded", str(exc)) from exc
    except InvalidInput as exc:
        raise ExplainCommandError("explanation_refused", input_rejections(exc)) from exc
    except (ExplanationError, UnitError) as exc:
        raise ExplainCommandError("explanation_refused", str(exc)) from exc
    if attachment.lineage_doc:
        SHARED_VERIFIER.note_built(paths, report)
    path = attachment.path
    return {
        "candidate": attachment.candidate,
        "report": attachment.report,
        "created": attachment.created,
        "lineage_doc": attachment.lineage_doc,
        "path": str(path.relative_to(paths.root)) if path.is_relative_to(paths.root) else str(path),
        "explanation": explanation_summary(attachment.report, report),
    }


def _views(path: Path) -> list[Path]:
    """The path made absolute as given, and with symlinks resolved."""
    views = [Path(os.path.abspath(path))]
    with contextlib.suppress(OSError, RuntimeError):
        views.append(path.resolve())
    return views


def _in_operator_area(path: Path, paths: FactoryPaths) -> bool:
    """Under a `.factory/operator` directory (case-folded, as given or resolved), or the same file as one
    under the project's operator area (a hard link)."""
    operator = [str(Path(os.path.abspath(paths.operator))).casefold()]
    with contextlib.suppress(OSError, RuntimeError):
        operator.append(str(paths.operator.resolve()).casefold())
    for view in _views(path):
        parts = [x.casefold() for x in view.parts]
        if any(a == ".factory" and b == "operator" for a, b in itertools.pairwise(parts)):
            return True
        text = str(view).casefold()
        if any(text == op or text.startswith(op.rstrip(os.sep) + os.sep) for op in operator):
            return True
    return False


def _same_file_under(directory: Path, st: os.stat_result) -> bool:
    if not directory.is_dir():
        return False
    for dirpath, _dirs, files in os.walk(directory, followlinks=False):
        for name in files:
            with contextlib.suppress(OSError):
                other = os.lstat(os.path.join(dirpath, name))
                if (other.st_dev, other.st_ino) == (st.st_dev, st.st_ino):
                    return True
    return False


def _read_input_bytes(path: Path, paths: FactoryPaths | None) -> bytes:
    """The bytes of a regular file that is not a symlink and not in the operator area (bounded)."""
    if paths is not None and _in_operator_area(path, paths):
        raise ExplainCommandError(
            "invalid_input",
            "the input is in the operator area (.factory/operator: acceptance data, labels, tokens): refused",
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        if os.path.islink(path):
            raise ExplainCommandError("invalid_input", "the input is a symlink: give the file itself")
        fd = os.open(path, flags)
    except ExplainCommandError:
        raise
    except OSError as exc:
        raise ExplainCommandError(
            "invalid_input", f"the input file cannot be opened ({exc.strerror})"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ExplainCommandError("invalid_input", "the input is not a regular file")
        if st.st_size > MAX_INPUT_BYTES:
            raise ExplainCommandError(
                "invalid_input", f"the input file is larger than {MAX_INPUT_BYTES} bytes"
            )
        if paths is not None and _same_file_under(paths.operator, st):
            raise ExplainCommandError(
                "invalid_input", "the input is the same file as one in the operator area: refused"
            )
        chunks, total = [], 0
        while chunk := os.read(fd, 1 << 20):
            total += len(chunk)
            if total > MAX_INPUT_BYTES:
                raise ExplainCommandError(
                    "invalid_input", f"the input file is larger than {MAX_INPUT_BYTES} bytes"
                )
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _bounded_json(doc: Any) -> None:
    """Refuse a decoded JSON input with too many values, records with too many keys or a too long string."""
    stack, seen, decoded = [doc], 0, 0
    while stack:
        v = stack.pop()
        seen += 1
        if seen > MAX_JSON_VALUES:
            raise ExplainCommandError(
                "invalid_input", f"the input has more than {MAX_JSON_VALUES} JSON values"
            )
        if isinstance(v, str):
            size = len(v.encode("utf-8", "surrogatepass"))
            decoded += size
            if size > MAX_FIELD_BYTES or decoded > MAX_DECODED_BYTES:
                raise ExplainCommandError("invalid_input", "a string value of the input is too large")
        elif isinstance(v, dict):
            if len(v) > MAX_FIELDS:
                raise ExplainCommandError(
                    "invalid_input", f"an object of the input has more than {MAX_FIELDS} keys"
                )
            stack.extend(v.values())
        elif isinstance(v, list):
            stack.extend(v)


def _json_records(data: bytes) -> list[Any]:
    try:
        doc = loads_strict(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, CanonicalError, RecursionError, TypeError) as exc:
        raise ExplainCommandError(
            "invalid_input", "the input is not strict UTF-8 JSON (or nests too deeply)"
        ) from exc
    _bounded_json(doc)
    return [doc] if isinstance(doc, dict) else doc  # type: ignore[no-any-return]


def _parquet_records(data: bytes, max_records: int) -> list[Any]:
    """Records of a flat parquet file, refused from its metadata before any page is read when it has too
    many rows or columns, nested or binary columns, or declares more than `MAX_DECODED_BYTES`
    uncompressed (dictionary pages included); string columns are read as dictionaries so a repeated
    value is measured, not copied, before the records are built."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    try:
        meta_file = pq.ParquetFile(pa.BufferReader(data))
        md, schema = meta_file.metadata, meta_file.schema_arrow
    except Exception as exc:  # any unreadable parquet is refused
        raise ExplainCommandError("invalid_input", "the input is not a readable parquet file") from exc
    if md.num_rows > max_records:
        raise ExplainCommandError(
            "budget_exceeded",
            f"{md.num_rows} records requested, more than the local-explanation limit of {max_records}; "
            "refused",
        )
    if md.num_columns > MAX_FIELDS:
        raise ExplainCommandError("invalid_input", f"the input has more than {MAX_FIELDS} columns")
    strings: list[str] = []
    for f in schema:
        t = f.type.value_type if pa.types.is_dictionary(f.type) else f.type
        if pa.types.is_string(t) or pa.types.is_large_string(t):
            strings.append(f.name)
        elif not (
            pa.types.is_boolean(t) or pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_null(t)
        ):
            raise ExplainCommandError(
                "invalid_input", f"parquet input must have {PARQUET_TYPES} only (use JSON)"
            )
    declared = sum(
        md.row_group(i).column(j).total_uncompressed_size
        for i in range(md.num_row_groups)
        for j in range(md.row_group(i).num_columns)
    )
    if declared > MAX_DECODED_BYTES or any(md.row_group(i).num_rows < 0 for i in range(md.num_row_groups)):
        raise ExplainCommandError(
            "invalid_input", f"the parquet input declares more than {MAX_DECODED_BYTES} bytes uncompressed"
        )
    try:
        table = pq.ParquetFile(pa.BufferReader(data), read_dictionary=strings).read(use_threads=False)
    except Exception as exc:  # pages that do not match their metadata are refused
        raise ExplainCommandError("invalid_input", "the parquet input cannot be read") from exc
    if table.num_rows > max_records or table.nbytes > MAX_DECODED_BYTES:
        raise ExplainCommandError(
            "invalid_input", "the parquet input decodes to more than its metadata declares"
        )
    decoded = 0
    for name in strings:
        for chunk in table.column(name).chunks:
            lengths = (
                pc.take(pc.binary_length(chunk.dictionary), chunk.indices)
                if pa.types.is_dictionary(chunk.type)
                else pc.binary_length(chunk)
            )
            longest = pc.max(lengths).as_py() or 0
            decoded += pc.sum(lengths).as_py() or 0
            if longest > MAX_FIELD_BYTES or decoded > MAX_DECODED_BYTES:
                raise ExplainCommandError("invalid_input", "a string value of the input is too large")
    return [
        {str(k): (None if isinstance(v, float) and v != v else v) for k, v in row.items()}
        for row in table.to_pylist()
    ]


def read_explain_input(
    path: Path, *, max_records: int, paths: FactoryPaths | None = None
) -> list[dict[str, Any]]:
    """Records for a local explanation: a `.json` object or array of objects (strict JSON), or a flat
    `.parquet` file (one record per row). Refused before any predictor is loaded: an unsupported suffix,
    a symlink, a file in the project's operator area (`paths`), a file over `MAX_INPUT_BYTES`, an input
    that decodes beyond the bounds above, or more than `max_records` records. Refusals name no key or
    value of the input."""
    p = Path(path)
    if p.suffix.lower() not in INPUT_SUFFIXES:
        raise ExplainCommandError("invalid_input", f"use one of {list(INPUT_SUFFIXES)} for --input")
    data = _read_input_bytes(p, paths)
    records = _json_records(data) if p.suffix.lower() == ".json" else _parquet_records(data, max_records)
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ExplainCommandError("invalid_input", "the JSON input must be an object or an array of objects")
    if not records:
        raise ExplainCommandError("invalid_input", "the input has no records")
    if len(records) > max_records:
        raise ExplainCommandError(
            "budget_exceeded",
            f"{len(records)} records requested, more than the local-explanation limit of {max_records}; "
            "refused",
        )
    if any(len(r) > MAX_FIELDS for r in records):
        raise ExplainCommandError("invalid_input", f"a record has more than {MAX_FIELDS} fields")
    return records


def explain_local_command(
    paths: FactoryPaths, candidate: str, input_file: Path, *, seed: int = 0
) -> dict[str, Any]:
    """`factory explain local --candidate <digest> --input <file>`: local explanations of the records in
    the file, returned to the caller and not stored. The output names each record by the digest of its
    validated request; the payload is not copied (unit names, references, contributions, predictions).

    Refused (`ExplainCommandError`): a malformed digest, an input `read_explain_input` refuses, records
    the candidate's input checks reject (positions and codes only), a candidate that is not intact, a
    case without units."""
    from mlops_factory.explain.report import explain_local
    from mlops_factory.explain.scoring import BudgetExceeded, ExplanationError, LocalBudget
    from mlops_factory.explain.units import UnitError
    from mlops_factory.interfaces.predictor import InvalidInput, PredictorLoadError

    _require_digest(candidate)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ExplainCommandError("usage", "seed must be a non-negative integer")
    budget = LocalBudget()
    records = read_explain_input(Path(input_file), max_records=budget.max_records, paths=paths)
    try:
        out = explain_local(paths, candidate, records, seed=seed, budget=budget)
    except PredictorLoadError as exc:
        raise ExplainCommandError("candidate_refused", str(exc)) from exc
    except BudgetExceeded as exc:
        raise ExplainCommandError("budget_exceeded", str(exc)) from exc
    except InvalidInput as exc:
        raise ExplainCommandError("invalid_input", input_rejections(exc)) from exc
    except (ExplanationError, UnitError) as exc:
        raise ExplainCommandError("explanation_refused", str(exc)) from exc
    return {
        "candidate": candidate,
        "stored": False,
        "basis": EXPLANATION_BASIS,
        "explanations": [e.model_dump(mode="json") for e in out],
    }
