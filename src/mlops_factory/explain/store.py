"""Content-addressed explanation reports and their attachment to a frozen candidate (E01).

    .factory/reports/explanations/<case>/<hex>.json   canonical JSON of the report, sha256 == <hex>

A file is created once (`lineage.docs.write_once`: hard link of a temporary file, then read-only) and
never rewritten; storing the same report again is a no-op, a different content under the same name is
refused. Loading re-hashes the file.

Attaching (`attach_report`) checks that the candidate the report names is intact (R02 `require_intact`:
manifest, bundle members, artifact files), that the report describes it (case, model id) and that every
reference the report makes is the one the trusted side computes now (`verify_references`): the
candidate's split manifest and data contract, the case's evaluation contract, the dev file digest (bytes
re-hashed), the unit set, its digest and reference values, the sampled rows (count, row-id digest,
positives/negatives, and the sample check that follows from them and the evaluation contract's
`min_samples`), the metric, and the current explainer digest. Only then is the report stored. The other
checks need the explanation to be recomputed: `explain.report.reproduces(paths, report)` rebuilds the
report from the parameters it records and compares digests.
The candidate document and its bundle are not touched, so the candidate digest does not change; the
report refers to the candidate, never the other way round.

The report is also put into the lineage document store (`.factory/lineage/docs/`, `attach_evidence`)
when its schema is resolvable there (`contracts.registry.model_for`, a lazy entry since the E01
integration); otherwise a document of an unknown schema would make every later `DocStore.iter()` fail,
so it is not written (`Attachment.lineage_doc` says which).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mlops_factory.canonical import CanonicalError, canonical_bytes, digest_bytes, is_digest, loads_strict
from mlops_factory.contracts import registry
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.explain.checks import sample_check
from mlops_factory.explain.contracts import ExplanationReport
from mlops_factory.explain.data import SAMPLE_SIZES, rows_digest, sample_indices
from mlops_factory.explain.registry import spec_for
from mlops_factory.explain.scoring import ExplanationError
from mlops_factory.explain.source import explainer_digest
from mlops_factory.explain.specs import group_counts
from mlops_factory.explain.units import units_digest
from mlops_factory.lineage.docs import LineageError, write_once
from mlops_factory.lineage.freeze import attach_evidence, require_intact
from mlops_factory.paths import FactoryPaths


class ReportStoreError(ExplanationError):
    """A report is missing, unreadable, refers to a broken candidate, or no longer matches its digest."""


def reports_dir(paths: FactoryPaths) -> Path:
    return paths.reports / "explanations"


def report_path(paths: FactoryPaths, case: str, digest: str) -> Path:
    if not is_digest(digest):
        raise ReportStoreError(f"not a digest: {digest!r}")
    return reports_dir(paths) / case / f"{digest.removeprefix('sha256:')}.json"


def report_bytes(report: ExplanationReport) -> bytes:
    return canonical_bytes(report.model_dump(mode="python", by_alias=True))


def save_report(paths: FactoryPaths, report: ExplanationReport) -> tuple[str, bool]:
    """Store the report once. Returns (digest, created); the same content again gives created=False."""
    digest = report.content_digest()
    data = report_bytes(report)
    if digest_bytes(data) != digest:  # pragma: no cover - canonical JSON is the digest's definition
        raise ReportStoreError("report bytes do not match the report digest")
    try:
        created = write_once(report_path(paths, report.case, digest), data)
    except LineageError as exc:
        raise ReportStoreError(str(exc)) from exc
    return digest, created


def _read(path: Path, digest: str) -> ExplanationReport:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ReportStoreError(f"explanation report {digest} cannot be read: {exc}") from exc
    if digest_bytes(data) != digest:
        raise ReportStoreError(f"explanation report {digest} does not match its content")
    try:
        report = ExplanationReport.model_validate(loads_strict(data.decode("utf-8")))
    except (CanonicalError, ValueError) as exc:
        raise ReportStoreError(f"explanation report {digest} is unreadable: {exc}") from exc
    if report.content_digest() != digest:
        raise ReportStoreError(f"explanation report {digest} parses to another digest")
    return report


def load_report(paths: FactoryPaths, digest: str) -> ExplanationReport:
    if not is_digest(digest):
        raise ReportStoreError(f"not a digest: {digest!r}")
    base = reports_dir(paths)
    name = f"{digest.removeprefix('sha256:')}.json"
    if base.is_dir():
        for case_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            if (case_dir / name).is_file():
                return _read(case_dir / name, digest)
    raise ReportStoreError(f"explanation report {digest} is not stored")


def reports_for(paths: FactoryPaths, candidate: str) -> list[str]:
    """Digests of the stored reports that explain `candidate` (each file re-hashed)."""
    base = reports_dir(paths)
    out: list[str] = []
    if not base.is_dir():
        return out
    for case_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for p in sorted(case_dir.glob("*.json")):
            digest = "sha256:" + p.stem
            if is_digest(digest) and _read(p, digest).candidate == candidate:
                out.append(digest)
    return out


@dataclass(frozen=True)
class Attachment:
    report: str
    candidate: str
    path: Path
    created: bool
    """False when the identical report was already stored (re-running is idempotent)."""
    lineage_doc: bool
    """True when the report was also put into the lineage document store (`attach_evidence`)."""


def lineage_registered() -> bool:
    return registry.model_for("factory.explanation.report/v1") is ExplanationReport


def reference_problems(
    paths: FactoryPaths, report: ExplanationReport, manifest: CandidateManifest
) -> list[str]:
    """Differences between what the report says it explained and what the trusted side finds now."""
    problems: list[str] = []

    def same(what: str, got: object, want: object) -> None:
        if got != want:
            problems.append(f"{what}: report has {got!r}, expected {want!r}")

    same("split_manifest", report.split_manifest, manifest.split_manifest)
    same("data_contract", report.data_contract, manifest.contracts.get("data"))
    same("explainer", report.explainer, explainer_digest())
    try:
        spec = spec_for(report.case)
        ctx = spec.context(paths, manifest)  # re-reads and re-hashes the dev split, checks the contracts
    except ExplanationError as exc:
        problems.append(f"inputs cannot be rebuilt: {exc}")
        return problems
    same("evaluation_contract", report.evaluation_contract, ctx.contracts.evaluation_digest)
    same("sample.file", report.sample.file, ctx.dev_file)
    same("unit_set", report.unit_set, ctx.units.name)
    same("units", report.units, units_digest(ctx.units))
    same("unit_references", report.unit_references, list(ctx.units.references()))
    same("metric", (report.metric.name, report.metric.params), (ctx.metric, ctx.metric_params))
    same("sample.available_rows", report.sample.available_rows, len(ctx.requests))
    rows = sample_indices(len(ctx.requests), SAMPLE_SIZES[report.profile], report.seed)
    same("sample.rows", report.sample.rows, len(rows))
    same("sample.row_ids", report.sample.row_ids, rows_digest([ctx.row_ids[int(i)] for i in rows]))
    positives, negatives = spec.label_counts(ctx.y_true[rows])
    same("sample.positives", report.sample.positives, positives)
    same("sample.negatives", report.sample.negatives, negatives)
    # the sample check depends only on these counts and the evaluation contract: recompute it
    subjects, time_blocks = group_counts(ctx, rows)
    expected = sample_check(
        len(rows),
        positives=positives,
        negatives=negatives,
        min_samples=ctx.contracts.evaluation.min_samples,
        subjects=subjects,
        time_blocks=time_blocks,
    )
    same("checks.sample", next((c for c in report.checks if c.name == "sample"), None), expected)
    return problems


def verify_references(paths: FactoryPaths, report: ExplanationReport) -> CandidateManifest:
    """The intact candidate a report explains, after checking every reference (else `ReportStoreError`)."""
    try:
        manifest = require_intact(paths, report.candidate)
    except LineageError as exc:
        raise ReportStoreError(f"cannot attach to {report.candidate}: {exc}") from exc
    if manifest.case != report.case or manifest.model_id != report.model_id:
        raise ReportStoreError(
            f"the report describes {report.case}/{report.model_id}, the candidate is "
            f"{manifest.case}/{manifest.model_id}"
        )
    problems = reference_problems(paths, report, manifest)
    if problems:
        raise ReportStoreError("report references do not match the candidate: " + "; ".join(problems))
    return manifest


def attach_report(paths: FactoryPaths, report: ExplanationReport) -> Attachment:
    verify_references(paths, report)
    digest, created = save_report(paths, report)
    lineage_doc = False
    if lineage_registered():
        try:
            attach_evidence(paths, report)
        except LineageError as exc:
            raise ReportStoreError(f"lineage store refused the report: {exc}") from exc
        lineage_doc = True
    return Attachment(
        report=digest,
        candidate=report.candidate,
        path=report_path(paths, report.case, digest),
        created=created,
        lineage_doc=lineage_doc,
    )
