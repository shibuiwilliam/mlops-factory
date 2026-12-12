"""Acceptance evaluation of a frozen candidate on the trusted side (G02, ADR-0024).

    submit(paths, candidate, request_id=..., baseline=None)   -> Admission   (intake ledger)
    evaluate(paths, intake_id)                                -> AcceptanceResult
    run_acceptance(paths, candidate, request_id=..., ...)     -> submit + evaluate (resend-safe)
    evidence_problems(paths, report_digest)                   -> [] when the report is current evidence
    repin_evaluator(paths, holdout=..., request=..., context=...)  the evaluation_owner's re-pin
    judge(evaluation, y_true=..., candidate=..., ...)         -> (GateResult, slice results)

Admission (`submit`) checks, before any slot is consumed: the request id is an Identifier; the
candidate (and baseline) bundles re-hash (R02 `require_intact`); the code they execute is the code
their source snapshots recorded (`candidate_code_problems`); the candidate was frozen under the
current business/data/experiment contracts; the acceptance file is the one listed in the
candidate's (and the baseline's) split manifest; then it exports the evaluator bundle and lets the
intake ledger apply the evaluator pin and the one-evaluation / 2-per-request / 10-per-holdout rules.
A holdout pinned to an earlier evaluator version (`bundle.LAYOUT_V1`) is refused before any slot is
used (`evaluator_changed`, the detail naming both versions and the re-pin): this evaluator never
evaluates under another version's pin; the evaluation_owner re-pins the holdout (`repin_evaluator`)
after the independent check (`recheck`).

Evaluation (`evaluate`) takes the run lease, then re-checks against what was recorded at admission:
the live evaluator source and the holdout's pin (X19), the loaded evaluator code itself
(`bundle.loaded_code_problems`, no monkeypatch), every protected contract digest, the candidate
and baseline bundles and code, the candidate loading path (`serving/loader.py`,
`interfaces/predictor.py`: recorded at admission since evaluator version 2, which no longer hashes
them; a report is not current evidence after they change) and the acceptance file. Then, on the trusted side:

1. the acceptance file is read once; its digest is checked on those bytes, and inputs and labels
   are parsed from the same bytes. The case's history files (G04: the split files a request's
   history comes from, e.g. fraud's train/dev transactions and label events) are read once as
   well and must have the digests the candidate's (and the baseline's) split manifest lists;
2. the requests (built by the trusted adapter: no row id, no label of the predicted row) are passed
   to the candidate's Predictor, loaded through `serving.loader.load_predictor`, in batches of
   `info.max_batch` (copies of the records); a batch never holds a row together with a later row
   whose request carries its label or target (`AcceptanceInputs.latest_revealed`); the loaded case
   code is checked again;
   every request is compared (`_request_digest`) with the one built before any candidate code ran
   (load included): a request changed while a candidate ran is refused as `evaluator_changed`;
3. every batch is copied into plain builtin values as soon as `predict` returns (`plain_outputs`;
   only these copies are used) and must have exactly one output per row matching the frozen output
   schema (including `list[str]` / `list[float]` fields); any shortfall is a refusal, never a
   partial metric;
4. after the models ran: the bundles, the acceptance and history files on disk and the loaded code
   are checked again (anything changed while a candidate ran is refused); the predictions are
   stored content-addressed under `.factory/operator/evaluations/<case>/predictions/` (`saved`) and
   read back: the metrics are computed from the stored values (evaluator version 2), which must
   equal what the models returned (otherwise `saved.SavedPredictionsError`: a storage failure, left
   `running` and recoverable like a disk error, never a report);
5. only then are the labels decoded and joined by row id; slice masks come from the inputs (vision:
   from the labels, after scoring);
6. the G01 gate (`judge`) recomputes the metrics from the saved predictions, with each model's
   frozen parameters (`inference_config`, e.g. the threshold) as `candidate_params` /
   `baseline_params` (ADR-0022) and the CI clusters/blocks and day ids the adapter derives from the
   evaluation contract;
7. the report is written to the operator area (`.factory/operator/evaluations/<case>/reports/`),
   the intake ledger records its digest (`complete`), and only then is it published: saved with
   `interfaces.evaluation.save_report` (the canonical store G03 reads) and attached to the lineage
   store (`attach_evidence`). A resend publishes a completed report that is not yet published.

`evaluator_root` and `_loader` are test hooks. Their use is recorded in the intake and in the
report (`test_hook:`), and `evidence_problems` never counts such a report as current evidence.

Failures of the candidate (load error, exception, rejected rows, missing rows, schema mismatch) and
changed inputs make the evaluation final as `refused`. Any other exception (a crash of the
evaluator, disk, ledger) leaves it `running` and releases the lease; a process that dies keeps
its lease until another caller takes it over. Running it again is a recovery on the same intake
row, not a new query, and yields the same report (fixed seed, `created_at` = admission time).
Crash points (`FACTORY_CRASH_AT`): `acceptance_before_complete`, `acceptance_before_publish`.

Nothing here prints; refusal details carry counts, schema names and digests, never rows or labels.
"""

from __future__ import annotations

import hashlib
import math
import sys
import time
import types
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.canonical import (
    CanonicalError,
    canonical_bytes,
    digest_bytes,
    digest_file,
    is_digest,
    loads_strict,
)
from mlops_factory.contracts.base import FactoryModel
from mlops_factory.contracts.contracts import DataContract, EvaluationContract
from mlops_factory.contracts.manifests import (
    CandidateManifest,
    DataManifest,
    EvaluationReport,
    FileEntry,
    MetricResult,
    SliceResult,
)
from mlops_factory.contracts.registry import DocumentError, load_document
from mlops_factory.control.crash import crash_point
from mlops_factory.control.ledger import Ledger, LedgerError
from mlops_factory.evaluation import bundle as eb
from mlops_factory.evaluation import saved as sv
from mlops_factory.evaluation.case_adapters import ADAPTERS, adapter_for
from mlops_factory.evaluation.cases import (
    AcceptanceDataError,
    AcceptanceInputs,
    CaseAdapter,
    CaseNotSupported,
    CoverageError,
    OutputSchemaError,
    check_outputs,
    output_fields,
    plain_outputs,
)
from mlops_factory.evaluation.gate import GateError, GateInputs, evaluate_gate, slice_metric_for, truth_for
from mlops_factory.evaluation.intake import (
    Admission,
    EvaluationInProgress,
    EvaluationRefused,
    Intake,
    IntakeRecord,
    LeaseLost,
    Pin,
    holdout_identity,
    valid_request_id,
)
from mlops_factory.evaluation.metrics import METRICS, MetricParamError
from mlops_factory.evaluation.report import HoldoutUse, Isolation, build_report, development_view
from mlops_factory.interfaces.evaluation import GateResult, ReportStoreError, load_report, save_report
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorLoadError
from mlops_factory.lineage.docs import DocStore, LineageError, ManifestIndex, write_once
from mlops_factory.lineage.freeze import (
    attach_evidence,
    bundle_members,
    bundle_object_digest,
    load_candidate,
    require_intact,
)
from mlops_factory.objects import ObjectError, object_dir, verify
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import OperationRequest, PolicyContext, decide
from mlops_factory.serving.loader import LoadedCandidate, check_predictor, load_predictor

# the saved-prediction store moved to `saved` (V11); these names stay importable from here
predictions_path = sv.predictions_path
store_predictions = sv.store_predictions
read_predictions = sv.read_predictions

PROTECTED_CONTRACTS: tuple[str, ...] = ("business", "data", "experiment", "evaluation")
CANDIDATE_CONTRACTS: tuple[str, ...] = ("business", "data", "experiment")
ISOLATION: Isolation = "native_logical"
SEED = 0
MAX_DETAIL = 400
SOURCE_PREFIX = "src/mlops_factory/"  # where the package lives in a project's source snapshot
CRASH_BEFORE_COMPLETE = "acceptance_before_complete"
CRASH_BEFORE_PUBLISH = "acceptance_before_publish"
PREDICTOR_METHODS = ("predict", "validate", "warmup", "info")
HEARTBEAT_SECONDS = 1.0  # lease renewal interval when the reveal rule forces small batches
Loader = Callable[[FactoryPaths, str], LoadedCandidate]


@dataclass(frozen=True)
class AcceptanceResult:
    intake_id: str
    report_digest: str
    report: EvaluationReport
    resent: bool  # True: an existing report was returned (no new query, no candidate run)
    attempts: int
    holdout_seq: int

    def development_view(self, evidence_problems: Sequence[str] = ()) -> dict[str, Any]:
        return development_view(
            self.report, report_digest=self.report_digest, evidence_problems=evidence_problems
        )


@dataclass(frozen=True)
class _Prepared:
    adapter: CaseAdapter
    manifest: CandidateManifest
    baseline: CandidateManifest | None
    evaluation: EvaluationContract
    data: DataContract


@dataclass(frozen=True)
class _Hooks:
    """Test hooks used for one evaluation; non-default ones never yield current evidence."""

    loader: Loader
    loader_default: bool
    evaluator_root: Path | None
    evaluator_root_default: bool

    @staticmethod
    def of(evaluator_root: Path | None, loader: Loader | None) -> _Hooks:
        return _Hooks(
            loader=loader or load_predictor,
            loader_default=loader is None,
            evaluator_root=evaluator_root,
            evaluator_root_default=eb.is_default_root(evaluator_root),
        )

    def notes(self) -> list[str]:
        flags = (("loader", self.loader_default), ("evaluator source", self.evaluator_root_default))
        used = [name for name, default in flags if not default]
        if not used:
            return []
        return [
            f"test_hook: evaluated with a non-default {' and '.join(used)}; this report is never "
            "current acceptance evidence"
        ]


def _short(exc: BaseException | str) -> str:
    text = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    return text if len(text) <= MAX_DETAIL else text[:MAX_DETAIL] + "…"


# ----------------------------------------------------------------------------- contracts & inputs


def contract_path(paths: FactoryPaths, case: str, kind: str) -> Path:
    return paths.root / "contracts" / "cases" / case / f"{kind}.yaml"


def _contract[T: FactoryModel](paths: FactoryPaths, case: str, kind: str, model: type[T]) -> T:
    try:
        doc = load_document(contract_path(paths, case, kind), expect=model)
    except (OSError, DocumentError) as exc:
        raise EvaluationRefused("contract_unreadable", f"{kind} contract of {case}: {_short(exc)}") from exc
    assert isinstance(doc, model)
    return doc


def evaluation_contract(paths: FactoryPaths, case: str) -> EvaluationContract:
    return _contract(paths, case, "evaluation", EvaluationContract)


def protected_digests(paths: FactoryPaths, case: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for kind in PROTECTED_CONTRACTS:
        try:
            out[kind] = load_document(contract_path(paths, case, kind)).content_digest()
        except (OSError, DocumentError) as exc:
            raise EvaluationRefused(
                "contract_unreadable", f"{kind} contract of {case}: {_short(exc)}"
            ) from exc
    return out


def _intact(paths: FactoryPaths, digest: str, *, reason: str) -> CandidateManifest:
    if not is_digest(digest):
        raise EvaluationRefused("not_a_digest", f"{digest!r} is not a candidate digest (sha256:<64 hex>)")
    try:
        return require_intact(paths, digest)
    except (LineageError, OSError, ValueError) as exc:
        raise EvaluationRefused(reason, f"{digest}: {_short(exc)}") from exc


def _split_manifest(paths: FactoryPaths, digest: str) -> DataManifest | None:
    """The split manifest by digest: the lineage store (freeze stores it), else the manifests dir."""
    try:
        found = DocStore.for_paths(paths).find(digest)
    except LineageError:
        found = None
    if isinstance(found, DataManifest):
        return found
    return ManifestIndex.load(paths).get(digest)


def _bundle_unchanged(paths: FactoryPaths, digest: str, object_digest: str) -> bool:
    """Re-hash a bundle after the models ran (members and candidate document; cheap)."""
    try:
        man = load_candidate(paths, digest)
        members = verify(paths.objects, object_digest)
    except (LineageError, ObjectError, OSError, ValueError):
        return False
    return bundle_object_digest(man) == object_digest and members == bundle_members(man)


def _acceptance_entry(paths: FactoryPaths, man: CandidateManifest, adapter: CaseAdapter) -> FileEntry:
    """The acceptance file as listed in the split manifest the model was trained with."""
    split = _split_manifest(paths, man.split_manifest)
    if split is None:
        raise EvaluationRefused("holdout_mismatch", f"split manifest {man.split_manifest} is not recorded")
    rel = adapter.acceptance_file(paths).relative_to(paths.factory).as_posix()
    entry = next((f for f in split.files if f.path == rel), None)
    if entry is None:
        raise EvaluationRefused("holdout_mismatch", f"split manifest {man.split_manifest} lists no {rel}")
    return entry


def _acceptance_digest(paths: FactoryPaths, adapter: CaseAdapter) -> str | None:
    p = adapter.acceptance_file(paths)
    return digest_file(p) if p.is_file() and not p.is_symlink() else None


def _read_rows(paths: FactoryPaths, adapter: CaseAdapter, expected: str) -> bytes:
    """The acceptance bytes, read once, refused unless they have the admitted digest."""
    try:
        rows = adapter.read_rows(paths)
    except AcceptanceDataError as exc:
        raise EvaluationRefused("holdout_changed", str(exc)) from exc
    if digest_bytes(rows) != expected:
        raise EvaluationRefused("holdout_changed", "the acceptance rows differ from the admitted ones")
    return rows


def _history_entries(
    paths: FactoryPaths, man: CandidateManifest, adapter: CaseAdapter, base: CandidateManifest | None = None
) -> dict[str, FileEntry]:
    """The case's history files as listed in the model's split manifest; a baseline must have been
    trained with the same files (else the requests would mix two data versions)."""
    files = adapter.history_files(paths)
    if not files:
        return {}
    split = _split_manifest(paths, man.split_manifest)
    if split is None:
        raise EvaluationRefused("holdout_mismatch", f"split manifest {man.split_manifest} is not recorded")
    listed = {f.path: f for f in split.files}
    out: dict[str, FileEntry] = {}
    for p in files:
        rel = p.relative_to(paths.factory).as_posix()
        if rel not in listed:
            raise EvaluationRefused("holdout_mismatch", f"split manifest {man.split_manifest} lists no {rel}")
        out[rel] = listed[rel]
    if base is not None:
        theirs = _history_entries(paths, base, adapter)
        if {k: v.digest for k, v in theirs.items()} != {k: v.digest for k, v in out.items()}:
            raise EvaluationRefused("holdout_mismatch", "the baseline was trained with other history files")
    return out


def _history_on_disk(paths: FactoryPaths, entries: Mapping[str, FileEntry]) -> list[str]:
    """History files whose bytes on disk are not the listed ones."""
    changed = []
    for rel, entry in entries.items():
        p = paths.factory / rel
        if p.is_symlink() or not p.is_file() or digest_file(p) != entry.digest:
            changed.append(rel)
    return changed


def _read_history(paths: FactoryPaths, entries: Mapping[str, FileEntry]) -> dict[str, bytes]:
    """Each history file read once; refused unless it has the listed digest."""
    out: dict[str, bytes] = {}
    for rel, entry in entries.items():
        p = paths.factory / rel
        try:
            data = b"" if p.is_symlink() else p.read_bytes()
        except OSError:
            data = b""
        if digest_bytes(data) != entry.digest:
            raise EvaluationRefused("holdout_changed", f"history file {rel} differs from the split manifest")
        out[rel] = data
    return out


# ----------------------------------------------------------------------------- code integrity


def _snapshot_files(paths: FactoryPaths, man: CandidateManifest) -> dict[str, str]:
    p = object_dir(paths.objects, bundle_object_digest(man)) / "source" / "snapshot.json"
    data = p.read_bytes()
    if digest_bytes(data) != man.source_snapshot:
        raise LineageError("the bundle's source snapshot does not match the candidate")
    doc = loads_strict(data.decode("utf-8"))
    files = doc.get("files") if isinstance(doc, dict) else None
    if not isinstance(files, list):
        raise LineageError("the bundle's source snapshot lists no files")
    return {str(f.get("path")): str(f.get("sha256")) for f in files if isinstance(f, Mapping)}


def candidate_code_problems(paths: FactoryPaths, man: CandidateManifest) -> list[str]:
    """Differences between the code a candidate executes here and what its source snapshot recorded.

    The case package (`cases/<case>/**/*.py`) must be exactly the snapshot's. The loading path
    (`serving/loader.py`, `interfaces/predictor.py`) and `interfaces/cases.py` must match when the
    snapshot lists them (a project snapshot always does). Since evaluator version 2 the loading path
    is not in the evaluator digest: this check (and the runtime check of the loaded modules) is what
    pins it, per candidate."""
    try:
        snap = _snapshot_files(paths, man)
    except (OSError, LineageError, CanonicalError, ValueError) as exc:
        return [f"the candidate's source snapshot is unreadable: {_short(exc)}"]
    root = eb.package_root()
    case_dir = root / "cases" / man.case
    live = {
        f"cases/{man.case}/{p.relative_to(case_dir).as_posix()}": digest_file(p)
        for p in sorted(case_dir.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    prefix = f"{SOURCE_PREFIX}cases/{man.case}/"
    recorded = {
        k.removeprefix(SOURCE_PREFIX): v
        for k, v in snap.items()
        if k.startswith(prefix) and k.endswith(".py")
    }
    problems: list[str] = []
    if not recorded:
        problems.append(f"the source snapshot records no code for case {man.case}")
    changed = sorted(n for n in live.keys() | recorded.keys() if live.get(n) != recorded.get(n))
    if changed:
        problems.append(f"case code differs from the frozen snapshot: {changed[:8]}")
    for rel in (*eb.LOADING_MEMBERS, eb.CASE_INTERFACE_MEMBER):
        key = SOURCE_PREFIX + rel
        if key in snap and snap[key] != digest_file(root / rel):
            problems.append(f"{rel} differs from the frozen snapshot")
    return problems


def _loading_digests() -> dict[str, str]:
    """{member: digest} of the running candidate loading path, recorded at admission (version 2)."""
    return {rel: digest_file(p) for rel, p in eb.loading_files(None).items()}


def _loading_changed(rec: IntakeRecord) -> list[str]:
    """Loading-path files that differ from the ones recorded at admission (none recorded: version 1)."""
    recorded = rec.inputs.get("loading")
    if not isinstance(recorded, Mapping):
        return []
    live = _loading_digests()
    return sorted(n for n in live.keys() | recorded.keys() if live.get(n) != recorded.get(n))


def _require_candidate_code(paths: FactoryPaths, man: CandidateManifest, role: str) -> None:
    problems = candidate_code_problems(paths, man)
    if problems:
        reason = "candidate_code_changed" if role == "candidate" else "baseline_code_changed"
        raise EvaluationRefused(reason, f"{role}: " + "; ".join(problems))


def _evaluator_runtime_problems() -> list[str]:
    """The loaded evaluator is the hashed code: modules, the metric registry and the adapters. The
    candidate loading path (not hashed since version 2, checked per candidate snapshot) gets the same
    loaded-code checks."""
    modules = {**eb.evaluator_modules(), **eb.loading_modules()}
    problems = eb.loaded_code_problems(modules, expected_files=modules)
    metrics_mod = sys.modules.get("mlops_factory.evaluation.metrics")
    metrics_file = eb._real(metrics_mod.__file__) if metrics_mod and metrics_mod.__file__ else ""
    for name, m in METRICS.items():
        fn = m.fn
        if (
            not isinstance(fn, types.FunctionType)
            or eb._real(fn.__code__.co_filename) != metrics_file
            or getattr(metrics_mod, fn.__name__, None) is not fn
        ):
            problems.append(f"metric {name} is not computed by the hashed metrics module")
    problems += eb.namespace_problems(modules)  # constants, tables and class dictionaries too
    for case, adapter in ADAPTERS.items():
        # every class the adapter inherits from is a top-level class of a hashed module (whose
        # dictionary `namespace_problems` compared with its source)
        foreign = [
            c
            for c in type(adapter).__mro__[:-1]
            if c.__module__ not in modules or vars(sys.modules[c.__module__]).get(c.__qualname__) is not c
        ]
        if foreign or vars(adapter):
            problems.append(f"the {case} acceptance adapter is not the hashed one")
    return problems


def _require_evaluator_runtime() -> None:
    problems = _evaluator_runtime_problems()
    if problems:
        raise EvaluationRefused("evaluator_changed", "runtime: " + "; ".join(problems[:6]))


def _require_case_runtime(case: str, predictor: object | None = None) -> None:
    """The loaded case package is the code in its (snapshot-checked) files; with the default loader,
    the predictor is an instance of one of its classes without per-instance method overrides."""
    pkg = f"mlops_factory.cases.{case}"
    names = [n for n in list(sys.modules) if n == pkg or n.startswith(pkg + ".")]
    case_dir = eb._real(eb.package_root() / "cases" / case)
    problems = [
        f"{n} runs from outside the case package"
        for n in names
        if not eb._real(getattr(sys.modules[n], "__file__", "") or "").startswith(case_dir + "/")
    ]
    problems += eb.loaded_code_problems(names)
    if predictor is not None:
        module = type(predictor).__module__
        if module != pkg and not module.startswith(pkg + "."):
            problems.append(f"the predictor is a {type(predictor).__name__} from outside the case package")
        overrides = sorted(set(getattr(predictor, "__dict__", {})) & set(PREDICTOR_METHODS))
        if overrides:
            problems.append(f"the predictor overrides {overrides} per instance")
    if problems:
        raise EvaluationRefused("candidate_code_changed", "runtime: " + "; ".join(problems[:6]))


# ----------------------------------------------------------------------------- stores


def pending_report_path(paths: FactoryPaths, case: str, digest: str) -> Path:
    """The operator-area copy of a report, written before the ledger records it."""
    if not is_digest(digest):
        raise ValueError(f"not a digest: {digest!r}")
    return paths.operator / "evaluations" / case / "reports" / f"{digest.removeprefix('sha256:')}.json"


def _report_bytes(report: EvaluationReport) -> bytes:
    return canonical_bytes(report.model_dump(mode="python", by_alias=True))


def _store_pending(paths: FactoryPaths, case: str, report: EvaluationReport) -> str:
    digest = report.content_digest()
    write_once(pending_report_path(paths, case, digest), _report_bytes(report))
    return digest


def _pending(paths: FactoryPaths, case: str, digest: str) -> EvaluationReport | None:
    p = pending_report_path(paths, case, digest)
    try:
        data = p.read_bytes()
        report = EvaluationReport.model_validate(loads_strict(data.decode("utf-8")))
    except (OSError, ValueError, CanonicalError):
        return None
    return report if digest_bytes(data) == digest and report.content_digest() == digest else None


def _publish(paths: FactoryPaths, report: EvaluationReport) -> str:
    """The canonical report store (read by G03), then the lineage store; both idempotent."""
    digest = save_report(paths, report)
    if DocStore.for_paths(paths).find(digest) is None:
        attach_evidence(paths, report)
    return digest


# ----------------------------------------------------------------------------- admission


def _refuse_admission(led: Ledger, candidate: str, exc: EvaluationRefused, actor: str) -> EvaluationRefused:
    led.record("evaluation", candidate, "admission_refused", actor, reason=exc.reason)
    exc.audited = True
    return exc


def submit(
    paths: FactoryPaths,
    candidate: str,
    *,
    request_id: str,
    baseline: str | None = None,
    evaluator_root: Path | None = None,
    actor: str = "agent",
) -> Admission:
    """Admit one logical evaluation of `candidate` (against `baseline`, None = initial baseline)."""
    with Ledger(paths.control_db) as led:
        try:
            return _submit(paths, led, candidate, request_id, baseline, evaluator_root, actor)
        except EvaluationRefused as exc:
            if exc.audited:
                raise  # the intake ledger audited it in the same transaction
            raise _refuse_admission(led, candidate, exc, actor) from None


def _submit(
    paths: FactoryPaths,
    led: Ledger,
    candidate: str,
    request_id: str,
    baseline: str | None,
    evaluator_root: Path | None,
    actor: str,
) -> Admission:
    if not valid_request_id(request_id):
        raise EvaluationRefused(
            "invalid_request_id", "a request id is lower case [a-z0-9][a-z0-9_.:-]* (at most 128)"
        )
    man = _intact(paths, candidate, reason="candidate_unverified")
    try:
        adapter = adapter_for(man.case)
    except CaseNotSupported as exc:
        raise EvaluationRefused("case_not_supported", str(exc)) from exc
    evaluation = evaluation_contract(paths, man.case)
    contract_digest = evaluation.content_digest()
    intake = Intake(led)
    resent = intake.resend(candidate, contract_digest, baseline, actor=actor)
    if resent is not None:
        return resent  # the same logical evaluation: no new query, whatever its state
    _require_evaluator_runtime()
    _require_case_runtime(man.case)
    protected = protected_digests(paths, man.case)
    frozen: dict[str, str] = {str(k): v for k, v in man.contracts.items()}
    changed = sorted(k for k in CANDIDATE_CONTRACTS if frozen.get(k) != protected[k])
    if changed:
        raise EvaluationRefused(
            "contract_mismatch", f"candidate was frozen under other {changed} contracts than the current ones"
        )
    _require_candidate_code(paths, man, "candidate")
    base_man: CandidateManifest | None = None
    if baseline is not None:
        if baseline == candidate:
            raise EvaluationRefused("baseline_invalid", "a candidate cannot be its own baseline")
        base_man = _intact(paths, baseline, reason="baseline_unverified")
        if base_man.case != man.case:
            raise EvaluationRefused(
                "baseline_invalid", f"baseline is for case {base_man.case}, not {man.case}"
            )
        _require_candidate_code(paths, base_man, "baseline")
    entry = _acceptance_entry(paths, man, adapter)
    try:
        rows_bytes = adapter.read_rows(paths)
    except AcceptanceDataError as exc:
        raise EvaluationRefused("holdout_mismatch", str(exc)) from exc
    if digest_bytes(rows_bytes) != entry.digest:
        raise EvaluationRefused(
            "holdout_mismatch",
            "the acceptance rows on disk are not the ones of the candidate's split manifest",
        )
    base_object = None
    if base_man is not None:
        if _acceptance_entry(paths, base_man, adapter).digest != entry.digest:
            raise EvaluationRefused(
                "holdout_mismatch", "the baseline was trained with another acceptance split"
            )
        base_object = bundle_object_digest(base_man)
    changed_history = _history_on_disk(paths, _history_entries(paths, man, adapter, base_man))
    if changed_history:
        raise EvaluationRefused(
            "holdout_mismatch", f"history files differ from the candidate's split manifest: {changed_history}"
        )
    try:
        rows = adapter.row_ids(rows_bytes)
    except AcceptanceDataError as exc:
        raise EvaluationRefused("acceptance_data", str(exc)) from exc
    if not rows:  # refused before a holdout slot is used (review of U07)
        raise EvaluationRefused("acceptance_data", "the acceptance split has no evaluable rows")
    holdout = holdout_identity(man.case, rows)
    try:
        evaluator = eb.export_bundle(paths, evaluator_root)
    except eb.EvaluatorBundleError as exc:
        raise EvaluationRefused("evaluator_bundle", _short(exc)) from exc
    refusal = pin_version_refusal(paths, intake, holdout, evaluator)
    if refusal is not None:
        raise refusal  # before `admit`: no holdout or request slot is used
    inputs = {
        "candidate_object": bundle_object_digest(man),
        "baseline_object": base_object,
        "split_manifest": man.split_manifest,
        "acceptance_file": entry.digest,
        "rows": len(rows),
        "protected": protected,
        "max_per_request": evaluation.max_candidates_per_request,
        "max_per_holdout": evaluation.max_candidates_per_holdout,
        "evaluator_root_default": eb.is_default_root(evaluator_root),
        "loading": _loading_digests(),
    }
    return intake.admit(
        candidate=candidate,
        evaluation_contract=contract_digest,
        case=man.case,
        request_id=request_id,
        holdout=holdout,
        baseline=baseline,
        evaluator=evaluator,
        inputs=inputs,
        max_per_request=evaluation.max_candidates_per_request,
        max_per_holdout=evaluation.max_candidates_per_holdout,
        actor=actor,
    )


# ----------------------------------------------------------------------------- evaluation


def evaluate(
    paths: FactoryPaths,
    intake_id: str,
    *,
    candidate: str | None = None,
    evaluator_root: Path | None = None,
    actor: str = "evaluator",
    _loader: Loader | None = None,
) -> AcceptanceResult:
    """Run (or return) the admitted evaluation `intake_id`. `candidate`, when given, must be the
    admitted candidate (a swapped digest is refused without touching the admitted evaluation).
    `evaluator_root` and `_loader` are test hooks (see the module docstring)."""
    hooks = _Hooks.of(evaluator_root, _loader)
    with Ledger(paths.control_db) as led:
        intake = Intake(led)
        rec = intake.get(intake_id)
        if candidate is not None and candidate != rec.candidate:
            intake.note(intake_id, "candidate_mismatch_refused", actor=actor, given=candidate)
            raise EvaluationRefused(
                "candidate_mismatch",
                f"{intake_id} admitted {rec.candidate}; {candidate} is another candidate",
            )
        if rec.state == "completed":
            return _completed(paths, rec, resent=True)
        if rec.state == "refused":
            raise EvaluationRefused(rec.refusal or "refused", str((rec.outcome or {}).get("detail", "")))
        token = uuid.uuid4().hex
        rec = intake.start(intake_id, token=token, actor=actor)  # EvaluationInProgress while held
        try:
            prepared = _prepare(paths, intake, rec, hooks)
            report = _run(paths, rec, prepared, hooks, lambda: intake.renew(intake_id, token=token))
            digest = _store_pending(paths, rec.case, report)
            crash_point(CRASH_BEFORE_COMPLETE)
            rec = intake.complete(
                intake_id,
                token=token,
                report=digest,
                verdict=report.verdict,
                outcome={
                    "verdict": report.verdict,
                    "predictions": report.predictions,
                    "attempt": rec.attempts,
                    "loader_default": hooks.loader_default,
                    "evaluator_root_default": hooks.evaluator_root_default,
                },
                actor=actor,
            )
        except (EvaluationInProgress, LeaseLost):
            raise
        except EvaluationRefused as exc:
            if exc.reason == "evaluator_changed":
                intake.taint(rec.request_id, exc.detail, actor=actor)
            intake.refuse(intake_id, reason=exc.reason, detail=exc.detail, actor=actor, token=token)
            raise
        except BaseException:
            with suppress(Exception):  # a crash of this run: leave it `running`, recoverable now
                intake.release(intake_id, token=token)
            raise
    crash_point(CRASH_BEFORE_PUBLISH)
    _publish_or_refuse(paths, report)
    return AcceptanceResult(
        intake_id=intake_id,
        report_digest=digest,
        report=report,
        resent=False,
        attempts=rec.attempts,
        holdout_seq=rec.holdout_seq,
    )


def _publish_or_refuse(paths: FactoryPaths, report: EvaluationReport) -> None:
    try:
        _publish(paths, report)
    except (LineageError, ReportStoreError, OSError) as exc:
        raise EvaluationRefused(
            "report_unavailable", f"the completed report could not be published: {_short(exc)}"
        ) from exc


def run_acceptance(
    paths: FactoryPaths,
    candidate: str,
    *,
    request_id: str,
    baseline: str | None = None,
    evaluator_root: Path | None = None,
    actor: str = "agent",
    _loader: Loader | None = None,
) -> AcceptanceResult:
    """Admit and evaluate; a resend returns the existing report, a crashed evaluation is recovered."""
    adm = submit(
        paths,
        candidate,
        request_id=request_id,
        baseline=baseline,
        evaluator_root=evaluator_root,
        actor=actor,
    )
    # an existing evaluation that has not completed (e.g. after a crash) is recovered, not re-admitted
    return evaluate(
        paths,
        adm.record.intake_id,
        candidate=candidate,
        evaluator_root=evaluator_root,
        actor=actor,
        _loader=_loader,
    )


def _completed(paths: FactoryPaths, rec: IntakeRecord, *, resent: bool) -> AcceptanceResult:
    assert rec.report is not None
    try:
        report = load_report(paths, rec.report)
    except ReportStoreError as exc:
        pending = _pending(paths, rec.case, rec.report)
        if pending is None:  # neither published nor in the operator area: the evidence is gone
            raise EvaluationRefused("report_unavailable", _short(exc)) from exc
        report = pending
        _publish_or_refuse(paths, report)  # completed but not yet published (crash after commit)
    else:
        if DocStore.for_paths(paths).find(rec.report) is None:
            _publish_or_refuse(paths, report)
    return AcceptanceResult(
        intake_id=rec.intake_id,
        report_digest=rec.report,
        report=report,
        resent=resent,
        attempts=rec.attempts,
        holdout_seq=rec.holdout_seq,
    )


def _prepare(paths: FactoryPaths, intake: Intake, rec: IntakeRecord, hooks: _Hooks) -> _Prepared:
    try:
        eb.require_live(paths, rec.evaluator, hooks.evaluator_root)
    except eb.EvaluatorChanged as exc:
        layout = eb.bundle_layout(paths, rec.evaluator)
        if layout is not None and layout != eb.LAYOUT:
            raise EvaluationRefused(
                "evaluator_changed",
                f"admitted under evaluator version {layout} ({rec.evaluator}); this evaluator is version "
                f"{eb.LAYOUT} ({exc.live}): {REPIN_REQUIRED}",
            ) from exc
        raise EvaluationRefused("evaluator_changed", _short(str(exc))) from exc
    except eb.EvaluatorBundleError as exc:
        raise EvaluationRefused("evaluator_bundle", _short(exc)) from exc
    pin = intake.pin(rec.holdout)
    if pin is None or pin.evaluator != rec.evaluator:
        raise EvaluationRefused(
            "evaluator_changed",
            f"holdout {rec.holdout} is pinned to {pin.evaluator if pin else None}, not {rec.evaluator}",
        )
    _require_evaluator_runtime()
    reg = intake.registration(rec.request_id)
    if reg is not None and reg.state == "tainted":
        raise EvaluationRefused("request_tainted", f"request {rec.request_id}: {reg.detail}")
    protected = protected_digests(paths, rec.case)
    changed = sorted(k for k, v in rec.inputs["protected"].items() if protected.get(k) != v)
    if changed:
        raise EvaluationRefused("contract_changed", f"protected contracts changed since intake: {changed}")
    try:
        adapter = adapter_for(rec.case)
    except CaseNotSupported as exc:  # a record written under an old case id (V16): refused, never half-read
        raise EvaluationRefused("case_not_supported", str(exc)) from exc
    man = _intact(paths, rec.candidate, reason="candidate_changed")
    if bundle_object_digest(man) != rec.inputs["candidate_object"]:
        raise EvaluationRefused("candidate_changed", "the candidate bundle differs from the admitted one")
    _require_candidate_code(paths, man, "candidate")
    loading = _loading_changed(rec)
    if loading:
        raise EvaluationRefused(
            "candidate_code_changed", f"the candidate loading path changed since admission: {loading}"
        )
    base_man = None
    if rec.baseline is not None:
        base_man = _intact(paths, rec.baseline, reason="baseline_changed")
        if bundle_object_digest(base_man) != rec.inputs["baseline_object"]:
            raise EvaluationRefused("baseline_changed", "the baseline bundle differs from the admitted one")
        _require_candidate_code(paths, base_man, "baseline")
    return _Prepared(
        adapter=adapter,
        manifest=man,
        baseline=base_man,
        evaluation=evaluation_contract(paths, rec.case),
        data=_contract(paths, rec.case, "data", DataContract),
    )


def _output_schema(paths: FactoryPaths, man: CandidateManifest) -> dict[str, Any]:
    p = object_dir(paths.objects, bundle_object_digest(man)) / "schema" / "output.json"
    try:
        if digest_file(p) != man.output_schema:
            raise EvaluationRefused(
                "candidate_changed", "the bundle's output schema differs from the candidate"
            )
        doc = loads_strict(p.read_text(encoding="utf-8"))
    except (OSError, CanonicalError, ValueError) as exc:
        raise EvaluationRefused(
            "output_schema", f"the frozen output schema is unreadable: {_short(exc)}"
        ) from exc
    if not isinstance(doc, dict):
        raise EvaluationRefused("output_schema", "the frozen output schema is not an object")
    return doc


def _score(
    paths: FactoryPaths,
    digest: str,
    man: CandidateManifest,
    inputs: AcceptanceInputs,
    adapter: CaseAdapter,
    hooks: _Hooks,
    heartbeat: Callable[[], None],
    role: str,
    expected: Sequence[bytes],
) -> np.ndarray:
    """Run one frozen model on the acceptance inputs. The Predictor never sees row ids or labels.
    `expected`: the digest of every request, taken before any candidate code ran."""
    try:
        loaded = hooks.loader(paths, digest)
        predictor: Predictor = check_predictor(loaded.predictor, man)
    except PredictorLoadError as exc:
        raise EvaluationRefused("predictor_load", f"{role}: {_short(exc)}") from exc
    if loaded.candidate != digest or loaded.manifest.content_digest() != digest:
        raise EvaluationRefused("candidate_changed", f"{role}: the loader returned another candidate")
    _require_case_runtime(man.case, predictor if hooks.loader_default else None)
    schema = _output_schema(paths, man)
    try:
        fields = output_fields(schema)
    except OutputSchemaError as exc:
        raise EvaluationRefused("output_schema", f"{role}: {exc}") from exc
    try:  # read once and validated here: `info` is candidate code and may answer differently
        batch = predictor.info.max_batch
    except Exception as exc:  # a predictor without readable info is not run
        raise EvaluationRefused("predictor_load", f"{role}: predictor info is unreadable") from exc
    if isinstance(batch, bool) or not isinstance(batch, int) or int.__int__(batch) < 1:
        raise EvaluationRefused("predictor_load", f"{role}: max_batch must be a positive integer")
    batch = int.__int__(batch)
    outputs: list[Any] = []
    records = inputs.records
    if len(expected) != len(records):
        raise EvaluationRefused(
            "evaluator_changed", f"{role}: the request count changed during the evaluation"
        )
    last_beat = time.monotonic()
    for start, stop in _batches(len(records), batch, inputs.latest_revealed):
        try:
            chunk = [dict(r) for r in records[start:stop]]
        except Exception as exc:  # it was built before any candidate ran: the builder state changed
            raise EvaluationRefused(
                "evaluator_changed",
                f"runtime: {role}: a request could not be built again ({type(exc).__name__})",
            ) from exc
        if any(_request_digest(r) != expected[start + i] for i, r in enumerate(chunk)):
            raise EvaluationRefused(
                "evaluator_changed",
                f"runtime: {role}: a request differs from the one built before any candidate code ran",
            )
        try:
            out = predictor.predict(chunk)
        except InvalidInput as exc:
            rejected = len({e.get("index") for e in exc.errors})
            raise EvaluationRefused(
                "coverage",
                f"{role} rejected {rejected} of {len(chunk)} acceptance rows of a batch; "
                "unscored rows are never dropped from the evaluation",
            ) from exc
        except Exception as exc:  # any failure of the candidate itself is final, not retried
            raise EvaluationRefused(
                "predictor_error", f"{role} failed on an acceptance batch ({type(exc).__name__})"
            ) from exc
        try:  # frozen now: an output cannot change after `predict` returned it
            frozen = plain_outputs(out)
            check_outputs(frozen, len(chunk), fields)
        except CoverageError as exc:
            raise EvaluationRefused("coverage", f"{role}: {exc}") from exc
        except (OutputSchemaError, ArithmeticError, TypeError, ValueError) as exc:
            detail = (
                exc if isinstance(exc, OutputSchemaError) else f"malformed outputs ({type(exc).__name__})"
            )
            raise EvaluationRefused("output_schema", f"{role}: {detail}") from exc
        outputs.extend(frozen)
        now = time.monotonic()
        if inputs.latest_revealed is None or stop == len(records) or now - last_beat >= HEARTBEAT_SECONDS:
            heartbeat()
            last_beat = now
    try:
        values = adapter.predictions(outputs, schema, man, inputs)
    except (OutputSchemaError, ArithmeticError) as exc:
        raise EvaluationRefused("output_schema", f"{role}: {exc}") from exc
    scalar = values.dtype != object  # ranking predictions are lists, checked by the adapter
    if values.shape != (len(records),) or (scalar and not np.isfinite(values).all()):
        raise EvaluationRefused(
            "coverage", f"{role}: predictions do not cover every acceptance row with a finite value"
        )
    return values


def _request_digest(record: Mapping[str, Any]) -> bytes:
    """A digest of one request as built by the trusted adapter (builtin values only)."""
    return hashlib.sha256(repr(record).encode("utf-8", "backslashreplace")).digest()


def _batches(n: int, max_batch: int, latest_revealed: np.ndarray | None) -> Iterator[tuple[int, int]]:
    """[start, stop) of each predict call: at most `max_batch` rows, and (with `latest_revealed`) a
    new call whenever a row's request carries the label/target of a row of the current call."""
    if latest_revealed is None:
        for start in range(0, n, max_batch):
            yield start, min(start + max_batch, n)
        return
    if len(latest_revealed) != n or any(int(v) >= i for i, v in enumerate(latest_revealed)):
        raise EvaluationRefused("acceptance_data", "a request reveals a row that is not earlier than it")
    start = 0
    for i in range(1, n + 1):
        if i == n or i - start >= max_batch or int(latest_revealed[i]) >= start:
            yield start, i
            start = i


def _run(
    paths: FactoryPaths, rec: IntakeRecord, prep: _Prepared, hooks: _Hooks, heartbeat: Callable[[], None]
) -> EvaluationReport:
    adapter = prep.adapter
    expected_rows = str(rec.inputs["acceptance_file"])
    rows = _read_rows(paths, adapter, expected_rows)  # read once; inputs and labels come from these bytes
    history_entries = _history_entries(paths, prep.manifest, adapter, prep.baseline)
    history = _read_history(paths, history_entries)  # read once, digests from the split manifest
    try:
        inputs = adapter.inputs(rows, prep.data, prep.evaluation, history)
    except AcceptanceDataError as exc:
        raise EvaluationRefused("acceptance_data", str(exc)) from exc
    if holdout_identity(rec.case, inputs.row_ids) != rec.holdout:
        raise EvaluationRefused("holdout_changed", "the acceptance rows differ from the admitted holdout")
    try:
        cand_params = adapter.metric_params(prep.manifest, inputs)
        base_params = adapter.metric_params(prep.baseline, inputs) if prep.baseline is not None else None
        frozen_notes = adapter.frozen_notes(prep.manifest, inputs)
    except AcceptanceDataError as exc:
        raise EvaluationRefused("frozen_config", str(exc)) from exc
    for metric_name, key in adapter.shared_params:
        if base_params is not None and cand_params.get(metric_name, {}).get(key) != base_params.get(
            metric_name, {}
        ).get(key):
            raise EvaluationRefused(
                "frozen_config",
                f"candidate and baseline froze different {key} for {metric_name}; a paired comparison "
                "needs one value",
            )
    # every request, built before any candidate code runs (loading included): what a model receives
    # later is compared with these, so a request changed while a candidate runs is never sent
    expected = [_request_digest(r) for r in inputs.records]

    cand = _score(
        paths, rec.candidate, prep.manifest, inputs, adapter, hooks, heartbeat, "candidate", expected
    )
    base = None
    if prep.baseline is not None:
        assert rec.baseline is not None
        base = _score(
            paths, rec.baseline, prep.baseline, inputs, adapter, hooks, heartbeat, "baseline", expected
        )
    # anything changed while the models ran is refused: bundles, the acceptance file, loaded code
    if not _bundle_unchanged(paths, rec.candidate, rec.inputs["candidate_object"]):
        raise EvaluationRefused("candidate_changed", "the candidate bundle changed during the evaluation")
    if rec.baseline is not None and not _bundle_unchanged(paths, rec.baseline, rec.inputs["baseline_object"]):
        raise EvaluationRefused("baseline_changed", "the baseline bundle changed during the evaluation")
    if _acceptance_digest(paths, adapter) != expected_rows:
        raise EvaluationRefused("holdout_changed", "the acceptance file changed while the models ran")
    if _history_on_disk(paths, history_entries):
        raise EvaluationRefused("holdout_changed", "a history file changed while the models ran")
    _require_evaluator_runtime()
    _require_case_runtime(rec.case)

    # stored first, then read back: the metrics are computed from the saved predictions (version 2)
    predictions = sv.store_predictions(paths, rec.case, inputs.row_ids, cand, adapter.prediction_column)
    cand = _saved(paths, rec.case, predictions, inputs.row_ids, adapter.prediction_column, cand, "candidate")
    notes: list[str] = [*hooks.notes(), *inputs.notes, *frozen_notes]
    if base is not None:
        base_predictions = sv.store_predictions(
            paths, rec.case, inputs.row_ids, base, adapter.prediction_column
        )
        base = _saved(
            paths, rec.case, base_predictions, inputs.row_ids, adapter.prediction_column, base, "baseline"
        )
        notes.append(sv.baseline_note(base_predictions))

    # labels are decoded only now, from the verified bytes, and joined by row id
    try:
        y_true = adapter.labels(rows, prep.data, inputs.row_ids)
        masks = {**inputs.slices, **adapter.label_slices(prep.evaluation, y_true, inputs)}
        notes += adapter.label_notes(y_true, inputs)
    except AcceptanceDataError as exc:
        raise EvaluationRefused("acceptance_data", str(exc)) from exc
    try:
        gate, slices = judge(
            prep.evaluation,
            y_true=y_true,
            candidate=cand,
            baseline=base,
            masks=masks,
            inputs=inputs,
            candidate_params=cand_params,
            baseline_params=base_params,
        )
    except (GateError, MetricParamError) as exc:
        raise EvaluationRefused("gate_error", _short(exc)) from exc
    return build_report(
        contract=prep.evaluation,
        contract_digest=rec.evaluation_contract,
        gate=gate,
        candidate=rec.candidate,
        baseline=rec.baseline,
        evaluator=rec.evaluator,
        data_manifest=prep.manifest.split_manifest,
        predictions=predictions,
        rows=len(inputs.row_ids),
        slices=slices,
        isolation=ISOLATION,
        holdout=HoldoutUse(
            holdout=rec.holdout, seq=rec.holdout_seq, limit=int(rec.inputs["max_per_holdout"])
        ),
        created_at=datetime.fromisoformat(rec.admitted_at.replace("Z", "+00:00")),
        notes=notes,
    )


def _saved(
    paths: FactoryPaths,
    case: str,
    digest: str,
    row_ids: Sequence[str],
    column: str,
    returned: np.ndarray,
    role: str,
) -> np.ndarray:
    """The stored predictions read back; they must be exactly what the model returned (a difference is a
    storage failure, `SavedPredictionsError`: the run stays recoverable, nothing is reported)."""
    values = sv.saved_values(paths, case, digest, row_ids, column)
    if not sv.same_values(values, returned):
        raise sv.SavedPredictionsError(
            f"{role}: the stored predictions {digest} differ from the model's outputs"
        )
    return values


def judge(
    evaluation: EvaluationContract,
    *,
    y_true: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray | None,
    masks: Mapping[str, np.ndarray],
    inputs: AcceptanceInputs,
    candidate_params: Mapping[str, Mapping[str, float]],
    baseline_params: Mapping[str, Mapping[str, float]] | None,
) -> tuple[GateResult, list[SliceResult]]:
    """The gate and the slice estimates from saved predictions (the acceptance run and `recheck`).

    Raises GateError / MetricParamError like `evaluate_gate`."""
    gate = evaluate_gate(
        evaluation,
        GateInputs(
            y_true=y_true,
            candidate=candidate,
            baseline=baseline,
            slices=masks,
            clusters=inputs.clusters,
            blocks=inputs.blocks,
            days=inputs.days,
        ),
        candidate_params=candidate_params,
        baseline_params=baseline_params,
        seed=SEED,
    )
    slices = _slice_results(
        evaluation, gate, y_true, candidate, baseline, masks, candidate_params, baseline_params
    )
    return gate, slices


def _point(fn: Any, truth: np.ndarray | None, pred: np.ndarray, params: Mapping[str, float]) -> float | None:
    if truth is None or len(pred) == 0:
        return None
    try:
        value = fn(truth, pred, **params)
    except (MetricParamError, ValueError):
        return None
    return None if value is None or not math.isfinite(value) else float(value)


def _slice_results(
    evaluation: EvaluationContract,
    gate: GateResult,
    y_true: np.ndarray,
    cand: np.ndarray,
    base: np.ndarray | None,
    masks: Mapping[str, np.ndarray],
    cand_params: Mapping[str, Mapping[str, float]],
    base_params: Mapping[str, Mapping[str, float]] | None,
) -> list[SliceResult]:
    """Slice point estimates for the full report (operators); verdicts come from the gate only."""
    if not evaluation.slices:
        return []
    metric = slice_metric_for(evaluation)
    out = []
    for spec in evaluation.slices:
        m = masks[spec.name]
        truth = truth_for(metric, y_true[m], None)
        n = int(m.sum())
        value = _point(metric.fn, truth, cand[m], cand_params.get(metric.name, {}))
        results = [MetricResult(name=metric.name, value=value, n=n)]
        if base is not None:
            bp = (base_params or {}).get(metric.name, {})
            results.append(
                MetricResult(name=f"{metric.name}.baseline", value=_point(metric.fn, truth, base[m], bp), n=n)
            )
        out.append(
            SliceResult(name=spec.name, metrics=results, verdict=gate.slices.get(spec.name, "inconclusive"))
        )
    return out


# ----------------------------------------------------------------------------- evaluator pins

REPIN_REQUIRED = (
    "a re-pin is required: the evaluation_owner re-pins the holdout to this evaluator "
    "(change_evaluator, acceptance.repin_evaluator) after the independent check (evaluation.recheck); "
    "the earlier version's bundle and reports are kept unchanged"
)


def pin_version_refusal(
    paths: FactoryPaths, intake: Intake, holdout: str, live: str
) -> EvaluationRefused | None:
    """The refusal (`evaluator_changed`, naming the re-pin) for a holdout pinned to an earlier evaluator
    version.

    None when the holdout has no pin, is pinned to `live`, or is pinned to another bundle of the current
    version or to a bundle that does not verify (the intake refuses those as `evaluator_changed`)."""
    pin = intake.pin(holdout)
    if pin is None or pin.evaluator == live:
        return None
    layout = eb.bundle_layout(paths, pin.evaluator)
    if layout is None or layout == eb.LAYOUT:
        return None
    return EvaluationRefused(
        "evaluator_changed",
        f"holdout {holdout} is pinned to evaluator {pin.evaluator} of version {layout}; this evaluator is "
        f"version {eb.LAYOUT} ({live}) and never evaluates under an earlier version's pin: {REPIN_REQUIRED}",
    )


def repin_evaluator(
    paths: FactoryPaths,
    *,
    holdout: str,
    request: OperationRequest,
    context: PolicyContext,
    evaluator: str | None = None,
    evaluator_root: Path | None = None,
) -> Pin:
    """Re-pin a holdout to a new evaluator version: the policy's `change_evaluator` operation.

    `evaluator` defaults to the live evaluator (exported first). The request must name this holdout
    and evaluator in its evidence (`holdout`, `evaluator`) and pass `decide` (a human role with its
    token, a new version with an independent acceptance check); anything else is refused and
    audited. Reports judged under the previous pin stop being current evidence; they and the previous
    bundle are never rewritten. A holdout pinned to an earlier evaluator version (`bundle.LAYOUT_V1`) is
    re-pinned the same way; `recheck.recheck_holdout` is the independent check to run first."""
    target = evaluator or eb.export_bundle(paths, evaluator_root)
    with Ledger(paths.control_db) as led:
        intake = Intake(led)

        def refuse(reason: str) -> EvaluationRefused:
            led.record(
                "holdout",
                holdout,
                "evaluator_repin_denied",
                request.actor.actor_id,
                role=request.actor.role.value,
                evaluator=target,
                reason=reason,
            )
            return EvaluationRefused("repin_denied", reason)

        if request.operation != "change_evaluator":
            raise refuse(f"operation {request.operation!r} is not change_evaluator")
        if request.evidence.get("holdout") != holdout or request.evidence.get("evaluator") != target:
            raise refuse("the decision does not name this holdout and evaluator")
        decision = decide(request, context)
        if not decision.allowed:
            raise refuse("; ".join(decision.reasons))
        try:
            eb.verify_bundle(paths, target)
        except eb.EvaluatorBundleError as exc:
            raise refuse(f"the evaluator bundle does not verify: {_short(exc)}") from exc
        return intake.repin(
            holdout,
            target,
            actor=f"{request.actor.actor_id} ({request.actor.role.value})",
            reason="; ".join(decision.reasons) or "change_evaluator",
        )


# ----------------------------------------------------------------------------- evidence currency


def evidence_problems(
    paths: FactoryPaths, report_digest: str, *, evaluator_root: Path | None = None
) -> list[str]:
    """Why a stored report is not current acceptance evidence (empty: it is).

    A report is current only if: it was produced through the intake with the default loader and
    evaluator source (its digest is the completed outcome of that logical evaluation); its request
    was never tainted; the live evaluator is the report's evaluator and still the holdout's pin; the
    evaluation contract and every contract the candidate references are unchanged; the acceptance
    file is the admitted one; and the candidate's and baseline's bundles and code still verify.
    Promotion (G03) must use only current reports: old evidence never promotes after the evaluator,
    a contract, the holdout or the candidate's code changed. A non-default `evaluator_root` is a
    test hook and makes every report non-current."""
    try:
        report = load_report(paths, report_digest)
    except ReportStoreError as exc:
        return [f"report_unavailable: {_short(exc)}"]
    problems: list[str] = []
    if not eb.is_default_root(evaluator_root):
        problems.append("non_default_evaluator: evidence was checked against a non-default evaluator source")
    rec: IntakeRecord | None = None
    with Ledger(paths.control_db) as led:
        intake = Intake(led)
        found = intake.find(report.candidate, report.evaluation_contract)
        if found is None or found.state != "completed" or found.report != report_digest:
            problems.append(
                "not_from_intake: the report is not the recorded outcome of an admitted evaluation"
            )
        else:
            rec = found
            reg = intake.registration(rec.request_id)
            if reg is None or reg.state != "active":
                problems.append(
                    f"request_tainted: request {rec.request_id}: the evaluator changed during the trial"
                )
            if rec.evaluator != report.evaluator:
                problems.append("evaluator_mismatch: the report names another evaluator than its admission")
            outcome = rec.outcome or {}
            if (
                rec.inputs.get("evaluator_root_default") is not True
                or outcome.get("evaluator_root_default") is not True
            ):
                problems.append(
                    "non_default_evaluator: the report was produced with a non-default evaluator source"
                )
            if outcome.get("loader_default") is not True:
                problems.append(
                    "non_default_loader: the report was produced with a non-default predictor loader"
                )
            pin = intake.pin(rec.holdout)
            if pin is None or pin.evaluator != report.evaluator:
                problems.append(
                    f"evaluator_changed: the holdout is pinned to {pin.evaluator if pin else None}, "
                    f"not the report's {report.evaluator}"
                )
    try:
        eb.require_live(paths, report.evaluator, evaluator_root)
    except eb.EvaluatorChanged as exc:
        layout = eb.bundle_layout(paths, report.evaluator)
        if layout is not None and layout != eb.LAYOUT:
            problems.append(
                f"evaluator_changed: the report was judged by evaluator version {layout}, the live evaluator "
                f"is version {eb.LAYOUT}; the report stays that version's evidence, unchanged; current "
                "evidence needs a re-pin of the holdout by the evaluation_owner (change_evaluator) and a new "
                "evaluation"
            )
        else:
            problems.append(f"evaluator_changed: {_short(str(exc))}")
    except eb.EvaluatorBundleError as exc:
        problems.append(f"evaluator_bundle: {_short(exc)}")
    man: CandidateManifest | None = None
    try:
        man = require_intact(paths, report.candidate)
    except (LineageError, OSError, ValueError):
        problems.append("candidate_changed: the candidate bundle no longer verifies")
    if man is not None and candidate_code_problems(paths, man):
        problems.append("candidate_code_changed: the code the candidate executes differs from its snapshot")
    if report.baseline_candidate is not None:
        try:
            base = require_intact(paths, report.baseline_candidate)
        except (LineageError, OSError, ValueError):
            problems.append("baseline_changed: the baseline bundle no longer verifies")
        else:
            if candidate_code_problems(paths, base):
                problems.append(
                    "baseline_code_changed: the code the baseline executes differs from its snapshot"
                )
    if rec is not None and _loading_changed(rec):
        problems.append(
            "candidate_code_changed: the candidate loading path changed since this evaluation: "
            f"{_loading_changed(rec)}"
        )
    case = rec.case if rec is not None else (man.case if man is not None else None)
    if case is not None:
        problems += _contract_problems(paths, case, report, man)
    if rec is not None:
        try:
            adapter = adapter_for(rec.case)
        except CaseNotSupported as exc:
            adapter = None
            # a record of an old case id has no adapter now: its holdout and history files cannot be
            # checked, and that is a problem of the evidence, not a check that passes by being skipped
            problems.append(f"case_not_supported: {exc}")
        if adapter is not None and _acceptance_digest(paths, adapter) != rec.inputs.get("acceptance_file"):
            problems.append("holdout_changed: the acceptance file is not the one this report was computed on")
        if adapter is not None and man is not None:
            try:
                changed = _history_on_disk(paths, _history_entries(paths, man, adapter))
            except EvaluationRefused as exc:
                changed = [exc.detail]
            if changed:
                problems.append(f"holdout_changed: history files differ from the split manifest: {changed}")
    return problems


def _contract_problems(
    paths: FactoryPaths, case: str, report: EvaluationReport, man: CandidateManifest | None
) -> list[str]:
    try:
        current = protected_digests(paths, case)
    except EvaluationRefused as exc:
        return [f"contract_unreadable: {exc.detail}"]
    out = []
    if current["evaluation"] != report.evaluation_contract:
        out.append("contract_changed: the evaluation contract changed after this report")
    if man is not None:
        frozen = {str(k): v for k, v in man.contracts.items()}
        changed = sorted(k for k in CANDIDATE_CONTRACTS if frozen.get(k) != current[k])
        if changed:
            out.append(f"contract_changed: the candidate's {changed} contracts changed after this report")
    return out


__all__ = [
    "AcceptanceResult",
    "EvaluationRefused",
    "LedgerError",
    "candidate_code_problems",
    "evaluate",
    "evidence_problems",
    "judge",
    "pending_report_path",
    "pin_version_refusal",
    "predictions_path",
    "read_predictions",
    "repin_evaluator",
    "run_acceptance",
    "store_predictions",
    "submit",
]
