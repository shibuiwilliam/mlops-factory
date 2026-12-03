"""Model Cards generated from recorded evidence (R02).

No number in a card is typed by hand: metrics come from the tracking run (dev measurements of
the trainer) and from the EvaluationReport (acceptance evaluation), counts from the data
manifests and the run record, operating limits from the deployment contract. Identifiers,
digests and dates are rendered as code spans; numeric facts appear only in tables, so every
number can be checked against the evidence. Undecided items are listed with their owner,
the task that resolves them and the operations they block; missing evidence (no acceptance
evaluation, no release, no deployment contract) is stated as pending, never filled in.

Evidence is consistency-checked before rendering: the run, trial, split and contracts must be
the ones the candidate references, the evaluation report must evaluate this candidate under
the given evaluation contract, and the release must deploy this candidate.

Explanations (E03, ADR-0045): the "Explanations" section is rendered only from the explanation
reports attached to this candidate, i.e. the `ExplanationReport` lineage documents that name it
(`explain.store.attach_report` records them); the files in `.factory/reports/explanations/` are
copies. Each attached report (at most `MAX_CHECKED_REPORTS`, in the order of profile, seed and digest)
is re-checked when the card is generated (`ExplanationVerifier`): its stored copy must be the attached
document byte for byte, its references must be what the trusted side computes now
(`explain.store.verify_references`) and it must reproduce (`explain.report.reproduces`, remembered per
process and explainer digest). A report that fails is listed as invalid by digest and none of its values
is used; reports over the bound are listed as not checked. With nothing attached the section says
**pending (not computed)** (the card shows the Japanese label, see `explanation_section`) with the command
that computes one, and nothing is filled in. The card depends on evidence only: no file times, no other
candidate's or case's files. Free text of a report (reasons, check details, warnings) is copied verbatim
into code spans; its limitation texts are copied as they are; its numbers appear only in tables.
Explanations are diagnostics of the dev sample: not causal, not an acceptance criterion, not a basis for
decisions about individuals.

Parameter search (N03, ADR-0069): when the candidate came out of a search loop (`CardEvidence.search`, the
`tuning.report.SearchReport` of the loop that froze it), the card adds a "Parameter search" section after
the development metrics and a table in "Acceptance evaluation". The section states that every dev value of
a searched candidate is OPTIMISTIC (selected on dev; not generalisation evidence), lists the points asked,
run, failed, cancelled and refused, the ranges, the sampler and seed, the selected trial and the number of
looks at dev. The acceptance table gives the search trials consumed and the holdout evaluations as SEPARATE
counts. Without a search the card is byte for byte what it was before.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mlops_factory.canonical import canonical_bytes, format_utc
from mlops_factory.contracts.base import FactoryModel, Owner, iter_unknowns
from mlops_factory.contracts.contracts import (
    BusinessContract,
    DataContract,
    DeploymentContract,
    EvaluationContract,
)
from mlops_factory.contracts.manifests import (
    CandidateManifest,
    DataManifest,
    EvaluationReport,
    MetricResult,
    ReleaseManifest,
    RunRecord,
    TrialSpec,
)
from mlops_factory.contracts.registry import load_document
from mlops_factory.interfaces.tracking import RunInfo, TrackingStore
from mlops_factory.lineage.docs import DocStore, LineageError, ManifestIndex, data_ancestry, doc_bytes
from mlops_factory.lineage.freeze import require_intact
from mlops_factory.paths import FactoryPaths

if TYPE_CHECKING:  # the explainer pulls in numpy/scipy/pandas: imported only when reports exist
    from mlops_factory.explain.contracts import ExplanationReport
    from mlops_factory.tuning.report import SearchLink, SearchReport

GENERATOR = "mlops_factory.lineage.model_card"
EXPLANATION_SCHEMA = "factory.explanation.report/v1"
EXPLANATION_KIND = "explanation.report-v1"
"""Lineage document kind (`lineage.docs.kind_of`) of `factory.explanation.report/v1`."""
EXPLAIN_COMMAND = "factory explain report --candidate {candidate}"
MAX_CHECKED_REPORTS = 8
"""At most this many attached reports are checked per card or review (the rest are listed, unused)."""
MAX_LISTED_UNCHECKED = 20
MAX_PROBLEM_CHARS = 600
MAX_REMEMBERED = 4096
PROFILE_ORDER = {"lite": 0, "standard": 1, "extended": 2}
ACCEPTANCE_RULE = (
    "the search consumes dev trials only; acceptance is a separate, single-use evaluation of one frozen "
    "candidate (one candidate once, two candidates per request, ten per holdout)"
)
STATUS_SEVERITY = {"faithful": 0, "inconclusive": 1, "unfaithful": 2}


class CardError(LineageError):
    """The evidence does not belong together; no card is produced."""


@dataclass(frozen=True)
class ExplanationEntry:
    """An explanation report attached to the candidate (a lineage document), as checked now.

    `report` is set only when every check passed: the stored copy in the explanation report store
    is the attached document byte for byte, its references match what the trusted side computes now
    (`explain.store.verify_references`) and it reproduces (`explain.report.reproduces`). Otherwise
    `report` is None and `problems` says why; an invalid report is listed by digest, none of its
    values is used."""

    digest: str
    report: ExplanationReport | None
    problems: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.report is None) == (not self.problems):
            raise ValueError("an explanation entry has either a checked report or problems, not both")

    @property
    def valid(self) -> bool:
        return self.report is not None


@dataclass(frozen=True)
class ExplanationSet:
    """The explanation reports attached to one candidate, checked for one card / review.

    Order: by the attached document's profile (lite, standard, extended), seed and digest; never by
    file times. Only the first `bound` are checked; the rest are `unchecked` (listed, never used).
    `problem` is set when the attached documents cannot be read at all."""

    candidate: str
    entries: tuple[ExplanationEntry, ...] = ()
    unchecked: tuple[str, ...] = ()
    bound: int = MAX_CHECKED_REPORTS
    problem: str | None = None

    @property
    def attached(self) -> int:
        return len(self.entries) + len(self.unchecked)

    @property
    def valid(self) -> tuple[ExplanationEntry, ...]:
        return tuple(e for e in self.entries if e.report is not None)

    @property
    def invalid(self) -> tuple[ExplanationEntry, ...]:
        return tuple(e for e in self.entries if e.report is None)

    @property
    def worst_status(self) -> str | None:
        """The most severe status among the valid reports (unfaithful > inconclusive > faithful)."""
        statuses = [e.report.status for e in self.entries if e.report is not None]
        return max(statuses, key=lambda x: STATUS_SEVERITY[x]) if statuses else None

    @property
    def warnings(self) -> tuple[tuple[str, str], ...]:
        """(report digest, warning) of every valid report, in report order."""
        return tuple((e.digest, w) for e in self.entries if e.report is not None for w in e.report.warnings)


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_PROBLEM_CHARS else text[:MAX_PROBLEM_CHARS] + "…"


def _short(exc: BaseException) -> str:
    return _clip(f"{type(exc).__name__}: {exc}")


def _order(item: tuple[str, ExplanationReport]) -> tuple[int, int, str]:
    digest, report = item
    return PROFILE_ORDER.get(report.profile, len(PROFILE_ORDER)), report.seed, digest


class ExplanationVerifier:
    """Checks attached explanation reports; remembers reproductions (in memory only).

    Each collection re-checks the cheap facts of every considered report (the stored copy, the
    references). Reproduction, the expensive part, is done once per (project, report digest,
    candidate, current explainer digest) and remembered for the life of the process: a report is a
    pure function of what its digest and the explainer digest name, and the references that could
    change are re-checked every time. Nothing is persisted: a stored "it reproduced" would be a claim
    that any writer of the project could forge. Code replaced inside the running process (e.g. a test's
    monkeypatch) is not seen, as for the explainer itself (ADR-0043)."""

    def __init__(self, *, bound: int = MAX_CHECKED_REPORTS) -> None:
        if bound < 1:
            raise ValueError("the bound must be positive")
        self.bound = bound
        self._reproduced: dict[tuple[str, str, str, str], str | None] = {}
        self._locks: dict[tuple[str, str, str, str], threading.Lock] = {}
        self._guard = threading.Lock()

    def remembered(self) -> int:
        with self._guard:
            return len(self._reproduced)

    def note_built(self, paths: FactoryPaths, report: ExplanationReport) -> None:
        """A report this process has just built (and attached) reproduces by construction."""
        key = (str(paths.root), report.content_digest(), report.candidate, report.explainer)
        with self._guard:
            self._remember(key, None)

    def _remember(self, key: tuple[str, str, str, str], value: str | None) -> None:
        if len(self._reproduced) >= MAX_REMEMBERED:
            self._reproduced.clear()
        self._reproduced[key] = value

    def collect(
        self,
        paths: FactoryPaths,
        candidate: str,
        *,
        documents: Sequence[tuple[str, FactoryModel]] | None = None,
    ) -> ExplanationSet:
        """The checked explanation reports attached to `candidate`. Never raises.

        `documents` are the lineage documents when the caller already read them (`DocStore.iter()`);
        otherwise only the explanation report documents are read from the lineage store."""
        try:
            attached = sorted(self._attached(paths, candidate, documents), key=_order)
        except Exception as exc:  # noqa: BLE001 - shown as a problem, never a card or permit failure
            return ExplanationSet(
                candidate,
                bound=self.bound,
                problem=f"the attached explanation reports cannot be read: {_short(exc)}",
            )
        considered, rest = attached[: self.bound], attached[self.bound :]
        entries = []
        for digest, report in considered:
            try:
                entries.append(self._check(paths, candidate, digest, report))
            except Exception as exc:  # noqa: BLE001 - e.g. the explainer cannot be imported
                entries.append(ExplanationEntry(digest, None, (f"cannot be checked: {_short(exc)}",)))
        return ExplanationSet(candidate, tuple(entries), tuple(d for d, _ in rest), self.bound)

    def _attached(
        self, paths: FactoryPaths, candidate: str, documents: Sequence[tuple[str, FactoryModel]] | None
    ) -> list[tuple[str, ExplanationReport]]:
        if documents is None:
            store = DocStore.for_paths(paths)
            kind_dir = store.dir / EXPLANATION_KIND
            if not kind_dir.is_dir():
                return []
            from mlops_factory.explain.contracts import ExplanationReport

            documents = [
                ("sha256:" + f.stem, store.get("sha256:" + f.stem, ExplanationReport))
                for f in sorted(kind_dir.glob("*.json"))
            ]
        return [  # ty: ignore[invalid-explicit-return]
            (digest, doc)  # type: ignore[misc]
            for digest, doc in documents
            if getattr(doc, "schema_version", None) == EXPLANATION_SCHEMA
            and getattr(doc, "candidate", None) == candidate
        ]

    def _check(
        self, paths: FactoryPaths, candidate: str, digest: str, report: ExplanationReport
    ) -> ExplanationEntry:
        from mlops_factory.explain.source import explainer_digest
        from mlops_factory.explain.store import report_path, verify_references

        copy = report_path(paths, report.case, digest)
        try:
            if copy.is_symlink():
                return ExplanationEntry(
                    digest, None, ("the stored copy is a symlink, not the stored report",)
                )
            data = copy.read_bytes()
        except FileNotFoundError:
            return ExplanationEntry(
                digest, None, ("the stored copy is missing from the explanation report store",)
            )
        except OSError as exc:
            return ExplanationEntry(digest, None, (f"the stored copy cannot be read: {_short(exc)}",))
        if data != doc_bytes(report):
            return ExplanationEntry(digest, None, ("the stored copy differs from the attached report",))
        try:
            verify_references(paths, report)
        except Exception as exc:  # noqa: BLE001 - ReportStoreError and anything that stops the check
            return ExplanationEntry(
                digest, None, (f"references do not match the candidate now: {_short(exc)}",)
            )
        problem = self._reproduction(paths, candidate, digest, report, explainer_digest())
        return ExplanationEntry(digest, None, (problem,)) if problem else ExplanationEntry(digest, report)

    def _reproduction(
        self, paths: FactoryPaths, candidate: str, digest: str, report: ExplanationReport, explainer: str
    ) -> str | None:
        key = (str(paths.root), digest, candidate, explainer)
        with self._guard:
            if key in self._reproduced:
                return self._reproduced[key]
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:  # one reproduction per key, also when two reviews ask at once
            with self._guard:
                if key in self._reproduced:
                    return self._reproduced[key]
            from mlops_factory.explain.report import reproduces

            try:
                same = reproduces(paths, report)
            except Exception as exc:  # noqa: BLE001 - not remembered: it may be transient
                return f"cannot be reproduced: {_short(exc)}"
            problem = (
                None
                if same
                else "does not reproduce: rebuilding it from the parameters it records gives another digest"
            )
            with self._guard:
                self._remember(key, problem)
                self._locks.pop(key, None)
            return problem


SHARED_VERIFIER = ExplanationVerifier()
"""The process's verifier (cards, reviews and the review page share its remembered reproductions)."""


def collect_explanations(
    paths: FactoryPaths, candidate: str, *, verifier: ExplanationVerifier | None = None
) -> ExplanationSet:
    """The explanation reports attached to `candidate` (lineage documents), checked now. Never raises."""
    return (verifier or SHARED_VERIFIER).collect(paths, candidate)


@dataclass(frozen=True)
class CardEvidence:
    candidate: CandidateManifest
    run_info: RunInfo
    run_record: RunRecord
    trial: TrialSpec
    business: BusinessContract
    data: DataContract
    evaluation_contract: EvaluationContract
    split: DataManifest
    roots: tuple[DataManifest, ...]
    evaluation: EvaluationReport | None = None
    deployment: DeploymentContract | None = None
    release: ReleaseManifest | None = None
    explanations: ExplanationSet | None = None
    """Explanation reports attached to this candidate, as checked (`ExplanationVerifier`)."""
    search: SearchReport | None = None
    """The search report attached to this candidate (N03), None when none is (a candidate no search made, or
    one that cannot be tied to the searches of its request: see `search_link`)."""
    search_link: SearchLink | None = None
    """How the search is tied to the candidate (run / only frozen loop / caller), or why it is not
    (`not_tied`: a search exists for the request but this candidate cannot be tied to it). None: no lookup
    was made."""

    @property
    def digest(self) -> str:
        return self.candidate.content_digest()

    def check(self) -> None:
        c = self.candidate
        problems = []
        if self.run_info.run_id != c.run.mlflow_run_id:
            problems.append("tracking run is not the candidate's run")
        if (self.run_record.job_id, self.run_record.trial_key) != (c.run.job_id, c.run.trial_key):
            problems.append("run record is not the candidate's run")
        if self.trial.trial_key != c.run.trial_key:
            problems.append("trial spec is not the candidate's trial")
        if self.business.content_digest() != c.contracts.get("business"):
            problems.append("business contract differs from the version the candidate references")
        if self.data.content_digest() != c.contracts.get("data"):
            problems.append("data contract differs from the version the candidate references")
        if self.split.content_digest() != c.split_manifest:
            problems.append("split manifest is not the candidate's")
        for doc in (self.business, self.data, self.evaluation_contract):
            if doc.case != c.case:
                problems.append(f"{type(doc).__name__} is for case {doc.case}")
        if self.evaluation is not None:
            if self.evaluation.candidate != self.digest:
                problems.append("evaluation report evaluates another candidate")
            if self.evaluation.evaluation_contract != self.evaluation_contract.content_digest():
                problems.append("evaluation report used another evaluation contract version")
        if self.release is not None and self.release.candidate != self.digest:
            problems.append("release deploys another candidate")
        if self.deployment is not None and self.deployment.case != c.case:
            problems.append("deployment contract is for another case")
        if self.explanations is not None and self.explanations.candidate != self.digest:
            problems.append("explanation reports were collected for another candidate")
        for e in self.explanations.valid if self.explanations is not None else ():
            if e.report is not None and (e.report.candidate, e.report.case) != (self.digest, c.case):
                problems.append(f"explanation report {e.digest} explains another candidate")
        if self.search is not None:
            if self.search.case != c.case:
                problems.append(f"search report is for case {self.search.case}")
            if self.search.request != self.trial.request_id:
                problems.append("search report is of another improvement request than the candidate's trial")
            if self.search.loop_state != "frozen":
                problems.append("search report is of a loop that froze no candidate")
        if problems:
            raise CardError("; ".join(problems))


# ----------------------------------------------------------------------------- collection


def collect_evidence(
    paths: FactoryPaths,
    candidate_digest: str,
    tracking: TrackingStore,
    *,
    contracts_dir: Path | None = None,
    evaluation: EvaluationReport | None = None,
    release: ReleaseManifest | None = None,
    explanations: ExplanationSet | None = None,
    verifier: ExplanationVerifier | None = None,
    search: SearchReport | Literal["auto"] | None = "auto",
) -> CardEvidence:
    """Gather the evidence of a frozen candidate (bundle verified first).

    `explanations` are the candidate's checked explanation reports; when None they are collected here
    from the lineage documents read below (`verifier`, default the process's), so a caller that shows
    them elsewhere passes the same set it checked once.

    `search` is the report of the search loop the candidate came from. `"auto"` (the default) asks the
    project's ledger (`tuning.report.lookup_search`): a frozen search loop whose frozen record names the
    candidate's MLflow run is attached as a link; the request's only frozen search loop is attached as
    context that is NOT proof; several frozen loops (or a frozen record that names another run) attach
    nothing and the card says that a search exists but this candidate cannot be tied to it. A project without
    a ledger or without a search loop for the request gives no search and the card is unchanged. None says
    it is not a searched candidate. The candidate manifest (v1) has no study reference."""
    man = require_intact(paths, candidate_digest)
    store = DocStore.for_paths(paths)
    documents = list(store.iter())
    docs = [d for _, d in documents]
    runs = [
        d
        for d in docs
        if isinstance(d, RunRecord) and (d.job_id, d.trial_key) == (man.run.job_id, man.run.trial_key)
    ]
    trials = [d for d in docs if isinstance(d, TrialSpec) and d.trial_key == man.run.trial_key]
    if not runs or not trials:
        raise CardError("run record or trial spec of the candidate is not in the lineage store")
    index = ManifestIndex.load(paths, store)
    split = index.get(man.split_manifest)
    if split is None:
        raise CardError("split manifest of the candidate is not recorded")
    chain, _other, missing = data_ancestry(man.split_manifest, index, store)
    if missing:
        raise CardError(f"unresolved data lineage {sorted(missing)}")
    roots = tuple(m for m in chain if not m.parents)
    cdir = contracts_dir or (paths.root / "contracts" / "cases" / man.case)

    def load(name: str, model: type[FactoryModel]) -> FactoryModel:
        return load_document(cdir / f"{name}.yaml", expect=model)

    deployment = load("deployment", DeploymentContract) if (cdir / "deployment.yaml").is_file() else None
    link: SearchLink | None = None
    if search == "auto":
        from mlops_factory.tuning.report import lookup_search

        try:
            found = lookup_search(paths, trials[0].request_id, man.case, run_id=man.run.mlflow_run_id)
            search, link = (found.report, found.link) if found is not None else (None, None)
        except Exception as exc:  # noqa: BLE001 - a card must not silently drop the optimism notice
            raise CardError(
                f"the search of request {trials[0].request_id} cannot be read ({type(exc).__name__}): "
                "pass search=None only for a candidate no search made"
            ) from None
    ev = CardEvidence(
        candidate=man,
        run_info=tracking.get_run(man.run.mlflow_run_id),
        run_record=runs[0],
        trial=trials[0],
        business=load("business", BusinessContract),  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        data=load("data", DataContract),  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        evaluation_contract=load("evaluation", EvaluationContract),  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        split=split,
        roots=roots,
        evaluation=evaluation,
        deployment=deployment,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        release=release,
        explanations=(
            (verifier or SHARED_VERIFIER).collect(paths, candidate_digest, documents=documents)
            if explanations is None
            else explanations
        ),
        search=search,
        search_link=link,
    )
    ev.check()
    return ev


# ----------------------------------------------------------------------------- rendering


def num(value: object) -> str:
    """Numbers are copied verbatim (shortest round-trip repr); absent values say so."""
    if value is None:
        return "**unknown**"
    if isinstance(value, bool):
        return f"`{str(value).lower()}`"
    if isinstance(value, int | float):
        return repr(value)
    return f"`{value}`"


def code(value: object) -> str:
    return "**none**" if value is None else f"`{value}`"


def _table(header: Iterable[str], rows: Iterable[Iterable[str]]) -> list[str]:
    h = list(header)
    out = ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _owner_row(role_label: str, owner: Owner | None, source: str) -> list[str]:
    if owner is None:
        return [code(role_label), "**unknown**", source]
    return [code(owner.role.value), owner.name, source]


def _metric_rows(metrics: Iterable[MetricResult]) -> list[list[str]]:
    return [[code(m.name), num(m.value), num(m.ci_low), num(m.ci_high), num(m.n)] for m in metrics]


# ----------------------------------------------------------------------------- explanations (E03)


def verbatim(text: str) -> str:
    """Free text copied from a report into a code span (never re-typed: its numbers are the report's)."""
    t = " ".join(str(text).split())
    fence = "`" * (max((len(run) for run in _backtick_runs(t)), default=0) + 1)
    pad = " " if t.startswith("`") or t.endswith("`") else ""
    return f"{fence}{pad}{t}{pad}{fence}"


def _backtick_runs(text: str) -> list[str]:
    runs: list[str] = []
    current = ""
    for ch in text:
        if ch == "`":
            current += ch
        elif current:
            runs.append(current)
            current = ""
    if current:
        runs.append(current)
    return runs


def _cell(text: str) -> str:
    """A code span that is safe inside a table cell (a pipe would split the cell)."""
    return code(str(text).replace("|", "\\|"))


def opt(value: object) -> str:
    """A number that a report may leave out (no interval, no value): absent values are **none**."""
    return "**none**" if value is None else num(value)


def _reference_value(value: Any) -> str:
    if value is None:
        return "**none**"
    if isinstance(value, bool | int | float):
        return num(value)
    if isinstance(value, str):
        return _cell(value)
    return _cell(canonical_bytes(value).decode("utf-8"))


def _explanation_report_lines(digest: str, r: ExplanationReport) -> list[str]:
    s, calls = r.sample, r.calls
    lines = [f"### Explanation report {code(digest)}", ""]
    lines += _table(
        ["item", "value"],
        [
            ["status", f"**{r.status}**"],
            ["explainer (source digest)", code(r.explainer)],
            ["unit set / unit definition", f"{_cell(r.unit_set)} / {code(r.units)}"],
            ["sample", f"split {code(s.split)}, file {code(s.file)}, row ids {code(s.row_ids)}"],
            ["sample rows", num(s.rows)],
            ["rows available in the split", num(s.available_rows)],
            ["positives in the sample", opt(s.positives)],
            ["negatives in the sample", opt(s.negatives)],
            ["seed", num(r.seed)],
            ["profile", code(r.profile)],
            ["split manifest", code(r.split_manifest)],
            ["data contract", code(r.data_contract)],
            ["evaluation contract", code(r.evaluation_contract)],
            ["primary metric", f"{code(r.metric.name)} ({code(r.metric.direction)})"],
            ["primary metric on the sample, unpermuted", opt(r.metric.value)],
            ["mean prediction", num(r.prediction_mean)],
            ["mean prediction at the reference", num(r.reference_prediction)],
            ["predictor evaluations", num(calls.evaluations)],
            ["planned evaluations", num(calls.planned_evaluations)],
            ["evaluation budget", num(calls.max_evaluations)],
        ],
    )
    lines += ["", "Methods (as recorded in the report):", ""]
    lines += _table(
        ["method", "version", "parameter", "value"],
        [
            [code(m.name), _cell(m.version), code(k), _reference_value(v)]
            for m in r.methods
            for k, v in sorted(m.params.items())
        ],
    )
    lines += ["", "Status reasons (verbatim from the report):", ""]
    lines += [f"- {verbatim(x)}" for x in r.reasons]
    lines += ["", "Checks (faithfulness and sanity; a failed check makes the status `unfaithful`):", ""]
    lines += _table(
        ["check", "status", "value", "threshold", "CI low", "CI high", "n"],
        [
            [
                code(c.name),
                f"**{c.status}**",
                opt(c.value),
                opt(c.threshold),
                opt(c.ci_low),
                opt(c.ci_high),
                num(c.n),
            ]
            for c in r.checks
        ],
    )
    lines += ["", "Check details (verbatim from the report):", ""]
    lines += [f"- {code(c.name)}: {verbatim(c.detail)}" for c in r.checks]
    lines += ["", "Units and their references (aggregates of the dev split, or rules):", ""]
    lines += _table(
        ["unit", "reference rule", "reference value"],
        [[_cell(u.unit), _cell(u.rule), _reference_value(u.value)] for u in r.unit_references],
    )
    lines += [
        "",
        f"Importance by unit: permutation importance is the drop of {code(r.metric.name)} when the unit is "
        "permuted across the sample (positive = worse), with its bootstrap interval; the contribution "
        "columns summarize the local Shapley contributions over the sample.",
        "",
    ]
    lines += _table(
        [
            "unit",
            "permutation importance",
            "CI low",
            "CI high",
            "CI level",
            "resamples",
            "mean abs contribution",
            "mean contribution",
            "share of abs contribution",
            "positive share",
            "negative share",
        ],
        [
            [
                _cell(u.unit),
                opt(u.permutation_importance.value),
                opt(u.permutation_importance.ci_low),
                opt(u.permutation_importance.ci_high),
                num(u.permutation_importance.level),
                num(u.permutation_importance.resamples),
                num(u.mean_abs_contribution),
                num(u.mean_contribution),
                num(u.share_of_abs_contribution),
                num(u.positive_share),
                num(u.negative_share),
            ]
            for u in r.importance
        ],
    )
    lines += ["", "Warnings for people (shortcut suspicion is a warning, never a verdict):", ""]
    lines += [f"- {verbatim(w)}" for w in r.warnings] or ["- none in this report"]
    lines += ["", "Limitations (the report's fixed text):", ""]
    lines += [f"- {x}" for x in r.limitations]
    return lines


def explanation_section(candidate: str, found: ExplanationSet) -> list[str]:
    """The card's "Explanations" section from the attached reports as checked; only valid ones are used.

    Nothing attached -> a "pending (not computed)" notice (the card shows the Japanese label, below). Every
    valid report is shown (in the set's order) and the most severe status and every warning across them are
    stated first, so adding reports cannot hide one."""
    lines = [
        "## Explanations",
        "",
        "Explanations describe how this frozen candidate's output responds when parts of a request are "
        "replaced by reference values, computed on a sample of its dev split. They are diagnostics: "
        "**not causal**, **not an acceptance criterion** (the verdict above is decided from saved "
        "predictions only; explanations never change it, a gate or a release permit) and **not a basis "
        "for decisions or actions about individuals**.",
        "Only explanation reports attached to this candidate (lineage documents) are considered, in the "
        "order of their profile, seed and digest, up to the bound below. Each is checked when this card is "
        "generated (the stored copy, the references, reproduction); a report that fails a check is listed "
        "as invalid and none of its values is used.",
        "",
    ]
    if found.problem is not None:
        lines += [f"**unknown**: {verbatim(found.problem)}"]
        return lines
    if found.attached == 0:
        lines.append(
            "**pending (未計算): no explanation report is attached to this candidate.** Nothing is "
            "filled in. Compute and attach one with "
            f"`{EXPLAIN_COMMAND.format(candidate=candidate)}` (dev sample; the evaluation is not changed)."
        )
        return lines
    valid = found.valid
    worst = found.worst_status
    lines += _table(
        ["item", "value"],
        [
            ["explanation reports attached (lineage)", num(found.attached)],
            ["checked for this card (bound)", num(found.bound)],
            ["checked", num(len(found.entries))],
            ["valid", num(len(valid))],
            ["not checked (over the bound)", num(len(found.unchecked))],
            ["most severe status of the valid reports", f"**{worst}**" if worst else "**none**"],
        ],
    )
    if not valid:
        lines += [
            "",
            "**No valid explanation report**: every attached report failed a check or was not checked, so "
            "nothing below is used. Compute and attach a new one with "
            f"`{EXPLAIN_COMMAND.format(candidate=candidate)}`.",
        ]
    if found.warnings:
        lines += ["", "Warnings of the valid reports (verbatim; a warning for people, never a verdict):", ""]
        lines += [f"- {code(d)}: {verbatim(w)}" for d, w in found.warnings]
    for e in valid:
        assert e.report is not None
        lines += ["", *_explanation_report_lines(e.digest, e.report)]
    if found.invalid:
        lines += ["", "Invalid explanation reports (not used):", ""]
        lines += [f"- {code(e.digest)}: " + "; ".join(verbatim(p) for p in e.problems) for e in found.invalid]
    if found.unchecked:
        lines += ["", "Attached but not checked (over the bound; not used):", ""]
        lines += [f"- {code(d)}" for d in found.unchecked[:MAX_LISTED_UNCHECKED]]
        if len(found.unchecked) > MAX_LISTED_UNCHECKED:
            lines.append("- … (the count is in the table above)")
    return lines


# ----------------------------------------------------------------------------- parameter search (N03)


def _dev(value: float | None) -> str:
    return opt(value)


def _link_lines(r: SearchReport, link: SearchLink | None) -> list[str]:
    """How the search relates to this candidate, worded by how firm the link is (never as a bare fact when
    it is not proven: the candidate manifest has no study reference)."""
    head = f"Search loop {code(r.loop)} of request {code(r.request)} (state {code(r.loop_state)}, "
    head += f"search report {code(r.digest)})."
    basis = link.basis if link is not None else "caller"
    if basis == "run":
        how = (
            "Link: the loop's frozen record names this candidate's MLflow run, so this candidate is the "
            "product of this loop."
        )
    elif basis == "only_frozen_loop":
        how = (
            "Link: **not proven**. This is the only frozen search loop of the request and its frozen record "
            "does not name this candidate's run; the candidate manifest has no study reference. This "
            "candidate may not be the product of this search, so read it as context."
        )
    else:
        how = (
            "Link: the report was supplied by the caller; the candidate manifest has no study reference, so "
            "nothing in this card proves this candidate is the product of the search."
        )
    rows = [["link of the candidate to this search", code(basis)]]
    if link is not None:
        rows += [
            [
                "search loops of this request / of them frozen",
                f"{num(link.search_loops)} / {num(link.frozen_loops)}",
            ],
            ["basis of the link", verbatim(link.note)],
        ]
    return [head, "", how, "", *_table(["item", "value"], rows)]


def search_reading(ev: CardEvidence) -> str | None:
    """The reading every dev value of the card carries when a search may have made the candidate: the
    optimism label for an attached search, a conditional one when a search exists that cannot be tied."""
    if ev.search is not None:
        return f"{ev.search.optimism}; see Parameter search"
    if ev.search_link is not None and ev.search_link.basis == "not_tied":
        return (
            "possibly OPTIMISTIC (selected on dev if this candidate came from a search; a search exists for "
            "this request and cannot be tied to it); see Parameter search"
        )
    return None


def search_not_tied_section(request: str, link: SearchLink) -> list[str]:
    """A search exists for the candidate's request but this candidate cannot be tied to it: nothing of that
    search is attached (it may not be this candidate's product), and the dev values stay under suspicion."""
    return [
        "## Parameter search (not tied to this candidate)",
        "",
        f"> A search exists for request {code(request)}, but this candidate cannot be tied to it: it may not "
        "be the product of that search, and it may be. Its dev values are therefore marked possibly "
        "OPTIMISTIC (selected on dev; not generalisation evidence) and must not be reported alone as an "
        "outcome. Nothing of the search is attached to this card.",
        "",
        *_table(
            ["item", "value"],
            [
                ["search loops of this request", num(link.search_loops)],
                ["of them frozen a candidate", num(link.frozen_loops)],
                ["why not tied", verbatim(link.note)],
            ],
        ),
    ]


def search_section(r: SearchReport, link: SearchLink | None = None) -> list[str]:
    """The "Parameter search" section: what was searched, what it cost, what was selected, and the limit.

    Every dev value sits in a table row that names it OPTIMISTIC; numbers appear only in tables. Counts,
    params and dev values are copied from the report (itself built from the ledger)."""
    c, p, sel = r.counts, r.provenance, r.selection
    lines = [
        "## Parameter search (dev values are optimistic)",
        "",
        f"> **{r.optimism}.** {r.optimism_ja}。",
        "> The dev value of a searched candidate is the best of several tries on the same dev split. It is "
        "not a measured improvement and must not be reported alone as an outcome; the effect of a search "
        "is judged only by the acceptance evaluation, a separate, single-use evaluation of one frozen "
        "candidate.",
        "",
        *_link_lines(r, link),
        "",
    ]
    lines += _table(
        ["item", "value"],
        [
            ["stop reason (controller rule)", f"{code(r.stop_reason)} / outcome {code(r.stop_outcome)}"],
            ["sampler / seed", f"{code(p.sampler)} / {num(p.seed)}"],
            ["pruner / parallelism", f"{code(p.pruner)} / {num(p.parallelism)}"],
            ["study cap (profile trial budget)", num(p.study_cap)],
            ["points asked from the study", num(c.asked)],
            ["points run (one pipeline workflow each)", num(c.run)],
            ["complete (a dev value was told)", num(c.complete)],
            ["failed / cancelled", f"{num(c.failed)} / {num(c.cancelled)}"],
            ["refused by the scope check (nothing ran)", num(c.refused)],
            ["still open / sync failed", f"{num(c.open)} / {num(c.sync_failed)}"],
            ["range proposals refused", num(c.range_proposals_refused)],
            ["looks at the dev split", num(c.looks_at_dev)],
            ["ledger hash chain intact when the report was built", code(r.ledger_chain_ok)],
            ["experiment contract v2", code(p.experiment_contract_v2)],
            ["studies", ", ".join(code(x) for x in p.study_ids) or "**none**"],
            ["search spaces", ", ".join(code(x) for x in p.space_digests) or "**none**"],
        ],
    )
    lines += ["", "How the looks at dev are counted: " + r.looks_rule + ".", ""]
    if r.ranges:
        rows = []
        for rg in r.ranges:
            for path, spec in sorted(rg.ranges.items()):
                shown = (
                    ", ".join(code(x) for x in spec.get("choices", []))
                    if "choices" in spec
                    else f"{num(spec.get('low'))} to {num(spec.get('high'))}"
                )
                rows.append([num(rg.proposal), code(path), shown, num(rg.points)])
        lines += ["Searched ranges (inside the case's tunable bounds):", ""]
        lines += _table(["range proposal", "param", "range", "points drawn"], rows)
        lines.append("")
    lines += ["Points and their dev values (all OPTIMISTIC):", ""]
    lines += _table(
        ["point", "trial", "study trial", "outcome", "dev value", "reading", "params"],
        [
            [
                num(t.proposal),
                num(t.trial) if t.trial is not None else "**none**",
                num(t.study_trial),
                code(t.outcome + (f" ({t.reason})" if t.reason else "")),
                _dev(t.dev_value),
                "OPTIMISTIC (selected on dev)" if t.dev_value is not None else "no dev value",
                _cell(canonical_bytes(t.params).decode("utf-8")),
            ]
            for t in r.trials
        ],
    )
    lines += ["", "Adopted-incumbent chain (the starting incumbent, then each adopted trial):", ""]
    lines += _table(
        ["trial", "kind", "dev value", "CI low", "CI high", "paired delta CI low", "reading"],
        [
            [
                num(s.trial),
                code(s.kind),
                _dev(s.dev_value),
                opt(s.ci_low),
                opt(s.ci_high),
                opt(s.delta_low),
                (
                    "OPTIMISTIC (selected on dev)"
                    if s.kind == "adopted"
                    else "measured before the search, not selected by it (not OPTIMISTIC by selection; "
                    "still a dev value, not generalisation evidence)"
                ),
            ]
            for s in r.chain
        ],
    )
    lines += [
        "",
        f"Selection rule: {r.selection.rule}.",
        "",
    ]
    optimistic = "OPTIMISTIC (selected on dev; not generalisation evidence)"
    lines += _table(
        ["selected", "value", "reading"],
        [
            [
                "loop trial / study trial",
                f"{opt(sel.trial)} / {opt(sel.study_trial)}",
                "identifies the trial",
            ],
            [f"dev value of the selected trial ({code(sel.metric)})", _dev(sel.dev_value), optimistic],
            ["best dev value among all complete trials", _dev(sel.best_dev_value_any_trial), optimistic],
        ],
    )
    lines += ["", "Reproduction: " + r.how_to_reproduce + ".", ""]
    rep = r.reproduction
    if rep is None:
        lines.append("Measured reproduction: **not measured** (this report did not run it).")
    else:
        lines += _table(
            [
                "study",
                "records / points asked",
                "status",
                "replay identical",
                "space digest verified",
                "best trial recorded",
            ],
            [
                [
                    code(s.study_id),
                    f"{num(s.trials)} / {opt(s.points_asked)}",
                    f"**{s.status}**",
                    code(s.replay_identical),
                    code(s.space_digest_verified),
                    opt(s.best_trial_recorded),
                ]
                for s in rep.studies
            ]
            or [
                ["**none**", f"{num(0)} / **none**", f"**{rep.status}**", "**none**", "**none**", "**none**"]
            ],
        )
        lines += [
            "",
            f"Reproduction result: **{rep.status}**. Caveat: this {rep.caveat}. Replayed with Optuna "
            f"{code(rep.optuna_version)} (the ledger does not record the version of the original search).",
        ]
        if rep.status != "match":
            lines += [
                "",
                "A reproduction that is not a match is not a success: " + "; ".join(rep.reasons) + ".",
            ]
    if r.frozen is not None:
        lines += [
            "",
            f"Frozen record: {code(r.frozen.ref)} ({code(r.frozen.digest)}); digest verified "
            f"{code(r.frozen.digest_verified)}, search block agrees with the ledger "
            f"{code(r.frozen.search_block_agrees)}, selected trial agrees with the ledger's chain "
            f"{code(r.frozen.selected_trial_agrees)}, run named {code(r.frozen.mlflow_run_id)}.",
        ]
    lines += ["", "Limits:", "", *[f"- {x}" for x in r.limitations]]
    return lines


def search_acceptance_lines(r: SearchReport) -> list[str]:
    """In "Acceptance evaluation": the search's trials and the holdout evaluations, as SEPARATE counts."""
    a = r.acceptance
    lines = [
        "",
        "Search trials and holdout use (separate counts, never added together): " + ACCEPTANCE_RULE + ".",
        "",
    ]
    if a is None:
        return [*lines, "**pending**: the holdout use was not read from the acceptance intake for this card."]
    lines += _table(
        ["quantity", "value", "source"],
        [
            [
                "trials consumed by the request, ALL its loops (dev trial budget)",
                opt(a.request_trials_consumed_all_loops),
                "ledger budget",
            ],
            ["loops of this request on the same dev split", num(a.loops_on_this_dev_split), "ledger events"],
            ["points asked from the study", num(r.counts.asked), "search report"],
            [
                "acceptance evaluations of this request (cap)",
                f"{num(a.request_evaluations)} ({num(a.request_cap)})",
                "acceptance intake",
            ],
            [
                "evaluations of each holdout, all candidates (cap)",
                ", ".join(f"{code(h)}: {num(n)}" for h, n in sorted(a.holdout_uses.items()))
                + f" ({num(a.holdout_cap)})"
                if a.holdout_uses
                else f"**none** ({num(a.holdout_cap)})",
                "acceptance intake",
            ],
            [
                "evaluations of this request admitted while the search loop ran",
                num(a.evaluations_admitted_during_loop),
                "acceptance intake",
            ],
        ],
    )
    lines += [
        "",
        "The search consumes no holdout evaluation: it reads dev data only. " + a.repeated_loops_note + ".",
    ]
    return lines


def render_model_card(ev: CardEvidence) -> str:
    ev.check()
    c, run, info = ev.candidate, ev.run_record, ev.run_info
    lines: list[str] = [
        f"# Model Card: {c.case} / `{c.model_id}`",
        "",
        f"> Generated by `{GENERATOR}` from recorded evidence; do not edit by hand. Every number is",
        "> copied from the evidence named in its section. Undecided values are marked **unknown** and",
        "> missing evidence is marked **pending**.",
        "",
        "## Identity",
        "",
    ]
    version = (
        f"{code(c.run.mlflow_model_name)} version {num(c.run.mlflow_model_version)} "
        "(numeric; aliases are not used)"
        if c.run.mlflow_model_name
        else "**none** (not registered)"
    )
    env = c.environment
    lines += _table(
        ["item", "value"],
        [
            ["candidate", code(ev.digest)],
            ["case / model", f"{code(c.case)} / {code(c.model_id)}"],
            ["registry", version],
            [
                "run",
                f"job {code(c.run.job_id)}, trial {code(c.run.trial_key)}, "
                f"MLflow run {code(c.run.mlflow_run_id)}, attempt {num(run.attempt)}",
            ],
            ["source snapshot", code(c.source_snapshot)],
            ["git head", code(c.git_head) if c.git_head else "**unknown** (not a git checkout)"],
            ["uv.lock / dvc.lock", f"{code(c.uv_lock)} / {code(c.dvc_lock)}"],
            ["seed / device", f"{num(c.seed)} / {code(env.device)}"],
            ["content time (end of the producing run)", code(format_utc(c.created_at))],
            ["environment", f"Python {code(env.python)}, {code(env.platform)}, {code(env.machine)}"],
        ],
    )

    b = ev.business
    lines += [
        "",
        "## Intended use",
        "",
        f"- **Decision supported**: {b.decision}",
        f"- **Objective**: {b.objective}",
        f"- **Target population**: {b.target_population}",
        f"- **Current method**: {b.current_method}",
        f"- **Primary metric**: `{b.primary_metric.name}` ({b.primary_metric.direction}, "
        f"{b.primary_metric.unit}): {b.primary_metric.definition}",
        "",
        "## Uses outside the scope",
        "",
        "**Not applicable** (not built or evaluated for):",
        "",
        *[f"- {u}" for u in b.non_applicable_uses],
        "",
        "**Prohibited**:",
        "",
        *[f"- {u}" for u in b.prohibited_uses],
        "",
        "## Data",
        "",
    ]
    datasets = [*ev.roots, ev.split]
    lines += _table(
        ["dataset", "kind", "license", "rows", "manifest"],
        [
            [code(m.asset_id), m.kind, code(m.source.license), num(m.row_count), code(m.content_digest())]
            for m in datasets
        ],
    )
    if ev.split.split_counts:
        lines += ["", "Split counts (split manifest):", ""]
        lines += _table(
            ["split", "rows"], [[code(k), num(v)] for k, v in sorted(ev.split.split_counts.items())]
        )
    if ev.split.exclusions:
        lines += ["", "Exclusions (split manifest):", ""]
        lines += _table(["reason", "rows"], [[code(e.reason), num(e.count)] for e in ev.split.exclusions])
    transforms = [*ev.split.transforms, *c.transforms]
    if transforms:
        lines += ["", "Transforms:", ""]
        lines += _table(
            ["transform", "version", "code", "params"],
            [[code(t.name), code(t.version), code(t.code_digest), code(t.params_digest)] for t in transforms],
        )
    d = ev.data
    lines += ["", "### Data limits", ""]
    lines += [f"- {x}" for x in d.known_limits] or ["- **unknown**: the data contract lists no known limits"]
    lines += [
        f"- Time: {d.time.available_at_rule} (source timezone: {d.time.source_timezone})"
        + (f"; assumption: {d.time.assumption}" if d.time.assumption else ""),
        f"- Label `{d.label.column}` ({d.label.source}); labels that have not arrived are never "
        "treated as negatives.",
        f"- Rights: {d.rights.license}; redistribution: {d.rights.redistribution}; personal data: "
        f"{d.rights.personal_data}.",
    ]
    if any(m.kind == "synthetic" for m in ev.roots):
        lines.append(
            "- Synthetic data: the model learned generated rules; this is not evidence of "
            "real-world performance."
        )
    if any(m.kind == "raw" and m.source.url.startswith("https://") for m in ev.roots):
        lines.append(
            "- Public benchmark: its acceptance rows are already public; they are not an unknown "
            "future distribution."
        )
    pretrained = [m for m in ev.roots if m.asset_id.startswith("model-")]
    if pretrained:
        lines += ["", "Pretrained public models in the lineage (license as declared by the publisher):", ""]
        lines += [f"- `{m.asset_id}` ({m.source.license}): " + "; ".join(m.notes) for m in pretrained]
    else:
        lines.append("- Pretrained public models: none in this candidate's data lineage.")

    lines += [
        "",
        "## Development metrics",
        "",
        f"From tracking run `{info.run_id}` (status `{info.status}`): the trainer's own dev measurements.",
        "They are not acceptance evidence; the acceptance evaluator recomputes metrics from saved "
        "predictions.",
        "",
    ]
    reading = search_reading(ev)
    if info.metrics and reading is not None:
        lines += [
            f"**These dev values are {reading}.** They come from the run that a search may have selected "
            "among several tries on the same dev split; each row below repeats the reading.",
            "",
            *_table(
                ["metric", "value", "reading"],
                [[code(k), num(v), reading] for k, v in sorted(info.metrics.items())],
            ),
        ]
    elif info.metrics:
        lines += _table(["metric", "value"], [[code(k), num(v)] for k, v in sorted(info.metrics.items())])
    else:
        lines.append("**pending**: the run recorded no metrics.")
    r = run.resources
    lines += ["", "Resources (run record):", ""]
    lines += _table(
        ["resource", "value"],
        [
            ["wall seconds", num(r.wall_seconds)],
            ["cpu seconds", num(r.cpu_seconds)],
            ["peak RSS MiB", num(r.peak_rss_mib)],
            ["disk bytes", num(r.disk_bytes)],
        ],
    )

    if ev.search is not None:
        lines += ["", *search_section(ev.search, ev.search_link)]
    elif ev.search_link is not None and ev.search_link.basis == "not_tied":
        lines += ["", *search_not_tied_section(ev.trial.request_id, ev.search_link)]

    lines += ["", "## Acceptance evaluation", ""]
    e = ev.evaluation
    if e is None:
        lines += [
            "**pending: no acceptance evaluation yet.** No EvaluationReport references this candidate "
            "(task `G02`).",
            "The candidate must not be promoted on the development metrics above.",
        ]
    else:
        lines += [
            f"- Verdict: **{e.verdict}** (report {code(e.content_digest())})",
            f"- Evaluation contract {code(e.evaluation_contract)}, evaluator {code(e.evaluator)}, "
            f"data {code(e.data_manifest)}, predictions {code(e.predictions)}",
            f"- Baseline: {code(e.baseline_candidate)}",
            f"- Isolation: `{e.isolation}`"
            + (
                " (logical separation only: same OS user in the native profile)"
                if e.isolation == "native_logical"
                else ""
            ),
            "",
        ]
        lines += _table(["metric", "value", "CI low", "CI high", "n"], _metric_rows(e.metrics))
        if e.slices:
            lines += ["", "Slices:", ""]
            rows = []
            for s in e.slices:
                for row in _metric_rows(s.metrics):
                    rows.append([code(s.name), *row, f"**{s.verdict}**"])
            lines += _table(["slice", "metric", "value", "CI low", "CI high", "n", "verdict"], rows)
            weak = [s.name for s in e.slices if s.verdict != "pass"]
            lines += [
                "",
                "Known weaknesses: "
                + (", ".join(f"`{w}`" for w in weak) if weak else "none found by the slices."),
            ]
        lines += ["", "Reasons:", "", *[f"- {x}" for x in e.reasons]]
    if ev.search is not None:
        lines += search_acceptance_lines(ev.search)

    lines += ["", *explanation_section(ev.digest, ev.explanations or ExplanationSet(ev.digest))]

    lines += ["", "## Thresholds and pending decisions", ""]
    unknowns = [
        (f"{label}{path[1:]}", u)
        for label, doc in (
            ("business", ev.business),
            ("data", ev.data),
            ("evaluation", ev.evaluation_contract),
        )
        for path, u in iter_unknowns(doc)
    ]
    if unknowns:
        for where, u in unknowns:
            blocks = ", ".join(f"`{op.value}`" for op in u.blocks)
            lines.append(
                f"- `{where}`: **unknown**; owner `{u.owner.value}`, resolved by `{u.resolution_task}`, "
                f"blocks {blocks}. {u.note}"
            )
    else:
        lines.append("- No unknown values in the referenced contracts.")
    if c.inference_config:
        lines += ["", "Inference config bound into the candidate (fixed on dev before acceptance):", ""]
        lines += _table(["key", "value"], [[code(k), num(v)] for k, v in sorted(c.inference_config.items())])

    lines += ["", "## Monitoring", ""]
    dep = ev.deployment
    if dep is None:
        lines.append(
            "**pending**: no deployment contract supplied; monitoring is defined by `L02` and `O01`."
        )
    else:
        slo = dep.slo
        lines += _table(
            ["operating limit (deployment contract)", "value"],
            [
                [code("p95_latency_ms"), num(slo.p95_latency_ms)],
                [code("max_error_rate"), num(slo.max_error_rate)],
                [code("rollback_seconds"), num(slo.rollback_seconds)],
                [code("load_rps"), num(slo.load_rps)],
                [code("load_seconds"), num(slo.load_seconds)],
                [code("batch_max_failed_row_rate"), num(dep.batch_max_failed_row_rate)],
            ],
        )
        lines += ["", "Compatibility checks:", "", *[f"- {x}" for x in dep.compatibility_checks]]
        lines += [
            "",
            f"- Fallback: {dep.fallback}",
            "- Drift, data quality and label-maturity monitoring: **pending** (`L02`, `O01`).",
        ]

    lines += ["", "## Recovery", ""]
    rel = ev.release
    if rel is None:
        lines.append(
            "**pending: not deployed.** No release manifest deploys this candidate; no recovery target "
            "yet (`S05`)."
        )
    else:
        lines += _table(
            ["item", "value"],
            [
                ["release", code(rel.release_id)],
                ["slot", code(rel.slot)],
                ["route generation", num(rel.route_generation)],
                [
                    "recovery release",
                    code(rel.recovery_release) if rel.recovery_release else "**none** (first release)",
                ],
            ],
        )

    lines += ["", "## Owners", ""]
    lines += _table(
        ["role", "name", "source"],
        [
            _owner_row("business_owner", ev.business.owner, "business contract"),
            _owner_row("data_owner", ev.data.owner, "data contract"),
            _owner_row("evaluation_owner", ev.evaluation_contract.owner, "evaluation contract"),
            _owner_row("model_operator", dep.owner if dep else None, "deployment contract"),
        ],
    )

    lines += ["", "## Evidence", ""]
    refs: list[tuple[str, str | None]] = [
        ("candidate", ev.digest),
        ("trial spec", ev.trial.content_digest()),
        ("run record", run.content_digest()),
        ("split manifest", c.split_manifest),
        *[(f"root data `{m.asset_id}`", m.content_digest()) for m in ev.roots],
        *[(f"{k} contract", v) for k, v in sorted(c.contracts.items())],
        ("evaluation contract (current)", ev.evaluation_contract.content_digest()),
        ("evaluation report", e.content_digest() if e else None),
        ("release manifest", rel.content_digest() if rel else None),
    ]
    lines += [f"- {k}: {code(v) if v else '**pending**'}" for k, v in refs]
    found = ev.explanations or ExplanationSet(ev.digest)
    if found.valid:
        lines += [f"- explanation report: {code(x.digest)}" for x in found.valid]
    elif found.attached or found.problem:
        lines.append("- explanation report: **none valid** (see Explanations)")
    else:
        lines.append("- explanation report: **pending**")
    return "\n".join(lines) + "\n"


def card_path(paths: FactoryPaths, man: CandidateManifest) -> Path:
    hexd = man.content_digest().removeprefix("sha256:")[:16]
    return paths.reports / "model-cards" / man.case / f"{man.model_id}-{hexd}.md"


def write_model_card(paths: FactoryPaths, ev: CardEvidence) -> Path:
    """Write the card next to other local reports (regenerated from evidence; not hand-edited)."""
    target = card_path(paths, ev.candidate)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".md.partial")
    tmp.write_text(render_model_card(ev), encoding="utf-8")
    tmp.replace(target)
    return target
