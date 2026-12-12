"""The six cases: contract versions, baseline and comparison models, current candidate (Y02).

Contract documents are read with the project's own strict loader (`contracts.registry.load_document`):
only the schema version, the content digest and, from the newest experiment contract, the model ids
and roles are shown. Nothing of a contract's text (owners, loss assumptions, budgets) is returned.
A contract that does not parse is `refused` (unreadable), a case with no contract directory is
`not_measured` (unavailable).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.contracts.registry import DocumentError, load_document
from mlops_factory.obs.dashboard.model import Dashboard
from mlops_factory.paths import FactoryPaths

from . import candidates as cand
from .build import (
    Sources,
    dash_source,
    measure_of,
    measured_value,
    missing_value,
    refused_measure,
)
from .files import contract_refused, there
from .models import CaseItem, ContractEntry, Measure, Reason
from .scope import NONE, NOTE_DOCUMENTS, Selector

EXPERIMENT_DOCS = ("experiment.v2", "experiment")  # the newest version first


def _rel(paths: FactoryPaths, p: Path) -> str:
    try:
        return p.relative_to(paths.root).as_posix()
    except ValueError:
        return p.name


def contract_dir(paths: FactoryPaths, case: str) -> Path:
    return paths.root / "contracts" / "cases" / case


def _entries(paths: FactoryPaths, case: str, src: Sources) -> tuple[list[ContractEntry], dict[str, object]]:
    """The contract entries of a case, and the parsed documents by file stem (for the models)."""
    directory = contract_dir(paths, case)
    docs: dict[str, object] = {}
    if not directory.is_dir():
        return [], docs
    out: list[ContractEntry] = []
    for path in sorted(directory.glob("*.yaml")):
        rel = _rel(paths, path)
        try:
            # the loader reads whatever is there (a pipe would block it for ever): looked at first
            if contract_refused(paths.root, path):
                raise DocumentError("not a plain file")
            doc = load_document(path)
            digest = doc.content_digest()
        except (DocumentError, OSError, ValueError, UnicodeDecodeError):
            sid = src.book.file(rel, None, kind="document", note="contract document that does not parse")
            out.append(
                ContractEntry(
                    name=_contract_name(path.stem),  # ty: ignore[invalid-argument-type]
                    version=refused_measure(
                        "contract_version", "unreadable", "schema_version", [sid], src=src
                    ),
                    digest=refused_measure("contract_digest", "unreadable", "digest", [sid], src=src),
                )
            )
            continue
        sid = src.book.file(rel, digest, kind="document", note="contract document")
        docs[path.stem] = doc
        out.append(
            ContractEntry(
                name=_contract_name(path.stem),  # ty: ignore[invalid-argument-type]
                version=measured_value(
                    "contract_version", str(getattr(doc, "schema_version", "")), "schema_version", [sid], src
                ),
                digest=measured_value("contract_digest", digest, "digest", [sid], src),
            )
        )
    return out, docs


def _models(
    paths: FactoryPaths, case: str, docs: dict[str, object], entries: list[ContractEntry], src: Sources
) -> tuple[Measure, list[Measure]]:
    directory = contract_dir(paths, case)
    for stem in EXPERIMENT_DOCS:
        path = directory / f"{stem}.yaml"
        doc = docs.get(stem)
        rel = _rel(paths, path)
        if doc is None:
            # present but not read (it did not parse, or is not a plain file): refused, not guessed
            if there(path):
                sid = src.book.file(
                    rel, None, kind="document", note="experiment contract that does not parse"
                )
                return (
                    refused_measure("baseline_model", "unreadable", "model_id", [sid], src=src),
                    [],
                )
            continue
        digest = doc.content_digest()  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
        sid = src.book.file(rel, digest, kind="document", note="experiment contract (models and roles)")
        baseline: Measure | None = None
        comparisons: list[Measure] = []
        for m in getattr(doc, "models", []):
            if m.role == "baseline" and baseline is None:
                baseline = measured_value("baseline_model", m.id, "model_id", [sid], src)
            elif m.role == "comparison":
                comparisons.append(measured_value("comparison_model", m.id, "model_id", [sid], src))
        if baseline is None:
            baseline = missing_value("baseline_model", "not_recorded", "model_id", [sid], src)
        return baseline, comparisons
    dsid = src.book.file(
        _rel(paths, directory),
        None,
        kind="directory",
        present=directory.is_dir(),
        note="no experiment contract of this case",
    )
    return missing_value("baseline_model", "unavailable", "model_id", [dsid], src), []


def _contract_name(stem: str) -> str:
    known = ("autonomy", "business", "data", "deployment", "evaluation", "experiment", "experiment.v2")
    return stem if stem in known else "other"


def _not_this_model(paths: FactoryPaths, case: str, current: Any, sel: Selector) -> tuple[Reason, str] | None:
    """Why the newest release record cannot be shown as the current candidate of the selected model, as
    (reason, note), or None when it serves that model (or no model was asked for, or no release is recorded).

    Only a verified candidate document of this case that names another model proves "serves another model"
    (found by its digest, whatever the cut of the scan); a release that names no candidate, one that is not in
    the store and one whose document cannot be verified are each said as such, never as "another model"."""
    if sel.model is None or current is None:
        return None
    named = current.label("candidate")
    if not named:
        return "not_recorded", "the record names none"
    rec = cand.find(paths, named)
    if rec is None:
        return "unavailable", "candidate not in the lineage store"
    if rec.integrity != "verified" or rec.case != case or rec.model_id is None:
        return "unavailable", "the document is listed by its digest only: no field of it is shown"
    if rec.model_id != sel.model:
        return "not_recorded", "the newest release serves another model of this case"
    return None


def case_items(
    paths: FactoryPaths,
    dash: Dashboard,
    result: cand.ScanResult,
    src: Sources,
    sel: Selector = NONE,
    *,
    unread: bool = False,
) -> list[CaseItem]:
    """The case items; with a selection only the project's, and with a model only what belongs to that
    model: its comparison model, its candidates (newest, counted), and the current candidate when the
    newest release serves it (else the current candidate is `not_recorded` with the note that says why).
    `unread`: a candidate document is not read, so which case it belongs to is not known and no case's count
    or newest candidate is."""
    dash_sid = dash_source(src)
    store_present = cand.stored(paths)
    store_sid = src.book.file(
        _rel(paths, paths.lineage / "docs"),
        None,
        kind="directory",
        present=store_present,
        note="candidate documents (candidate-v1, candidate-v2)",
    )
    items: list[CaseItem] = []
    for case in CASES:
        if sel.project is not None and case != sel.project:
            continue
        entries, docs = _entries(paths, case, src)
        baseline, comparisons = _models(paths, case, docs, entries, src)
        if sel.model is not None:
            comparisons = [c for c in comparisons if c.value == sel.model]
        current = next(
            (
                r
                for r in dash.rows
                if r.section == "releases" and r.label("case") == case and r.label("current") == "yes"
            ),
            None,
        )
        unshown = _not_this_model(paths, case, current, sel)
        if unshown is not None:
            reason, note = unshown
            current_candidate = missing_value(
                "current_candidate",
                reason,
                "digest",
                [dash_sid],
                src,
                note=note,
            )
            route_generation = missing_value(
                "route_generation",
                reason,
                "generation",
                [dash_sid],
                src,
                note=note,
            )
        elif current is not None and current.label("candidate"):
            digest = current.label("candidate") or ""
            current_candidate = measured_value(
                "current_candidate",
                digest,
                "digest",
                list(current.values[0].sources),
                src,
                note="the candidate of the newest release record",
            )
            gen = next((v for v in current.values if v.metric == "route_generation"), None)
            route_generation = (
                measure_of(gen, src)
                if gen is not None
                else missing_value("route_generation", "not_recorded", "generation", [dash_sid], src)
            )
        else:
            current_candidate = missing_value(
                "current_candidate", "not_recorded", "digest", [dash_sid], src, note="no release recorded"
            )
            route_generation = missing_value(
                "route_generation", "not_recorded", "generation", [dash_sid], src, note="no release recorded"
            )
        mine = [
            r for r in result.records if r.case == case and (sel.model is None or r.model_id == sel.model)
        ]
        if unread:  # the newest may be the document that is not read
            newest_candidate = refused_measure(
                "newest_candidate", "unreadable", "digest", [store_sid], note=NOTE_DOCUMENTS, src=src
            )
        elif sel.model is not None and result.truncated:  # the model's newest may be unread
            newest_candidate = missing_value(
                "newest_candidate",
                "unavailable",
                "digest",
                [store_sid],
                src,
                note="the list is longer than what was read: only the newest documents were read",
            )
        elif mine:
            newest = mine[0]
            sid = src.book.file(newest.path, newest.digest, kind="document", note="newest candidate")
            newest_candidate = measured_value("newest_candidate", newest.digest, "digest", [sid], src)
        else:
            newest_candidate = missing_value(
                "newest_candidate", "not_measured", "digest", [store_sid], src, note="no candidate frozen"
            )
        if unread:
            candidate_count = refused_measure(
                "candidate_count", "unreadable", "count", [store_sid], note=NOTE_DOCUMENTS, src=src
            )
        elif store_present and result.truncated:  # a case's size is only known from the documents read
            candidate_count = missing_value(
                "candidate_count",
                "unavailable",
                "count",
                [store_sid],
                src,
                note="the list is longer than what was read: only the newest documents were read",
            )
        elif store_present:
            candidate_count = measured_value(
                "candidate_count", len(mine), "count", [store_sid], src, n=len(mine)
            )
        else:
            candidate_count = missing_value(
                "candidate_count", "unavailable", "count", [store_sid], src, note="no candidate store"
            )
        items.append(
            CaseItem(
                case=case,  # ty: ignore[invalid-argument-type]
                contracts=entries,
                baseline_model=baseline,
                comparison_models=comparisons,
                current_candidate=current_candidate,
                route_generation=route_generation,
                newest_candidate=newest_candidate,
                candidate_count=candidate_count,
            )
        )
    return items
