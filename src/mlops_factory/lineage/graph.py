"""Provenance graph over factory documents and query functions (R02).

Nodes are documents from the lineage store and the data-manifest index (data manifests,
trial specs, run records, candidates, evaluation reports, permits, releases, predictions,
feedback, contracts). An edge points from a document to what it was derived from or depends
on, using the references the documents carry (digests, and the trial key / job id / release
id / prediction id / feedback id where the contract uses ids). A reference that resolves to
nothing becomes a `missing` node, so a gap is reported instead of silently shortening a trace.

This holds the provenance MLflow does not: data and split manifests with their transforms and
parents, review labels derived from feedback events, snapshots derived from review labels,
and which trial/run/candidate consumed them. Typical queries:

- `trace_to_raw(graph, digest)`: candidate -> run -> trial -> split -> raw (all paths),
  and from a prediction or feedback event back through release/candidate to raw data;
- `downstream_paths(graph, feedback_digest, ...)`: feedback -> review labels -> new snapshot
  -> next trial -> next run -> next candidate;
- `dependents(graph, digest, kind)`: e.g. every candidate built on a raw asset (impact of a
  deletion or a defect in that data).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from mlops_factory.contracts.base import FactoryModel
from mlops_factory.contracts.contracts import CONTRACT_MODELS
from mlops_factory.contracts.manifests import (
    CandidateManifest,
    CandidateManifestV2,
    DataManifest,
    EvaluationReport,
    FeedbackEvent,
    PredictionEvent,
    ReleaseManifest,
    ReleasePermit,
    RunRecord,
    TransformRef,
    TrialSpec,
    TrialSpecV2,
)
from mlops_factory.lineage.docs import RAW_KINDS, DocStore, ManifestIndex
from mlops_factory.paths import FactoryPaths

KIND: dict[type[FactoryModel], str] = {
    DataManifest: "data",
    TrialSpec: "trial",
    TrialSpecV2: "trial",
    RunRecord: "run",
    CandidateManifest: "candidate",
    CandidateManifestV2: "candidate",
    EvaluationReport: "evaluation",
    ReleasePermit: "permit",
    ReleaseManifest: "release",
    PredictionEvent: "prediction",
    FeedbackEvent: "feedback",
    **{m: "contract" for m in CONTRACT_MODELS.values()},
}


@dataclass(frozen=True)
class Node:
    id: str  # the document digest, or "<ref-kind>:<id>" for an unresolved id reference
    # data | trial | run | candidate | evaluation | permit | release | prediction | feedback | missing
    kind: str
    label: str
    doc: FactoryModel | None = None

    @property
    def missing(self) -> bool:
        return self.doc is None

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "label": self.label}


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    relation: str


@dataclass
class LineageGraph:
    nodes: dict[str, Node] = field(default_factory=dict)
    out_edges: dict[str, list[Edge]] = field(default_factory=dict)
    in_edges: dict[str, list[Edge]] = field(default_factory=dict)

    def node(self, node_id: str) -> Node:
        return self.nodes[node_id]

    def add_node(self, node: Node) -> None:
        old = self.nodes.get(node.id)
        if old is None or (old.missing and not node.missing):
            self.nodes[node.id] = node

    def add_edge(self, src: str, dst: str, relation: str, *, missing_label: str | None = None) -> None:
        if dst not in self.nodes:
            self.add_node(Node(id=dst, kind="missing", label=missing_label or dst))
        e = Edge(src, dst, relation)
        if e not in self.out_edges.setdefault(src, []):
            self.out_edges[src].append(e)
            self.in_edges.setdefault(dst, []).append(e)

    def parents(self, node_id: str) -> list[Node]:
        return [self.nodes[e.dst] for e in self.out_edges.get(node_id, [])]

    def children(self, node_id: str) -> list[Node]:
        return [self.nodes[e.src] for e in self.in_edges.get(node_id, [])]

    def find(self, kind: str | None = None, predicate: Callable[[Node], bool] | None = None) -> list[Node]:
        return [
            n
            for n in sorted(self.nodes.values(), key=lambda n: (n.kind, n.label, n.id))
            if (kind is None or n.kind == kind) and (predicate is None or predicate(n))
        ]


def _label(doc: FactoryModel) -> str:
    if isinstance(doc, DataManifest):
        return f"{doc.asset_id} ({doc.kind})"
    if isinstance(doc, TrialSpec | TrialSpecV2):
        return f"trial {doc.trial_key}"
    if isinstance(doc, RunRecord):
        return f"run {doc.job_id} (attempt {doc.attempt}, {doc.state})"
    if isinstance(doc, CandidateManifestV2):
        backend = doc.inference_backend
        return f"candidate.v2 {doc.case}/{doc.model_id} ({backend.kind} {backend.version})"
    if isinstance(doc, CandidateManifest):
        return f"candidate {doc.case}/{doc.model_id}"
    if isinstance(doc, EvaluationReport):
        return f"evaluation {doc.verdict}"
    if isinstance(doc, ReleasePermit):
        return f"permit {doc.permit_id}"
    if isinstance(doc, ReleaseManifest):
        return f"release {doc.release_id} ({doc.slot})"
    if isinstance(doc, PredictionEvent):
        return f"prediction {doc.prediction_id}"
    if isinstance(doc, FeedbackEvent):
        return f"feedback {doc.feedback_id} (v{doc.version}, {doc.source})"
    case = getattr(doc, "case", "")
    return f"{type(doc).__name__} {case}".strip()


def build_graph(paths: FactoryPaths, store: DocStore | None = None) -> LineageGraph:
    store = store or DocStore.for_paths(paths)
    index = ManifestIndex.load(paths, store)
    docs: dict[str, FactoryModel] = {d: m for d, m in index.manifests.items()}
    for d, doc in store.iter():
        docs.setdefault(d, doc)
    return graph_from_documents(docs)


def graph_from_documents(docs: dict[str, FactoryModel]) -> LineageGraph:
    g = LineageGraph()
    trials: dict[str, str] = {}
    runs: dict[str, list[str]] = {}
    releases: dict[str, str] = {}
    predictions: dict[str, str] = {}
    feedback: dict[str, list[str]] = {}
    for d, doc in docs.items():
        kind = next((k for t, k in KIND.items() if isinstance(doc, t)), "document")
        g.add_node(Node(id=d, kind=kind, label=_label(doc), doc=doc))
        if isinstance(doc, TrialSpec | TrialSpecV2):
            trials[doc.trial_key] = d
        elif isinstance(doc, RunRecord):
            runs.setdefault(doc.job_id, []).append(d)
        elif isinstance(doc, ReleaseManifest):
            releases[doc.release_id] = d
        elif isinstance(doc, PredictionEvent):
            predictions[doc.prediction_id] = d
        elif isinstance(doc, FeedbackEvent):
            feedback.setdefault(doc.feedback_id, []).append(d)

    def ref(src: str, key: str | None, table: dict[str, str], ref_kind: str, relation: str) -> None:
        if key is None:
            return
        g.add_edge(src, table.get(key, f"{ref_kind}:{key}"), relation, missing_label=f"{ref_kind} {key}")

    for d, doc in docs.items():
        if isinstance(doc, DataManifest):
            for p in doc.parents:
                g.add_edge(d, p, "derived_from")
        elif isinstance(doc, TrialSpec | TrialSpecV2):
            g.add_edge(d, doc.inputs.split_manifest, "uses_split")
            if doc.inputs.data_manifest != doc.inputs.split_manifest:
                g.add_edge(d, doc.inputs.data_manifest, "uses_data")
            for c in doc.inputs.contract_digests.values():
                if c in docs:
                    g.add_edge(d, c, "governed_by")
        elif isinstance(doc, RunRecord):
            ref(d, doc.trial_key, trials, "trial", "executes")
        elif isinstance(doc, CandidateManifest | CandidateManifestV2):
            run_ids = [
                r
                for r in runs.get(doc.run.job_id, [])
                if getattr(docs[r], "trial_key", None) == doc.run.trial_key
            ]
            if run_ids:
                for r in run_ids:
                    g.add_edge(d, r, "frozen_from")
            else:
                g.add_edge(d, f"run:{doc.run.job_id}", "frozen_from", missing_label=f"run {doc.run.job_id}")
            g.add_edge(d, doc.split_manifest, "uses_split")
            for c in doc.contracts.values():
                if c in docs:
                    g.add_edge(d, c, "governed_by")
        elif isinstance(doc, EvaluationReport):
            g.add_edge(d, doc.candidate, "evaluates")
            if doc.baseline_candidate is not None:
                g.add_edge(d, doc.baseline_candidate, "compares_with")
            g.add_edge(d, doc.data_manifest, "evaluated_on")
            if doc.evaluation_contract in docs:
                g.add_edge(d, doc.evaluation_contract, "governed_by")
        elif isinstance(doc, ReleasePermit):
            g.add_edge(d, doc.candidate, "permits")
            g.add_edge(d, doc.evaluation_report, "justified_by")
        elif isinstance(doc, ReleaseManifest):
            g.add_edge(d, doc.candidate, "deploys")
            g.add_edge(d, doc.permit, "authorized_by")
            ref(d, doc.recovery_release, releases, "release", "recovers_to")
        elif isinstance(doc, PredictionEvent):
            ref(d, doc.release_id, releases, "release", "served_by")
            g.add_edge(d, doc.candidate, "predicted_with")
        elif isinstance(doc, FeedbackEvent):
            ref(d, doc.prediction_id, predictions, "prediction", "labels")
            if doc.corrects is not None:
                targets = [f for f in feedback.get(doc.corrects, []) if f != d]
                for t in targets or [f"feedback:{doc.corrects}"]:
                    g.add_edge(d, t, "corrects", missing_label=f"feedback {doc.corrects}")
    return g


# ----------------------------------------------------------------------------- queries


def _walk(
    g: LineageGraph,
    start: str,
    step: Callable[[str], list[Edge]],
    nxt: Callable[[Edge], str],
    stop: Callable[[Node], bool],
    relations: frozenset[str] | None,
    limit: int,
) -> list[list[Node]]:
    """All simple paths from `start` until `stop` or a dead end (bounded by `limit`)."""
    paths: list[list[Node]] = []
    stack: list[list[str]] = [[start]]
    while stack and len(paths) < limit:
        path = stack.pop()
        here = path[-1]
        node = g.nodes[here]
        edges = [e for e in step(here) if relations is None or e.relation in relations]
        onward = [nxt(e) for e in edges if nxt(e) not in path]
        if (len(path) > 1 and stop(node)) or not onward:
            paths.append([g.nodes[i] for i in path])
            continue
        for n in reversed(onward):
            stack.append([*path, n])
    return paths


def upstream_paths(
    g: LineageGraph,
    start: str,
    *,
    stop: Callable[[Node], bool] = lambda n: False,
    relations: Iterable[str] | None = None,
    limit: int = 10_000,
) -> list[list[Node]]:
    rel = frozenset(relations) if relations is not None else None
    return _walk(g, start, lambda i: g.out_edges.get(i, []), lambda e: e.dst, stop, rel, limit)


def downstream_paths(
    g: LineageGraph,
    start: str,
    *,
    stop: Callable[[Node], bool] = lambda n: False,
    relations: Iterable[str] | None = None,
    limit: int = 10_000,
) -> list[list[Node]]:
    rel = frozenset(relations) if relations is not None else None
    return _walk(g, start, lambda i: g.in_edges.get(i, []), lambda e: e.src, stop, rel, limit)


def _closure(g: LineageGraph, start: str, step: Callable[[str], list[Node]]) -> list[Node]:
    seen = {start}
    out: list[Node] = []
    q = deque([start])
    while q:
        for n in step(q.popleft()):
            if n.id not in seen:
                seen.add(n.id)
                out.append(n)
                q.append(n.id)
    return out


def ancestors(g: LineageGraph, node_id: str) -> list[Node]:
    return _closure(g, node_id, g.parents)


def descendants(g: LineageGraph, node_id: str) -> list[Node]:
    return _closure(g, node_id, g.children)


def is_raw(n: Node) -> bool:
    """A root of the data lineage: a raw/synthetic/fixture asset or a manifest without parents."""
    return isinstance(n.doc, DataManifest) and (n.doc.kind in RAW_KINDS or not n.doc.parents)


# Provenance follows derivation and use; contract edges ("governed_by") are not data lineage.
TRACE_RELATIONS = frozenset(
    {
        "derived_from",
        "uses_split",
        "uses_data",
        "executes",
        "frozen_from",
        "evaluates",
        "compares_with",
        "evaluated_on",
        "permits",
        "justified_by",
        "deploys",
        "authorized_by",
        "served_by",
        "predicted_with",
        "labels",
        "corrects",
    }
)


@dataclass(frozen=True)
class Provenance:
    start: Node
    paths: tuple[tuple[Node, ...], ...]
    raw: tuple[Node, ...]
    missing: tuple[Node, ...]
    transforms: tuple[TransformRef, ...]

    @property
    def complete(self) -> bool:
        return bool(self.raw) and not self.missing

    def chains(self) -> list[list[str]]:
        return [[n.kind for n in p] for p in self.paths]

    def as_dict(self) -> dict[str, Any]:
        return {
            "start": self.start.as_dict(),
            "complete": self.complete,
            "paths": [[n.as_dict() for n in p] for p in self.paths],
            "raw": [n.as_dict() for n in self.raw],
            "missing": [n.as_dict() for n in self.missing],
            "transforms": [t.model_dump(mode="json") for t in self.transforms],
        }


def trace_to_raw(g: LineageGraph, start: str) -> Provenance:
    """Every upstream path from `start` to raw data (or to a gap), with the transforms used."""
    if start not in g.nodes:
        raise KeyError(f"{start} is not in the lineage graph")
    paths = [
        p
        for p in upstream_paths(g, start, stop=is_raw, relations=TRACE_RELATIONS)
        if len(p) > 1 and (is_raw(p[-1]) or p[-1].missing)
    ]
    nodes = {n.id: n for p in paths for n in p}
    transforms: list[TransformRef] = []
    for n in nodes.values():
        for t in getattr(n.doc, "transforms", []) or []:
            if t not in transforms:
                transforms.append(t)
    return Provenance(
        start=g.nodes[start],
        paths=tuple(tuple(p) for p in paths),
        raw=tuple(n for n in nodes.values() if is_raw(n)),
        missing=tuple(n for n in nodes.values() if n.missing),
        transforms=tuple(transforms),
    )


def trace_candidate_to_raw(g: LineageGraph, candidate: str) -> Provenance:
    """candidate -> run -> trial -> split -> ... -> raw (only through the producing run)."""
    node = g.nodes.get(candidate)
    if node is None or node.kind != "candidate":
        raise KeyError(f"{candidate} is not a candidate in the lineage graph")
    full = trace_to_raw(g, candidate)
    via_run = tuple(p for p in full.paths if len(p) > 1 and p[1].kind in ("run", "missing"))
    nodes = {n.id: n for p in via_run for n in p}
    return Provenance(
        start=node,
        paths=via_run,
        raw=tuple(n for n in nodes.values() if is_raw(n)),
        missing=tuple(n for n in nodes.values() if n.missing),
        transforms=full.transforms,
    )


def feedback_to_next_runs(g: LineageGraph, feedback: str) -> list[list[Node]]:
    """Paths feedback -> review labels -> snapshot -> trial -> run (-> candidate ...)."""
    node = g.nodes.get(feedback)
    if node is None or node.kind != "feedback":
        raise KeyError(f"{feedback} is not a feedback event in the lineage graph")
    paths = downstream_paths(
        g, feedback, relations=("derived_from", "uses_split", "uses_data", "executes", "frozen_from")
    )
    return [p for p in paths if any(n.kind == "run" for n in p)]


def dependents(g: LineageGraph, node_id: str, kind: str) -> list[Node]:
    """Documents of `kind` that (transitively) depend on `node_id`."""
    return [n for n in descendants(g, node_id) if n.kind == kind]


def prediction_lineage(g: LineageGraph, prediction_id: str) -> Provenance:
    hits = g.find("prediction", lambda n: getattr(n.doc, "prediction_id", None) == prediction_id)
    if not hits:
        raise KeyError(f"prediction {prediction_id} is not recorded")
    return trace_to_raw(g, hits[0].id)


def describe(path: Iterable[Node]) -> str:
    return " -> ".join(n.label for n in path)
