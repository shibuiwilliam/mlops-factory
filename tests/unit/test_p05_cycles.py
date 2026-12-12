"""P05 (design 19 §2, ADR-0079): package cycles of loops/tuning, batch/orchestration and serving/explain.

The graph is P02's (`tests/unit/test_p02_layer_boundaries.py`, loaded by path: one reader of the imports, not
two). Its `import` kind is what runs when a module is imported (module-level imports); `runtime` adds the
lazy, dynamic and named imports.

What P05 changed (import-time: no package of a targeted pair reaches the other when it is imported):

- loops -> tuning: `loops.experiment.searching` imports `tuning` inside the functions that run a search
  (and under `TYPE_CHECKING` for annotations). Importing the search helpers loads neither `tuning` nor
  Optuna.
- batch -> orchestration: the payload base types (`PayloadModel`, `SafeId`, `Note`, `ProfileName`,
  `word_tokens`) moved to the kernel (`contracts.payload_base`); `orchestration.payloads` re-exports the
  same objects and `batch.workflow` declares its payloads from the kernel (sandbox passthrough). Importing
  `batch.workflow` loads no `orchestration`.
- serving -> explain: `FiniteFloat` and `MethodRef` moved to the kernel (`contracts.explanation_base`);
  `explain.contracts` re-exports the same objects and `serving.explain` imports `explain` where an
  explainer is built or runs. Importing `serving.explain` loads no `explain`.

Each is checked on the graph and in a fresh interpreter. The runtime cycles remain (lazy imports, the
pinned `serving.loader`, files outside P05's paths) and are recorded with their reason in `REMAINING`; the
record only shrinks: a new importer fails, and an importer that no longer imports fails until the record
is lowered.

The files whose bytes are pinned (the stage cache's code deps, the evaluator bundle, the case packages) are
compared with the commit P05 started from: P05 changes none of them, so no stage cache key changes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from collections import deque
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from mlops_factory.cases import case_module
from mlops_factory.contracts.contracts import DataContract, EvaluationContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.evaluation.bundle import evaluator_files, loading_files
from mlops_factory.loops.experiment import searching
from mlops_factory.loops.experiment.hypothesis import SCHEMA, ExperimentHypothesis
from mlops_factory.testing import accepted_pins

ROOT = Path(__file__).resolve().parents[2]
P02_TEST = ROOT / "tests" / "unit" / "test_p02_layer_boundaries.py"
PKG = "mlops_factory"

# The commit P05 started from (HEAD when it was claimed). The pinned files must equal it byte for byte.
BASELINE_COMMIT = "862c93421e9978af1154ea227f4fa4dbc9f70cbe"
# code deps that are not source files: the lock is a shared file no feature task writes (hook-enforced); a
# dependency change moves every stage cache key and is reviewed as such, not here.
NOT_SOURCE = frozenset({"uv.lock"})

_M17 = "left for M17 (design 19 §7)"
# (importer package, imported package, graph, importer modules, reason): the edges that still close a
# targeted cycle. `graph` is P02's `import` or `runtime`. Shrink only.
REMAINING: tuple[tuple[str, str, str, frozenset[str], str], ...] = (
    (
        "batch",
        "orchestration",
        "runtime",
        frozenset({"batch.cli"}),
        "`factory batch submit` connects to Temporal (orchestration.worker) and starts the workflow "
        "(orchestration.batch) inside the command; inverted by the Orchestrator port (P08)",
    ),
    (
        "orchestration",
        "batch",
        "import",
        frozenset({"orchestration.batch"}),
        "the batch activities and the worker registration (the kept direction: orchestration runs batch)",
    ),
    (
        "serving",
        "explain",
        "runtime",
        frozenset({"serving.explain"}),
        "the online explainer builds and runs E01's local explanations (lazy imports, the kept direction)",
    ),
    (
        "explain",
        "serving",
        "import",
        frozenset({"explain.report"}),
        "explain.report loads a candidate only through serving.loader.load_predictor (byte-pinned in the "
        "evaluator bundle; tests patch explain.report.load_predictor); explain also reaches serving through "
        "the pinned evaluation.acceptance; " + _M17,
    ),
    (
        "loops",
        "tuning",
        "runtime",
        frozenset({"loops.experiment.controller", "loops.experiment.scope", "loops.experiment.searching"}),
        "lazy imports where a search loop runs (controller, scope.check) and in the search helpers; an "
        "inverted search strategy needs loops/experiment/controller.py and scope.py; " + _M17,
    ),
    (
        "tuning",
        "loops",
        "runtime",
        frozenset({"tuning.cli", "tuning.objective", "tuning.report", "tuning.space"}),
        "the search space is built from loops.experiment.scope.TUNABLES and the objective from devcompare; "
        "the tune CLI and report read the loop ledger",
    ),
)
# (importer package, imported package): no import-time path from the first to the second (any route).
CUT_AT_IMPORT: tuple[tuple[str, str], ...] = (
    ("loops", "tuning"),
    ("batch", "orchestration"),
    ("serving", "explain"),
)


@cache
def _p02() -> ModuleType:
    """P02's graph builder, loaded from its test file (not imported as a test module twice)."""
    spec = importlib.util.spec_from_file_location("_p05_p02_graph", P02_TEST)
    assert spec is not None and spec.loader is not None, f"cannot load {P02_TEST}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _full(name: str) -> str:
    return f"{PKG}.{name}"


def _short(module: str) -> str:
    return module.removeprefix(PKG + ".")


def _kinds(graph: str) -> frozenset[str]:
    return frozenset(_p02().GRAPH_KINDS[graph])


def _package_pairs(graph: str) -> set[tuple[str, str]]:
    p02 = _p02()
    return {(a, b) for a, b in p02.graph_pairs(p02._graph().edges, _kinds(graph), "package") if a != b}


def _path(pairs: Iterable[tuple[str, str]], start: str, goal: str) -> list[str] | None:
    """A shortest path `start` -> `goal` (breadth first), or None."""
    nxt: dict[str, set[str]] = {}
    for a, b in pairs:
        nxt.setdefault(a, set()).add(b)
    came: dict[str, str | None] = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            out: list[str] = []
            at: str | None = node
            while at is not None:
                out.append(at)
                at = came[at]
            return out[::-1]
        for child in sorted(nxt.get(node, ())):
            if child not in came:
                came[child] = node
                queue.append(child)
    return None


def _importers(graph: str, importer: str, imported: str) -> set[str]:
    p02 = _p02()
    return {
        _short(e.importer)
        for e in p02._graph().edges
        if e.kind in _kinds(graph)
        and p02.under(e.importer, _full(importer))
        and p02.under(e.imported, _full(imported))
    }


# ================================================================================ P05-S1: the cycles


def test_p05_s1_the_path_finder_and_the_graph_are_the_ones_measured() -> None:
    assert _path([("a", "b"), ("b", "c"), ("c", "a")], "a", "c") == ["a", "b", "c"]
    assert _path([("a", "b"), ("c", "a")], "a", "c") is None
    # the graph is P02's: its import-time package cycles are the ones its ceiling counts
    p02 = _p02()
    measured = p02.cycle_count(_package_pairs("import"))
    assert measured == p02.cycle_count(p02.graph_pairs(p02._graph().edges, p02.IMPORT_KINDS, "package"))
    # what remains on import-time cycles holds none of the targeted pairs
    for component in p02.strongly_connected(_package_pairs("import")):
        for a, b in CUT_AT_IMPORT:
            assert not (_full(a) in component and _full(b) in component), (a, b, component)


@pytest.mark.parametrize(("importer", "imported"), CUT_AT_IMPORT)
def test_p05_s1_no_import_time_path_between_the_targeted_packages(importer: str, imported: str) -> None:
    pairs = _package_pairs("import")
    a, b = _full(importer), _full(imported)
    assert _path(pairs, a, b) is None, f"import-time path {importer} -> {imported}: {_path(pairs, a, b)}"
    # so the two are not on one import-time cycle, whatever path leads back
    assert not [c for c in _p02().strongly_connected(pairs) if a in c and b in c]
    # and no module of the first imports a module of the second when it is imported
    assert _importers("import", importer, imported) == set()


def _loaded_after_import(module: str, prefixes: tuple[str, ...]) -> list[str]:
    """The modules under `prefixes` a fresh interpreter has loaded after importing `module`."""
    code = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module!r})\n"
        f"prefixes = {prefixes!r}\n"
        "print(json.dumps(sorted(m for m in sys.modules\n"
        "    if any(m == p or m.startswith(p + '.') for p in prefixes))))\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    loaded: list[str] = json.loads(done.stdout.strip().splitlines()[-1])
    return loaded


@pytest.mark.parametrize(
    ("module", "absent"),
    [
        ("mlops_factory.loops.experiment.searching", ("mlops_factory.tuning", "optuna")),
        ("mlops_factory.batch.workflow", ("mlops_factory.orchestration",)),
        ("mlops_factory.serving.explain", ("mlops_factory.explain",)),
        ("mlops_factory.contracts.payload_base", ("temporalio", "mlops_factory.orchestration")),
        ("mlops_factory.contracts.explanation_base", ("mlops_factory.explain", "mlops_factory.serving")),
    ],
)
def test_p05_s1_importing_a_module_loads_nothing_of_the_cut_side(
    module: str, absent: tuple[str, ...]
) -> None:
    """Behaviour, not only the graph: a fresh interpreter imports the module without the other package."""
    assert _loaded_after_import(module, absent) == []


def test_p05_s1_the_moved_types_are_the_same_objects_at_their_old_paths() -> None:
    """Re-exports, not copies: the payload guard's `isinstance(x, PayloadModel)` and the explanation
    report's schema see one class each."""
    from mlops_factory.batch import workflow
    from mlops_factory.contracts import explanation_base, payload_base
    from mlops_factory.explain import contracts as explain_contracts
    from mlops_factory.orchestration import payloads

    for name in (
        "PayloadModel",
        "SafeId",
        "Note",
        "ProfileName",
        "word_tokens",
        "MAX_NOTE",
        "MAX_VALUE_TOKENS",
    ):
        assert getattr(payloads, name) is getattr(payload_base, name), name
    for name in ("PayloadModel", "SafeId", "Note", "ProfileName", "word_tokens"):
        assert getattr(workflow, name) is getattr(payload_base, name), name
    assert issubclass(workflow.BatchJobRequest, payloads.PayloadModel)
    payloads.ensure_payload_safe(payloads.safe_validate(workflow.BatchJobRequest, _request_doc()))
    for name in ("FiniteFloat", "MethodRef"):
        assert getattr(explain_contracts, name) is getattr(explanation_base, name), name
    # the moved rules still refuse what they refused
    assert payload_base.word_tokens("case-pipeline-nlp-0123456789abcdef") == ["case", "pipeline", "nlp"]
    try:
        payloads.safe_validate(workflow.BatchJobRequest, {**_request_doc(), "case": "one-two-three-four"})
    except payloads.PayloadRefused as exc:
        assert exc.code == "invalid_schema"
    else:
        raise AssertionError("an id with four word-like tokens must be refused")


def _request_doc() -> dict[str, object]:
    return {
        "case": "fraud_demo",
        "candidate": "sha256:" + "a" * 64,
        "snapshot": "sha256:" + "b" * 64,
        "job": "sha256:" + "c" * 64,
        "chunk_size": 10,
    }


def _search(root: Path) -> searching.Search:
    d = ROOT / "contracts" / "cases" / "anomaly_demo"
    ev, data = load_document(d / "evaluation.yaml"), load_document(d / "data.yaml")
    assert isinstance(ev, EvaluationContract) and isinstance(data, DataContract)
    return searching.Search(
        root=root,
        case="anomaly_demo",
        model="iforest",
        profile="lite",
        request="req-p05",
        experiment=searching.load_experiment_v2(ROOT, "anomaly_demo"),
        evaluation=ev,
        data=data,
        models=dict(case_module("anomaly_demo").MODELS),
    )


def _range_hypothesis(ranges: dict[str, object]) -> ExperimentHypothesis:
    return ExperimentHypothesis.model_validate(
        {
            "schema_version": SCHEMA,
            "case": "anomaly_demo",
            "model": "iforest",
            "observation": "aggregate dev metric of the incumbent",
            "change": "search the isolation forest",
            "mechanism": "more trees separate failures better",
            "scope": {"params": {}, "ranges": ranges},
            "expected": {"metric": "average_precision", "direction": "increase", "min_effect": 0.01},
            "refute_if": "the paired dev delta CI upper bound is below the predicted minimum effect",
        }
    )


def test_p05_s1_a_search_still_reaches_tuning_when_it_runs(tmp_path: Path) -> None:
    """The deferred imports resolve when a search runs: `Search.space_of` is `tuning.space.build_space` of
    the hypothesis's ranges (same digest as a direct build, a range outside TUNABLES refused as before) and
    `Search.study` opens a `tuning.study.TuningStudy` of that space."""
    from mlops_factory.tuning.space import SearchSpace, SpaceRefusal, build_space
    from mlops_factory.tuning.study import TuningStudy

    bound = [
        n
        for n in ("build_space", "TuningStudy", "DevOnlyObjective", "DevPrediction")
        if hasattr(searching, n)
    ]
    assert bound == [], f"tuning names bound at import time again: {bound}"
    search = _search(tmp_path)
    path = "train.iforest.n_estimators"
    h = _range_hypothesis({path: {"low": 50, "high": 200}})
    space = search.space_of(h)
    direct = build_space(
        "anomaly_demo",
        "iforest",
        search.experiment,
        forbidden_columns=search.data.forbidden_features,
        narrowing={path: {"low": 50, "high": 200}},
        paths=[path],
        models=search.models,
    )
    assert isinstance(space, SearchSpace) and space.digest == direct.digest
    wide = _range_hypothesis({path: {"low": 1, "high": 5000}})  # TUNABLES: 10..1000
    try:
        search.space_of(wide)
    except SpaceRefusal:
        pass
    else:
        raise AssertionError("a range outside TUNABLES must be refused")
    try:
        study = search.study(space)
        assert isinstance(study, TuningStudy) and search.study(space) is study  # cached per space
    finally:
        search.close()
    assert search.studies == {}


def test_p05_s1_the_remaining_cycle_edges_are_recorded_and_only_shrink() -> None:
    problems: list[str] = []
    for importer, imported, graph, recorded, reason in REMAINING:
        assert len(reason.split()) >= 5, f"{importer} -> {imported} needs a real reason"
        found = _importers(graph, importer, imported)
        if found - recorded:
            problems.append(f"{importer} -> {imported} ({graph}): new importers {sorted(found - recorded)}")
        if recorded - found:
            problems.append(
                f"{importer} -> {imported} ({graph}): {sorted(recorded - found)} no longer import it; "
                "remove them from REMAINING"
            )
    assert not problems, "\n".join(problems)


def test_p05_s1_runtime_paths_still_join_the_targeted_packages() -> None:
    """Facts, not claims: in the runtime graph every targeted pair still reaches each other (one strongly
    connected component holds the runtime package graph), so P05 removed no runtime cycle."""
    pairs = _package_pairs("runtime")
    for a, b in (("batch", "orchestration"), ("serving", "explain"), ("loops", "tuning")):
        assert _path(pairs, _full(a), _full(b)) and _path(pairs, _full(b), _full(a)), (a, b)


# ================================================================================ P05-S1: pinned bytes


def _pinned_paths() -> set[str]:
    """Repository-relative paths whose bytes are pinned: every code dep of a pipeline spec, the evaluator
    bundle's files and every file of the case packages."""
    out: set[str] = set()
    for spec_path in sorted((ROOT / "pipelines").glob("*/pipeline.yaml")):
        doc = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        out.update(str(p) for p in doc.get("common_code_deps") or [])
        for stage in doc.get("stages") or []:
            out.update(str(p) for p in stage.get("code_deps") or [])
    package = ROOT / "src" / PKG
    out.update(p.resolve().relative_to(ROOT).as_posix() for p in evaluator_files(package).values())
    # V11: the candidate loading path is pinned per candidate snapshot, no longer in the evaluator bundle
    out.update(p.resolve().relative_to(ROOT).as_posix() for p in loading_files(package).values())
    out.update(
        p.relative_to(ROOT).as_posix()
        for p in (package / "cases").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    return out - NOT_SOURCE


# V16 (ADR-0086): the case packages and pipeline directories were renamed `<case>` -> `<case>_demo`. A renamed
# file is compared with the bytes of its predecessor at the baseline commit (a moved file with the same bytes
# is no change); the changed files are recorded in contracts/pins/accepted-changes.yaml under the new path.
_CASE_DIR = r"(src/mlops_factory/cases|pipelines)/(anomaly|fraud|forecast|recommendation|vision|nlp)"


def _predecessor(path: str) -> str:
    """The path a file had before the V16 rename (the path itself when it was not renamed)."""
    return re.sub(rf"^{_CASE_DIR}_demo/", r"\1/\2/", path)


def _successor(path: str) -> str:
    """The path a file of the baseline commit has since the V16 rename."""
    return re.sub(rf"^{_CASE_DIR}/", r"\1/\2_demo/", path)


def _blob_id(data: bytes) -> str:
    """The git blob id of `data` (what `git ls-tree` prints)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _baseline_blobs(paths: Iterable[str]) -> dict[str, str]:
    """{path: blob} at BASELINE_COMMIT (fails with the reason when git or the commit is missing; no skip)."""
    git = shutil.which("git")
    assert git is not None, "P05-S1 compares the pinned files with git: git is not on PATH"
    have = subprocess.run(
        [git, "rev-parse", "--verify", f"{BASELINE_COMMIT}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert have.returncode == 0, (
        f"baseline commit {BASELINE_COMMIT} is not in this clone: {have.stderr.strip()}"
    )
    listed = subprocess.run(
        [git, "ls-tree", "-r", "-z", BASELINE_COMMIT, "--", "src/mlops_factory", "pipelines"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    blobs: dict[str, str] = {}
    for entry in listed.stdout.split(b"\0"):
        if not entry:
            continue
        meta, _, name = entry.partition(b"\t")
        blobs[_successor(name.decode())] = meta.split()[2].decode()
    wanted = set(paths)
    return {p: b for p, b in blobs.items() if p in wanted or p.startswith(f"src/{PKG}/cases/")}


def test_p05_s1_the_pinned_set_is_the_one_the_keys_hash() -> None:
    pinned = _pinned_paths()
    for must in (
        "src/mlops_factory/pipelines/stage.py",  # every stage's code dep
        "src/mlops_factory/serving/loader.py",  # candidate loading path (LOADING_MEMBERS, V11)
        "src/mlops_factory/evaluation/acceptance.py",
        "src/mlops_factory/cases/fraud_demo/pipeline.py",
        "src/mlops_factory/cases/__init__.py",
    ):
        assert must in pinned, must
    # P05's own files are not pinned (it may change them)
    for own in (
        "src/mlops_factory/loops/experiment/searching.py",
        "src/mlops_factory/serving/explain.py",
        "src/mlops_factory/explain/report.py",
        "src/mlops_factory/batch/workflow.py",
        "src/mlops_factory/orchestration/payloads.py",
    ):
        assert own not in pinned, own
    assert _blob_id(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"  # git's empty blob


def test_p05_s1_pinned_files_are_byte_identical_to_the_baseline() -> None:
    pinned = _pinned_paths()
    baseline = _baseline_blobs(pinned)
    # a change recorded with its exact digest as a human decision (M17) is not a change here
    changed = sorted(
        p
        for p in pinned
        if p in baseline
        and _blob_id((ROOT / p).read_bytes()) != baseline[p]
        and not accepted_pins.accepted(p, (ROOT / p).read_bytes())
    )
    added = sorted(
        p for p in pinned if p not in baseline and not accepted_pins.accepted(p, (ROOT / p).read_bytes())
    )
    removed = sorted(p for p in baseline if not (ROOT / p).is_file())
    assert not changed, f"pinned files changed since {BASELINE_COMMIT[:12]}: {changed}"
    assert not added, f"files added to a pinned set since {BASELINE_COMMIT[:12]}: {added}"
    assert not removed, f"pinned files removed since {BASELINE_COMMIT[:12]}: {removed}"
