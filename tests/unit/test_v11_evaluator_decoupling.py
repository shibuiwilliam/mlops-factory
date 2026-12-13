"""V11 (M17): a new evaluator version, separate from serving and the loaders table (ADR-0079, design 19 §7).

V11-S1  The new evaluator recomputes the same metrics from saved predictions, the evidence of the old version
        is never rewritten, and the new evaluator refuses an old pin, stating that a re-pin is required.

The old evaluator is the code of the base commit (`BASE_COMMIT`, the last commit before V11: `git archive`
of its `src`, extracted into a temporary directory and put first on `sys.path` of a `python -I` child), never
a copy kept in this file. The new one is the working tree, in this process.

* Separate from serving: version 2's file set (`bundle.LAYOUT`) holds what computes the evaluation and not
  the candidate loading path (`serving/loader.py`, `interfaces/predictor.py` with its `LOADERS` table): a
  change there leaves the evaluator digest as it is, a change to a metric does not; the loading path is
  still checked in the running process. The digest version 1 gives a source tree, computed with the
  constants of version 2's module, is the digest the old code itself reports for that tree.
* Same metrics, every case: for each of the six evaluation contracts (the real files), synthetic labels,
  slice masks, CI keys and frozen parameters, and the predictions of a candidate and a baseline as the
  models return them (floats, class ids, lists of item ids). The old evaluator computes the gate and slice
  estimates from those values (as version 1 did, in memory); the new one stores them, reads them back from
  the stored file (`saved`) and computes from what it read (`acceptance.judge`). The results are equal,
  value for value (no tolerance), in update and initial mode.
* Same metrics, a real acceptance run: a temporary anomaly project (synthetic fixture readings, structure
  checks only, never performance evidence) with a trained baseline and isolation forest. The old evaluator
  runs the acceptance of the forest against the baseline (its report is version 1's evidence). The new one
  (a) recomputes that report from its saved predictions (`recheck`): the same metrics and, rebuilt with the
  report's own evaluator digest, the same report digest, without loading a candidate or writing a file;
  and (b) after the evaluation_owner's re-pin, evaluates the same model frozen under another snapshot: its
  metric and slice estimates equal the old report's.
* Since V16 (ADR-0086) the old evaluator's evidence is of the old case id (`anomaly`): the base commit's own
  project builder and evaluator write it, and it is added to a project of the current code (`anomaly_demo`),
  as in a project evaluated before the switch. The working tree's evaluator refuses to recheck such a record
  (`case_not_supported`), so the recomputation of the old report is the body of `recheck_report` applied to
  it (`_recompute_old_report`), and the evaluation after the re-pin is of the `anomaly_demo` candidate.
* Old evidence: the version 1 bundle still verifies with its own members (the loading path included), the
  old report is returned unchanged on a resend, is never current evidence again (the problem names the
  version and the re-pin), and every file the old run wrote keeps its bytes through everything the new
  evaluator does here.
* Refusal: a new admission on the holdout pinned to version 1 is refused (`evaluator_changed`, the code
  the intake and the console already know) with a detail naming both versions and the re-pin by the
  evaluation_owner, before any holdout slot is used; the agent cannot re-pin.
* Comments: the Japanese comments K15 left in two pinned files (`ALLOWED` there: `cases/nlp_demo/evaldata.py`,
  `evaluation/case_adapters.py`) are English now, and their code (tokens without comments and docstrings)
  is the base commit's.

Labels and per-row values stay inside the test; assertions compare digests, names, counts and aggregates.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import textwrap
import tokenize
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlops_factory import caseids
from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.contracts import DataContract, EvaluationContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation import acceptance, case_adapters, recheck
from mlops_factory.evaluation import bundle as eb
from mlops_factory.evaluation import saved as sv
from mlops_factory.evaluation.cases import AcceptanceInputs, AnomalyAdapter
from mlops_factory.evaluation.intake import EvaluationRefused, Intake, holdout_identity
from mlops_factory.evaluation.metrics import as_ranking_array
from mlops_factory.evaluation.report import HoldoutUse, build_report
from mlops_factory.interfaces.evaluation import load_report, report_path
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import ActorClaim, OperationRequest, PolicyContext, hash_token, load_policy
from mlops_factory.testing import anomaly_demo as anomaly_project

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "src" / "mlops_factory"
# the last commit before V11: its evaluator is version 1 (`serving/loader.py` among its members)
BASE_COMMIT = "bb499025c183059e4619caeb91aae37265a8a1bc"
CASES = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
N_ROWS = 400
SEED = 20261205
K15_PINNED = ("src/mlops_factory/cases/nlp_demo/evaldata.py", "src/mlops_factory/evaluation/case_adapters.py")
JAPANESE = re.compile("[　-〿぀-ゟ゠-ヿㇰ-ㇿ㐀-䶿一-鿿豈-﫿＀-￯]")


# ============================================================================ the base commit's code


def _base_sources(into: Path) -> Path:
    """The `src` tree of the base commit, extracted from git (never the working tree).

    `contracts`, `pyproject.toml` and `uv.lock` of the base commit come with it: the base commit's own
    project builder (`testing.anomaly`) takes them from the repository root next to `src`."""
    archive = into / "base.tar"
    with archive.open("wb") as out:
        run = subprocess.run(
            [
                "git",
                "-C",
                str(ROOT),
                "archive",
                "--format=tar",
                BASE_COMMIT,
                "src",
                "contracts",
                "pyproject.toml",
                "uv.lock",
            ],
            stdout=out,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
    assert run.returncode == 0, run.stderr.decode(errors="replace")[-800:]
    target = into / "base"
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    package = target / "src" / "mlops_factory"
    bundle_src = (package / "evaluation" / "bundle.py").read_text(encoding="utf-8")
    assert 'LAYOUT = "factory.evaluator-bundle/v1"' in bundle_src  # really before V11
    assert not (package / "evaluation" / "saved.py").exists()
    return target / "src"


def _child(script: str, args: list[str], home: Path) -> dict[str, Any]:
    """Run `script` in a `python -I` child; it writes its JSON result to the last argument."""
    out = Path(args[-1])
    env = {"FACTORY_NO_NETWORK": "1", "HOME": str(home), "PATH": "/usr/bin:/bin"}
    run = subprocess.run(
        [sys.executable, "-I", "-c", script, *args],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=600,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    doc: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return doc


@pytest.fixture(scope="module")
def base_src(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _base_sources(tmp_path_factory.mktemp("v11-base"))


# ============================================================================ the anomaly project


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A project of the current code (case `anomaly_demo`) with a baseline, the forest and the forest again
    under another source snapshot, all frozen."""
    root = anomaly_project.make_project(tmp_path_factory.mktemp("v11-template"))
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    ids = {"request_id": "req-freeze", "budget_reservation_id": "res-freeze"}
    baseline = freeze_candidate(
        root,
        "baseline",
        store,
        request_id=ids["request_id"],
        budget_reservation_id=ids["budget_reservation_id"],
    ).digest
    iforest = freeze_candidate(
        root,
        "iforest",
        store,
        request_id=ids["request_id"],
        budget_reservation_id=ids["budget_reservation_id"],
    ).digest
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "variant.txt").write_text("the same model under another source snapshot\n")
    variant = freeze_candidate(
        root,
        "iforest",
        store,
        emit_lineage=False,
        request_id=ids["request_id"],
        budget_reservation_id=ids["budget_reservation_id"],
    ).digest
    assert len({baseline, iforest, variant}) == 3
    return {"root": root, "baseline": baseline, "iforest": iforest, "variant": variant}


# V16 (ADR-0086): the old evaluator reads only the old case ids (`anomaly`), so the evidence of version 1 is
# written by the base commit's own code, in a child process, on a project of the old id built by the base
# commit's own project builder (`testing.anomaly`). The template above (the current code, `anomaly_demo`) is
# the project the current evaluator works on; `_graft_old_evidence` puts the old evidence into it, which is
# what a project that was evaluated before the switch looks like afterwards: old-id records and files next
# to the files of the `<case>_demo` case.
OLD_PROJECT = textwrap.dedent(
    """
    import json, sys
    src, base, out = sys.argv[1:4]
    sys.path.insert(0, src)
    from pathlib import Path
    import mlops_factory
    from mlops_factory.cases.anomaly.candidate import freeze_candidate
    from mlops_factory.testing import anomaly as project

    assert mlops_factory.__file__.startswith(src), mlops_factory.__file__
    root = project.make_project(Path(base))
    project.stage_inputs(root)
    store = project.local_store(root)
    project.train(root, store)
    ids = {"request_id": "req-freeze", "budget_reservation_id": "res-freeze"}
    baseline = freeze_candidate(root, "baseline", store, **ids).digest
    iforest = freeze_candidate(root, "iforest", store, **ids).digest
    Path(out).write_text(json.dumps({"root": str(root), "baseline": baseline, "iforest": iforest}))
    """
)


OLD_ACCEPTANCE = textwrap.dedent(
    """
    import json, sys
    src, root, candidate, baseline, out = sys.argv[1:6]
    sys.path.insert(0, src)
    from pathlib import Path
    import mlops_factory
    from mlops_factory.evaluation import bundle as eb
    from mlops_factory.evaluation.acceptance import run_acceptance
    from mlops_factory.paths import FactoryPaths

    paths = FactoryPaths(Path(root))
    res = run_acceptance(paths, candidate, request_id="req-old", baseline=baseline)
    files = {rel: str(p) for rel, p in eb.evaluator_files().items()}
    Path(out).write_text(json.dumps({
        "source": mlops_factory.__file__,
        "layout": eb.LAYOUT,
        "evaluator": res.report.evaluator,
        "live": eb.evaluator_digest(),
        "members": sorted(files),
        "report": res.report_digest,
        "intake_id": res.intake_id,
        "metrics": [m.model_dump(mode="json") for m in res.report.metrics],
        "slices": [s.model_dump(mode="json") for s in res.report.slices],
        "verdict": res.report.verdict,
    }))
    """
)


def _graft_old_evidence(old_root: Path, into: Path) -> None:
    """Add what the old code wrote below `.factory` (ledger, objects, lineage, reports, predictions, the
    old id's data and work files) and the old id's contracts to `into`. A file `into` has stays as it is."""
    old, new = FactoryPaths(old_root), FactoryPaths(into)
    assert not new.control_db.exists()  # the old ledger comes whole
    skipped = {old.mlflow}
    for src in sorted(old.factory.rglob("*")):
        if any(parent in skipped for parent in (src, *src.parents)):
            continue
        dest = new.factory / src.relative_to(old.factory)
        if src.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        elif not dest.exists():
            shutil.copy2(src, dest)
    shutil.copytree(old_root / "contracts" / "cases" / OLD_CASE, into / "contracts" / "cases" / OLD_CASE)


@pytest.fixture(scope="module")
def old_world(
    template: dict[str, Any], base_src: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """The template project after the old evaluator (version 1) accepted the forest against the baseline,
    under the old id, in the base commit's own project (grafted into a copy of the template)."""
    base = tmp_path_factory.mktemp("v11-old")
    built = _child(OLD_PROJECT, [str(base_src), str(base), str(base / "project.json")], base)
    doc = _child(
        OLD_ACCEPTANCE,
        [str(base_src), built["root"], built["iforest"], built["baseline"], str(base / "old.json")],
        base,
    )
    assert doc["source"].startswith(str(base_src.resolve())) or doc["source"].startswith(str(base_src))
    assert doc["layout"] == eb.LAYOUT_V1 and doc["evaluator"] == doc["live"]
    root = base / "world"
    shutil.copytree(template["root"], root, symlinks=True)
    _graft_old_evidence(Path(built["root"]), root)
    return {**template, "root": root, "old": doc}


def _project(world: dict[str, Any], tmp_path: Path) -> tuple[Path, FactoryPaths]:
    root = tmp_path / "proj"
    shutil.copytree(world["root"], root, symlinks=True)
    return root, FactoryPaths(root)


def _files(paths: FactoryPaths) -> dict[str, str]:
    """{path: sha256} of every file below `.factory` except the append-only control ledger."""
    ledger = paths.control_db.name
    return {
        p.relative_to(paths.factory).as_posix(): digest_file(p)
        for p in sorted(paths.factory.rglob("*"))
        if p.is_file() and not p.name.startswith(ledger)
    }


def _policy(paths: FactoryPaths) -> PolicyContext:
    tokens = {
        "claude": (hash_token("agent-token"), Role.agent),
        "owner": (hash_token("owner-token"), Role.evaluation_owner),
    }
    return PolicyContext(policy=load_policy(ROOT), autonomy=None, now=datetime.now(UTC), token_hashes=tokens)


def _codes(problems: list[str]) -> set[str]:
    return {p.split(":", 1)[0] for p in problems}


# The evidence of the old evaluator is written under the old case id (`anomaly`, see OLD_PROJECT). Since V16
# (ADR-0086, decision 3) the evaluator has adapters only for the `<case>_demo` ids and refuses a record of
# an old id (`case_not_supported`: tests/integration/test_v16_record_readers.py), and it refuses a run whose
# adapter table was extended (`evaluator_changed`: the loaded code must be the hashed code). So the two tests
# of the anomaly project below show (1) what the current evaluator does with the old-id evidence as it is
# (the stores read it, an old pin refuses a new admission, a recheck of the old-id record is refused, no
# byte of it changes), and (2) that its arithmetic reproduces the old report: `_recompute_old_report` is the
# body of `recheck.recheck_report` applied to the old-id record with the working tree's own adapter and
# `judge` (all but the lookup of the adapter by the old id), and the evaluation of the `anomaly_demo`
# candidate of the same model after the re-pin is the real path.
OLD_CASE = "anomaly"


class _OldIdAnomalyAdapter(AnomalyAdapter):
    """The working tree's anomaly adapter for the id the old evidence was written under (not registered)."""

    case = OLD_CASE


def _recompute_old_report(paths: FactoryPaths, report_digest: str) -> Any:
    """The report the working tree's evaluator rebuilds from the old report's own stored predictions."""
    report = load_report(paths, report_digest)
    with Ledger(paths.control_db) as led:
        rec = Intake(led).find(report.candidate, report.evaluation_contract)
    assert rec is not None and rec.state == "completed" and rec.report == report_digest
    assert rec.case == OLD_CASE  # the record the working tree's `recheck_report` refuses
    adapter = _OldIdAnomalyAdapter()
    evaluation = acceptance.evaluation_contract(paths, OLD_CASE)
    data = acceptance._contract(paths, OLD_CASE, "data", DataContract)
    man = acceptance._intact(paths, rec.candidate, reason="candidate_changed")
    assert rec.baseline is not None
    base_man = acceptance._intact(paths, rec.baseline, reason="baseline_changed")
    rows = acceptance._read_rows(paths, adapter, str(rec.inputs["acceptance_file"]))
    inputs = adapter.inputs(rows, data, evaluation, None)
    assert rec.holdout == holdout_identity(OLD_CASE, inputs.row_ids)
    column = adapter.prediction_column
    base_digest = sv.baseline_predictions(report.reasons)
    assert base_digest is not None
    cand = sv.saved_values(paths, OLD_CASE, report.predictions, inputs.row_ids, column)
    base = sv.saved_values(paths, OLD_CASE, base_digest, inputs.row_ids, column)
    y_true = adapter.labels(rows, data, inputs.row_ids)
    gate, slices = acceptance.judge(
        evaluation,
        y_true=y_true,
        candidate=cand,
        baseline=base,
        masks={**inputs.slices, **adapter.label_slices(evaluation, y_true, inputs)},
        inputs=inputs,
        candidate_params=adapter.metric_params(man, inputs),
        baseline_params=adapter.metric_params(base_man, inputs),
    )
    return build_report(
        contract=evaluation,
        contract_digest=rec.evaluation_contract,
        gate=gate,
        candidate=rec.candidate,
        baseline=rec.baseline,
        evaluator=report.evaluator,
        data_manifest=man.split_manifest,
        predictions=report.predictions,
        rows=len(inputs.row_ids),
        slices=slices,
        isolation=acceptance.ISOLATION,
        holdout=HoldoutUse(
            holdout=rec.holdout, seq=rec.holdout_seq, limit=int(rec.inputs["max_per_holdout"])
        ),
        created_at=datetime.fromisoformat(rec.admitted_at.replace("Z", "+00:00")),
    )


# ============================================================================ V11-S1: the file set


def _package_copy(dest: Path) -> Path:
    for rel in (*eb.REQUIRED_MEMBERS, *eb.LOADING_MEMBERS):
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PKG / rel, dest / rel)
    return dest


def test_s1_version_2_is_separate_from_serving_and_the_loaders_table(
    tmp_path: Path, base_src: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    members = eb.evaluator_files()
    assert eb.LAYOUT == "factory.evaluator-bundle/v2" and eb.BUNDLE_META["layout"] == eb.LAYOUT
    assert set(members) == set(eb.REQUIRED_MEMBERS)
    assert not set(eb.LOADING_MEMBERS) & set(members)
    assert {
        "evaluation/saved.py",
        "evaluation/recheck.py",
        "evaluation/metrics.py",
        "evaluation/gate.py",
    } <= set(members)
    assert set(eb.REQUIRED_MEMBERS_V1) == (
        set(eb.REQUIRED_MEMBERS) - {"evaluation/saved.py", "evaluation/recheck.py"}
    ) | set(eb.LOADING_MEMBERS)

    # serving and the loaders table changed: the same evaluator; a metric changed: another one
    pkg = _package_copy(tmp_path / "pkg")
    live = eb.evaluator_digest()
    assert eb.evaluator_digest(pkg) == live
    loader = pkg / "serving" / "loader.py"
    loader.write_text(loader.read_text() + "\n# a serving change\n")
    table = pkg / "interfaces" / "predictor.py"
    text = table.read_text()
    last = (
        '        "nlp_demo",\n    )'  # the last entry of the table (formatted one entry per line since V16)
    )
    assert last in text
    table.write_text(text.replace(last, '        "nlp_demo",\n        "seventh",\n    )'))
    assert eb.evaluator_digest(pkg) == live
    metrics = pkg / "evaluation" / "metrics.py"
    metrics.write_text(metrics.read_text() + "\n# a metric change\n")
    assert eb.evaluator_digest(pkg) != live

    # what version 1 gives the base commit's tree is what the old code reports for it
    old_files = {rel: base_src / "mlops_factory" / rel for rel in eb.REQUIRED_MEMBERS_V1}
    v1 = digest_json(
        {"files": {rel: digest_file(p) for rel, p in old_files.items()}, "meta": eb.BUNDLE_META_V1}
    )
    out = tmp_path / "v1.json"
    script = textwrap.dedent(
        """
        import json, sys
        sys.path.insert(0, sys.argv[1])
        from pathlib import Path
        from mlops_factory.evaluation import bundle as eb
        doc = {"digest": eb.evaluator_digest(), "members": sorted(eb.evaluator_files())}
        Path(sys.argv[2]).write_text(json.dumps(doc))
        """
    )
    doc = _child(script, [str(base_src), str(out)], tmp_path)
    assert doc["digest"] == v1 != live
    assert sorted(doc["members"]) == sorted(eb.REQUIRED_MEMBERS_V1)

    # the loading path is not hashed, but its loaded code is still checked in this process
    import mlops_factory.serving.loader as loader_module

    assert acceptance._evaluator_runtime_problems() == []
    monkeypatch.setattr(loader_module, "check_predictor", lambda predictor, manifest: predictor)
    problems = acceptance._evaluator_runtime_problems()
    assert any("mlops_factory.serving.loader" in p for p in problems), problems
    monkeypatch.undo()
    assert acceptance._evaluator_runtime_problems() == []


# ============================================================================ V11-S1: same metrics, six cases


def _contract(case: str) -> EvaluationContract:
    doc = load_document(ROOT / "contracts" / "cases" / case / "evaluation.yaml", expect=EvaluationContract)
    assert isinstance(doc, EvaluationContract)
    return doc


def _case_data(case: str, rng: np.random.Generator) -> dict[str, Any]:
    """Synthetic labels, CI keys, slice masks, frozen parameters and model outputs for one contract."""
    n = N_ROWS
    contract = _contract(case)
    clusters = blocks = days = None
    params: tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]] = ({}, {})
    if case in ("anomaly_demo", "fraud_demo", "nlp_demo"):
        y: Any = (rng.random(n) < 0.3).astype(np.int64)
        cand: Any = np.clip(0.5 * y + 0.8 * rng.random(n), 0.0, 1.0)
        base: Any = rng.random(n)
        if case == "anomaly_demo":
            params = (
                {"recall_at_alert_rate": {"alert_rate": 0.05, "threshold": 0.7}},
                {"recall_at_alert_rate": {"alert_rate": 0.05, "threshold": 0.6}},
            )
        elif case == "fraud_demo":
            days = np.asarray([f"2026-01-{1 + i % 10:02d}" for i in range(n)], dtype=object)
            clusters = np.asarray([f"c{i % 40}" for i in range(n)], dtype=object)
            same = {"recall_at_daily_review_cap": {"review_cap": 5.0}}
            params = (same, same)
        else:
            clusters = np.asarray([f"g{i % 150}" for i in range(n)], dtype=object)
            params = (
                {"ham_false_positive_rate": {"threshold": 0.5}},
                {"ham_false_positive_rate": {"threshold": 0.4}},
            )
    elif case == "forecast_demo":
        y = rng.gamma(2.0, 50.0, n)
        cand = y + rng.normal(0.0, 10.0, n)
        base = y + rng.normal(0.0, 25.0, n)
        blocks = np.asarray([f"2026-02-{1 + i // 24:02d}" for i in range(n)], dtype=object)
    elif case == "recommendation_demo":
        catalog = [f"i{k}" for k in range(60)]
        truth = [list(rng.choice(catalog, size=int(rng.integers(1, 5)), replace=False)) for _ in range(n)]
        y = as_ranking_array([str(v) for v in t] for t in truth)

        def ranked(t: list[str], hits: int) -> list[str]:
            rest = [c for c in rng.permutation(catalog).tolist() if c not in t]
            return [str(v) for v in [*t[:hits], *rest][:10]]

        cand = as_ranking_array(ranked(list(t), 2) for t in y)
        base = as_ranking_array(ranked(list(t), 0) for t in y)
        clusters = np.asarray([f"u{i}" for i in range(n)], dtype=object)
        same = {"catalog_coverage": {"catalog_size": 60.0}}
        params = (same, same)
    else:  # vision
        y = rng.integers(0, 10, n).astype(np.int64)
        flip = rng.random(n)
        cand = np.where(flip < 0.2, rng.integers(0, 10, n), y).astype(np.int64)
        base = np.where(flip < 0.4, rng.integers(0, 10, n), y).astype(np.int64)
        same = {"macro_f1": {"n_classes": 10.0}, "accuracy": {"n_classes": 10.0}}
        params = (same, same)
    masks = {}
    for spec in contract.slices:
        if case == "vision_demo":
            masks[spec.name] = np.asarray(y == int(spec.definition.rsplit("==", 1)[1]), dtype=bool)
        else:
            masks[spec.name] = rng.random(n) < 0.4
    return {
        "row_ids": [f"r{i:04d}" for i in range(n)],
        "y_true": y,
        "candidate": cand,
        "baseline": base,
        "masks": masks,
        "clusters": clusters,
        "blocks": blocks,
        "days": days,
        "candidate_params": params[0],
        "baseline_params": params[1],
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {
            "dtype": "object" if value.dtype == object else str(value.dtype),
            "values": [_jsonable(v) for v in value.tolist()],
        }
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


OLD_GATES = textwrap.dedent(
    """
    import dataclasses, json, sys
    src, inputs_path, out = sys.argv[1:4]
    sys.path.insert(0, src)
    from pathlib import Path
    import numpy as np
    import mlops_factory
    from mlops_factory.contracts.contracts import EvaluationContract
    from mlops_factory.contracts.registry import load_document
    from mlops_factory.evaluation import acceptance
    from mlops_factory.evaluation.gate import GateInputs, evaluate_gate
    from mlops_factory.evaluation.metrics import as_ranking_array

    def array(doc):
        if doc is None:
            return None
        if doc["dtype"] == "object":
            vals = doc["values"]
            if vals and isinstance(vals[0], list):
                return as_ranking_array(vals)
            return np.asarray(vals, dtype=object)
        return np.asarray(doc["values"], dtype=doc["dtype"])

    cases = json.loads(Path(inputs_path).read_text())
    result = {"source": mlops_factory.__file__}
    for key, d in cases.items():
        contract = load_document(Path(d["contract"]), expect=EvaluationContract)
        y, cand = array(d["y_true"]), array(d["candidate"])
        base = array(d["baseline"]) if d["baseline"] is not None else None
        masks = {k: array(v) for k, v in d["masks"].items()}
        bp = d["baseline_params"] if base is not None else None
        gate = evaluate_gate(
            contract,
            GateInputs(y_true=y, candidate=cand, baseline=base, slices=masks, clusters=array(d["clusters"]),
                       blocks=array(d["blocks"]), days=array(d["days"])),
            candidate_params=d["candidate_params"], baseline_params=bp, seed=acceptance.SEED,
        )
        slices = acceptance._slice_results(contract, gate, y, cand, base, masks, d["candidate_params"], bp)
        dumped = [s.model_dump(mode="json") for s in slices]
        result[key] = {"gate": dataclasses.asdict(gate), "slices": dumped}
    Path(out).write_text(json.dumps(result))
    """
)


def test_s1_old_and_new_evaluator_compute_the_same_metrics_for_every_case(
    tmp_path: Path, base_src: Path
) -> None:
    rng = np.random.default_rng(SEED)
    paths = FactoryPaths(tmp_path / "proj").ensure()
    docs: dict[str, Any] = {}
    new: dict[str, Any] = {}
    for case in CASES:
        d = _case_data(case, rng)
        contract = _contract(case)
        column = {"forecast_demo": "prediction", "recommendation_demo": "items", "vision_demo": "label"}.get(
            case, "score"
        )
        # the new evaluator: stored, read back, computed from what it read
        stored = {
            role: sv.store_predictions(paths, case, d["row_ids"], d[role], column)
            for role in ("candidate", "baseline")
        }
        read = {role: sv.saved_values(paths, case, stored[role], d["row_ids"], column) for role in stored}
        for role in stored:
            assert sv.same_values(read[role], d[role]), (case, role)
        inputs = AcceptanceInputs(
            row_ids=tuple(d["row_ids"]),
            records=[],
            slices={},
            clusters=d["clusters"],
            blocks=d["blocks"],
            days=d["days"],
        )
        for mode in ("update", "initial"):
            base = read["baseline"] if mode == "update" else None
            gate, slices = acceptance.judge(
                contract,
                y_true=d["y_true"],
                candidate=read["candidate"],
                baseline=base,
                masks=d["masks"],
                inputs=inputs,
                candidate_params=d["candidate_params"],
                baseline_params=d["baseline_params"] if base is not None else None,
            )
            key = f"{case}/{mode}"
            new[key] = json.loads(
                json.dumps(
                    {"gate": dataclasses.asdict(gate), "slices": [s.model_dump(mode="json") for s in slices]}
                )
            )
            # the old evaluator gets the values as the models returned them
            docs[key] = {
                # the old evaluator reads the v1 file of the case's old id (the values are the demo file's)
                "contract": str(ROOT / "contracts" / "cases" / caseids.legacy_name(case) / "evaluation.yaml"),
                "y_true": _jsonable(d["y_true"]),
                "candidate": _jsonable(d["candidate"]),
                "baseline": _jsonable(d["baseline"]) if mode == "update" else None,
                "masks": _jsonable(d["masks"]),
                "clusters": _jsonable(d["clusters"]),
                "blocks": _jsonable(d["blocks"]),
                "days": _jsonable(d["days"]),
                "candidate_params": d["candidate_params"],
                "baseline_params": d["baseline_params"],
            }
    (tmp_path / "inputs.json").write_text(json.dumps(docs))
    old = _child(
        OLD_GATES, [str(base_src), str(tmp_path / "inputs.json"), str(tmp_path / "old.json")], tmp_path
    )
    assert old.pop("source").startswith(str(base_src))
    assert set(old) == set(new) and len(new) == 2 * len(CASES)
    for key in sorted(new):
        assert old[key] == new[key], key
        comparisons = new[key]["gate"]["comparisons"]
        primary = _contract(key.split("/")[0]).primary_metric.name
        assert comparisons and comparisons[0]["metric"] == primary, key
        assert comparisons[0]["candidate"]["value"] is not None, key  # a computed value, not an empty result
        if key.endswith("/update"):
            assert comparisons[0]["delta"]["value"] is not None, key
    # the slices of each contract were estimated as well
    assert all(new[f"{case}/update"]["slices"] for case in CASES)


# ============================================================================ V11-S1: the anomaly project


def test_s1_old_evidence_is_kept_and_an_old_pin_is_refused_with_a_repin(
    old_world: dict[str, Any], tmp_path: Path
) -> None:
    _root, paths = _project(old_world, tmp_path)
    old = old_world["old"]
    before = _files(paths)
    assert any(k.startswith("reports/") for k in before) and any(k.startswith("objects/") for k in before)

    # the version 1 bundle verifies with its own members, the loading path included
    assert eb.bundle_layout(paths, old["evaluator"]) == eb.LAYOUT_V1
    v1_members = eb.verify_bundle(paths, old["evaluator"])
    assert set(v1_members) == set(old["members"]) == set(eb.REQUIRED_MEMBERS_V1)
    assert v1_members["serving/loader.py"] == digest_file(PKG / "serving" / "loader.py")
    live = eb.evaluator_digest()
    assert live != old["evaluator"]

    # the old report is returned as it is on a resend, and is not current evidence
    res = acceptance.evaluate(paths, old["intake_id"])
    assert res.resent and res.report_digest == old["report"] and res.report.evaluator == old["evaluator"]
    problems = acceptance.evidence_problems(paths, old["report"])
    assert "evaluator_changed" in _codes(problems)
    version = next(p for p in problems if p.startswith("evaluator_changed:"))
    for words in (eb.LAYOUT_V1, eb.LAYOUT, "evaluation_owner", "re-pin", "unchanged"):
        assert words in version, words

    # a new admission on the holdout pinned to version 1: refused, naming the re-pin, no slot used
    with Ledger(paths.control_db) as led:
        rec = Intake(led).get(old["intake_id"])
        pin = Intake(led).pin(rec.holdout)
        assert pin is not None and pin.evaluator == old["evaluator"]
        count = Intake(led).holdout_count(rec.holdout)
    with pytest.raises(EvaluationRefused) as exc:
        acceptance.submit(paths, old_world["variant"], request_id="req-new", baseline=old_world["baseline"])
    assert exc.value.reason == "evaluator_changed"
    detail = exc.value.detail
    for words in (
        "re-pin is required",
        "evaluation_owner",
        "change_evaluator",
        eb.LAYOUT_V1,
        eb.LAYOUT,
        live,
    ):
        assert words in detail, words
    with Ledger(paths.control_db) as led:
        intake = Intake(led)
        assert intake.holdout_count(rec.holdout) == count == 1
        assert [r.intake_id for r in intake.records(holdout=rec.holdout)] == [old["intake_id"]]
        refusals = [e for e in led.events(old_world["variant"]) if e["kind"] == "admission_refused"]
        assert led.verify_chain() == []
    assert len(refusals) == 1 and "evaluator_changed" in json.dumps(refusals[0])

    # the agent cannot re-pin; nothing the new evaluator did changed a file of the old evidence
    ctx = _policy(paths)
    evidence = {"holdout": rec.holdout, "evaluator": live, "new_version_and_acceptance": True}
    agent = OperationRequest(
        "change_evaluator", ActorClaim("claude", Role.agent, "agent-token"), "anomaly_demo", evidence=evidence
    )
    with pytest.raises(EvaluationRefused) as exc:
        acceptance.repin_evaluator(paths, holdout=rec.holdout, request=agent, context=ctx)
    assert exc.value.reason == "repin_denied"
    after = _files(paths)
    assert {k: v for k, v in after.items() if k in before} == before
    assert load_report(paths, old["report"]).content_digest() == old["report"]
    assert (
        digest_file(report_path(paths, old["report"]))
        == before[report_path(paths, old["report"]).relative_to(paths.factory).as_posix()]
    )


def test_s1_the_new_evaluator_recomputes_the_same_metrics_from_saved_predictions(
    old_world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root, paths = _project(old_world, tmp_path)
    old = old_world["old"]
    before = _files(paths)
    live = eb.evaluator_digest()

    # the independent check: version 1's report recomputed by version 2 from its saved predictions. The report
    # is of the old id, which `recheck_report` refuses since V16 (nothing is half-recomputed or written)...
    with Ledger(paths.control_db) as led:
        holdout = Intake(led).get(old["intake_id"]).holdout
    for refused in (
        lambda: recheck.recheck_report(paths, old["report"]),
        lambda: recheck.recheck_holdout(paths, holdout),
    ):
        with pytest.raises(EvaluationRefused) as exc:
            refused()
        assert exc.value.reason == "case_not_supported" and "anomaly_demo" in exc.value.detail
    # ...so the same recomputation (the body of `recheck_report`, with the working tree's `judge`) is applied
    # to the old report's own stored predictions: the same metrics, slices and verdict, rebuilt with the
    # report's evaluator digest and the same document
    rebuilt = _recompute_old_report(paths, old["report"])
    assert rebuilt.evaluator != live and rebuilt.evaluator == old["evaluator"]
    assert [m.model_dump(mode="json") for m in rebuilt.metrics] == old["metrics"] != []
    assert [s.model_dump(mode="json") for s in rebuilt.slices] == old["slices"] != []
    assert rebuilt.verdict == old["verdict"]
    assert eb.bundle_layout(paths, old["evaluator"]) == eb.LAYOUT_V1
    assert _files(paths) == before  # the check wrote nothing

    # the evaluation_owner re-pins the holdout; the same model under another snapshot is evaluated again
    ctx = _policy(paths)
    owner = OperationRequest(
        "change_evaluator",
        ActorClaim("owner", Role.evaluation_owner, "owner-token"),
        "anomaly_demo",
        evidence={"holdout": holdout, "evaluator": live, "new_version_and_acceptance": True},
    )
    assert acceptance.repin_evaluator(paths, holdout=holdout, request=owner, context=ctx).evaluator == live
    new = acceptance.run_acceptance(
        paths, old_world["variant"], request_id="req-new", baseline=old_world["baseline"]
    )
    assert new.report.evaluator == live and new.holdout_seq == 2
    assert [m.model_dump(mode="json") for m in new.report.metrics] == old["metrics"]
    assert [s.model_dump(mode="json") for s in new.report.slices] == old["slices"]
    assert new.report.verdict == old["verdict"]
    assert acceptance.evidence_problems(paths, new.report_digest) == []
    assert "evaluator_changed" in _codes(acceptance.evidence_problems(paths, old["report"]))
    again = recheck.recheck_report(paths, new.report_digest)
    assert again.same_report and again.report_version == eb.LAYOUT
    after = _files(paths)
    assert {k: v for k, v in after.items() if k in before} == before  # nothing of version 1 rewritten

    # the loading path is no longer hashed with the evaluator: its files are recorded at admission, and a
    # report whose loading path changed afterwards is not current evidence
    with Ledger(paths.control_db) as led:
        loading = Intake(led).get(new.intake_id).inputs["loading"]
    assert loading == {rel: digest_file(PKG / rel) for rel in eb.LOADING_MEMBERS}
    edited = _package_copy(tmp_path / "edited")
    edited_loader = edited / "serving" / "loader.py"
    edited_loader.write_text(edited_loader.read_text() + "\n# edited\n")
    monkeypatch.setattr(eb, "loading_files", lambda root=None: {r: edited / r for r in eb.LOADING_MEMBERS})
    problems = acceptance.evidence_problems(paths, new.report_digest)
    assert _codes(problems) == {"candidate_code_changed"} and "serving/loader.py" in problems[0]
    monkeypatch.undo()
    assert acceptance.evidence_problems(paths, new.report_digest) == []

    # a stored prediction file that no longer matches its digest is refused, never recomputed: the old
    # report's file (the recomputation of its rows) and the new report's (the recheck of the working tree)
    for case, report_digest in ((OLD_CASE, old["report"]), ("anomaly_demo", new.report_digest)):
        pred = sv.predictions_path(paths, case, load_report(paths, report_digest).predictions)
        frame = pd.read_parquet(pred)
        frame[frame.columns[1]] = frame[frame.columns[1]][::-1].to_numpy()
        buf = io.BytesIO()
        frame.to_parquet(buf, index=False)
        pred.chmod(0o644)  # stored read-only (write once)
        pred.write_bytes(buf.getvalue())
    with pytest.raises(sv.SavedPredictionsError):
        _recompute_old_report(paths, old["report"])
    with pytest.raises(EvaluationRefused) as exc:
        recheck.recheck_report(paths, new.report_digest)
    assert exc.value.reason == "report_unavailable" and "stored predictions" in exc.value.detail


# ============================================================================ V11-S1: pinned comments


def _docstring_starts(source: str) -> set[tuple[int, int]]:
    starts: set[tuple[int, int]] = set()
    for node in ast.walk(ast.parse(source)):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for st in body:
            if (
                isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Constant)
                and isinstance(st.value.value, str)
            ):
                starts.add((st.lineno, st.col_offset))
    return starts


def _split(source: str) -> tuple[list[tuple[int, str]], list[str]]:
    """(code tokens without comments, blank lines and docstrings; the comment and docstring texts)."""
    docs = _docstring_starts(source)
    code: list[tuple[int, str]] = []
    prose: list[str] = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT or (tok.type == tokenize.STRING and tok.start in docs):
            prose.append(tok.string)
        elif tok.type != tokenize.NL:
            code.append((tok.type, tok.string))
    return code, prose


def _old_names_in_path(rel: str) -> str:
    """The path of a case package file at the base commit (V16 renamed `cases/<case>` to `<case>_demo`)."""
    return re.sub(r"/cases/(anomaly|fraud|forecast|recommendation|vision|nlp)_demo/", r"/cases/\1/", rel)


def _old_names(text: str) -> str:
    """`fraud_demo` -> `fraud` (V16 renamed the case ids; nothing else may differ from the base commit)."""
    return re.sub(
        r"(?<![A-Za-z0-9_])(anomaly|fraud|forecast|recommendation|vision|nlp)_demo(?![A-Za-z0-9_])",
        r"\1",
        text,
    )


def test_s1_the_pinned_comments_k15_left_are_english_and_the_code_is_unchanged() -> None:
    for rel in K15_PINNED:
        now = (ROOT / rel).read_text(encoding="utf-8")
        shown = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{BASE_COMMIT}:{_old_names_in_path(rel)}"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert shown.returncode == 0, shown.stderr[-400:]
        code_now, prose_now = _split(now)
        code_base, prose_base = _split(shown.stdout)
        assert any(JAPANESE.search(t) for t in prose_base), rel  # what K15 left
        assert not [t for t in prose_now if JAPANESE.search(t)], rel
        # comments and docstrings only; since V16 also the case names (`<case>_demo`, ADR-0086), so the code
        # is compared with the new names mapped back to the old ones
        assert [(t, _old_names(v)) for t, v in code_now] == code_base, rel
        assert hashlib.sha256(now.encode()).hexdigest() != hashlib.sha256(shown.stdout.encode()).hexdigest()
    # the contract's own words stay: they are data the code matches, not comments
    from mlops_factory.cases.nlp_demo import evaldata

    assert JAPANESE.search(evaldata._LEN) and JAPANESE.search(case_adapters.NLP_LENGTH.pattern)
