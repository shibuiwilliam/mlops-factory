"""N01 (ADR-0069): the study as a working store: reproducible sequence, pickle-free storage, refusals.

S3  a sequential ask/tell run gives the same trial parameter sequence in two fresh processes (and when a
    study is resumed in a new process); the parallelism is recorded, nothing is claimed for parallel use
S4  the study DB holds no pickle, a corrupt DB / another case's DB / another space's study / a stale
    trial number / a foreign storage URL are refused, and the results are typed JSON records
Nothing is trained and nothing uses the network: values told to the study are a fixed function of the
params. Every project root is a temporary directory; the repository's own `.factory` is never touched.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import optuna
import pytest

from mlops_factory.canonical import CanonicalError, digest_json
from mlops_factory.cases import case_module
from mlops_factory.contracts.contracts import (
    DataContract,
    EvaluationContract,
    ExperimentContract,
    ExperimentContractV2,
)
from mlops_factory.contracts.manifests import TrialTuning
from mlops_factory.contracts.registry import load_document
from mlops_factory.loops.experiment import scope
from mlops_factory.loops.experiment.hypothesis import SCHEMA, ExperimentHypothesis
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import case_params
from mlops_factory.tuning import result as result_mod
from mlops_factory.tuning import study as study_mod
from mlops_factory.tuning.space import SearchSpace, build_space
from mlops_factory.tuning.study import (
    StudyRefusal,
    TrialRecord,
    TuningStudy,
    check_storage_url,
    pickle_free,
    storage_url_for,
    study_db_path,
    trial_records,
)

REPO = Path(__file__).resolve().parents[2]
PICKLE_HEADERS = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
HOSTILE = b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00\x8c\x01a\x94."  # the shape of a pickle stream


def contracts(case: str) -> tuple[ExperimentContractV2, EvaluationContract, DataContract]:
    d = REPO / "contracts" / "cases" / case
    exp, ev, data = (
        load_document(d / "experiment.v2.yaml"),
        load_document(d / "evaluation.yaml"),
        load_document(d / "data.yaml"),
    )
    assert isinstance(exp, ExperimentContractV2) and isinstance(ev, EvaluationContract)
    assert isinstance(data, DataContract)
    return exp, ev, data


def forecast_space(**kw: Any) -> tuple[ExperimentContractV2, EvaluationContract, SearchSpace]:
    exp, ev, data = contracts("forecast_demo")
    return exp, ev, build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features, **kw)


DIGEST = "sha256:" + "e" * 64


def sealed(study: TuningStudy, value: float) -> Any:
    """A sealed result as DevOnlyObjective mints it (these tests tell values without an evaluation)."""
    return result_mod._mint(
        case=study.case,
        metric=study.metric,
        direction=study.direction,
        value=value,
        rows=1,
        prediction_digest=DIGEST,
        split_digest=DIGEST,
        space_digest=study.space.digest,
    )


def open_study(root: Path, profile: str = "extended", **kw: Any) -> TuningStudy:
    exp, ev, space = forecast_space()
    kw.setdefault("experiment", exp)
    kw.setdefault("evaluation", ev)
    kw.setdefault("space", space)
    kw.setdefault("data", contracts("forecast_demo")[2])
    kw.setdefault("request_id", "req-1")
    return TuningStudy.open(FactoryPaths(root), profile=profile, **kw)


def told(params: dict[str, Any]) -> float:
    """A fixed, params-dependent value (what the evaluator would return) so TPE has a signal to follow."""
    import math

    return float(
        abs(math.log(params["train.hgb.learning_rate"]) + 3.0)
        + params["train.hgb.max_iter"] / 2000.0
        + params["train.hgb.max_leaf_nodes"] / 255.0
        + (0.5 if params["train.hgb.loss"] != "squared_error" else 0.0)
    )


# a child process: opens the study under `root`, asks `n` more trials (telling each with `told`, unless
# `leave` is set: then the last asked trial is left outstanding) and prints the trial sequence as JSON
CHILD = textwrap.dedent(
    """
    import json, math, sys
    from pathlib import Path
    from mlops_factory.contracts.registry import load_document
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.tuning.space import build_space
    from mlops_factory.tuning import result
    from mlops_factory.tuning.study import TuningStudy

    D = "sha256:" + "e" * 64

    def seal(st, v):
        return result._mint(case=st.case, metric=st.metric, direction=st.direction, value=v, rows=1,
                            prediction_digest=D, split_digest=D, space_digest=st.space.digest)

    a = sys.argv
    root, seed, profile, n = Path(a[1]), int(a[2]), a[3], int(a[4])
    leave, flip, repo = a[5] == "1", a[6] == "1", Path(a[7])
    d = repo / "contracts" / "cases" / "forecast_demo"
    exp, ev, data = (load_document(d / "experiment.v2.yaml"), load_document(d / "evaluation.yaml"),
                     load_document(d / "data.yaml"))
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)

    def told(p):
        v = abs(math.log(p["train.hgb.learning_rate"]) + 3.0) + p["train.hgb.max_iter"] / 2000.0
        v += p["train.hgb.max_leaf_nodes"] / 255.0
        v += 0.5 if p["train.hgb.loss"] != "squared_error" else 0.0
        return -v if flip else v

    out = []
    with TuningStudy.open(FactoryPaths(root), experiment=exp, evaluation=ev, data=data, space=space,
                          profile=profile, seed=seed, request_id="req-1") as st:
        pending = st.outstanding()
        if pending is not None:
            out.append({"number": pending.number, "params": pending.params, "resumed": True})
            if not leave:
                st.tell(pending.number, seal(st, told(pending.params)))
        for i in range(n):
            if pending is not None and leave:
                break
            t = st.ask()
            out.append({"number": t.number, "params": t.params, "resumed": False})
            if leave and i == n - 1:
                break
            st.tell(t.number, seal(st, told(t.params)))
    print(json.dumps(out))
    """
)


def child(
    root: Path,
    *,
    seed: int = 0,
    profile: str = "extended",
    n: int = 12,
    leave: bool = False,
    flip: bool = False,
) -> list[dict[str, Any]]:
    env = {**os.environ, "FACTORY_NO_NETWORK": "1", "PYTHONHASHSEED": "random"}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            CHILD,
            str(root),
            str(seed),
            profile,
            str(n),
            "1" if leave else "0",
            "1" if flip else "0",
            str(REPO),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out: list[dict[str, Any]] = json.loads(proc.stdout.strip().splitlines()[-1])
    return out


def sequence(rows: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    return [(r["number"], r["params"]) for r in rows]


# ------------------------------------------------------------------ S3: reproducible sequential runs


def test_two_fresh_processes_give_the_same_trial_sequence(tmp_path: Path) -> None:
    a = child(tmp_path / "a")
    b = child(tmp_path / "b")
    assert len(a) == 12 and [r["number"] for r in a] == list(range(12))
    assert sequence(a) == sequence(b)
    # floats are identical bit for bit (the DB stores doubles), not merely close
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    # and an in-process run gives the same sequence as the child processes
    with open_study(tmp_path / "c") as st:
        mine = []
        for _ in range(12):
            t = st.ask()
            mine.append((t.number, t.params))
            st.tell(t.number, sealed(st, told(t.params)))
    assert [(n, p) for n, p in mine] == sequence(a)


def test_the_sequence_is_not_vacuously_constant(tmp_path: Path) -> None:
    base = child(tmp_path / "base")
    other_seed = child(tmp_path / "seed1", seed=1)
    assert sequence(base) != sequence(other_seed)  # the seed matters
    assert child(tmp_path / "seed1b", seed=1) == other_seed  # and is itself reproducible
    # the told values matter: the same seed with the opposite objective follows the startup trials
    # (random, value-independent) and then diverges, so TPE really reads the values it is told
    flipped = child(tmp_path / "flip", flip=True)
    startup = 6  # extended: cap 12 -> n_startup_trials 6
    assert sequence(flipped)[:startup] == sequence(base)[:startup]
    assert sequence(flipped)[startup:] != sequence(base)[startup:]
    # each trial is distinct (the sequence is not a repeated point)
    assert len({json.dumps(p, sort_keys=True) for _, p in sequence(base)}) == 12


def test_a_study_resumed_in_a_new_process_continues_exactly_like_an_uninterrupted_run(tmp_path: Path) -> None:
    whole = child(tmp_path / "whole")
    first = child(tmp_path / "split", n=5)
    second = child(tmp_path / "split", n=7)  # a new process, the same project and study
    assert sequence(first + second) == sequence(whole)
    assert [r["number"] for r in first + second] == list(range(12))


def test_a_trial_asked_but_never_told_is_resumed_unchanged_and_the_run_still_matches(tmp_path: Path) -> None:
    whole = child(tmp_path / "whole")
    died = child(tmp_path / "died", n=4, leave=True)  # asks 4 trials, the 4th is left outstanding
    assert [r["number"] for r in died] == [0, 1, 2, 3]
    resumed = child(tmp_path / "died", n=8)  # first reports the outstanding trial, tells it, asks on
    assert resumed[0]["resumed"] is True and resumed[0]["number"] == 3
    assert resumed[0]["params"] == died[3]["params"]
    assert sequence(died[:3] + resumed[:9])[:12] == sequence(whole)[:12]
    assert [r["number"] for r in resumed] == [3, 4, 5, 6, 7, 8, 9, 10, 11]


def test_the_parallelism_is_recorded_and_fixed_to_one(tmp_path: Path) -> None:
    with open_study(tmp_path) as st:
        for _ in range(4):
            t = st.ask()
            st.tell(t.number, sealed(st, told(t.params)))
        recs = st.trial_records()
    assert [r.tuning.parallelism for r in recs] == [1, 1, 1, 1]
    assert all(r.tuning.sampler == "tpe" for r in recs)
    exp, _, _ = contracts("forecast_demo")
    assert exp.tuning.parallelism == 1 and {r.tuning.seed for r in recs} == {0}
    # the DB itself records it too, so a reader of the working store sees how it was run
    con = sqlite3.connect(study_db_path(FactoryPaths(tmp_path), "forecast_demo"))
    attrs = {k: json.loads(v) for k, v in con.execute("SELECT key, value_json FROM study_user_attributes")}
    con.close()
    assert attrs["factory.parallelism"] == 1 and attrs["factory.sampler"] == "tpe"
    assert attrs["factory.seed"] == 0 and attrs["factory.direction"] == "minimize"


def test_sampled_points_are_typed_inside_the_space_and_admitted_by_the_loops_own_scope_check(
    tmp_path: Path,
) -> None:
    for case, model, metric, direction, effect in (
        ("anomaly_demo", "iforest", "average_precision", "increase", 0.02),
        ("forecast_demo", "hgb", "mae", "decrease", 1.0),
    ):
        exp2, ev, data = contracts(case)
        exp1 = load_document(REPO / "contracts" / "cases" / case / "experiment.yaml")
        assert isinstance(exp1, ExperimentContract)
        space = build_space(case, model, exp2, forbidden_columns=data.forbidden_features, include_seed=True)
        ctx = scope.ScopeContext(case, exp1, ev, data, dict(case_module(case).MODELS), case_params(case))
        with TuningStudy.open(
            FactoryPaths(tmp_path / case),
            experiment=exp2,
            evaluation=ev,
            data=data,
            space=space,
            profile="extended",
            request_id="req-1",
        ) as st:
            for _ in range(st.cap):
                t = st.ask()
                assert not space.problems(t.params)
                for d in space.dimensions:
                    v = t.params[d.path]
                    if d.kind == "int":
                        assert type(v) is int and d.low <= v <= d.high  # type: ignore[operator]
                    elif d.kind == "float":
                        assert type(v) is float and d.low <= v <= d.high  # type: ignore[operator]
                    else:
                        assert v in d.choices
                h = ExperimentHypothesis.model_validate(
                    {
                        "schema_version": SCHEMA,
                        "case": case,
                        "model": model,
                        "observation": "dev metric of the incumbent",
                        "change": "search point",
                        "mechanism": "capacity",
                        "scope": {"params": t.params, "paths": []},
                        "expected": {"metric": metric, "direction": direction, "min_effect": effect},
                        "refute_if": "the paired dev delta CI upper bound is below the predicted effect",
                    }
                )
                assert [r.code for r in scope.check(h, ctx)] == [], t.params
                st.tell(t.number, sealed(st, 0.5))


def test_a_narrowed_space_samples_only_inside_the_narrowed_range(tmp_path: Path) -> None:
    exp, ev, space = forecast_space(
        narrowing={
            "train.hgb.max_iter": {"low": 50, "high": 120},
            "train.hgb.learning_rate": {"low": 0.01, "high": 0.1},
            "train.hgb.loss": {"choices": ["absolute_error", "poisson"]},
        }
    )
    with open_study(tmp_path, experiment=exp, evaluation=ev, space=space) as st:
        for _ in range(st.cap):
            t = st.ask()
            p = t.params
            assert 50 <= p["train.hgb.max_iter"] <= 120
            assert 0.01 <= p["train.hgb.learning_rate"] <= 0.1
            assert p["train.hgb.loss"] in ("absolute_error", "poisson")
            st.tell(t.number, sealed(st, told(p)))


# ------------------------------------------------------------------ S4: the working store


def run_mixed(root: Path) -> Path:
    with open_study(root) as st:
        t = st.ask()
        st.tell(t.number, sealed(st, 1.25))
        st.fail(st.ask().number, "oom_killed")
        st.cancel(st.ask().number, "stop_requested")
        t = st.ask()
        st.tell(t.number, sealed(st, 0.75))
    return Path(study_db_path(FactoryPaths(root), "forecast_demo"))


def all_values(db: Path) -> list[tuple[str, str, Any]]:
    con = sqlite3.connect(db)
    out: list[tuple[str, str, Any]] = []
    for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        cols = [r[1] for r in con.execute(f'PRAGMA table_info("{table}")')]
        for row in con.execute(f'SELECT * FROM "{table}"'):
            out.extend((table, c, v) for c, v in zip(cols, row, strict=True))
    con.close()
    return out


def test_the_study_db_holds_no_pickle_and_no_binary_value(tmp_path: Path) -> None:
    db = run_mixed(tmp_path)
    con = sqlite3.connect(db)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    assert {"studies", "trials", "trial_params", "trial_values", "study_user_attributes"} <= set(tables)
    for table in tables:
        for _cid, name, typ, *_ in con.execute(f'PRAGMA table_info("{table}")'):
            assert "BLOB" not in typ.upper() and "BINARY" not in typ.upper(), (table, name, typ)
    con.close()
    values = all_values(db)
    assert len(values) > 50
    for table, col, v in values:
        assert not isinstance(v, bytes), (table, col)
        if isinstance(v, str):
            assert not v.encode("utf-8", "ignore").startswith(PICKLE_HEADERS), (table, col)
    assert pickle_free(db)
    # what the schema stores is readable as plain data: distributions and attributes are JSON text
    con = sqlite3.connect(db)
    dists = [json.loads(r[0]) for r in con.execute("SELECT distribution_json FROM trial_params")]
    assert dists and all(isinstance(d, dict) and "name" in d for d in dists)
    for (blob,) in con.execute("SELECT value_json FROM study_user_attributes"):
        json.loads(blob)
    for (blob,) in con.execute("SELECT value_json FROM trial_user_attributes"):
        json.loads(blob)
    con.close()


def test_the_tuning_package_cannot_pickle() -> None:
    forbidden = {"pickle", "cPickle", "joblib", "dill", "cloudpickle", "shelve", "marshal", "torch"}
    for f in sorted((REPO / "src" / "mlops_factory" / "tuning").glob("*.py")):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for n in names:
                assert n.split(".")[0] not in forbidden, (f.name, n)
            if (
                isinstance(node, ast.Attribute)
                and node.attr in {"loads", "load", "dumps", "dump"}
                and isinstance(node.value, ast.Name)
                and node.value.id in forbidden
            ):
                raise AssertionError((f.name, node.attr))


@pytest.mark.parametrize("how", ["binary", "pickle_text"])
def test_a_db_carrying_a_binary_or_pickle_value_is_refused(tmp_path: Path, how: str) -> None:
    db = run_mixed(tmp_path)
    con = sqlite3.connect(db)
    value: Any = HOSTILE if how == "binary" else HOSTILE.decode("latin-1")
    con.execute("UPDATE study_user_attributes SET value_json = ? WHERE key = 'factory.sampler'", (value,))
    con.commit()
    con.close()
    assert not pickle_free(db)
    before = db.read_bytes()
    with pytest.raises(StudyRefusal) as ei:
        open_study(tmp_path)
    assert ei.value.code in ("pickle_in_db", "binary_in_db")
    assert db.read_bytes() == before  # refused, not repaired or rewritten


def test_a_corrupt_db_is_refused_and_left_alone(tmp_path: Path) -> None:
    good = run_mixed(tmp_path / "src")
    raw = good.read_bytes()
    assert len(raw) > 20000
    cases = {
        "garbage": b"this is not a database" * 400,
        "truncated": raw[: len(raw) // 3],
        "middle_overwritten": raw[:8192] + b"\xff" * 8192 + raw[16384:],
        "header_only": raw[:100],
    }
    for name, content in cases.items():
        root = tmp_path / name
        db = study_db_path(FactoryPaths(root), "forecast_demo")
        db.parent.mkdir(parents=True)
        db.write_bytes(content)
        with pytest.raises(StudyRefusal) as ei:
            open_study(root)
        assert ei.value.code in ("corrupt_db", "not_a_study_db"), (name, ei.value)
        assert db.read_bytes() == content, name


def test_a_sqlite_file_that_is_not_a_study_db_is_refused_untouched(tmp_path: Path) -> None:
    db = study_db_path(FactoryPaths(tmp_path), "forecast_demo")
    db.parent.mkdir(parents=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE ledger (id INTEGER PRIMARY KEY, note TEXT)")
    con.execute("INSERT INTO ledger (note) VALUES ('mine')")
    con.commit()
    con.close()
    digest = hashlib.sha256(db.read_bytes()).hexdigest()
    with pytest.raises(StudyRefusal) as ei:
        open_study(tmp_path)
    assert ei.value.code == "not_a_study_db"
    assert hashlib.sha256(db.read_bytes()).hexdigest() == digest  # Optuna's tables were not added to it


def test_an_empty_db_file_is_a_new_study_not_a_corruption(tmp_path: Path) -> None:
    db = study_db_path(FactoryPaths(tmp_path), "forecast_demo")
    db.parent.mkdir(parents=True)
    db.write_bytes(b"")
    with open_study(tmp_path) as st:
        assert st.asked() == 0


def test_another_cases_db_is_refused(tmp_path: Path) -> None:
    aexp, aev, adata = contracts("anomaly_demo")
    aspace = build_space("anomaly_demo", "iforest", aexp, forbidden_columns=adata.forbidden_features)
    with TuningStudy.open(
        FactoryPaths(tmp_path),
        experiment=aexp,
        evaluation=aev,
        data=adata,
        space=aspace,
        profile="lite",
        request_id="req-1",
    ) as st:
        st.tell(st.ask().number, sealed(st, 0.5))
    anomaly_db = study_db_path(FactoryPaths(tmp_path), "anomaly_demo")
    # the anomaly study DB is put where the forecast one belongs (a copy, a restore into the wrong file)
    forecast_db = study_db_path(FactoryPaths(tmp_path), "forecast_demo")
    shutil.copy(anomaly_db, forecast_db)
    before = forecast_db.read_bytes()
    with pytest.raises(StudyRefusal) as ei:
        open_study(tmp_path)
    assert ei.value.code == "foreign_case"
    assert forecast_db.read_bytes() == before
    # a study that is not a factory study at all is refused as well
    other = tmp_path / "other"
    db = study_db_path(FactoryPaths(other), "forecast_demo")
    db.parent.mkdir(parents=True)
    optuna.create_study(study_name="someone-elses", storage=f"sqlite:///{db}")
    with pytest.raises(StudyRefusal) as ei:
        open_study(other)
    assert ei.value.code == "foreign_study"


def test_a_study_of_another_space_seed_profile_or_contract_is_refused(tmp_path: Path) -> None:
    _, _, space = forecast_space()
    with open_study(tmp_path, "standard") as st:
        st.tell(st.ask().number, sealed(st, 1.0))
        name = st.study_id
    db = study_db_path(FactoryPaths(tmp_path), "forecast_demo")

    def stored_attr(path: Path, key: str) -> Any:
        con = sqlite3.connect(path)
        try:
            return json.loads(
                con.execute("SELECT value_json FROM study_user_attributes WHERE key = ?", (key,)).fetchone()[
                    0
                ]
            )
        finally:
            con.close()

    def rewrite(key: str, value: Any) -> None:
        con = sqlite3.connect(db)
        con.execute("UPDATE study_user_attributes SET value_json = ? WHERE key = ?", (json.dumps(value), key))
        con.commit()
        con.close()

    # the same study name whose recorded space / contract / seed / profile is not this search's
    _, _, other = forecast_space(narrowing={"train.hgb.max_iter": {"low": 50, "high": 400}})
    assert other.digest != space.digest
    for key, value in (
        ("factory.space_digest", other.digest),
        ("factory.experiment_digest", "sha256:" + "0" * 64),
        ("factory.seed", 1),
        ("factory.profile", "lite"),
        ("factory.direction", "maximize"),
    ):
        good = stored_attr(db, key)
        rewrite(key, value)
        with pytest.raises(StudyRefusal) as ei:
            open_study(tmp_path, "standard")
        assert ei.value.code == "study_mismatch", key
        rewrite(key, good)
    with open_study(tmp_path, "standard") as st:  # the repaired attributes are accepted again
        assert st.study_id == name and st.asked() == 1
    # opening the same study with another seed or profile than it was created with is refused
    with pytest.raises(StudyRefusal) as ei:
        open_study(tmp_path, "standard", seed=1)
    assert ei.value.code == "study_mismatch"
    with pytest.raises(StudyRefusal) as ei:
        open_study(tmp_path, "extended")
    assert ei.value.code == "study_mismatch"


def test_two_spaces_coexist_in_one_db_without_mixing_their_trials(tmp_path: Path) -> None:
    exp, ev, full = forecast_space()
    _, _, narrow = forecast_space(narrowing={"train.hgb.max_iter": {"low": 50, "high": 400}})
    with open_study(tmp_path, "standard", experiment=exp, evaluation=ev, space=full) as a:
        a.tell(a.ask().number, sealed(a, 1.0))
        a_name = a.study_id
    with open_study(tmp_path, "standard", experiment=exp, evaluation=ev, space=narrow) as b:
        assert b.study_id != a_name and b.asked() == 0
        b.tell(b.ask().number, sealed(b, 2.0))
        b.tell(b.ask().number, sealed(b, 3.0))
    with open_study(tmp_path, "standard", experiment=exp, evaluation=ev, space=full) as a:
        assert a.asked() == 1 and [r.value for r in a.trial_records()] == [1.0]
    # a request id gives one study per request (the cap is per request)
    with (
        open_study(tmp_path / "lite", "lite", request_id="req-1") as r1,
        open_study(tmp_path / "lite", "lite", request_id="req-2") as r2,
    ):
        assert r1.study_id != r2.study_id


def test_a_stale_or_unknown_trial_number_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    with open_study(tmp_path) as st:
        t = st.ask()
        for bad in (99, -1, True, 1.5, "0", None):
            with pytest.raises(StudyRefusal) as ei:
                st.tell(bad, sealed(st, 1.0))  # type: ignore[arg-type]
            assert ei.value.code == "stale_trial", bad
            with pytest.raises(StudyRefusal) as ei:
                st.fail(bad)  # type: ignore[arg-type]
            assert ei.value.code == "stale_trial", bad
        st.tell(t.number, sealed(st, 1.0))
        with pytest.raises(StudyRefusal) as ei:  # told twice
            st.tell(t.number, sealed(st, 5.0))
        assert ei.value.code == "stale_trial"
        t2 = st.ask()
        st.fail(t2.number)
        with pytest.raises(StudyRefusal) as ei:  # already failed counts as told
            st.tell(t2.number, sealed(st, 2.0))
        assert ei.value.code == "stale_trial"
        with pytest.raises(StudyRefusal) as ei:
            st.cancel(t2.number)
        assert ei.value.code == "stale_trial"
        assert [r.value for r in st.trial_records()] == [1.0, None]
        # a trial number that was never asked here is stale too
        with pytest.raises(StudyRefusal):
            st.tell(st.asked() + 3, sealed(st, 1.0))
        # non-finite values are no values (they cannot even be sealed); the trial stays outstanding
        t3 = st.ask()
        for bad_value in (float("nan"), float("inf")):
            with pytest.raises(CanonicalError):  # a non-finite value cannot even be sealed
                result_mod._mint(**{**sealed(st, 1.0).model_dump(exclude={"seal"}), "value": bad_value})
            with pytest.raises(StudyRefusal) as ei:  # and an edited copy of a sealed result is not sealed
                st.tell(t3.number, sealed(st, 1.0).model_copy(update={"value": bad_value}))
            assert ei.value.code == "unsealed_value"
        for raw in (1.0, True, None, "failed", "retry"):
            with pytest.raises(StudyRefusal) as ei:
                st.tell(t3.number, raw)  # type: ignore[arg-type]
            assert ei.value.code == "unsealed_value", raw
        with pytest.raises(StudyRefusal) as ei:
            st.fail(t3.number, "has spaces and\nnewline")
        assert ei.value.code == "bad_reason"
        assert st.outstanding() is not None and st.outstanding().number == t3.number  # type: ignore[union-attr]


def test_a_closed_study_is_refused(tmp_path: Path) -> None:
    st = open_study(tmp_path)
    st.close()
    st.close()
    for call in (st.ask, st.outstanding, st.trial_records):
        with pytest.raises(StudyRefusal) as ei:
            call()
        assert ei.value.code == "closed"


@pytest.mark.parametrize(
    "url",
    [
        "sqlite:///:memory:",
        "sqlite://",
        "sqlite:///relative/forecast.db",
        "sqlite:////tmp/elsewhere/forecast.db",
        "sqlite:////etc/forecast.db",
        "postgresql://u:p@localhost/db",
        "mysql://localhost/x",
        "http://localhost/forecast.db",
        "sqlite:///{own}?mode=rw",
        "sqlite:///{own}.other",
        "sqlite:///{anomaly}",  # the project's own folder, another case's DB
        "",
    ],
)
def test_a_storage_url_that_is_not_the_projects_own_path_is_refused(tmp_path: Path, url: str) -> None:
    paths = FactoryPaths(tmp_path)
    url = url.format(own=study_db_path(paths, "forecast_demo"), anomaly=study_db_path(paths, "anomaly_demo"))
    with pytest.raises(StudyRefusal) as ei:
        check_storage_url(url, paths, "forecast_demo")
    assert ei.value.code == "storage_url"
    with pytest.raises(StudyRefusal) as ei:
        open_study(tmp_path, storage_url=url)
    assert ei.value.code == "storage_url"
    assert not (tmp_path / ".factory" / "tuning" / "forecast_demo.db").exists()  # nothing was created
    assert not Path("/tmp/elsewhere/forecast.db").exists()


def test_the_projects_own_storage_url_is_accepted_and_lives_under_factory_tuning(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    url = storage_url_for(study_db_path(paths, "forecast_demo"))
    assert (
        check_storage_url(url, paths, "forecast_demo")
        == tmp_path / ".factory" / "tuning" / "forecast_demo.db"
    )
    with open_study(tmp_path, storage_url=url) as st:
        assert st.db_path == tmp_path / ".factory" / "tuning" / "forecast_demo.db"
    assert (tmp_path / ".factory" / "tuning" / "forecast_demo.db").is_file()


def test_a_tuning_directory_that_is_a_symlink_out_of_the_project_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "proj"
    (root / ".factory").mkdir(parents=True)
    (root / ".factory" / "tuning").symlink_to(outside, target_is_directory=True)
    with pytest.raises(StudyRefusal) as ei:
        open_study(root)
    assert ei.value.code == "symlink_in_path"
    assert list(outside.iterdir()) == []


def test_results_are_typed_json_records_and_the_db_is_not_the_source_of_truth(tmp_path: Path) -> None:
    exp, _, space = forecast_space()
    with open_study(tmp_path) as st:
        for outcome in (1.5, "failed", "cancelled", 0.25):
            t = st.ask()
            if outcome == "failed":
                st.fail(t.number, "why_failed")
            elif outcome == "cancelled":
                st.cancel(t.number, "why_cancelled")
            else:
                st.tell(t.number, sealed(st, float(outcome)))
        recs = trial_records(st)
        assert recs == st.trial_records()
        study_id = st.study_id
    assert [(r.tuning.trial_number, r.state, r.value, r.outcome_reason) for r in recs] == [
        (0, "complete", 1.5, None),
        (1, "failed", None, "why_failed"),
        (2, "cancelled", None, "why_cancelled"),
        (3, "complete", 0.25, None),
    ]
    for r in recs:
        assert isinstance(r, TrialRecord)
        assert (
            r.tuning.study_id == study_id and r.tuning.sampler == "tpe" and r.tuning.direction == "minimize"
        )
        assert r.space_digest == space.digest and r.experiment_digest == digest_json(
            exp.model_dump(mode="json")
        )
        assert r.objective_split == "dev_validation" and r.value_is_optimistic_after_selection is True
        assert set(r.params) == set(space.paths) and not space.problems(r.params)
        # the typed block a TrialSpecV2 carries
        assert TrialTuning.model_validate(json.loads(r.tuning.model_dump_json())) == r.tuning
    ledger = tmp_path / "ledger-records.json"  # what a caller writes to the ledger: canonical typed JSON
    ledger.write_text(json.dumps([json.loads(r.model_dump_json()) for r in recs], sort_keys=True))
    # the DB can be lost: the records are what stays, and they parse back to the same typed values
    shutil.rmtree(tmp_path / ".factory")
    back = [TrialRecord.model_validate(d) for d in json.loads(ledger.read_text())]
    assert back == recs
    with open_study(tmp_path) as st:  # a recreated store is a new, empty working store, not a restore
        assert st.asked() == 0
    # extra or unknown fields are not records
    bad = json.loads(recs[0].model_dump_json())
    bad["pickled"] = "x"
    with pytest.raises(ValueError):
        TrialRecord.model_validate(bad)


def test_objective_of_the_study_is_the_contracts_primary_metric_for_every_case(tmp_path: Path) -> None:
    for case in scope.TUNABLES:
        exp, ev, data = contracts(case)
        model = next(
            m
            for m in sorted({t.model for t in scope.TUNABLES[case]})
            if any(t.model == m and t.allowed_change in exp.allowed_changes for t in scope.TUNABLES[case])
        )
        space = build_space(case, model, exp, forbidden_columns=data.forbidden_features)
        with TuningStudy.open(
            FactoryPaths(tmp_path / case),
            experiment=exp,
            evaluation=ev,
            data=data,
            space=space,
            profile="lite",
            request_id="req-1",
        ) as st:
            assert (st.metric, st.direction) == (exp.tuning.objective.metric, exp.tuning.objective.direction)
            assert st.cap == 3
        assert study_mod.study_db_path(FactoryPaths(tmp_path / case), case).is_file()


# ------------------------------------------------------------------ follow-up: atomic across processes

CONC = textwrap.dedent(
    """
    import json, sys, time
    from pathlib import Path
    from mlops_factory.contracts.registry import load_document
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.tuning import result
    from mlops_factory.tuning.space import build_space
    from mlops_factory.tuning.study import StudyRefusal, TuningStudy

    root, repo, go, mode = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    d = repo / "contracts" / "cases" / "forecast_demo"
    exp, ev, data = (load_document(d / "experiment.v2.yaml"), load_document(d / "evaluation.yaml"),
                     load_document(d / "data.yaml"))
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    D = "sha256:" + "e" * 64
    while not go.exists():  # barrier: every child starts asking at the same moment
        time.sleep(0.001)
    out = {"asked": [], "refused": {}}
    with TuningStudy.open(FactoryPaths(root), experiment=exp, evaluation=ev, data=data, space=space,
                          profile="lite", request_id="req-1") as st:
        for _ in range(60):
            try:
                t = st.ask()
            except StudyRefusal as exc:
                out["refused"][exc.code] = out["refused"].get(exc.code, 0) + 1
                if exc.code == "trial_cap_reached":
                    break
                time.sleep(0.005)
                continue
            out["asked"].append([t.number, t.params])
            time.sleep(0.03)  # the "training": the other process asks meanwhile
            st.tell(t.number, result._mint(case=st.case, metric=st.metric, direction=st.direction, value=1.0,
                                           rows=1, prediction_digest=D, split_digest=D,
                                           space_digest=st.space.digest))
    print(json.dumps(out))
    """
)


def spawn(script: str, *args: str) -> subprocess.Popen[str]:
    env = {**os.environ, "FACTORY_NO_NETWORK": "1"}
    return subprocess.Popen(
        [sys.executable, "-c", script, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )


def finish(proc: subprocess.Popen[str]) -> dict[str, Any]:
    out, err = proc.communicate(timeout=180)
    assert proc.returncode == 0, err[-2000:]
    parsed: dict[str, Any] = json.loads(out.strip().splitlines()[-1])
    return parsed


def test_two_processes_asking_together_cannot_exceed_the_cap_or_share_a_trial(tmp_path: Path) -> None:
    go = tmp_path / "go"
    root = tmp_path / "proj"
    procs = [spawn(CONC, str(root), str(REPO), str(go), "x") for _ in range(2)]
    time.sleep(1.5)  # both are waiting at the barrier
    go.write_text("go")
    results = [finish(p) for p in procs]
    asked = [a for r in results for a in r["asked"]]
    numbers = [n for n, _ in asked]
    assert sorted(numbers) == [0, 1, 2]  # the lite cap is 3: exactly 3 trials in total, none twice
    assert (
        len({json.dumps(p, sort_keys=True) for _, p in asked}) == 3
    )  # and no two trials got the same params
    with open_study(root, "lite") as st:
        recs = st.trial_records()
        assert st.request_asked() == 3 and [r.state for r in recs] == ["complete"] * 3
        assert all(r.tuning.parallelism == 1 for r in recs)
    codes = {c for r in results for c in r["refused"]}
    assert codes <= {"trial_outstanding", "trial_cap_reached"}
    assert any(r["refused"].get("trial_cap_reached") for r in results)


HOLD = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from mlops_factory.contracts.registry import load_document
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.tuning.space import build_space
    from mlops_factory.tuning.study import TuningStudy

    root, repo, asked, release = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    d = repo / "contracts" / "cases" / "forecast_demo"
    exp, ev, data = (load_document(d / "experiment.v2.yaml"), load_document(d / "evaluation.yaml"),
                     load_document(d / "data.yaml"))
    space = build_space("forecast_demo", "hgb", exp, forbidden_columns=data.forbidden_features)
    with TuningStudy.open(FactoryPaths(root), experiment=exp, evaluation=ev, data=data, space=space,
                          profile="standard", request_id="req-1") as st:
        t = st.ask()
        asked.write_text(str(t.number))
        while not release.exists():
            time.sleep(0.01)
        st.fail(t.number, "released")
    """
)


def test_a_second_concurrent_ask_is_refused_with_the_parallelism_reason(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    asked, release = tmp_path / "asked", tmp_path / "release"
    holder = spawn(HOLD, str(root), str(REPO), str(asked), str(release))
    deadline = time.monotonic() + 120
    while not asked.exists():
        assert time.monotonic() < deadline and holder.poll() is None, "the holder did not ask"
        time.sleep(0.02)
    with open_study(root, "standard") as st:  # another process (this one), another handle, same request
        with pytest.raises(StudyRefusal) as ei:
            st.ask()
        assert ei.value.code == "trial_outstanding"
        assert st.request_asked() == 1  # the refused ask created no trial
        resumed = st.outstanding()
        assert resumed is not None and resumed.number == 0 and resumed.resumed
        release.write_text("go")
        holder.communicate(timeout=60)
        assert holder.returncode == 0
        assert st.ask().number == 1  # the holder is done: the next trial may be asked


def test_ask_tell_and_reads_take_the_exclusive_study_lock(tmp_path: Path) -> None:
    """Hold the DB's lock from outside: every operation on the study must wait for it (and time out)."""
    from filelock import FileLock

    with open_study(tmp_path, "standard") as st:
        t = st.ask()
        lock = FileLock(str(st.db_path) + ".lock")
        with lock:
            st._lock.timeout = 0.2
            for call in (
                st.ask,
                st.outstanding,
                st.asked,
                st.request_asked,
                st.trial_records,
                lambda: st.tell(t.number, sealed(st, 1.0)),
                lambda: st.fail(t.number),
                lambda: st.cancel(t.number),
                lambda: st.report(t.number, 0, 1.0),
                lambda: st.prune(t.number),
            ):
                with pytest.raises(StudyRefusal) as ei:
                    call()  # type: ignore[operator]
                assert ei.value.code == "lock_timeout"
        st._lock.timeout = 30
        assert st.outstanding() is not None  # nothing above changed the trial
        st.tell(t.number, sealed(st, 1.0))
    # opening takes the lock as well
    probe = open_study(tmp_path / "other", "standard")
    probe.close()
    lock2 = FileLock(str(study_db_path(FactoryPaths(tmp_path / "other"), "forecast_demo")) + ".lock")
    with lock2:
        t0 = time.monotonic()
        with pytest.raises(StudyRefusal) as ei, patch_lock_timeout(0.2):
            open_study(tmp_path / "other", "standard")
        assert ei.value.code == "lock_timeout" and time.monotonic() - t0 < 10


def patch_lock_timeout(seconds: float) -> Any:
    import contextlib

    @contextlib.contextmanager
    def cm() -> Any:
        old = study_mod.LOCK_TIMEOUT_SECONDS
        study_mod.LOCK_TIMEOUT_SECONDS = seconds  # type: ignore[misc]
        try:
            yield
        finally:
            study_mod.LOCK_TIMEOUT_SECONDS = old  # type: ignore[misc]

    return cm()


# ------------------------------------------------------------------ follow-up: the DB path


def snapshot(d: Path) -> list[str]:
    return sorted(str(p.relative_to(d)) for p in d.rglob("*"))


def test_a_symlink_anywhere_on_the_db_path_is_refused_and_nothing_is_written_through_it(
    tmp_path: Path,
) -> None:
    # 1. .factory itself is a link to somewhere else
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    root1 = tmp_path / "p1"
    root1.mkdir()
    (root1 / ".factory").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(StudyRefusal) as ei:
        open_study(root1)
    assert ei.value.code == "symlink_in_path" and snapshot(elsewhere) == []
    # 2. .factory/tuning resolves to another directory INSIDE .factory (operator holds acceptance material)
    root2 = tmp_path / "p2"
    (root2 / ".factory" / "operator").mkdir(parents=True)
    (root2 / ".factory" / "operator" / "keep.txt").write_text("x")
    (root2 / ".factory" / "tuning").symlink_to(root2 / ".factory" / "operator", target_is_directory=True)
    before = snapshot(root2 / ".factory" / "operator")
    with pytest.raises(StudyRefusal) as ei:
        open_study(root2)
    assert ei.value.code == "symlink_in_path"
    assert snapshot(root2 / ".factory" / "operator") == before
    # 3. the DB file is a link (even to a perfectly good DB)
    good = tmp_path / "good"
    run_mixed(good)
    root3 = tmp_path / "p3"
    (root3 / ".factory" / "tuning").mkdir(parents=True)
    (root3 / ".factory" / "tuning" / "forecast_demo.db").symlink_to(
        study_db_path(FactoryPaths(good), "forecast_demo")
    )
    digest = hashlib.sha256(study_db_path(FactoryPaths(good), "forecast_demo").read_bytes()).hexdigest()
    with pytest.raises(StudyRefusal) as ei:
        open_study(root3)
    assert ei.value.code == "symlink_in_path"
    assert (
        hashlib.sha256(study_db_path(FactoryPaths(good), "forecast_demo").read_bytes()).hexdigest() == digest
    )
    # 4. the lock file is a link
    root4 = tmp_path / "p4"
    (root4 / ".factory" / "tuning").mkdir(parents=True)
    target = tmp_path / "lock-target"
    target.write_text("x")
    (root4 / ".factory" / "tuning" / "forecast_demo.db.lock").symlink_to(target)
    with pytest.raises(StudyRefusal) as ei:
        open_study(root4)
    assert ei.value.code == "symlink_in_path" and target.read_text() == "x"
    # the storage URL of a link is refused the same way
    with pytest.raises(StudyRefusal) as ei:
        check_storage_url(
            storage_url_for(study_db_path(FactoryPaths(root3), "forecast_demo")),
            FactoryPaths(root3),
            "forecast_demo",
        )
    assert ei.value.code == "symlink_in_path"


@pytest.mark.parametrize("name", ["a?b", "a#b", "a%b", "a%2Fb", "q?mode=ro"])
def test_a_project_path_that_cannot_be_a_storage_url_is_refused_and_no_db_appears_elsewhere(
    tmp_path: Path, name: str
) -> None:
    root = tmp_path / name
    root.mkdir()
    with pytest.raises(StudyRefusal) as ei:
        open_study(root)
    assert ei.value.code == "unsafe_path"
    assert snapshot(root) == []  # nothing inside the project ...
    stem = name.split("?")[0].split("#")[0].split("%")[0]
    assert not (tmp_path / stem / ".factory").exists()  # ... and nothing at the truncated path
    assert [p.name for p in tmp_path.iterdir()] == [name]
    with pytest.raises(StudyRefusal) as ei:
        storage_url_for(root / ".factory" / "tuning" / "forecast_demo.db")
    assert ei.value.code == "unsafe_path"


def test_a_project_path_with_spaces_and_unicode_works(tmp_path: Path) -> None:
    root = tmp_path / "my project 実験"
    root.mkdir()
    with open_study(root) as st:
        st.tell(st.ask().number, sealed(st, 1.0))
        assert st.db_path == root / ".factory" / "tuning" / "forecast_demo.db"
        assert st.trial_records()[0].value == 1.0
    assert (root / ".factory" / "tuning" / "forecast_demo.db").is_file()
