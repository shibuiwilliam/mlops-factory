"""A03-S3 (M11): LightGBM and XGBoost in Quick modeling, in a child process.

The pytest process may not import xgboost or lightgbm (`tests/conftest.py`: their OpenMP runtimes cannot
share a process with multi-threaded torch). Every check here therefore runs in a fresh `python -I`
interpreter, the pattern of `tests/unit/test_m01_tabular_group.py`, and reads one JSON line the child
prints.

A03-S3  `available_boosters()` decides whether the boosters are used: it reports them available in a clean
        process and unavailable, with a reason code and one warning per family, when the environment
        switch is set (then nothing is imported); LightGBM and XGBoost train and predict for binary and
        regression through `models.make_model` without torch ever being imported; the searched ranges sit
        inside the bounded parameters of `tabular/params.py`; thread counts are cut to the profile; a
        saved native model loads back with the same digest and the same predictions.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from typing import Any

import pytest


def _run(code: str, *, env: dict[str, str] | None = None, timeout: int = 300) -> dict[str, Any]:
    child_env = {k: v for k, v in os.environ.items() if k not in ("FACTORY_QUICK_DISABLE_BOOSTERS",)}
    child_env.update(env or {})
    child_env["FACTORY_NO_NETWORK"] = "1"
    proc = subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=child_env,
    )
    assert proc.returncode == 0, f"child failed ({proc.returncode}):\n{proc.stderr[-3000:]}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"no JSON line in the child's output:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    out: dict[str, Any] = json.loads(lines[-1])
    return out


def test_s3_the_boosters_are_reported_available_in_a_clean_process_without_torch() -> None:
    out = _run(
        """
        import json, sys
        from mlops_factory.quick import boosters
        watched = ("mlops_factory.tabular", "xgboost", "lightgbm", "torch")
        before = sorted(m for m in watched if m in sys.modules)
        status = boosters.available_boosters()
        print(json.dumps({
            "before": before,
            "available": status.available,
            "families": list(status.families),
            "reason": status.reason,
            "versions": sorted(status.versions),
            "warnings": len(status.warnings()),
            "torch": "torch" in sys.modules,
            "via_tabular": "mlops_factory.tabular.process" in sys.modules,
        }))
        """
    )
    assert out["before"] == []  # importing the module costs nothing: the check imports lazily
    assert out["available"] is True and out["reason"] is None
    assert out["families"] == ["lightgbm", "xgboost"] and out["versions"] == ["lightgbm", "xgboost"]
    assert out["warnings"] == 0
    assert out["torch"] is False
    assert (
        out["via_tabular"] is True
    )  # the libraries came in through `mlops_factory.tabular` (the repository rule)


def test_s3_the_environment_switch_makes_them_unavailable_and_imports_nothing() -> None:
    out = _run(
        """
        import json, sys
        from mlops_factory.quick import boosters, models
        watched = ("mlops_factory.tabular", "xgboost", "lightgbm", "torch")
        status = boosters.available_boosters()
        warn = [(w.code.value, w.detail) for w in status.warnings()]
        print(json.dumps({
            "available": status.available,
            "reason": status.reason,
            "families": list(status.families),
            "warn": warn,
            "imported": sorted(m for m in watched if m in sys.modules),
            "left": list(models.available_families("binary", status.available)),
        }))
        """,
        env={"FACTORY_QUICK_DISABLE_BOOSTERS": "1"},
    )
    assert out["available"] is False and out["reason"] == "disabled" and out["families"] == []
    assert out["warn"] == [
        ["booster_unavailable", "lightgbm disabled"],
        ["booster_unavailable", "xgboost disabled"],
    ]
    assert out["imported"] == []  # not even `mlops_factory.tabular`
    assert out["left"] == ["hgb", "logistic"]  # the search continues without the boosters


def test_s3_the_boosters_train_and_predict_binary_and_regression_without_torch() -> None:
    out = _run(
        """
        import json, sys
        import numpy as np
        from mlops_factory.quick import boosters
        status = boosters.available_boosters()          # the repository rule: tabular first
        assert status.available, status
        from mlops_factory.quick import metrics, models
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 5))
        results = {}
        for task in ("binary", "regression"):
            y = ((x[:, 0] + rng.normal(0, 0.5, 400) > 0).astype(int) if task == "binary"
                 else 3.0 * x[:, 0] + rng.normal(0, 0.1, 400))
            for family in ("lightgbm", "xgboost"):
                params = {"n_estimators": 60, "learning_rate": 0.2}
                model = models.make_model(family, task, params, seed=3, n_jobs=2)
                model.fit(x[:300], y[:300])
                scores = model.predict_scores(x[300:])
                metric = "average_precision" if task == "binary" else "mae"
                results[f"{task}:{family}"] = {
                    "shape": list(scores.shape),
                    "finite": bool(np.isfinite(scores).all()),
                    "in_unit": bool(((scores >= 0) & (scores <= 1)).all()),
                    "value": metrics.compute(task, metric, y[300:], scores),
                    "dtype": str(scores.dtype),
                }
        # the sklearn families work in the same process after the boosters
        label = (x[:300, 0] > 0).astype(int)
        sk = models.make_model("hgb", "binary", {}, seed=1, n_jobs=1).fit(x[:300], label)
        results["sklearn_after"] = list(sk.predict_scores(x[300:]).shape)
        lin = models.make_baseline("linear", "regression", seed=1).fit(x[:300], x[:300, 1])
        results["linear_after"] = list(lin.predict_scores(x[300:]).shape)
        results["torch"] = "torch" in sys.modules
        print(json.dumps(results))
        """
    )
    assert out["torch"] is False
    assert out["sklearn_after"] == [100] and out["linear_after"] == [100]
    for task, good in (("binary", lambda v: v > 0.8), ("regression", lambda v: v < 1.0)):
        for family in ("lightgbm", "xgboost"):
            row = out[f"{task}:{family}"]
            assert row["shape"] == [100] and row["finite"] and row["dtype"] == "float64"
            assert good(row["value"]), (task, family, row["value"])
            if task == "binary":
                assert row["in_unit"]  # probabilities


def test_s3_booster_fits_are_deterministic_and_the_native_file_roundtrips(tmp_path: Any) -> None:
    out = _run(
        f"""
        import hashlib, json, pathlib, sys
        import numpy as np
        from mlops_factory.quick import boosters
        assert boosters.available_boosters().available
        from mlops_factory import tabular
        from mlops_factory.quick import models
        rng = np.random.default_rng(1)
        x = rng.normal(size=(300, 4))
        y = (x[:, 0] > 0).astype(int)
        directory = pathlib.Path({str(tmp_path)!r})
        out = {{}}
        for family in ("lightgbm", "xgboost"):
            a = models.make_model(family, "binary", {{"n_estimators": 40}}, seed=5, n_jobs=1).fit(x, y)
            b = models.make_model(family, "binary", {{"n_estimators": 40}}, seed=5, n_jobs=2).fit(x, y)
            c = models.make_model(family, "binary", {{"n_estimators": 40}}, seed=6, n_jobs=1, ).fit(x, y)
            pa, pb = a.predict_scores(x), b.predict_scores(x)
            path, digest = models.save_model(a, directory, "model_" + family)
            loaded = models.load_model(path, family=family, task="binary", expected_digest=digest)
            big = models.load_model(path, family=family, task="binary", n_jobs=64, expected_digest=digest)
            wrong = None
            try:
                models.load_model(path, family=family, task="binary", expected_digest="sha256:" + "0" * 64)
            except Exception as exc:
                wrong = type(exc).__name__
            out[family] = {{
                "same_seed_same_scores": bool(np.array_equal(pa, pb)),
                "digest_matches_file": digest == "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
                "suffix": path.suffix,
                "loaded_equal": bool(np.array_equal(loaded.predict_scores(x), pa)),
                "loaded_n_classes": loaded.n_classes,
                "loaded_jobs_cut": big.n_jobs,
                "tabular_digest": tabular.model_digest(path) == digest,
                "wrong_digest_refused": wrong,
                "mode": oct(path.stat().st_mode & 0o777),
                "not_pickle": not path.read_bytes().startswith((b"\\x80", b"PK")),
            }}
        out["torch"] = "torch" in sys.modules
        print(json.dumps(out))
        """
    )
    assert out["torch"] is False
    for family, suffix in (("lightgbm", ".txt"), ("xgboost", ".ubj")):
        row = out[family]
        assert row["suffix"] == suffix
        assert (
            row["same_seed_same_scores"] is True
        )  # also for 1 versus 2 threads (tabular's determinism flags)
        assert row["digest_matches_file"] is True and row["tabular_digest"] is True
        assert row["loaded_equal"] is True
        assert row["loaded_n_classes"] == 2  # binary boosters: implied by the task, restored on load
        assert row["loaded_jobs_cut"] == 2  # n_jobs 64 is cut to the lite profile's cpu_threads on load too
        assert row["wrong_digest_refused"] is not None
        assert row["mode"] == "0o600" and row["not_pickle"] is True


def test_s3_searched_ranges_sit_inside_the_bounded_booster_parameters() -> None:
    out = _run(
        """
        import json
        from mlops_factory.quick import boosters
        assert boosters.available_boosters().available
        from mlops_factory.quick import models
        refused = {}
        for family in ("lightgbm", "xgboost"):
            for end in ("low", "high"):
                params = {}
                for spec in models.SEARCH_SPACES[family]:
                    value = spec.low if end == "low" else spec.high
                    params[spec.name] = int(value) if spec.integer else float(value)
                try:
                    model = models.make_model(family, "binary", params, seed=1, n_jobs=1)
                    refused[f"{family}:{end}"] = None
                except ValueError as exc:
                    refused[f"{family}:{end}"] = str(exc)
        print(json.dumps(refused))
        """
    )
    assert out == {f"{f}:{e}": None for f in ("lightgbm", "xgboost") for e in ("low", "high")}


def test_s3_threads_are_cut_to_the_profile_and_misuse_is_refused_without_values() -> None:
    out = _run(
        """
        import json
        from mlops_factory.quick import boosters
        assert boosters.available_boosters().available
        from mlops_factory.quick import models
        lite = models.make_model("xgboost", "binary", {}, seed=1, n_jobs=64, profile="lite")
        standard = models.make_model("lightgbm", "regression", {}, seed=1, n_jobs=64, profile="standard")
        errors = {}
        for name, call in {
            "multiclass": lambda: models.make_model("xgboost", "multiclass", {}, 1, 1, n_classes=3),
            "unknown_name": lambda: models.make_model("lightgbm", "binary", {"max_depth": 3}, 1, 1),
            "out_of_range": lambda: models.make_model("xgboost", "binary", {"learning_rate": 5.0}, 1, 1),
            "unfitted": lambda: models.save_model(lite, "/tmp/never-written", "x"),
        }.items():
            try:
                call()
                errors[name] = None
            except Exception as exc:
                errors[name] = [type(exc).__name__, str(exc)]
        print(json.dumps({
            "lite_jobs": lite.n_jobs,
            "lite_booster_jobs": lite.booster_params.n_jobs,
            "standard_jobs": standard.n_jobs,
            "objective": [lite.booster_params.objective, standard.booster_params.objective],
            "errors": errors,
        }))
        """
    )
    assert out["lite_jobs"] == out["lite_booster_jobs"] == 2  # the lite profile's cpu_threads
    assert out["standard_jobs"] == 4
    assert out["objective"] == ["binary", "regression"]
    for name in ("multiclass", "unknown_name", "out_of_range", "unfitted"):
        kind, text = out["errors"][name]
        assert kind == "ValueError", (name, kind, text)
    assert (
        "learning_rate" in out["errors"]["out_of_range"][1] and "5.0" not in out["errors"]["out_of_range"][1]
    )
    assert "max_depth" in out["errors"]["unknown_name"][1]


def test_s3_features_metrics_and_a_booster_work_end_to_end_in_one_process() -> None:
    out = _run(
        """
        import json, sys
        import numpy as np, pandas as pd
        from mlops_factory.quick import boosters
        assert boosters.available_boosters().available
        from mlops_factory.quick import features, metrics, models
        from mlops_factory.quick.results import ColumnRef, ColumnRoles
        rng = np.random.default_rng(2)
        n = 500
        frame = pd.DataFrame({
            "y": rng.integers(0, 2, n),
            "a": rng.normal(size=n),
            "b": rng.choice(["p", "q", "r"], n),
            "when": pd.Series(pd.date_range("2021-01-01", periods=n, freq="h")),
        })
        frame["y"] = ((frame["a"] + (frame["b"] == "p") + rng.normal(0, 0.5, n)) > 0.5).astype(int)
        roles = ColumnRoles(
            target=ColumnRef(position=0, name="y"),
            features=tuple(ColumnRef(position=i, name=c) for i, c in enumerate(frame.columns) if i),
        )
        train, test = frame.iloc[:350].reset_index(drop=True), frame.iloc[350:].reset_index(drop=True)
        plan = features.build_feature_plan(roles, train, for_linear=False)
        fitted, xt = features.fit_transform(plan, train)
        xs = features.transform(fitted, test)
        scores = {}
        for family in ("lightgbm", "xgboost", "hgb"):
            m = models.make_model(family, "binary", {}, seed=1, n_jobs=2).fit(xt, train["y"].to_numpy())
            scores[family] = m.predict_scores(xs)
        dummy = models.make_baseline("dummy", "binary", seed=1).fit(xt, train["y"].to_numpy())
        pair = metrics.paired_difference(
            "binary", "average_precision", test["y"].to_numpy(), scores["lightgbm"],
            dummy.predict_scores(xs), baseline="dummy", strategy="stratified", seed=1,
        )
        print(json.dumps({
            "names": list(fitted.feature_names),
            "n_features": fitted.n_features,
            "verdict": pair.verdict,
            "diff": pair.diff,
            "torch": "torch" in sys.modules,
        }))
        """
    )
    assert out["torch"] is False
    assert out["names"] == [f"f{i:04d}" for i in range(1, out["n_features"] + 1)]
    assert out["verdict"] == "better" and out["diff"] > 0


def test_s3_a_booster_refuses_to_run_after_torch_was_imported_first() -> None:
    """The guard of `mlops_factory.tabular` reaches Quick modeling: no booster fit in a process that imported
    torch before the boosters (it would crash); `available_boosters()` says so with a reason code."""
    out = _run(
        """
        import json
        try:
            import torch  # noqa: F401
        except ImportError:
            print(json.dumps({"skipped": True}))
            raise SystemExit(0)
        from mlops_factory.quick import boosters
        status = boosters.available_boosters()
        print(json.dumps({"skipped": False, "available": status.available, "reason": status.reason}))
        """,
        timeout=600,
    )
    if out["skipped"]:
        pytest.skip("torch is not installed")
    assert out["available"] is False
    assert out["reason"] == "torch_before_booster"
