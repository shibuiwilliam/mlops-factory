"""M01-S1 (the `tabular` group and its lock) and M01-S4 (explicit failure without the group).

Nothing here fits a booster in the pytest process: xdist workers may have imported torch, which makes a
booster crash (spike S2-35). Every process-level check runs in a fresh interpreter.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
LOCK = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
ARM = "platform_machine == 'arm64' and sys_platform == 'darwin'"
INTEL = "platform_machine == 'x86_64' and sys_platform == 'darwin'"


def _run(code: str, *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


# ------------------------------------------------------------------------------------------ S1


def _group(name: str) -> list[Requirement]:
    return [Requirement(r) for r in PYPROJECT["dependency-groups"][name]]


def _lock_package(name: str) -> dict[str, Any]:
    matches = [p for p in LOCK["package"] if p["name"] == name]
    assert len(matches) == 1, f"{name}: {len(matches)} entries in uv.lock"
    return matches[0]


def test_s1_pyproject_declares_tabular_group_in_default_groups() -> None:
    names = {r.name for r in _group("tabular")}
    assert names == {"xgboost", "lightgbm"}
    defaults = PYPROJECT["tool"]["uv"]["default-groups"]
    assert "tabular" in defaults
    # the existing groups are neither removed nor renamed by adding tabular
    for existing in ("vision", "nlp"):
        assert existing in PYPROJECT["dependency-groups"], existing
        assert existing in defaults, existing
    assert _group("vision") and _group("nlp")


def test_s1_lock_pins_both_libraries_for_arm64_and_x86_64_macos() -> None:
    environments = PYPROJECT["tool"]["uv"]["environments"]
    # the two Macs, and since V09 (M17, the user's decision of 2026-12-05) Linux arm64 for the container image
    linux = "sys_platform == 'linux' and platform_machine == 'aarch64'"
    assert len(environments) == 3 and linux in environments
    assert LOCK["supported-markers"][:2] == [ARM, INTEL]
    assert LOCK["supported-markers"][2:] == ["platform_machine == 'aarch64' and sys_platform == 'linux'"]
    for library in ("xgboost", "lightgbm"):
        package = _lock_package(library)
        wheels = [w["url"].rsplit("/", 1)[-1] for w in package["wheels"]]
        assert any("macosx" in w and "arm64" in w for w in wheels), f"{library}: no arm64 macOS wheel"
        assert any("macosx" in w and "x86_64" in w for w in wheels), f"{library}: no x86_64 macOS wheel"
        # every wheel is pinned by a content hash
        assert all(re.fullmatch(r"sha256:[0-9a-f]{64}", w["hash"]) for w in package["wheels"])
        # the locked version satisfies the project's requirement
        (requirement,) = [r for r in _group("tabular") if r.name == library]
        assert requirement.specifier.contains(Version(package["version"]))


def test_s1_lock_attaches_tabular_to_the_project_for_both_environments() -> None:
    project = _lock_package("mlops-factory")
    locked = {d["name"]: d["marker"] for d in project["dev-dependencies"]["tabular"]}
    assert set(locked) == {"xgboost", "lightgbm"}
    for marker in locked.values():
        assert ARM in marker and INTEL in marker  # resolved in both environments
    # the lock records the same requirement the pyproject declares (the lock is not stale)
    recorded = {d["name"]: d["specifier"] for d in project["metadata"]["requires-dev"]["tabular"]}
    declared = {r.name: str(r.specifier) for r in _group("tabular")}
    assert recorded == declared
    # vision and nlp are still resolved by the same lock
    for existing in ("vision", "nlp"):
        assert project["dev-dependencies"][existing]
        assert project["metadata"]["requires-dev"][existing]


# ------------------------------------------------------------------------------------------ S4

_BLOCK = """
    import importlib.abc, sys
    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname.split(".")[0] == {blocked!r}:
                raise {exception}
            return None
    sys.meta_path.insert(0, Block())
"""


def _blocked(blocked: str, exception: str) -> str:
    return textwrap.dedent(_BLOCK).format(blocked=blocked, exception=exception)


# The dangerous order, simulated without importing the heavy real torch: the booster modules enter
# `sys.modules` AFTER a torch module (the guard reads that order; the real-torch order is checked in
# tests/integration/test_m01_boosters.py). A stand-in torch cannot be put before the real import:
# xgboost/scipy probe `torch` attributes.
TORCH_FIRST = """
import sys, types
import mlops_factory.tabular
_x, _l = sys.modules.pop('xgboost'), sys.modules.pop('lightgbm')
sys.modules['torch'] = types.ModuleType('torch')
sys.modules['xgboost'], sys.modules['lightgbm'] = _x, _l
"""


def _check_command(preamble: str) -> subprocess.CompletedProcess[str]:
    return _run(
        preamble
        + "\nimport runpy, sys\nsys.argv = ['mlops_factory.tabular', 'check']\n"
        + "runpy.run_module('mlops_factory.tabular', run_name='__main__')\n"
    )


@pytest.mark.parametrize("library", ["xgboost", "lightgbm"])
def test_s4_missing_group_fails_with_reason_code_and_nonzero(library: str) -> None:
    proc = _check_command(
        _blocked(library, f"ModuleNotFoundError('No module named {library}', name={library!r})")
    )
    assert proc.returncode == 70, proc.stderr
    report = json.loads(proc.stdout)
    assert report["ok"] is False
    assert report["reason"] == "group_missing"
    assert "uv sync --group tabular" in report["remedy"]
    assert library in report["detail"]


def test_s4_missing_openmp_library_is_a_distinct_reason_with_the_human_remedy() -> None:
    message = "dlopen(libxgboost.dylib): Library not loaded: @rpath/libomp.dylib"
    proc = _check_command(_blocked("xgboost", f"OSError({message!r})"))
    assert proc.returncode == 70, proc.stderr
    report = json.loads(proc.stdout)
    assert report["reason"] == "libomp_missing"
    assert report["remedy"] == "brew install libomp"


def test_s4_no_fallback_model_when_the_group_is_missing() -> None:
    """Importing the package works; fitting or loading fails explicitly; no other model is used."""
    proc = _run(
        _blocked("lightgbm", "ModuleNotFoundError('No module named lightgbm', name='lightgbm')")
        + """
import json, sys, tempfile, pathlib
import numpy as np
import mlops_factory.tabular as t
def _file():
    p = pathlib.Path(tempfile.mkdtemp()) / "m.txt"
    p.write_text("tree\\nversion=v4\\n")
    return p
out = {}
for label, call in {
    "fit_xgboost": lambda: t.fit(t.XGBoostParams(), np.zeros((8, 2)), np.zeros(8), profile="lite"),
    "fit_lightgbm": lambda: t.fit(t.LightGBMParams(), np.zeros((8, 2)), np.zeros(8), profile="lite"),
    "load": lambda: t.load_model(_file()),
}.items():
    try:
        call()
        out[label] = "returned a model"
    except t.TabularUnavailable as exc:
        out[label] = exc.reason
out["sklearn_model_imported"] = any(
    m in sys.modules for m in ("sklearn.ensemble", "sklearn.linear_model", "sklearn.tree")
)
print(json.dumps(out))
"""
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["fit_xgboost"] == out["fit_lightgbm"] == out["load"] == "group_missing"
    assert out["sklearn_model_imported"] is False  # nothing substituted a scikit-learn model


def test_s4_unknown_command_is_a_usage_error() -> None:
    proc = _run(
        "import sys; sys.argv=['x','install']\n"
        "import runpy; runpy.run_module('mlops_factory.tabular', run_name='__main__')"
    )
    assert proc.returncode == 64


# ----------------------------------------------------- torch-before-booster guard (process level)


def test_guard_refuses_when_torch_was_imported_before_the_boosters() -> None:
    proc = _check_command(TORCH_FIRST)
    assert proc.returncode == 71, proc.stderr
    report = json.loads(proc.stdout)
    assert report["ok"] is False
    assert report["reason"] == "torch_before_booster"
    assert "never imported torch" in report["remedy"] or "before torch" in report["remedy"]


def test_guard_accepts_torch_imported_after_the_boosters() -> None:
    proc = _run(
        """
import sys, types, json
import mlops_factory.tabular as t
sys.modules['torch'] = types.ModuleType('torch')   # torch arrives later: the safe order
t.ensure_safe_process()
print(json.dumps({"ok": True}))
"""
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"ok": True}


def test_guard_blocks_every_entry_point_not_only_fit() -> None:
    proc = _run(
        TORCH_FIRST
        + """
import json
import mlops_factory.tabular as t
import numpy as np
out = {}
for label, call in {
    "fit": lambda: t.fit(t.XGBoostParams(), np.zeros((4, 2)), np.zeros(4), profile="lite"),
    "load": lambda: t.load_model("/nonexistent/m.ubj"),
    "predict": lambda: t.predict(object(), np.zeros((1, 2)), profile="lite"),
}.items():
    try:
        call()
        out[label] = "no refusal"
    except t.TabularProcessError as exc:
        out[label] = exc.reason
print(json.dumps(out))
"""
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == dict.fromkeys(("fit", "load", "predict"), "torch_before_booster")


def test_importing_the_package_does_not_import_torch() -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed here (vision/nlp are arm64 only)")
    proc = _run("import sys; import mlops_factory.tabular; print('torch' in sys.modules)")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"


# ------------------------------------------------------------------------- source invariants


def test_tabular_sources_never_import_pickle_family_or_sklearn_wrappers() -> None:
    forbidden_modules = {"pickle", "cPickle", "_pickle", "joblib", "dill", "cloudpickle", "shelve", "marshal"}
    wrappers = {"XGBClassifier", "XGBRegressor", "XGBModel", "LGBMClassifier", "LGBMRegressor", "LGBMModel"}
    for source in sorted((ROOT / "src/mlops_factory/tabular").glob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported = {(node.module or "").split(".")[0]}
            elif isinstance(node, ast.Attribute | ast.Name):
                name = node.attr if isinstance(node, ast.Attribute) else node.id
                assert name not in wrappers, f"{source.name} uses the sklearn wrapper {name}"
                imported = set()
            else:
                continue
            assert not imported & forbidden_modules, f"{source.name} imports {imported & forbidden_modules}"
