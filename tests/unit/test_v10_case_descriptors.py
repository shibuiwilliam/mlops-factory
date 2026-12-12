"""V10 (M17): the cases are descriptors, and a case outside the source tree is a plugin (ADR-0079, design 19).

V10-S1  The six cases give the results of the base commit, and a fictional seventh case registers without
        editing the enumeration.

        Same results: the readings that now go through the case registry are computed at test time by the
        code of the base commit (`git archive c9fa4dc src`, extracted into a temporary directory and put first
        on `sys.path` of a `python -I` child) and by the working tree in another child, and compared: the case
        adapter lookup (`cases.CASES`, `case_module` and `implemented` for the six cases and for names that
        are not cases), the case vocabulary of the verification trace (`harness.trace.item`), the replay
        keys of the dashboard frames (`obs.dashboard.frames.REPLAY_KEY`), the fetch plan of every case and
        profile (`data.materialize.CASE_ASSETS`, and the calls `fetch_case` makes, with the downloads and the
        generators replaced by recorders) and the split build up to the raw manifest it derives from
        (`data.build.RAW_ASSET`, and `data.build.build_case` on the same fake split: the files it writes,
        byte for byte, and the parent asset id, for every case and profile). One difference is intended and
        checked: a replay key is classified by the shape of a case id, so a key of a word of that shape that
        is not a built-in case (`rp-html-...`) is now a replay; every key of a built-in case, and every key
        not of that shape, keeps its classification.

        One description: the built-in table agrees with every list that stays (the closed `CaseId` and
        `CASES` of contract v1, the console's `CaseName` and its two TypeScript lists, the data builders, the
        Predictor loaders of the evaluator's `interfaces/predictor.py` (equal, key for key), the hypothesis
        schema, the initial SLOs, the case lists of `testing.m3`, the case packages, the contract directories
        and the primary metric of each business contract).

        A seventh case: a fictional case behind a `kind: case` plugin (a temporary plugin root, its digest on
        a test allow-list, admitted by the plugin host) registers for the duration of a test and is then
        known to the registry and kept by the trace's writing side, refused in-process by `case_module` with
        its own reason, run only through the plugin host, and gone afterwards; the source files that list the
        cases are not touched. Registration is refused for a plugin not on the allow-list or with another
        digest, for a built-in descriptor, for a used id or plugin, and for an unvalidated
        (`model_construct`) descriptor that breaks a rule; the descriptor refuses a reserved id, a plugin of
        another kind, a plugin case with fetched data and a built-in with a plugin.

        Other processes: a trace span written while the case was registered reads back after it is gone
        and in a child process (stored items are checked by shape); a built-in case imports from the files
        the candidate sandbox stages without importing the case registry.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml
from pydantic import ValidationError

from mlops_factory.contracts import case_descriptors as cd
from mlops_factory.contracts.base import CASES as V1_CASES
from mlops_factory.contracts.base import CaseId
from mlops_factory.contracts.case_descriptors import (
    REGISTRY,
    CaseDescriptor,
    CaseRefused,
    UnknownCase,
    case_ids,
    get_case,
)
from mlops_factory.contracts.manifests import PluginRef

ROOT = Path(__file__).resolve().parents[2]
BASE_COMMIT = "c9fa4dc841cf67fe3ec2e37ac7b0094ee3eeb83c"  # c9fa4dc (V08), before V10
SIX = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
SIX_BASE = tuple(c.removesuffix("_demo") for c in SIX)  # the ids at the base commit (before V16)
NOT_CASES = ("toy_case", "", "Toy_case", "toy_case ", "html", "cases", "fraud-x")
SHAPED_NOT_CASES = ("toy_case", "html", "cases")  # of the shape of a case id, but not a built-in case
PROFILES = ("lite", "standard", "extended")
TOY_CASE = "toy_case"
# the files that hold the enumeration of the cases; registering a case must not change them
ENUMERATION_FILES = (
    "src/mlops_factory/contracts/case_descriptors.py",
    "src/mlops_factory/contracts/base.py",
    "src/mlops_factory/cases/__init__.py",
    "src/mlops_factory/harness/trace.py",
    "src/mlops_factory/obs/dashboard/frames.py",
    "src/mlops_factory/data/materialize.py",
    "src/mlops_factory/data/build.py",
)


# ================================================================================ golden: the base commit

GOLDEN_SCRIPT = textwrap.dedent(
    r"""
    import hashlib, json, shutil, sys
    from pathlib import Path

    if sys.argv[1]:
        sys.path.insert(0, sys.argv[1])
    work, out_path, contracts = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    SIX = tuple(sys.argv[5].split(","))  # the ids of the tree under test (the base commit has the old ones)
    NOT_CASES = ("toy_case", "", "Toy_case", "toy_case ", "html", "cases", "fraud-x")
    PROFILES = ("lite", "standard", "extended")

    import numpy as np
    import pandas as pd

    import mlops_factory.cases as cases
    from mlops_factory.data import build, materialize
    from mlops_factory.data import cases as cs
    from mlops_factory.harness.trace import item
    from mlops_factory.obs.dashboard.frames import REPLAY_KEY

    def outcome(fn):
        try:
            value = fn()
        except Exception as exc:  # the reading is the exception's type and text
            return {"raised": type(exc).__name__, "text": str(exc)}
        return {"value": value}

    doc = {"source": str(Path(cases.__file__).resolve()), "CASES": list(cases.CASES)}
    lookup = {}
    for c in SIX + NOT_CASES:
        lookup[c] = {
            "package": outcome(lambda: cases.case_module(c).__name__),
            "missing": outcome(lambda: cases.case_module(c, "no_such_module").__name__),
            "implemented": cases.implemented(c),
        }
    doc["lookup"] = lookup
    words = [f"case:{c}" for c in SIX + NOT_CASES] + ["case:toy_case:x", "case", "cases:toy_case"]
    doc["trace"] = {w: item(w) for w in words}
    hexes = ("0123456789abcdef0123", "0123456789abcdef012", "0123456789ABCDEF0123", "0123456789abcdef01234")
    keys = [f"rp-{c}-{h}" for c in SIX + NOT_CASES for h in hexes] + ["rp--0123456789abcdef0123", "x"]
    replay = {}
    for k in keys:
        m = REPLAY_KEY.fullmatch(k)
        replay[k] = None if m is None else [m.group(0), m.group(1)]
    doc["replay"] = replay

    doc["case_assets"] = materialize.CASE_ASSETS
    doc["raw_asset"] = build.RAW_ASSET
    calls = []
    def fake_model(root, model, offline=False):
        calls.append(["model", model, offline])
        return None, "m"

    def fake_fraud(root, profile):
        calls.append(["fraud_demo", profile])
        return None, "f"

    materialize.fetch_model = fake_model
    materialize.materialize_fraud = fake_fraud
    fetch = {}
    for c in SIX:
        for profile in PROFILES:
            for offline in (False, True):
                calls.clear()
                res = materialize.fetch_case(
                    work / "fetch", c, offline=offline, profile=profile,
                    fetch_registered=lambda a, o: (calls.append(["registered", a, o]), "r")[1],
                )
                fetch[f"{c}/{profile}/{offline}"] = {"result": [list(r) for r in res], "calls": list(calls)}
    doc["fetch"] = fetch
    doc["fetch_unknown"] = outcome(lambda: materialize.fetch_case(work / "fetch", "toy_case"))

    class Stop(Exception):
        pass

    parents = []

    def stop_at_parent(paths, asset_id):
        parents.append(asset_id)
        raise Stop(asset_id)

    def fake_builder(case):
        def builder(paths, contract, profile="lite", **_):
            n = 6
            ids = [f"r{i}" for i in range(n)]
            tx = [f"t{i}" for i in range(n)]
            table = pd.DataFrame({"row_id": ids, "label": [i % 2 for i in range(n)], "transaction_id": tx})
            split = pd.Series(["train", "train", "dev", "dev", "acceptance", "acceptance"], dtype="string")
            result = cs.CaseSplit(case, table, split, {"fake": 1}, {"rows": n})
            result.arrays["images"] = np.arange(n * 4, dtype=np.uint8).reshape(n, 2, 2)
            result.extra["label_events"] = pd.DataFrame({"transaction_id": [f"t{i}" for i in range(n)]})
            return result
        return builder

    build.manifest_path = stop_at_parent
    build.run_gates = lambda case, result, contract: {"fake": True}
    builds = {}
    for c in SIX:
        cs.BUILDERS[c] = fake_builder(c)
        for profile in PROFILES:
            root = work / f"build-{c}-{profile}"
            shutil.copytree(contracts, root / "contracts" / "cases")
            parents.clear()
            got = outcome(lambda: build.build_case(root, c, profile=profile))
            files = {
                p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((root / ".factory").rglob("*")) if p.is_file()
            }
            builds[f"{c}/{profile}"] = {"outcome": got, "parents": list(parents), "files": files}
    doc["build"] = builds
    out_path.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    """
)


def _base_sources(into: Path) -> Path:
    """The `src` tree of the base commit, extracted from git (never the working tree)."""
    archive = into / "base.tar"
    with archive.open("wb") as out:
        run = subprocess.run(
            ["git", "-C", str(ROOT), "archive", "--format=tar", BASE_COMMIT, "src"],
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
    assert (package / "cases" / "__init__.py").is_file()
    assert not (package / "contracts" / "case_descriptors.py").exists()  # really before V10
    return target / "src"


def _as_renamed(doc: dict[str, Any]) -> dict[str, Any]:
    """The reading of the base commit with its old case ids written as the ids of the tree (V16, ADR-0086):
    every standalone old id (a key, a value, `case:<id>`, `<id>/lite/True`; not `fraud-transactions-v1-lite`)
    and the id inside a replay key (`rp-<id>-<hex>`). The behaviour must equal the tree's after that."""
    old = "|".join(SIX_BASE)
    text = json.dumps(doc, sort_keys=True)
    text = re.sub(rf"(?<![\w-])({old})(?![\w-])", r"\1_demo", text)
    text = re.sub(rf"(?<=rp-)({old})(?=-[0-9a-fA-F])", r"\1_demo", text)
    renamed: dict[str, Any] = json.loads(text)
    return renamed


def test_s1_the_six_cases_read_as_at_the_base_commit(tmp_path: Path) -> None:
    script = tmp_path / "golden.py"
    script.write_text(GOLDEN_SCRIPT, encoding="utf-8")
    base_src = _base_sources(tmp_path)
    env = {"FACTORY_NO_NETWORK": "1", "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    contracts = ROOT / "contracts" / "cases"
    jobs = {}
    for label, src in (("base", str(base_src)), ("tree", "")):
        names = SIX_BASE if label == "base" else SIX
        out = tmp_path / f"{label}.json"
        work = tmp_path / f"work-{label}"
        work.mkdir()
        jobs[label] = (
            out,
            subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    str(script),
                    src,
                    str(work),
                    str(out),
                    str(contracts),
                    ",".join(names),
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            ),
        )
    docs: dict[str, dict[str, Any]] = {}
    for label, (out, proc) in jobs.items():
        _, err = proc.communicate(timeout=280)
        assert proc.returncode == 0, f"{label}: {err[-3000:]}"
        docs[label] = json.loads(out.read_text(encoding="utf-8"))
    base, tree = _as_renamed(docs.pop("base")), docs.pop("tree")
    # each child ran its own sources
    assert base.pop("source").startswith(str(base_src.resolve()))
    assert tree.pop("source") == str((ROOT / "src" / "mlops_factory" / "cases" / "__init__.py").resolve())
    assert set(base) == set(tree)
    # the one intended difference: a replay key is classified by the shape of a case id, not by six names
    # (so every process classifies a key alike); a word of that shape that is not a built-in case is now a
    # replay too. Every key of a built-in case, and every key not of that shape, keeps its classification.
    shaped = {k for k in tree["replay"] if any(k.startswith(f"rp-{w}-") for w in SHAPED_NOT_CASES)}
    assert shaped and all(base["replay"][k] is None for k in shaped)
    assert sorted(k for k in shaped if tree["replay"][k] is not None) == sorted(
        f"rp-{w}-0123456789abcdef0123" for w in SHAPED_NOT_CASES
    )
    for doc in (base, tree):
        doc["replay"] = {k: v for k, v in doc["replay"].items() if k not in shaped}
    different = sorted(k for k in base if base[k] != tree[k])
    assert not different, {k: (base[k], tree[k]) for k in different}

    # the comparison has substance: the readings are the cases' real answers, not empty or uniform
    assert tree["CASES"] == list(SIX)
    assert all(tree["lookup"][c]["package"] == {"value": f"mlops_factory.cases.{c}"} for c in SIX)
    assert all(tree["lookup"][c]["implemented"] for c in SIX)
    assert not any(tree["lookup"][c]["implemented"] for c in NOT_CASES)
    assert (
        tree["trace"]["case:fraud_demo"] == "case:fraud_demo"
        and tree["trace"]["case:toy_case"] != "case:toy_case"
    )
    assert tree["replay"]["rp-nlp_demo-0123456789abcdef0123"] == [
        "rp-nlp_demo-0123456789abcdef0123",
        "nlp_demo",
    ]
    assert tree["fetch"]["fraud_demo/standard/False"]["result"] == [["fraud-transactions-v1-standard", "f"]]
    assert tree["fetch"]["vision_demo/lite/True"]["calls"] == [
        ["registered", "fashion-mnist", True],
        ["model", "mobilenetv3_small_100", True],
    ]
    for c in SIX:
        for profile in PROFILES:
            got = tree["build"][f"{c}/{profile}"]
            expected = f"fraud-transactions-v1-{profile}" if c == "fraud_demo" else tree["case_assets"][c][0]
            assert got["parents"] == [expected]
            assert got["outcome"]["raised"] == "Stop"
            assert len(got["files"]) >= 5  # train/dev/acceptance, assignment, review labels


# ================================================================================ one description


def _business(case: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / "contracts" / "cases" / case / "business.yaml").read_text(encoding="utf-8"))


def test_s1_the_built_in_table_agrees_with_every_enumeration_that_stays() -> None:
    from mlops_factory import cases
    from mlops_factory.console.readmodels.models import CaseName
    from mlops_factory.data.cases import BUILDERS
    from mlops_factory.data.materialize import CASE_ASSETS
    from mlops_factory.interfaces.predictor import LOADERS

    builtin = REGISTRY.builtin_ids()
    assert builtin == SIX == get_args(CaseName)
    assert V1_CASES == SIX_BASE == get_args(CaseId)  # the v1 contracts keep the old ids (V15)
    assert builtin == cases.CASES and tuple(BUILDERS) == builtin and tuple(CASE_ASSETS) == builtin
    assert case_ids() == builtin  # nothing else is registered at import
    assert {d.id: d.predictor_loader for d in REGISTRY.builtins()} == LOADERS
    for desc in REGISTRY.builtins():
        c = desc.id
        assert desc.origin == "builtin" and desc.plugin is None
        assert desc.package == f"mlops_factory.cases.{c}"
        assert (ROOT / "src" / "mlops_factory" / "cases" / c / "__init__.py").is_file()
        assert desc.contracts_dir is not None and (ROOT / desc.contracts_dir / "data.yaml").is_file()
        assert desc.primary_metric == _business(c)["primary_metric"]["name"]
        assert CASE_ASSETS[c] == list(desc.source_assets)
    # the task is the one the metric of the business contract measures
    measures = {
        "average_precision": "binary",
        "mae": "regression",
        "recall_at_10": "ranking",
        "macro_f1": "multiclass",
    }
    for desc in REGISTRY.builtins():
        assert desc.task == measures[_business(desc.id)["primary_metric"]["name"]]
    assert {d.task for d in REGISTRY.builtins()} == set(measures.values())
    assert get_case("fraud_demo").split_parent_asset("lite") == "fraud-transactions-v1-lite"
    assert get_case("nlp_demo").split_parent_asset("lite") == "sms-spam"


# ================================================================================ the fictional seventh case

CASE_PLUGIN = '''"""A fictional seventh case (V10 test): a row scores the mean of its numbers (stdlib)."""
import json, sys
from pathlib import Path

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
rows = json.loads((Path(args["--input-dir"]) / "rows.json").read_text())["rows"]
scores = [sum(r["x"]) / len(r["x"]) for r in rows]
(Path(args["--output-dir"]) / "scores.json").write_text(json.dumps({"scores": scores}))
'''

CASE_MANIFEST = """schema_version = "factory.plugin-manifest/v1"
id = "{plugin_id}"
version = "0.1.0"
api_version = 1
kind = "{kind}"
problems = ["binary"]
formats = ["json"]
device = "cpu"
network = false
deterministic = true
entry = "toy_case.py"
distribution_digest = "{digest}"

[isolation]
process = "separate"
max_seconds = 30
max_output_bytes = 65536
env = []
"""
ZERO = "sha256:" + "0" * 64


def _plugin_root(tmp_path: Path, plugin_id: str = "toy-case", kind: str = "case") -> tuple[Path, str]:
    from mlops_factory.plugins import digest_plugin_root

    root = tmp_path / f"plugin-{plugin_id}-{kind}"
    root.mkdir()
    (root / "toy_case.py").write_text(CASE_PLUGIN, encoding="utf-8")
    manifest = root / "factory-plugin.toml"
    manifest.write_text(CASE_MANIFEST.format(plugin_id=plugin_id, kind=kind, digest=ZERO), encoding="utf-8")
    digest = digest_plugin_root(root)
    manifest.write_text(CASE_MANIFEST.format(plugin_id=plugin_id, kind=kind, digest=digest), encoding="utf-8")
    return root, digest


def _allow(*entries: tuple[str, str]) -> Any:
    from mlops_factory.plugins import parse_allow_list

    body = {
        "schema_version": "factory.plugin-allow-list/v1",
        "plugins": [
            {
                "id": pid,
                "distribution_digest": digest,
                "approved_by": "the V10 test",
                "approved_on": "2026-12-05",
                "reason": "a fictional seventh case for tests only",
            }
            for pid, digest in entries
        ],
    }
    return parse_allow_list(yaml.safe_dump(body, sort_keys=False))


def _toy(plugin: PluginRef, case: str = TOY_CASE) -> CaseDescriptor:
    return CaseDescriptor(
        id=case, origin="plugin", task="binary", primary_metric="average_precision", plugin=plugin
    )


def _file_digests() -> dict[str, str]:
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in ENUMERATION_FILES}


def test_s1_a_fictional_seventh_case_registers_without_editing_the_enumeration(tmp_path: Path) -> None:
    from mlops_factory import cases
    from mlops_factory.data import build
    from mlops_factory.data.materialize import CASE_ASSETS
    from mlops_factory.harness.trace import item
    from mlops_factory.obs.dashboard.frames import REPLAY_KEY
    from mlops_factory.plugins import PluginHost

    root, digest = _plugin_root(tmp_path)
    allow = _allow(("toy-case", digest))
    host = PluginHost(allow)
    admitted = host.admit(root)  # the manifest, the allow-list entry and the files agree
    manifest = admitted.manifest
    plugin = PluginRef(id=manifest.id, kind=manifest.kind, distribution_digest=admitted.digest)
    desc = _toy(plugin)
    key = f"rp-{TOY_CASE}-0123456789abcdef0123"
    files_before = _file_digests()
    assert TOY_CASE not in case_ids() and item(f"case:{TOY_CASE}") != f"case:{TOY_CASE}"
    # a replay key is classified by its shape: the same answer with and without the registration
    assert REPLAY_KEY.fullmatch(key) is not None
    with pytest.raises(cases.CaseNotImplemented, match="unknown case"):
        cases.case_module(TOY_CASE)

    with REGISTRY.added(desc, allowed=allow.plugins):
        assert case_ids() == (*SIX, TOY_CASE)  # the built-ins keep their order
        assert get_case(TOY_CASE) == desc and desc.package is None and desc.predictor_loader is None
        assert item(f"case:{TOY_CASE}") == f"case:{TOY_CASE}"
        m = REPLAY_KEY.fullmatch(key)
        assert m is not None and m.group(1) == TOY_CASE
        # never imported in-process, with its own reason; no data the factory fetches or splits
        with pytest.raises(cases.CaseNotImplemented, match="plugin case"):
            cases.case_module(TOY_CASE)
        assert not cases.implemented(TOY_CASE)
        assert TOY_CASE not in CASE_ASSETS
        with pytest.raises(Exception, match="plugin case has no data"):
            build.build_case(tmp_path / "project", TOY_CASE)
        # the v1 enumerations do not change
        assert cases.CASES == SIX and V1_CASES == SIX_BASE
        # its code runs through the plugin host only, in a separate process, on files
        rows = tmp_path / "rows.json"
        rows.write_text(json.dumps({"rows": [{"x": [1, 3]}, {"x": [0.5]}]}), encoding="utf-8")
        run = host.run(admitted, {"rows.json": rows}, work_dir=tmp_path / "run", stage="dev")
        out = {o.name: o for o in run.outputs}
        assert json.loads(out["scores.json"].content) == {"scores": [2.0, 0.5]}
        assert run.plugin_id == "toy-case" and run.distribution_digest == plugin.distribution_digest

    assert case_ids() == SIX and REGISTRY.find(TOY_CASE) is None
    assert item(f"case:{TOY_CASE}") != f"case:{TOY_CASE}" and REPLAY_KEY.fullmatch(key) is not None
    with pytest.raises(UnknownCase):
        get_case(TOY_CASE)
    assert _file_digests() == files_before


def test_s1_registration_refuses_what_the_allow_list_does_not_admit(tmp_path: Path) -> None:
    _root, digest = _plugin_root(tmp_path)
    plugin = PluginRef(id="toy-case", kind="case", distribution_digest=digest)
    desc = _toy(plugin)
    with pytest.raises(CaseRefused, match="not on the allow-list"):
        REGISTRY.register(desc, allowed=_allow(("other-plugin", digest)).plugins)
    with pytest.raises(CaseRefused, match="not on the allow-list"):
        REGISTRY.register(desc, allowed=())
    with pytest.raises(CaseRefused, match="digest"):
        REGISTRY.register(desc, allowed=_allow(("toy-case", ZERO)).plugins)
    # a built-in descriptor is the table, never a run-time registration
    with pytest.raises(CaseRefused, match="only a plugin case"):
        REGISTRY.register(get_case("fraud_demo"), allowed=())
    builtin_like = CaseDescriptor(
        id="extra",
        origin="builtin",
        task="binary",
        primary_metric="auc",
        source_assets=("a",),
        split_parent="a",
    )
    with pytest.raises(CaseRefused, match="only a plugin case"):
        REGISTRY.register(builtin_like, allowed=())
    allow = _allow(("toy-case", digest)).plugins
    # a used id: a built-in one, or a plugin case registered already; one plugin backs one case
    with pytest.raises(CaseRefused, match="registered"):
        REGISTRY.register(_toy(plugin, case="fraud_demo"), allowed=allow)
    with REGISTRY.added(desc, allowed=allow):
        with pytest.raises(CaseRefused, match="a case of that id is registered"):
            REGISTRY.register(desc, allowed=allow)
        with pytest.raises(CaseRefused, match="another case is registered with that plugin"):
            REGISTRY.register(_toy(plugin, case="toy_case_two"), allowed=allow)
    with pytest.raises(CaseRefused, match="cannot be removed"):
        REGISTRY.unregister("anomaly_demo")
    REGISTRY.unregister("never_registered")  # nothing to do
    assert case_ids() == SIX


def test_s1_the_descriptor_refuses_what_contradicts_its_origin(tmp_path: Path) -> None:
    _root, digest = _plugin_root(tmp_path)
    plugin = PluginRef(id="toy-case", kind="case", distribution_digest=digest)
    for bad in ("test", "html", "class", "Toy", "a", "toy-case", "x" * 33):
        with pytest.raises(ValidationError):
            _toy(plugin, case=bad)
    backend = PluginRef(id="toy-case", kind="backend", distribution_digest=digest)
    with pytest.raises(ValidationError, match="kind 'case'"):
        _toy(backend)
    with pytest.raises(ValidationError, match="kind 'case'"):
        CaseDescriptor(id=TOY_CASE, origin="plugin", task="binary", primary_metric="auc")
    with pytest.raises(ValidationError, match="no data the factory fetches"):
        CaseDescriptor(
            id=TOY_CASE,
            origin="plugin",
            task="binary",
            primary_metric="auc",
            plugin=plugin,
            source_assets=("ai4i2020",),
        )
    with pytest.raises(ValidationError, match="has no plugin"):
        CaseDescriptor(
            id="extra",
            origin="builtin",
            task="binary",
            primary_metric="auc",
            source_assets=("a",),
            split_parent="a",
            plugin=plugin,
        )
    with pytest.raises(ValidationError, match="source assets"):
        CaseDescriptor(id="extra", origin="builtin", task="binary", primary_metric="auc")
    with pytest.raises(ValidationError):  # a pickle-like or path-like asset name is not an asset id
        CaseDescriptor(
            id="extra",
            origin="builtin",
            task="binary",
            primary_metric="auc",
            source_assets=("../x",),
            split_parent="a",
        )
    with pytest.raises(CaseRefused):
        cd.CaseRegistry([_toy(plugin)])  # the built-in table holds built-in cases only
    with pytest.raises(CaseRefused):
        cd.CaseRegistry([get_case("nlp_demo"), get_case("nlp_demo")])
    with pytest.raises(CaseRefused, match="no data"):
        _toy(plugin).split_parent_asset("lite")


def test_s1_a_plugin_of_another_kind_cannot_stand_behind_a_case(tmp_path: Path) -> None:
    """A plugin admitted as a backend cannot stand behind a case: the descriptor takes the manifest's kind."""
    from mlops_factory.plugins import PluginHost

    root, digest = _plugin_root(tmp_path, plugin_id="toy-backend", kind="backend")
    admitted = PluginHost(_allow(("toy-backend", digest))).admit(root)
    with pytest.raises(ValidationError, match="kind 'case'"):
        _toy(PluginRef(id=admitted.manifest.id, kind=admitted.manifest.kind, distribution_digest=digest))
    shutil.rmtree(root)


def test_s1_registration_validates_the_descriptor_again(tmp_path: Path) -> None:
    """A descriptor built without validation (`model_construct`) cannot smuggle a reserved id or a plugin of
    another kind into the registry."""
    _root, digest = _plugin_root(tmp_path)
    allow = _allow(("toy-case", digest)).plugins
    good = PluginRef(id="toy-case", kind="case", distribution_digest=digest)
    for fields in (
        {"id": "test", "plugin": good},
        {"id": "toy-case", "plugin": good},
        {
            "id": TOY_CASE,
            "plugin": PluginRef.model_construct(id="toy-case", kind="backend", distribution_digest=digest),
        },
    ):
        forged = CaseDescriptor.model_construct(
            origin="plugin",
            task="binary",
            primary_metric="auc",
            source_assets=(),
            split_parent=None,
            **fields,
        )
        with pytest.raises(CaseRefused, match="does not validate"):
            REGISTRY.register(forged, allowed=allow)
    with pytest.raises(CaseRefused, match="not a case descriptor"):
        REGISTRY.register({"id": TOY_CASE}, allowed=allow)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    assert case_ids() == SIX


# ================================================================================ readers in other processes


def test_s1_a_trace_written_with_a_plugin_case_reads_back_after_it_is_gone(tmp_path: Path) -> None:
    """The trace keeps `case:<id>` only for a case registered in the WRITING process; a stored item is checked
    by the shape of a case id, so a process without the registration reads it."""
    from mlops_factory.harness.trace import EVENT_KINDS, Span, item, stored_item

    _root, digest = _plugin_root(tmp_path)
    plugin = PluginRef(id="toy-case", kind="case", distribution_digest=digest)
    name = sorted(EVENT_KINDS)[0]
    with REGISTRY.added(_toy(plugin), allowed=_allow(("toy-case", digest)).plugins):
        written = Span(seq=0, name=name, items=[item(f"case:{TOY_CASE}"), item("case:fraud_demo")])
        text = written.model_dump_json()
    assert TOY_CASE not in case_ids()
    assert json.loads(text)["items"] == [f"case:{TOY_CASE}", "case:fraud_demo"]
    back = Span.model_validate_json(text)  # read in a process where the case is not registered
    assert back == written
    # a child process that never registered it reads it too
    script = (
        "import sys; from mlops_factory.harness.trace import Span; "
        "print(Span.model_validate_json(sys.stdin.read()).items)"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], input=text, capture_output=True, text=True, timeout=120, check=False
    )
    assert out.returncode == 0, out.stderr[-1500:]
    assert out.stdout.strip() == str([f"case:{TOY_CASE}", "case:fraud_demo"])
    # writing without the registration digests the word; a word not of the shape of a case id is never stored
    assert item(f"case:{TOY_CASE}").startswith("case:#")
    assert stored_item(f"case:{TOY_CASE}") == f"case:{TOY_CASE}"
    for bad in ("case:html", "case:Toy", "case:toy-case"):
        assert stored_item(bad).startswith("case:#")
        with pytest.raises(ValidationError):
            Span(seq=0, name=name, items=[bad])


def test_s1_the_replay_key_shape_is_the_case_id_shape() -> None:
    from mlops_factory.contracts.base import OPEN_CASE_ID_PATTERN
    from mlops_factory.obs.dashboard import frames

    assert f"^{frames.CASE_ID_SHAPE}$" == OPEN_CASE_ID_PATTERN
    for case in SIX:
        assert frames.REPLAY_KEY.fullmatch(f"rp-{case}-0123456789abcdef0123") is not None


def _stage(into: Path, rels: list[str]) -> Path:
    package = ROOT / "src" / "mlops_factory"
    for rel in rels:
        target = into / "mlops_factory" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package / rel, target)
    return into


def _package_files(sub: str) -> list[str]:
    base = ROOT / "src" / "mlops_factory" / sub
    return [
        f"{sub}/{p.relative_to(base).as_posix()}" for p in base.rglob("*.py") if "__pycache__" not in p.parts
    ]


STAGED_SCRIPT = textwrap.dedent(
    """
    import json, sys
    sys.path.insert(0, sys.argv[1])
    import mlops_factory
    from mlops_factory.cases import case_module
    from mlops_factory.interfaces.predictor import resolve_loader
    doc = {"package": mlops_factory.__file__, "case": case_module("anomaly_demo").__name__}
    try:
        loader = resolve_loader("anomaly_demo")
        doc["loader"] = f"{loader.__module__}:{loader.__name__}"
    except ModuleNotFoundError as exc:
        doc["missing"] = exc.name
    doc["modules"] = sorted(m for m in sys.modules if m.startswith("mlops_factory"))
    print(json.dumps(doc))
    """
)


def _run_staged(staged: Path, tmp_path: Path) -> dict[str, Any]:
    out = subprocess.run(
        [sys.executable, "-I", "-c", STAGED_SCRIPT, str(staged)],
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    doc: dict[str, Any] = json.loads(out.stdout.strip().splitlines()[-1])
    assert doc["package"] == str(staged / "mlops_factory" / "__init__.py")  # the staged code, not the tree
    assert doc["case"] == "mlops_factory.cases.anomaly_demo"
    assert "mlops_factory.contracts.case_descriptors" not in doc["modules"]
    return doc


CLOSURE_SCRIPT = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path
    import mlops_factory
    from mlops_factory.interfaces.predictor import resolve_loader
    resolve_loader("anomaly_demo")
    root = Path(mlops_factory.__file__).resolve().parent
    files = sorted(
        Path(m.__file__).resolve().relative_to(root).as_posix()
        for name, m in list(sys.modules.items())
        if name.startswith("mlops_factory") and getattr(m, "__file__", None)
    )
    print(json.dumps(files))
    """
)


def test_s1_a_built_in_case_loads_from_the_staged_sandbox_code_without_the_registry(tmp_path: Path) -> None:
    """The candidate sandbox stages only `isolation.sandbox.CODE_FILES` and the case package. A built-in case
    must import from staged files without the case registry: the case lookup never imports it on that path.

    1. Exactly CODE_FILES and the anomaly package: `mlops_factory.cases` and the case package import, and
       resolving the loader does not fail on the registry. Found while testing V10 (not caused by it, the
       same at c9fa4dc): CODE_FILES lacks modules the anomaly Predictor imports (`backends/`, `profiles.py`),
       so the resolution from exactly those files stops at one of them; isolation/sandbox.py is outside
       V10's paths. The test accepts a missing module of the factory other than the registry.
    2. The anomaly loader's real import closure (measured in a fresh interpreter of the tree) staged alone:
       the loader resolves, and the registry is not in that closure."""
    from mlops_factory.isolation.sandbox import CODE_FILES

    exact = _run_staged(
        _stage(tmp_path / "exact", [*CODE_FILES, *_package_files("cases/anomaly_demo")]), tmp_path
    )
    if "loader" not in exact:
        missing = str(exact["missing"])
        assert missing.startswith("mlops_factory.") and "case_descriptors" not in missing, missing
    out = subprocess.run(
        [sys.executable, "-I", "-c", CLOSURE_SCRIPT],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    closure = json.loads(out.stdout.strip().splitlines()[-1])
    assert "cases/__init__.py" in closure and "contracts/case_descriptors.py" not in closure
    full = _run_staged(_stage(tmp_path / "closure", closure), tmp_path)
    assert full.get("loader") == "mlops_factory.cases.anomaly_demo.predictor:load", full.get("missing")


# ================================================================================ the lists that stay


def _ts_list(path: Path, pattern: str) -> tuple[str, ...]:
    """The string literals of the first array literal matched by `pattern` (read as text, never run)."""
    import re

    m = re.search(pattern + r"\s*\[([^\]]*)\]", path.read_text(encoding="utf-8"))
    assert m is not None, (path, pattern)
    return tuple(re.findall(r'"([^"]*)"', m.group(1)))


def test_s1_the_other_case_lists_equal_the_built_in_table() -> None:
    from mlops_factory.bench.slo import INITIAL_SLO
    from mlops_factory.loops.experiment.hypothesis import HYPOTHESIS_JSON_SCHEMA
    from mlops_factory.testing import m3

    builtin = REGISTRY.builtin_ids()
    assert tuple(HYPOTHESIS_JSON_SCHEMA["properties"]["case"]["enum"]) == builtin
    assert set(INITIAL_SLO) == set(builtin)
    assert builtin == m3.ALL_CASES and set(m3.CASES) == set(builtin) - {"anomaly_demo"}
    console = ROOT / "console" / "src"
    assert (
        _ts_list(console / "components" / "CaseList.ts", r"CASE_NAMES:\s*readonly CaseName\[\]\s*=")
        == builtin
    )
    assert _ts_list(console / "api" / "validate.ts", r"const cases\s*=") == builtin
