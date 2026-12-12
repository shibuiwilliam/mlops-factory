"""The `pipeline.spec.v1` of a case, built from the DVC render logic (J02, ADR-0068 decision 2-3).

`pipelines/runner.py` still decides which stages exist and what each depends on (its `CODE_DEPS`, the
case package's `STAGE_DEPS`, the params keys, the manifests and the contract). `spec_for_params`
reads those same tables, so the stage cache has the granularity of the old DVC DAG:

    stage -> code_deps (src files and uv.lock), inputs (contract, manifests, upstream outputs),
             params keys, outputs, depends_on (derived from which stage produces an input)

`load_spec` prefers `pipelines/<case>/pipeline.yaml` (J04 materialises those files) and falls back
to the derived spec. `dependency_differences` proves, stage by stage, that a spec and the retired DVC
DAG (`dvc.yaml` form) declare the same deps, params, outputs and edges (J04's equivalence test uses it).

This module imports no torch and no case adapter code beyond the case package `__init__`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.contracts.pipeline_spec import PipelineSpec, PipelineSpecError, PipelineStage
from mlops_factory.contracts.registry import DocumentError, load_document
from mlops_factory.pipelines import runner

SPEC_VERSION = "factory.pipeline.spec/v1"
CODE_PREFIXES = ("src/",)
CODE_FILES = ("uv.lock",)


def pipeline_yaml_path(root: Path, case: str) -> Path:
    return root / "pipelines" / case / "pipeline.yaml"


def params_path(root: Path, case: str) -> Path:
    return root / "pipelines" / case / "params.yaml"


def _is_code(path: str) -> bool:
    return path.startswith(CODE_PREFIXES) or path in CODE_FILES


def default_params(case: str, contract_case: str | None = None) -> dict[str, Any]:
    """The params document `runner.render` writes for `case` (defaults filled the same way)."""
    try:
        p = dict(runner.case_params(case))
    except KeyError:
        raise PipelineSpecError(f"case {case!r} has no default params; give a params file") from None
    p.setdefault("device", "cpu")
    p.setdefault("train", {"scale": 1.0})
    if contract_case:
        p["contract_case"] = contract_case
    return p


def _dvc_stage_table(
    case: str, params: Mapping[str, Any], contract_case: str | None
) -> dict[str, dict[str, Any]]:
    """Per stage: deps (all, in render order), param keys, outs. Mirrors the retired DVC renderer exactly; the
    frozen `dvc.yaml` files in the J02 tests guard the table."""
    work = f".factory/work/{case}"
    manifests = [f".factory/data/manifests/{a}.manifest.json" for a in params["assets"]]
    contract = f"contracts/cases/{contract_case or case}/data.yaml"
    case_deps = runner.case_stage_deps(case)
    code = list(runner.CODE_DEPS)
    return {
        "validate": {"deps": [*code, *manifests], "params": ["assets"], "outs": [f"{work}/validate.json"]},
        "split": {
            "deps": [*code, f"{work}/validate.json"],
            "params": [],
            "outs": [f"{work}/split.json", f"{work}/split"],
        },
        "features": {
            "deps": [*code, contract, f"{work}/split.json"],
            "params": ["features"],
            "outs": [f"{work}/features.json", f"{work}/features"],
        },
        "train": {
            "deps": [*code, *case_deps.get("train", ()), f"{work}/features.json"],
            "params": ["train", "device"],
            "outs": [f"{work}/model"],
        },
        "predict_dev": {
            "deps": [*code, *case_deps.get("predict_dev", ()), f"{work}/model"],
            "params": ["device"],
            "outs": [f"{work}/predictions"],
        },
    }


# What the stages really read beyond what the DVC DAG declared (J02 follow-up audit, 2026-11-21).
# The spec is a documented SUPERSET of the DVC deps: `missing_vs_dvc` must stay empty and
# `undocumented_extras` must stay empty, so a new extra needs a reason here. Each row is
# (stage, kind, item, reason); `{work}` is `.factory/work/<case>`, `{case}` the case.
DOCUMENTED_EXTRAS: tuple[tuple[str, str, str, str], ...] = (
    (
        "split",
        "deps",
        ".factory/data/manifests/{case}-split.manifest.json",
        "stage_split reads the split manifest and verifies each file against it",
    ),
    (
        "features",
        "deps",
        "{work}/split",
        "stage_features reads split/<train|dev> files; split.json only carries their digests",
    ),
    ("features", "params", "lagged_inputs", "stage_features reads params.get('lagged_inputs')"),
    ("features", "params", "contract_case", "stage_features reads params.get('contract_case')"),
    (
        "train",
        "deps",
        "{work}/features",
        "the case adapters and the fixture train read features/<train>.parquet|npz directly",
    ),
    ("train", "params", "features", "the case adapters check params['features'] against the contract"),
    ("train", "params", "lagged_inputs", "the forecast adapter reads params.get('lagged_inputs')"),
    ("predict_dev", "deps", "{work}/features.json", "predict_dev adapters read the feature metadata"),
    (
        "predict_dev",
        "deps",
        "{work}/features",
        "predict_dev reads features/dev.parquet|npz (the fixture does so directly)",
    ),
    ("predict_dev", "upstream", "features", "follows from reading the features outputs"),
)
OPTIONAL_PARAMS: frozenset[str] = frozenset({"lagged_inputs", "contract_case"})
"""Params keys the stages read with `.get(...)`: absent in most params files. The cache key records an
explicit `<absent>` sentinel for them, so adding the key later changes the key."""
ABSENT = "<absent>"


def _expand(template: str, case: str) -> str:
    return template.format(work=f".factory/work/{case}", case=case)


def documented_extras(case: str) -> set[tuple[str, str, str]]:
    return {(st, kind, _expand(item, case)) for st, kind, item, _why in DOCUMENTED_EXTRAS}


def _stage_table(
    case: str, params: Mapping[str, Any], contract_case: str | None
) -> dict[str, dict[str, Any]]:
    """The DVC table plus the documented extras."""
    table = _dvc_stage_table(case, params, contract_case)
    for st, kind, item, _why in DOCUMENTED_EXTRAS:
        value = _expand(item, case)
        if kind in ("deps", "params") and value not in table[st][kind]:  # an adapter may declare it already
            table[st][kind] = [*table[st][kind], value]
    return table


def normalise_params(spec: PipelineSpec, stage: str, doc: Mapping[str, Any]) -> dict[str, Any]:
    """`doc` with an explicit sentinel for each OPTIONAL param the stage declares but the file lacks
    (C03's `select_params` refuses a missing key)."""
    out = dict(doc)
    for key in spec.stage(stage).params:
        if key in OPTIONAL_PARAMS and key not in out:
            out[key] = ABSENT
    return out


def spec_for_params(
    case: str, params: Mapping[str, Any], *, contract_case: str | None = None
) -> PipelineSpec:
    """The validated spec for `case` with the given params document."""
    contract_case = contract_case or params.get("contract_case")
    table = _stage_table(case, params, contract_case)
    # The spec header names one of the six contract cases. The test-only `fixture` case (stage.py) is
    # not one of them; it borrows the case of its data contract. Every path still uses `case`.
    header_case = case if case in CASES else contract_case
    if header_case not in CASES:
        raise PipelineSpecError(f"case {case!r} is not one of the six cases and names no contract case")
    produced: dict[str, str] = {}
    for name, st in table.items():
        for o in st["outs"]:
            produced[o] = name
    stages: list[PipelineStage] = []
    for name, st in table.items():
        code, inputs, upstream = [], [], []
        for dep in st["deps"]:
            if _is_code(dep):
                code.append(dep)
                continue
            inputs.append(dep)
            producer = next((s for o, s in produced.items() if dep == o or dep.startswith(o + "/")), None)
            if producer and producer != name and producer not in upstream:
                upstream.append(producer)
        stages.append(
            PipelineStage(
                name=name,
                depends_on=upstream,
                code_deps=code,
                params=st["params"],
                inputs=inputs,
                outputs=st["outs"],
            )
        )
    return PipelineSpec.model_validate(
        {
            "schema_version": SPEC_VERSION,
            "case": header_case,
            "params_file": f"pipelines/{case}/params.yaml",
            "common_code_deps": [],
            "stages": [s.model_dump() for s in stages],
        }
    )


def spec_for_case(
    case: str,
    *,
    root: Path | None = None,
    params: Mapping[str, Any] | None = None,
    contract_case: str | None = None,
) -> PipelineSpec:
    """The derived spec: params from the argument, else the project's `params.yaml`, else the
    case defaults (the manifests named by `assets` are the only params-dependent part of the shape)."""
    doc: Mapping[str, Any]
    if params is not None:
        doc = params
    elif root is not None and params_path(root, case).is_file():
        doc = load_params_doc(root, case)
    else:
        doc = default_params(case, contract_case)
    return spec_for_params(case, doc, contract_case=contract_case)


def load_params_doc(root: Path, case: str) -> dict[str, Any]:
    p = params_path(root, case)
    try:
        doc = yaml.safe_load(p.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise PipelineSpecError(f"params file for {case} is unreadable ({type(exc).__name__})") from None
    if not isinstance(doc, dict):
        raise PipelineSpecError(f"params file for {case} is not a mapping")
    return doc


def load_pipeline_yaml(root: Path, case: str) -> PipelineSpec:
    """Validate `pipelines/<case>/pipeline.yaml` (a refusal never echoes file contents)."""
    path = pipeline_yaml_path(root, case)
    try:
        doc = load_document(path, expect=PipelineSpec)
    except DocumentError as exc:
        raise PipelineSpecError(f"pipeline.yaml for {case} is invalid: {str(exc)[:160]}") from None
    assert isinstance(doc, PipelineSpec)
    if doc.case != case:
        raise PipelineSpecError(f"pipeline.yaml names case {doc.case!r}, expected {case!r}")
    return doc


def load_spec(root: Path, case: str) -> PipelineSpec:
    """`pipeline.yaml` when it exists (J04), else the spec derived from the DVC render tables."""
    if pipeline_yaml_path(root, case).is_file():
        return load_pipeline_yaml(root, case)
    return spec_for_case(case, root=root)


# ----------------------------------------------------------------------------- equivalence with DVC


@dataclass(frozen=True)
class DependencyView:
    deps: frozenset[str]
    params: frozenset[tuple[str, str]]  # (params file, key)
    outs: frozenset[str]
    upstream: frozenset[str]  # stages whose outputs this stage reads


def spec_dependency_view(spec: PipelineSpec) -> dict[str, DependencyView]:
    out = {}
    for st in spec.stages:
        deps = {*spec.common_code_deps, *st.code_deps, *(i for i in st.inputs if not i.startswith("sha256:"))}
        out[st.name] = DependencyView(
            deps=frozenset(deps),
            params=frozenset((spec.params_file, k) for k in st.params),
            outs=frozenset(st.outputs),
            upstream=frozenset(st.depends_on),
        )
    return out


def dvc_dependency_view(dvc_doc: Mapping[str, Any]) -> dict[str, DependencyView]:
    """The same view of a parsed `dvc.yaml`; edges are derived the way DVC derives them (an output
    that a stage lists as a dependency, or a dependency inside an output directory)."""
    stages: Mapping[str, Mapping[str, Any]] = dvc_doc["stages"]
    produced = {o: n for n, s in stages.items() for o in s.get("outs", [])}
    out = {}
    for name, s in stages.items():
        deps = list(s.get("deps", []))
        params: set[tuple[str, str]] = set()
        for entry in s.get("params", []):
            if isinstance(entry, Mapping):
                for f, keys in entry.items():
                    params |= {(f, k) for k in keys}
            else:
                params.add(("params.yaml", str(entry)))
        up = {p for d in deps for o, p in produced.items() if (d == o or d.startswith(o + "/")) and p != name}
        out[name] = DependencyView(
            frozenset(deps), frozenset(params), frozenset(s.get("outs", [])), frozenset(up)
        )
    return out


def dvc_table_doc(
    case: str, *, params: Mapping[str, Any] | None = None, contract_case: str | None = None
) -> dict[str, Any]:
    """The `dvc.yaml`-shaped document (`stages: {name: {deps, params, outs}}`) of the retired DVC renderer
    for `case`, rebuilt from the same tables (`_dvc_stage_table`). DVC itself is gone (J04): this is the
    baseline that `dependency_differences` compares a spec with (the spec must declare everything the old
    DAG declared, plus only documented extras). The six committed `dvc.yaml` files of M5/M02 are frozen in
    `tests/unit/test_j02_activities.py` and checked against the spec independently of this table."""
    doc = dict(params) if params is not None else default_params(case, contract_case)
    pfile = f"pipelines/{case}/params.yaml"
    stages = {
        name: {
            "deps": list(st["deps"]),
            "params": [{pfile: list(st["params"])}] if st["params"] else [],
            "outs": list(st["outs"]),
        }
        for name, st in _dvc_stage_table(case, doc, contract_case or doc.get("contract_case")).items()
    }
    return {"stages": stages}


def dvc_render_view(
    case: str, *, params: Mapping[str, Any] | None = None, contract_case: str | None = None
) -> dict[str, DependencyView]:
    """The dependency view of the retired DVC DAG of `case` (see `dvc_table_doc`)."""
    return dvc_dependency_view(dvc_table_doc(case, params=params, contract_case=contract_case))


def missing_vs_dvc(spec: PipelineSpec, dvc_view: Mapping[str, DependencyView]) -> list[str]:
    """Everything the DVC DAG declares that the spec does not (must stay empty), plus any difference
    in the declared outputs. A stage only in one of them is reported."""
    mine = spec_dependency_view(spec)
    out: list[str] = []
    for name in sorted(set(mine) | set(dvc_view)):
        if name not in mine:
            out.append(f"{name}: stage only in DVC")
            continue
        if name not in dvc_view:
            out.append(f"{name}: stage only in the spec")
            continue
        a, b = mine[name], dvc_view[name]
        for label in ("deps", "params", "upstream"):
            lost = getattr(b, label) - getattr(a, label)
            if lost:
                out.append(f"{name}.{label}: only in DVC {sorted(map(str, lost))}")
        if a.outs != b.outs:
            out.append(
                f"{name}.outs: only in spec {sorted(a.outs - b.outs)}, only in DVC {sorted(b.outs - a.outs)}"
            )
    return out


def _spec_case_name(spec: PipelineSpec) -> str:
    return Path(spec.params_file).parts[1]


def extra_vs_dvc(spec: PipelineSpec, dvc_view: Mapping[str, DependencyView]) -> set[tuple[str, str, str]]:
    """What the spec declares beyond the DVC DAG, as (stage, kind, item)."""
    mine = spec_dependency_view(spec)
    out: set[tuple[str, str, str]] = set()
    for name, a in mine.items():
        b = dvc_view.get(name)
        if b is None:
            out.add((name, "stage", name))
            continue
        out |= {(name, "deps", d) for d in a.deps - b.deps}
        out |= {(name, "params", k) for _f, k in a.params - b.params}
        out |= {(name, "upstream", u) for u in a.upstream - b.upstream}
    return out


def undocumented_extras(spec: PipelineSpec, dvc_view: Mapping[str, DependencyView]) -> list[str]:
    """Extras with no row in `DOCUMENTED_EXTRAS` (must stay empty), and documented rows the spec lacks."""
    extra = extra_vs_dvc(spec, dvc_view)
    doc = documented_extras(_spec_case_name(spec))
    out = [f"{st}.{kind}: undocumented extra {item!r}" for st, kind, item in sorted(extra - doc)]
    declared = {
        (name, kind, item)
        for name, v in spec_dependency_view(spec).items()
        for kind, items in (
            ("deps", v.deps),
            ("params", {k for _f, k in v.params}),
            ("upstream", v.upstream),
        )
        for item in items
    }
    out += [
        f"{st}.{kind}: documented {item!r} is not in the spec" for st, kind, item in sorted(doc - declared)
    ]
    return out


def dependency_differences(spec: PipelineSpec, dvc_view: Mapping[str, DependencyView]) -> list[str]:
    """Empty means: the spec declares everything DVC did, and nothing beyond the documented extras."""
    return [*missing_vs_dvc(spec, dvc_view), *undocumented_extras(spec, dvc_view)]


def assert_equivalent_to_dvc(spec: PipelineSpec, dvc_doc: Mapping[str, Any]) -> None:
    diffs = dependency_differences(spec, dvc_dependency_view(dvc_doc))
    if diffs:
        raise PipelineSpecError("spec differs from the DVC render: " + "; ".join(diffs))


__all__ = [
    "ABSENT",
    "DOCUMENTED_EXTRAS",
    "OPTIONAL_PARAMS",
    "DependencyView",
    "assert_equivalent_to_dvc",
    "default_params",
    "dependency_differences",
    "documented_extras",
    "dvc_dependency_view",
    "dvc_render_view",
    "dvc_table_doc",
    "extra_vs_dvc",
    "load_params_doc",
    "load_pipeline_yaml",
    "load_spec",
    "missing_vs_dvc",
    "normalise_params",
    "spec_dependency_view",
    "spec_for_case",
    "spec_for_params",
    "undocumented_extras",
]
