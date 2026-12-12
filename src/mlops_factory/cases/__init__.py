"""Case adapters (U01–U06): one sub-package per case (ADR-0021, ADR-0034).

Shared code (the DVC stage and runner, the CLI, the smoke check) reaches a case only through the
entry points below, so a case adapter is added without editing shared files. A case without its
package (or without one entry point) stays explicitly unimplemented (exit 69 in the DVC stage, a
nonzero CLI exit), never a silent success.

Package `mlops_factory.cases.<case>` (`__init__.py`):
- `STAGE_DEPS: dict[str, tuple[str, ...]]` — project files the `train` / `predict_dev` stages import
  or read beyond the generic stage code (the runner adds them to `dvc.yaml`);
- `PARAMS: dict[str, Any]` — the case's `pipelines/<case>/params.yaml` (`assets`, `features`,
  optional `lagged_inputs`, `train`); `PARAM_NOTES: tuple[str, ...]` — optional header lines;
- `MODELS: dict[str, str]` — work directory name -> experiment-contract model id;
- `DEFAULT_MODEL: str` — the model directory `factory candidate freeze` uses by default.

Modules of the package:
- `.pipeline`: `train(root, work, params)`, `predict_dev(root, work, params)` (DVC stages) and
  `open_tracking(root)` (the MLflow store: server when running, else the local SQLite file);
- `.candidate`: `freeze_candidate(root, model, tracking, *, request_id, budget_reservation_id,
  profile) -> FrozenCandidate`;
- `.predictor`: `load(bundle_dir, manifest) -> Predictor` (registered in `interfaces/predictor.py`);
- `.evaldata` (optional): `dev_inputs(root, model, contract)` -> an object with `y_true`, `scores`,
  `source`, `row_ids`, `slices` and optionally `metric_params`, `clusters`, `blocks`, `days`,
  `dev_row_ids` (threshold drafts from dev, G01).

`mlops_factory.testing.<case>`: `run_smoke(base: Path) -> dict` (`make smoke CASE=<case>`).

`CASES` are the built-in cases: the v1 enumeration `contracts.base.CASES`, which the built-in table of the
case registry (`mlops_factory.contracts.case_descriptors`, V10) equals (a test binds them). A built-in case
never imports the registry: this module stays inside the import closure that the stage cache keys and the
candidate sandbox stage. A plugin case registered there is never imported in-process: `case_module`
refuses it explicitly (the registry is imported only to tell a plugin case from an unknown name).
"""

from __future__ import annotations

import importlib
from types import ModuleType

from mlops_factory import caseids
from mlops_factory.caseids import ACTIVE_CASES as CASES

__all__ = ["CASES", "CaseNotImplemented", "case_module", "implemented"]


class CaseNotImplemented(LookupError):
    """The case (or this entry point of it) has no adapter yet."""


def case_module(case: str, name: str = "", *, package: str = "mlops_factory.cases") -> ModuleType:
    """Import `<package>.<case>[.<name>]`. Raises CaseNotImplemented when exactly that module (or
    the case package) does not exist, and for a case that is not registered or is a plugin case; an import
    error *inside* an existing module propagates."""
    if case not in CASES:
        from mlops_factory.contracts.case_descriptors import REGISTRY  # lazy: never on a built-in case's path

        if REGISTRY.find(case) is not None:
            raise CaseNotImplemented(
                f"case {case!r} is a plugin case: it runs in the plugin host, not in-process"
            )
        hint = caseids.rejection_hint(case) if isinstance(case, str) else None
        raise CaseNotImplemented(f"unknown case {case!r}" + (f": {hint}" if hint else ""))
    target = f"{package}.{case}" + (f".{name}" if name else "")
    try:
        return importlib.import_module(target)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if target == missing or target.startswith(missing + "."):
            raise CaseNotImplemented(f"{target} is not implemented yet") from None
        raise


def implemented(case: str) -> bool:
    """True when the case package exists (its pipeline may still be incomplete)."""
    try:
        case_module(case)
    except CaseNotImplemented:
        return False
    return True
