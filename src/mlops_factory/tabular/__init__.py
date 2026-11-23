# isort: skip_file
"""Tabular gradient-boosted models: XGBoost and LightGBM, native-format storage (M7, M01).

Importing this package imports xgboost and lightgbm FIRST (`process`), before anything here can pull in
torch: a process that imported torch before using a booster crashes with SIGSEGV (spike S2-35), and
`ensure_safe_process()` turns that order into an explicit `TabularProcessError`; the opposite order (torch
imported after a booster) crashes too, so it is refused at import time (`TorchAfterBooster`, see
`process`). Missing libraries are `TabularUnavailable` with a reason code; there is never a fallback to
another model.

Plan: docs/dev/adr/0067-m7-plan.md, 0070. Spec: docs/design/16-serving-backends.md section 3.
"""

from __future__ import annotations

from mlops_factory.tabular.process import (
    EXIT_UNAVAILABLE,
    EXIT_UNSAFE_PROCESS,
    REASON_GROUP_MISSING,
    REASON_IMPORT_FAILED,
    REASON_LIBOMP_MISSING,
    REASON_TORCH_AFTER_BOOSTER,
    REASON_TORCH_BEFORE_BOOSTER,
    TabularProcessError,
    TabularUnavailable,
    TorchAfterBooster,
    booster_versions,
    ensure_safe_process,
    require_boosters,
)
from mlops_factory.tabular.params import (
    LightGBMParams,
    TabularParams,
    TabularParamsError,
    XGBoostParams,
    clamp_n_jobs,
    thread_limit,
    validate_within_profile,
    with_profile_threads,
)
from mlops_factory.tabular.io import (
    load_model,
    model_digest,
    save_model,
)
from mlops_factory.tabular.formats import MAX_MODEL_BYTES, ModelFormatError
from mlops_factory.tabular.train import fit, predict, prediction_digest

__all__ = [
    "EXIT_UNAVAILABLE",
    "EXIT_UNSAFE_PROCESS",
    "MAX_MODEL_BYTES",
    "REASON_GROUP_MISSING",
    "REASON_IMPORT_FAILED",
    "REASON_LIBOMP_MISSING",
    "REASON_TORCH_AFTER_BOOSTER",
    "REASON_TORCH_BEFORE_BOOSTER",
    "LightGBMParams",
    "ModelFormatError",
    "TabularParams",
    "TabularParamsError",
    "TabularProcessError",
    "TabularUnavailable",
    "TorchAfterBooster",
    "XGBoostParams",
    "booster_versions",
    "clamp_n_jobs",
    "ensure_safe_process",
    "fit",
    "load_model",
    "model_digest",
    "predict",
    "prediction_digest",
    "require_boosters",
    "save_model",
    "thread_limit",
    "validate_within_profile",
    "with_profile_threads",
]
