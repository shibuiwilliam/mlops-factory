"""Deterministic, bounded parameters for XGBoost and LightGBM (M01, ADR-0070).

Only the hyperparameters listed here can be tuned, each inside a fixed range; unknown names and
out-of-range, NaN or infinite values are refused (`extra="forbid"`). Determinism settings are not
tunable: XGBoost always uses `tree_method="hist"`; LightGBM always sets `deterministic=True` and
`force_row_wise=True` (spike S2-29: same seed gives identical predictions, also for n_jobs 1 versus 4).
`n_jobs` is explicit (LightGBM's -1 ignores OMP_NUM_THREADS, spike) and never above the profile's
CPU thread limit (`profiles.Profile.cpu_threads`).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mlops_factory.profiles import Profile, get_profile

Objective = Literal["binary", "regression"]

_MAX_SEED = 2**31 - 1


class TabularParamsError(ValueError):
    """Parameters refused: over the profile's thread limit or not a valid combination."""


class _BaseParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    objective: Objective = "binary"
    seed: int = Field(default=0, ge=0, le=_MAX_SEED, strict=True)
    n_jobs: int = Field(default=1, ge=1, le=64, strict=True)
    n_estimators: int = Field(default=100, ge=1, le=2000, strict=True)
    learning_rate: float = Field(default=0.1, ge=0.005, le=1.0)
    # Class weight of the positive class (binary only). None = no weighting.
    scale_pos_weight: float | None = Field(default=None, gt=0.0, le=1000.0)

    @model_validator(mode="after")
    def _weight_only_for_binary(self) -> _BaseParams:
        if self.scale_pos_weight is not None and self.objective != "binary":
            raise ValueError("scale_pos_weight (class weight) is only valid for objective=binary")
        return self


class XGBoostParams(_BaseParams):
    library: Literal["xgboost"] = "xgboost"
    tree_method: Literal["hist"] = "hist"
    max_depth: int = Field(default=6, ge=1, le=12)
    subsample: float = Field(default=1.0, ge=0.3, le=1.0)
    colsample_bytree: float = Field(default=1.0, ge=0.3, le=1.0)
    reg_lambda: float = Field(default=1.0, ge=0.0, le=100.0)
    min_child_weight: float = Field(default=1.0, ge=0.0, le=100.0)

    def booster_params(self) -> dict[str, Any]:
        """The dict for `xgboost.train` (the native API). `n_estimators` is `num_boost_round`."""
        params: dict[str, Any] = {
            "objective": "binary:logistic" if self.objective == "binary" else "reg:squarederror",
            "eta": self.learning_rate,
            "max_depth": self.max_depth,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "lambda": self.reg_lambda,
            "min_child_weight": self.min_child_weight,
            "tree_method": self.tree_method,
            "seed": self.seed,
            "nthread": self.n_jobs,
            "verbosity": 0,
        }
        if self.scale_pos_weight is not None:
            params["scale_pos_weight"] = self.scale_pos_weight
        return params


class LightGBMParams(_BaseParams):
    library: Literal["lightgbm"] = "lightgbm"
    deterministic: Literal[True] = True
    force_row_wise: Literal[True] = True
    num_leaves: int = Field(default=31, ge=2, le=256)
    min_data_in_leaf: int = Field(default=20, ge=1, le=1000)
    feature_fraction: float = Field(default=1.0, ge=0.3, le=1.0)
    bagging_fraction: float = Field(default=1.0, ge=0.3, le=1.0)
    lambda_l2: float = Field(default=0.0, ge=0.0, le=100.0)

    def booster_params(self) -> dict[str, Any]:
        """The dict for `lightgbm.train` (the native API). `n_estimators` is `num_boost_round`."""
        params: dict[str, Any] = {
            "objective": "binary" if self.objective == "binary" else "regression",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            # bagging_fraction takes effect only with bagging_freq > 0
            "bagging_freq": 1 if self.bagging_fraction < 1.0 else 0,
            "lambda_l2": self.lambda_l2,
            "seed": self.seed,
            "num_threads": self.n_jobs,
            "deterministic": self.deterministic,
            "force_row_wise": self.force_row_wise,
            "verbosity": -1,
        }
        if self.scale_pos_weight is not None:
            params["scale_pos_weight"] = self.scale_pos_weight
        return params


TabularParams = XGBoostParams | LightGBMParams


def _profile(profile: Profile | str) -> Profile:
    return profile if isinstance(profile, Profile) else get_profile(profile)


def thread_limit(profile: Profile | str) -> int:
    """The most threads one booster may use under `profile` (its `cpu_threads`)."""
    return _profile(profile).cpu_threads


def clamp_n_jobs(requested: int, profile: Profile | str) -> int:
    """`requested` reduced to the profile limit (at least 1). For callers that want a safe default."""
    return max(1, min(int(requested), thread_limit(profile)))


def with_profile_threads(params: TabularParams, profile: Profile | str) -> TabularParams:
    """A re-validated copy of `params` whose n_jobs is clamped to the profile limit."""
    clamped = clamp_n_jobs(params.n_jobs, profile)
    return type(params).model_validate({**params.model_dump(), "n_jobs": clamped})


def validate_within_profile(params: TabularParams, profile: Profile | str) -> None:
    """Refuse (no silent clamping) n_jobs outside 1..the profile's CPU thread limit.

    The lower bound matters: `model_copy(update=...)` skips pydantic validation, and 0 or -1 mean
    "all cores" to the libraries.
    """
    limit = thread_limit(profile)
    n_jobs = params.n_jobs
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or not 1 <= n_jobs <= limit:
        raise TabularParamsError(
            f"n_jobs={n_jobs!r} must be an integer from 1 to the "
            f"{_profile(profile).name} profile limit {limit}"
        )
