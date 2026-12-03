"""ModelRegistry: numbered model versions and mutable aliases (design 19 §3; today the MLflow registry in
`tracking/mlflow_adapter.py`, used through `release.controller.AliasRegistry`).

One candidate is one version, keyed by its candidate key (a version tag, so it survives restarts). Callers
pin the numeric version; an alias is a mutable pointer to one (stages are never used).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from mlops_factory.contracts.base import FactoryModel, PosInt
from mlops_factory.ports.common import IdempotencyKey

CANDIDATE_KEY_TAG = "factory.candidate_key"  # the version tag that carries the candidate key (as today)


class ModelVersion(FactoryModel):
    name: str
    version: PosInt  # numeric registry version (never an alias)
    candidate_key: IdempotencyKey
    run_id: str
    source: str
    tags: dict[str, str] = {}


@runtime_checkable
class ModelRegistry(Protocol):
    """Promises:

    - `timeout`: every operation honours `timeout_s` (`PortTimeout`).
    - `duplicate`: `ensure_version` with the same name and candidate key returns the existing version and
      creates no other (duplicates left by a writer that bypassed the lock are tagged and ignored); the same
      key with another run or source raises `Conflict`. `set_alias` writes the alias on every call (as
      today's `set_registered_model_alias`); re-sending it leaves the alias at the same version.
    - `lost_response`: re-send `ensure_version` with the same candidate key (one version); after
      `set_alias`, confirm with `resolve_alias`.
    - `cancel`: not applicable; no operation starts long-running work.
    - `corrupt`: not applicable; the registry holds references (`source`), and the bytes behind them are
      checked by the ObjectStore and the candidate digest.

    Preconditions of `ensure_version` (as today): `run_id` names an existing run (a malformed or unknown id
    raises `NotFound`) that is FINISHED, and `source` lies under that run's artifact location; otherwise
    `Conflict`. Unknown names, versions and aliases raise `NotFound`; `set_alias` to a missing version
    raises `NotFound`; reserved version tags (`CANDIDATE_KEY_TAG`, `mlflow.*`) raise `Refused`.
    """

    def ensure_version(
        self,
        name: str,
        *,
        candidate_key: IdempotencyKey,
        run_id: str,
        source: str,
        tags: Mapping[str, str] | None = None,
        timeout_s: float,
    ) -> ModelVersion: ...

    def get(self, name: str, version: int, *, timeout_s: float) -> ModelVersion: ...

    def set_alias(self, name: str, alias: str, version: int, *, timeout_s: float) -> ModelVersion:
        """Point `alias` at an existing version and return it (pinned versions are unaffected)."""
        ...

    def resolve_alias(self, name: str, alias: str, *, timeout_s: float) -> ModelVersion: ...
