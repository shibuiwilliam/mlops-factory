"""SecretProvider: gives an adapter a secret for one purpose (design 19 §3; today operator files).

Only adapters call it. A secret is never written to Git, MLflow, a manifest, a log or a transcript, and is
not passed to a child process. The holdout and permit keys stay local (design 19 §5).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import SecretStr

from mlops_factory.contracts.base import FactoryModel, Identifier


class Secret(FactoryModel):
    """A secret value. Its repr and its JSON form show a mask, never the value; read it with
    `value.get_secret_value()` at the point of use only."""

    ref: Identifier
    purpose: Identifier
    value: SecretStr


@runtime_checkable
class SecretProvider(Protocol):
    """Promises:

    - `timeout`: `get` honours `timeout_s` (`PortTimeout`).
    - `duplicate`: `get` is a read; asking again returns the same secret and changes nothing.
    - `lost_response`: ask again.
    - `cancel`: not applicable; `get` starts no work.
    - `corrupt`: not applicable; a secret is opaque, and the service that consumes it decides whether it
      is valid. A secret never appears in a repr or a serialised form.

    An unknown ref raises `NotFound`; a ref that may not be used for `purpose` raises `Refused`.
    """

    def get(self, ref: str, *, purpose: str, timeout_s: float) -> Secret: ...
