"""Actor registry: one token per actor, stored only as a SHA-256 hash with the actor's role (G03).

The agent, the service and each human role get their own token, so a request is attributed to
exactly one actor and role; the policy (`policy.decide`) re-authenticates every claim. The
registry lives under `.factory/operator/tokens/` (a secret path the agent's hooks refuse) with
mode 0600. A token is shown once, when it is created, and is never written anywhere.

Limits (docs/design/10-security.md): in the `native` profile the agent runs as the same OS user,
so file modes and path rules are logical separation, not a security boundary.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
from collections.abc import Mapping
from pathlib import Path

from mlops_factory.contracts.base import Role
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import hash_token

TokenHashes = Mapping[str, tuple[str, Role]]
TOKEN_PREFIX = "fct_"  # noqa: S105 - a marker prefix, not a secret


def registry_path(paths: FactoryPaths) -> Path:
    return paths.operator / "tokens" / "actors.json"


def load_token_hashes(paths: FactoryPaths) -> dict[str, tuple[str, Role]]:
    """actor_id -> (sha256 hex of the token, role). A missing registry has no actors."""
    p = registry_path(paths)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return {actor: (rec["sha256"], Role(rec["role"])) for actor, rec in data["actors"].items()}


def register_actor(paths: FactoryPaths, actor_id: str, role: Role) -> str:
    """Create (or rotate) the token of one actor and return it. Only its hash is stored."""
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    p = registry_path(paths)
    p.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(p.parent, 0o700)
    current = load_token_hashes(paths)
    current[actor_id] = (hash_token(token), role)
    body = {
        "schema_version": "factory.approval.actors/v1",
        "actors": {a: {"role": r.value, "sha256": h} for a, (h, r) in sorted(current.items())},
    }
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(body, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    return token


def identify(token: str | None, hashes: TokenHashes) -> tuple[str, Role] | None:
    """The (actor_id, role) whose token this is, comparing every hash in constant time."""
    if not token:
        return None
    digest = hash_token(token)
    found: tuple[str, Role] | None = None
    for actor, (expected, role) in hashes.items():
        if hmac.compare_digest(expected, digest):
            found = (actor, role)
    return found
