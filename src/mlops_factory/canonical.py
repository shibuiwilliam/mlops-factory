"""Canonical JSON and SHA-256 digests (stdlib-only).

Rules (docs/dev/adr/0004-contracts-and-canonical-json.md):
- UTF-8, keys sorted by code point, separators (",", ":"), no insignificant space.
- Only JSON types: dict[str, ...], list, str, int, float, bool, None.
  Tuples become lists. Datetimes must be timezone-aware and are rendered as
  RFC 3339 UTC with microseconds ("2026-11-14T00:00:00.000000Z").
- NaN/Infinity are rejected. -0.0 is normalized to 0.0. Integral floats keep
  their float form ("1.0") because the type is part of the meaning.
- Digest string form: "sha256:<64 lowercase hex>".
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any

DIGEST_PREFIX = "sha256:"
_CHUNK = 1 << 20


class CanonicalError(ValueError):
    """Value cannot be represented in canonical JSON."""


def format_utc(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise CanonicalError("naive datetime: timezone unknown")
    try:
        as_utc = value.astimezone(UTC)
    except OverflowError as exc:  # year 0 / year 10000 once converted: not representable
        raise CanonicalError("datetime out of range after UTC conversion") from exc
    return as_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _normalize(value: Any, path: str) -> Any:
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalError(f"non-finite float at {path}")
        return 0.0 if value == 0 else value
    if isinstance(value, Decimal):
        raise CanonicalError(f"Decimal at {path}: convert explicitly")
    if isinstance(value, datetime):
        return format_utc(value)
    if isinstance(value, Enum):
        return _normalize(value.value, path)
    if isinstance(value, PurePosixPath):
        return str(value)
    if isinstance(value, Path):
        raise CanonicalError(f"filesystem Path at {path}: use a project-relative posix string")
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise CanonicalError(f"non-string key {k!r} at {path}")
            out[k] = _normalize(v, f"{path}.{k}")
        return out
    if isinstance(value, list | tuple):
        return [_normalize(v, f"{path}[{i}]") for i, v in enumerate(value)]
    dump = getattr(value, "model_dump", None)
    if callable(dump):  # pydantic model
        return _normalize(dump(mode="json", by_alias=True, exclude_none=False), path)
    raise CanonicalError(f"unsupported type {type(value).__name__} at {path}")


def canonical_bytes(value: Any) -> bytes:
    normalized = _normalize(value, "$")
    return json.dumps(
        normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_bytes(data: bytes) -> str:
    return DIGEST_PREFIX + sha256_hex(data)


def digest_json(value: Any) -> str:
    return digest_bytes(canonical_bytes(value))


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return DIGEST_PREFIX + h.hexdigest()


def is_digest(value: object) -> bool:
    if not isinstance(value, str) or not value.startswith(DIGEST_PREFIX):
        return False
    hexpart = value[len(DIGEST_PREFIX) :]
    return len(hexpart) == 64 and all(c in "0123456789abcdef" for c in hexpart)


def loads_strict(text: str) -> Any:
    """json.loads that rejects NaN/Infinity and duplicate keys."""

    def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise CanonicalError(f"duplicate key {k!r}")
            out[k] = v
        return out

    def _const(name: str) -> Any:
        raise CanonicalError(f"non-finite number {name}")

    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_const)
