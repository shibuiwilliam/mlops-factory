"""ObjectStore: content-addressed, immutable bundles of files (design 19 §3; today `objects.py`).

The digest scheme is the one of `objects.py` and does not change: an object is a set of members (relative
POSIX name -> file digest `sha256:<hex>` of its bytes) plus a JSON `meta` mapping, and its digest is
`canonical.digest_json({"files": members, "meta": meta})`. Because the address is the content, a store
need not be trusted: the caller re-verifies bytes it gets back.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import JsonValue

from mlops_factory.contracts.base import Digest, FactoryModel


class ObjectManifest(FactoryModel):
    """What an object holds: member name -> file digest, and its meta. Never the bytes."""

    digest: Digest
    files: dict[str, Digest]
    meta: dict[str, JsonValue]


@runtime_checkable
class ObjectStore(Protocol):
    """Promises:

    - `timeout`: every operation honours `timeout_s` (`PortTimeout`).
    - `duplicate`: `put` is addressed by content; putting the same members and meta again returns the
      same digest and writes nothing new. Existing objects are never overwritten.
    - `lost_response`: after `OutcomeUnknown` from `put`, put again (same digest, still one object), or
      confirm with `exists(digest)` when the digest was computed locally.
    - `cancel`: not applicable; no operation leaves work running after it returns or times out, and an
      object is published atomically (rename) or not at all.
    - `corrupt`: `verify` and `materialize` re-hash every member; a member whose bytes differ, a missing
      member, an extra file or a manifest that does not hash to the address raises `CorruptData`, and
      `materialize` writes nothing into `dest` then. Putting content whose object exists but is corrupt
      raises `CorruptData` and leaves the object as it is (today's `objects.put` verifies the existing
      object and does not repair it; repairing is an operator's step).

    Mapping of today's `objects.ObjectError`: no manifest at the address (also a directory left without
    its manifest) is `NotFound`; an invalid member name or an empty object is `Refused`; every digest
    mismatch is `CorruptData`. `materialize` is new: today callers copy from `objects.object_dir` after
    `verify`.
    """

    def put(self, files: Mapping[str, Path], *, meta: Mapping[str, JsonValue], timeout_s: float) -> Digest:
        """Copy `files` ({member name: source file}) into the store and return the object digest."""
        ...

    def exists(self, digest: Digest, *, timeout_s: float) -> bool:
        """Whether an object with this digest is published (no bytes are checked)."""
        ...

    def verify(self, digest: Digest, *, timeout_s: float) -> ObjectManifest:
        """Re-hash every member and return the manifest, or raise `CorruptData`."""
        ...

    def materialize(self, digest: Digest, dest: Path, *, timeout_s: float) -> ObjectManifest:
        """Write the verified members under the new directory `dest` (which must not exist)."""
        ...
