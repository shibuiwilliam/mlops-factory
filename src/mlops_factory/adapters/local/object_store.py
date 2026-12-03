"""The local ObjectStore: `objects.py` behind the ObjectStore port (design 19 §3, P04).

`put` and `verify` call `objects.put` and `objects.verify` unchanged, so the digest scheme and the on-disk
layout (`<store>/<aa>/<hex>/` with `OBJECT_MANIFEST.json`, read-only members, publish by atomic rename) are
today's; an object written through this adapter is the object `objects.put` writes, and today's readers
(`objects.verify`, `evaluation.bundle.verify_bundle`, the candidate loaders via `objects.object_dir`) read it.
`materialize` is new (today callers copy from `objects.object_dir` after `verify`): it verifies, copies into a
sibling of `dest`, re-hashes the copies and renames the copy to `dest`.

Member names: a name must be a relative POSIX path in normal form (no empty, `.` or `..` part, no leading or
doubled `/`), not the manifest's name, and not a directory of another member. `put` refuses other names
(`Refused`; `objects.put` refuses `..`, absolute names and the manifest's name itself, and stores the other
non-normal names as objects that can never verify); `verify` and `materialize` treat a manifest that names a
member outside this form as `CorruptData` and read and write nothing for it (a forged manifest cannot make
`materialize` write outside `dest`).

Concurrent writers: two `put`s of the same content may race to publish; `objects.put` then fails in the loser
with an `OSError` from the rename. The adapter answers the loser with the published object after verifying it,
as the `duplicate` promise asks.

Error mapping (the port's docstring): an invalid member name, an empty object, a source that is not a file
and a malformed digest are `Refused`; no manifest at the address is `NotFound`; every other `ObjectError`
and an unreadable or malformed manifest are `CorruptData`; any other `OSError` is `PortUnavailable`.

Limit (reported, P04): `put` cannot be stopped once `objects.put` runs. When a `put` times out, the call keeps
running in its worker thread and may still publish the object (atomically, and only the object the content
names), so `PortTimeout` means "re-send or confirm with `exists`", as the port says; but the port's sentence
"no operation leaves work running after it times out" does not hold for `put`. `materialize` checks its stop
event between members and right before its rename, and publishes nothing once stopped (a stop that arrives
between that last check and the rename itself is the one window left).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import JsonValue

from mlops_factory import objects
from mlops_factory.adapters.local._calls import BoundedCalls, check_timeout
from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.contracts.base import Digest
from mlops_factory.objects import MANIFEST, ObjectError, object_dir
from mlops_factory.ports.errors import CorruptData, NotFound, PortTimeout, PortUnavailable, Refused
from mlops_factory.ports.object_store import ObjectManifest

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


def _check_digest(digest: str) -> None:
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise Refused(f"not an object digest: {digest!r}")


def name_problem(rel: object) -> str | None:
    """Why `rel` is not a member name an object can hold (None: it can)."""
    if not isinstance(rel, str) or not rel:
        return "empty or not a string"
    path = PurePosixPath(rel)
    if rel.startswith("/") or path.is_absolute():
        return "absolute"
    if path.as_posix() != rel or not path.parts or any(p in (".", "..") for p in rel.split("/")):
        return "not a relative path in normal form"
    if rel == MANIFEST:
        return "the manifest's own name"
    return None


def names_problem(names: list[str]) -> str | None:
    """Why this set of member names cannot be one object (a bad name, or a member that is a directory of
    another member), or None."""
    for rel in names:
        if (why := name_problem(rel)) is not None:
            return f"invalid object member name {rel!r} ({why})"
    every = set(names)
    for rel in names:
        for parent in PurePosixPath(rel).parents:
            if parent.as_posix() in every:
                return f"invalid object member name {parent.as_posix()!r} (a directory of {rel!r})"
    return None


class LocalObjectStore:
    """The ObjectStore port over `objects.py` and one store directory (today `FactoryPaths.objects`)."""

    def __init__(self, store: Path, *, calls: BoundedCalls | None = None) -> None:
        self.store = Path(store)
        self._calls = calls or BoundedCalls()

    def __repr__(self) -> str:
        return f"LocalObjectStore({str(self.store)!r})"

    # ------------------------------------------------------------------ the port

    def put(self, files: Mapping[str, Path], *, meta: Mapping[str, JsonValue], timeout_s: float) -> Digest:
        """Copy `files` ({member name: source file}) into the store and return the object digest."""
        check_timeout("put", timeout_s)
        if not files:
            raise Refused("an object needs at least one file")
        if (why := names_problem(list(files))) is not None:
            raise Refused(why)
        sources = {rel: Path(src) for rel, src in files.items()}
        for rel, src in sorted(sources.items()):
            if not src.is_file():
                raise Refused(f"object member {rel!r}: the source is not a file")
        body_meta = dict(meta)
        try:
            digest_json({"meta": body_meta})  # meta must have a canonical JSON form (else objects.put fails)
        except (TypeError, ValueError) as exc:
            raise Refused(f"put: meta has no canonical JSON form ({type(exc).__name__})") from exc

        def call(stop: threading.Event) -> str:
            try:
                return objects.put(self.store, sources, meta=body_meta)
            except ObjectError as exc:  # names were checked: the object at the address does not verify
                raise self._unverified(self._address(sources, body_meta), exc) from exc
            except (ValueError, KeyError, TypeError, AttributeError) as exc:  # an unreadable manifest
                raise CorruptData(f"put: the existing object has an unreadable manifest ({exc})") from exc
            except OSError as exc:
                # a concurrent put of the same content may have published first (the rename fails here)
                address = self._address(sources, body_meta)
                if address is not None and self._published(address):
                    return self._verified(address).digest
                raise PortUnavailable(f"put: {type(exc).__name__}: {exc}") from exc

        return self._calls.run("put", call, timeout_s)

    def exists(self, digest: Digest, *, timeout_s: float) -> bool:
        """Whether an object with this digest is published (its manifest exists; no bytes are checked)."""
        check_timeout("exists", timeout_s)
        _check_digest(digest)
        return self._calls.run("exists", lambda stop: self._published(digest), timeout_s)

    def verify(self, digest: Digest, *, timeout_s: float) -> ObjectManifest:
        """Re-hash every member (`objects.verify`) and return the manifest, or raise `CorruptData`."""
        check_timeout("verify", timeout_s)
        _check_digest(digest)
        return self._calls.run("verify", lambda stop: self._verified(digest), timeout_s)

    def materialize(self, digest: Digest, dest: Path, *, timeout_s: float) -> ObjectManifest:
        """Write the verified members under the new directory `dest` (which must not exist)."""
        check_timeout("materialize", timeout_s)
        _check_digest(digest)
        dest = Path(dest)
        if dest.exists() or dest.is_symlink():
            raise Refused(f"materialize: {dest} exists")

        def call(stop: threading.Event) -> ObjectManifest:
            manifest = self._verified(digest)
            src_dir = object_dir(self.store, digest)
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise PortUnavailable(f"materialize: {type(exc).__name__}: {exc}") from exc
            tmp = dest.parent / f".{dest.name}.tmp-{uuid.uuid4().hex}"
            try:
                tmp.mkdir()
                inside = tmp.resolve()
                for rel, want in sorted(manifest.files.items()):
                    if stop.is_set():
                        raise PortTimeout(f"materialize {digest}: stopped; nothing was written")
                    out = tmp / rel
                    if not out.resolve().is_relative_to(inside):  # names were checked; this is the backstop
                        raise CorruptData(f"object {digest}: member {rel!r} leaves the destination")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src_dir / rel, out)
                    if digest_file(out) != want:  # the member changed after it was verified
                        raise CorruptData(f"object {digest}: {rel} digest mismatch")
                if stop.is_set():  # the caller has been told PortTimeout: publish nothing
                    raise PortTimeout(f"materialize {digest}: stopped; nothing was written")
                if dest.exists() or dest.is_symlink():
                    raise Refused(f"materialize: {dest} exists")
                os.rename(tmp, dest)
            except OSError as exc:
                raise PortUnavailable(f"materialize: {type(exc).__name__}: {exc}") from exc
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            return manifest

        return self._calls.run("materialize", call, timeout_s)

    # ------------------------------------------------------------------ helpers

    def _published(self, digest: str) -> bool:
        return (object_dir(self.store, digest) / MANIFEST).is_file()

    @staticmethod
    def _address(sources: Mapping[str, Path], meta: Mapping[str, JsonValue]) -> str | None:
        """The digest `objects.put` gives these sources (to name the object on an error), or None."""
        try:
            files = {rel: digest_file(src) for rel, src in sorted(sources.items())}
        except OSError:
            return None
        return digest_json({"files": files, "meta": dict(meta)})

    def _unverified(self, digest: str | None, exc: Exception) -> NotFound | CorruptData:
        if digest is not None and not self._published(digest):
            return NotFound(f"object {digest} not found (no manifest at its address): {exc}")
        return CorruptData(str(exc))

    def _manifest_body(self, digest: str) -> dict[str, Any]:
        """The manifest at the address, checked before any member is read: it hashes to the address, and it
        names its members in the form `put` accepts (a forged name would make a reader leave the object)."""
        try:
            body = json.loads((object_dir(self.store, digest) / MANIFEST).read_text())
        except FileNotFoundError:
            raise NotFound(f"object {digest} not found") from None
        except ValueError as exc:
            raise CorruptData(f"object {digest}: unreadable manifest ({type(exc).__name__})") from exc
        except OSError as exc:
            raise PortUnavailable(f"verify: {type(exc).__name__}: {exc}") from exc
        if not (
            isinstance(body, dict)
            and set(body) == {"files", "meta"}
            and isinstance(body["files"], dict)
            and isinstance(body["meta"], dict)
        ):
            raise CorruptData(f"object {digest}: the manifest is not a {{files, meta}} document")
        if not body["files"]:
            raise CorruptData(f"object {digest}: the manifest names no member")
        if (why := names_problem(list(body["files"]))) is not None:
            raise CorruptData(f"object {digest}: {why}")
        if digest_json(body) != digest:
            raise CorruptData(f"object {digest}: manifest does not match its digest")
        return body

    def _verified(self, digest: str) -> ObjectManifest:
        if not self._published(digest):
            raise NotFound(f"object {digest} not found")
        body = self._manifest_body(digest)
        try:
            files = objects.verify(self.store, digest)
        except ObjectError as exc:
            raise self._unverified(digest, exc) from exc
        except (ValueError, KeyError, TypeError, AttributeError) as exc:  # an unreadable manifest
            raise CorruptData(f"object {digest}: unreadable manifest ({type(exc).__name__})") from exc
        except OSError as exc:
            raise PortUnavailable(f"verify: {type(exc).__name__}: {exc}") from exc
        # objects.verify read the manifest again: it must be the one checked above
        if files != body["files"]:
            raise CorruptData(f"object {digest}: the manifest changed while it was verified")
        try:
            return ObjectManifest.model_validate({"digest": digest, "files": files, "meta": body["meta"]})
        except ValueError as exc:  # a member digest that is not sha256:<hex>, or meta that is not JSON
            raise CorruptData(f"object {digest}: malformed manifest ({type(exc).__name__})") from exc
