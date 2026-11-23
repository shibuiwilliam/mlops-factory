"""Content-addressed, immutable object store: `.factory/objects/sha256/<aa>/<digest>/` (P01/R02).

A bundle is written to a temporary directory, its manifest (relative path ->
file digest) is computed, the bundle digest is the canonical-JSON digest of
that manifest, and the directory is published by atomic rename. Existing
objects are never overwritten: publishing the same content again is a no-op,
and `verify()` re-hashes every file. Files are made read-only (a hint, not a
security boundary in the native profile).
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import uuid
from collections.abc import Mapping
from pathlib import Path

from mlops_factory.canonical import digest_file, digest_json

MANIFEST = "OBJECT_MANIFEST.json"


class ObjectError(RuntimeError):
    pass


def object_dir(store: Path, digest: str) -> Path:
    hexd = digest.removeprefix("sha256:")
    return store / hexd[:2] / hexd


def put(store: Path, files: Mapping[str, Path], *, meta: Mapping[str, object] | None = None) -> str:
    """Copy `files` ({relative name: source path}) into the store. Returns the object digest."""
    if not files:
        raise ObjectError("an object needs at least one file")
    store.mkdir(parents=True, exist_ok=True)
    tmp = store / f".tmp-{uuid.uuid4().hex}"
    tmp.mkdir()
    try:
        entries = {}
        for rel, src in sorted(files.items()):
            if rel.startswith("/") or ".." in Path(rel).parts or rel == MANIFEST:
                raise ObjectError(f"invalid object member name {rel!r}")
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            entries[rel] = digest_file(dst)
        body = {"files": entries, "meta": dict(meta or {})}
        digest = digest_json(body)
        (tmp / MANIFEST).write_text(json.dumps(body, indent=1, sort_keys=True))
        final = object_dir(store, digest)
        if final.exists():
            verify(store, digest)
            shutil.rmtree(tmp)
            return digest
        final.parent.mkdir(parents=True, exist_ok=True)
        for p in tmp.rglob("*"):
            if p.is_file():
                p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.rename(tmp, final)  # atomic publish; fails if a concurrent writer won
        return digest
    except BaseException:
        if tmp.exists():
            for p in tmp.rglob("*"):
                if p.is_file():
                    p.chmod(stat.S_IWUSR | stat.S_IRUSR)
            shutil.rmtree(tmp, ignore_errors=True)
        raise


def verify(store: Path, digest: str) -> dict[str, str]:
    d = object_dir(store, digest)
    man_path = d / MANIFEST
    if not man_path.is_file():
        raise ObjectError(f"object {digest} not found")
    body = json.loads(man_path.read_text())
    if digest_json(body) != digest:
        raise ObjectError(f"object {digest}: manifest does not match its digest")
    for rel, fd in body["files"].items():
        p = d / rel
        if not p.is_file() or digest_file(p) != fd:
            raise ObjectError(f"object {digest}: {rel} digest mismatch")
    extra = (
        {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()} - set(body["files"]) - {MANIFEST}
    )
    if extra:
        raise ObjectError(f"object {digest}: unexpected files {sorted(extra)}")
    return dict(body["files"])


def read_meta(store: Path, digest: str) -> dict[str, object]:
    meta: dict[str, object] = json.loads((object_dir(store, digest) / MANIFEST).read_text())["meta"]
    return meta
