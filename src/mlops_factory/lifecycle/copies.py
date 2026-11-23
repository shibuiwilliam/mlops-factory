"""Derived copies of a file, found by content (Q02, X20).

DVC and MLflow keep their own copies of a file under their own names, so the deletion of a file
cannot rely on a registry that those tools never write to. A copy is a regular file with the same
bytes: the DVC cache names its files by the MD5 of the content (`files/md5/<2>/<30>`, and the
version-2 layout `<2>/<30>`), the MLflow artifact store (`.factory/mlflow/artifacts/`) is searched
for files of the same size and the same SHA-256. Symbolic links are neither followed nor deleted
as copies: a link is removed by its own tombstone, never by what it points to.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from mlops_factory.paths import FactoryPaths

_CHUNK = 1 << 20


@dataclass(frozen=True)
class Fingerprint:
    sha256: str  # hex
    md5: str  # hex (DVC's content name)
    size: int


def fingerprint_bytes(data: bytes) -> Fingerprint:
    # the MD5 is only the name DVC gives its cache files; it is not used for any security decision
    return Fingerprint(
        hashlib.sha256(data).hexdigest(), hashlib.md5(data, usedforsecurity=False).hexdigest(), len(data)
    )


def fingerprint_file(path: Path) -> Fingerprint:
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            sha.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return Fingerprint(sha.hexdigest(), md5.hexdigest(), size)


def _same(path: Path, fp: Fingerprint) -> bool:
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size != fp.size:
            return False
        return fingerprint_file(path).sha256 == fp.sha256
    except OSError:
        return False


def dvc_candidates(paths: FactoryPaths, fp: Fingerprint) -> list[Path]:
    head, tail = fp.md5[:2], fp.md5[2:]
    return [paths.dvc_cache / "files" / "md5" / head / tail, paths.dvc_cache / head / tail]


def find_copies(paths: FactoryPaths, fp: Fingerprint) -> list[tuple[str, Path]]:
    """`(asset kind, path)` of every DVC cache file and MLflow artifact holding exactly these bytes."""
    found: list[tuple[str, Path]] = []
    for p in dvc_candidates(paths, fp):
        if _same(p, fp):
            found.append(("dvc_cache", p))
    root = paths.mlflow / "artifacts"
    if root.is_dir():
        for dirpath, _dirs, files in os.walk(root, followlinks=False):
            for name in files:
                p = Path(dirpath, name)
                if _same(p, fp):
                    found.append(("mlflow_artifact", p))
    return sorted(found, key=lambda kp: (kp[0], str(kp[1])))
