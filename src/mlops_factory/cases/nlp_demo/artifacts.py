"""Byte-deterministic model files of the NLP case: skops and canonical JSON (U06).

Same rules as the anomaly adapter (ADR-0021), implemented here because a case package does not
import another case's package:
- zip members get a fixed date and a fixed order (skops stamps the wall clock);
- skops names its members and `__id__` fields after CPython `id()` values, which differ between
  processes. `canonical_skops` renumbers them in schema order. The mapping is one-to-one, so the
  file loads to the same object; the callers check that by re-loading and re-scoring.
Nothing here uses pickle or joblib.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any

from mlops_factory.canonical import canonical_bytes, digest_file, loads_strict

ZIP_DATE = (2026, 11, 14, 0, 0, 0)


class ArtifactError(ValueError):
    pass


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def copy_verified(src: Path, dst: Path, digest: str) -> None:
    """Copy `src` to `dst` atomically and check that the copy has `digest`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    shutil.copyfile(src, tmp)
    if digest_file(tmp) != digest:
        tmp.unlink(missing_ok=True)
        raise ArtifactError(f"{dst.name}: the copy does not have the recorded digest")
    os.replace(tmp, dst)


def json_bytes(value: Any) -> bytes:
    return canonical_bytes(value)


def read_json(path: Path) -> Any:
    return loads_strict(path.read_text(encoding="utf-8"))


def _zip(members: list[tuple[str, bytes]], compression: int) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members:
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = compression
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    return buf.getvalue()


def _renumber(node: Any, ids: dict[int, int], files: dict[str, str]) -> Any:
    if isinstance(node, list):
        return [_renumber(v, ids, files) for v in node]
    if not isinstance(node, dict):
        return node
    is_node = "__loader__" in node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if is_node and key == "__id__" and isinstance(value, int) and not isinstance(value, bool):
            out[key] = ids.setdefault(value, len(ids) + 1)
        elif is_node and key == "file" and isinstance(value, str):
            if value not in files:
                files[value] = f"m{len(files) + 1:06d}{Path(value).suffix}"
            out[key] = files[value]
        else:
            out[key] = _renumber(value, ids, files)
    return out


def canonical_skops(data: bytes) -> bytes:
    """Rewrite a skops archive so that the same object always gives the same bytes."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        if "schema.json" not in names:
            raise ArtifactError("not a skops archive (no schema.json)")
        schema = json.loads(zf.read("schema.json"))
        ids: dict[int, int] = {}
        files: dict[str, str] = {}
        schema = _renumber(schema, ids, files)
        unreferenced = sorted(set(names) - set(files) - {"schema.json"})
        if unreferenced:
            raise ArtifactError(f"{len(unreferenced)} skops members are not referenced by the schema")
        members = [("schema.json", json.dumps(schema, indent=2).encode())]
        members += [(new, zf.read(old)) for old, new in sorted(files.items(), key=lambda kv: kv[1])]
    return _zip(members, zipfile.ZIP_DEFLATED)


def schema_strings(data: bytes) -> set[str]:
    """Every JSON string (keys and values) of a skops archive's schema: what a model file could carry
    as text. Used to prove that a model stores no string derived from its training texts."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        schema = json.loads(zf.read("schema.json"))
    out: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                out.add(str(k))
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str):
            out.add(node)

    walk(schema)
    return out
