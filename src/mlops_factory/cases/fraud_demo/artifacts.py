"""Byte-deterministic model files: skops and canonical JSON (U02; same rules as cases/anomaly_demo).

Equal content gives equal bytes, so a re-run of the same trial reproduces the same artifact
digests (MLflow params stay consistent, DVC and freeze see identical files):
- zip members get a fixed date and a fixed order (skops stamps the wall clock);
- skops names its members and `__id__` fields after CPython `id()` values, which differ between
  processes. `canonical_skops` renumbers them in schema order. The mapping is one-to-one, so the
  file loads to the same object; the caller checks that by re-loading and re-scoring.
Nothing here uses pickle. Copied (not imported) from the anomaly adapter: case packages do not
depend on each other.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

from mlops_factory.canonical import canonical_bytes, loads_strict

ZIP_DATE = (2026, 11, 14, 0, 0, 0)


class ArtifactError(ValueError):
    pass


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _zip(members: list[tuple[str, bytes]], compression: int) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members:
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = compression
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    return buf.getvalue()


def json_bytes(value: Any) -> bytes:
    return canonical_bytes(value)


def read_json(path: Path) -> Any:
    return loads_strict(path.read_text(encoding="utf-8"))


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
                suffix = Path(value).suffix
                files[value] = f"m{len(files) + 1:06d}{suffix}"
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
            raise ArtifactError(f"skops members not referenced by the schema: {unreferenced[:5]}")
        members = [("schema.json", json.dumps(schema, indent=2).encode())]
        members += [(new, zf.read(old)) for old, new in sorted(files.items(), key=lambda kv: kv[1])]
    return _zip(members, zipfile.ZIP_DEFLATED)
