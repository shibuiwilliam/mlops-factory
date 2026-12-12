"""Byte-deterministic npz and canonical JSON for the recommendation models (U04).

`np.savez` stamps the wall clock into its zip members; here members get a fixed date and a fixed
(sorted) order, so equal arrays give equal bytes and a re-run of the same trial reproduces the
same artifact digests. Nothing uses pickle: object arrays are refused when writing and npz files
are read with `allow_pickle=False`. Sparse matrices are stored as their CSR arrays and stock codes
as a fixed-width unicode array (`<U..`), neither of which needs pickle.
"""

from __future__ import annotations

import io
import os
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.canonical import canonical_bytes, loads_strict

ZIP_DATE = (2026, 11, 15, 0, 0, 0)


class ArtifactError(ValueError):
    pass


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for key in sorted(arrays):
            arr = np.asarray(arrays[key])
            if arr.dtype.hasobject:
                raise ArtifactError(f"{key}: object arrays need pickle and are not written")
            member = io.BytesIO()
            np.save(member, arr, allow_pickle=False)
            info = zipfile.ZipInfo(f"{key}.npy", date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            zf.writestr(info, member.getvalue())
    return buf.getvalue()


def read_npz(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        raise ArtifactError(f"{path.name}: not a pickle-free npz ({exc})") from exc


def json_bytes(value: Any) -> bytes:
    return canonical_bytes(value)


def read_json(path: Path) -> Any:
    return loads_strict(path.read_text(encoding="utf-8"))
