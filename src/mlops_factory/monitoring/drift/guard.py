"""Keep acceptance data out of drift baselines and calibration (O02).

Two independent checks, both required for reference (baseline) and calibration data:

- `check_reference_file`: the file is not acceptance data by location. Refused: a path under
  `.factory/operator/` (as given or with symlinks resolved, case-folded as on APFS); any path component
  starting with the acceptance split's name (`acceptance.parquet`, `.../acceptance/train.parquet`); a
  file that is the same inode as a file under an operator area (a hard link or a symlink to acceptance
  data under another name); a missing or non-regular file. The same rules as the evaluator's
  `check_dev_source` (evaluation/thresholds.py), re-implemented here because that module belongs to the
  pinned evaluator bundle.
- `check_split_rows`: every row belongs to an allowed split according to the case's split assignment
  (`.factory/data/splits/<case>/assignment.parquet`, D02). Errors name counts only, never row ids.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import stat
from collections.abc import Collection, Sequence
from pathlib import Path

import pandas as pd

from mlops_factory.paths import FactoryPaths

ACCEPTANCE = "acceptance"


class AcceptanceRefused(ValueError):
    """The data may be acceptance data (location, inode or split assignment): refused."""


def _views(path: Path) -> list[Path]:
    views = [path.absolute()]
    with contextlib.suppress(OSError, RuntimeError):
        views.append(path.resolve())
    return views


def _under_operator(path: Path) -> bool:
    for p in _views(path):
        parts = [x.casefold() for x in p.parts]
        if any(a == ".factory" and b == "operator" for a, b in itertools.pairwise(parts)):
            return True
    return False


def _operator_dirs(path: Path, paths: FactoryPaths | None) -> list[Path]:
    found: list[Path] = [] if paths is None else [paths.operator]
    for p in _views(path):
        for i, part in enumerate(p.parts):
            if part.casefold() == ".factory":
                found.append(Path(*p.parts[: i + 1]) / "operator")
        found.extend(a / ".factory" / "operator" for a in p.parents if (a / ".factory" / "operator").is_dir())
    unique: dict[str, Path] = {}
    for d in found:
        with contextlib.suppress(OSError, RuntimeError):
            unique.setdefault(str(d.resolve()), d)
    return list(unique.values())


def _same_file_under(dirs: Sequence[Path], st: os.stat_result) -> bool:
    for d in dirs:
        if not d.is_dir():
            continue
        for dirpath, _dirs, files in os.walk(d, followlinks=False):
            for name in files:
                try:
                    other = os.stat(os.path.join(dirpath, name))
                except OSError:
                    continue
                if (other.st_dev, other.st_ino) == (st.st_dev, st.st_ino):
                    return True
    return False


def check_reference_file(path: str | os.PathLike[str], *, paths: FactoryPaths | None = None) -> Path:
    """The resolved path of a file that may serve as drift reference data, or AcceptanceRefused."""
    p = Path(path)
    if _under_operator(p):
        raise AcceptanceRefused(".factory/operator holds acceptance rows and labels: never a drift reference")
    for view in _views(p):
        hit = next((part for part in view.parts if part.casefold().startswith(ACCEPTANCE)), None)
        if hit is not None:
            raise AcceptanceRefused(f"path component {hit!r} names the acceptance split")
    try:
        st = os.stat(p)
    except OSError:
        raise AcceptanceRefused(f"{p.name} does not exist: its origin cannot be checked") from None
    if not stat.S_ISREG(st.st_mode):
        raise AcceptanceRefused(f"{p.name} is not a regular file")
    if _same_file_under(_operator_dirs(p, paths), st):
        raise AcceptanceRefused(f"{p.name} is the same file as one under .factory/operator")
    return p.resolve()


_CACHE: dict[tuple[str, int, int], dict[str, str]] = {}


def assignment_path(paths: FactoryPaths, case: str) -> Path:
    return paths.data / "splits" / case / "assignment.parquet"


def _assignment(paths: FactoryPaths, case: str) -> dict[str, str]:
    path = assignment_path(paths, case)
    try:
        st = path.stat()
    except OSError:
        raise AcceptanceRefused(
            f"no split assignment for {case} (data/splits/{case}/assignment.parquet):"
            " the rows' split cannot be checked"
        ) from None
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    cached: dict[str, str] | None = _CACHE.get(key)
    if cached is None:
        frame = pd.read_parquet(path, columns=["row_id", "split"])
        cached = dict(zip(frame["row_id"].astype(str), frame["split"].astype(str), strict=True))
        _CACHE.clear()
        _CACHE[key] = cached
    return cached


def check_split_rows(
    paths: FactoryPaths, case: str, row_ids: Sequence[object], allowed: Collection[str]
) -> None:
    """Every row id is assigned to one of `allowed` splits. Errors carry counts only."""
    if not row_ids:
        raise AcceptanceRefused("no row ids: the rows' split cannot be checked")
    assigned = _assignment(paths, case)
    counts: dict[str, int] = {}
    for rid in row_ids:
        split = assigned.get(str(rid), "<unassigned>")
        if split not in allowed:
            counts[split] = counts.get(split, 0) + 1
    if counts:
        detail = ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
        raise AcceptanceRefused(
            f"{sum(counts.values())} of {len(row_ids)} rows are not in {sorted(allowed)} ({detail})"
        )
