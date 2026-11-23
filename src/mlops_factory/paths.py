"""Project boundary detection and the `.factory` runtime layout.

Stdlib-only on purpose: `doctor` must work before `make setup` (B01).
See docs/dev/adr/0001-project-boundary-and-storage.md.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT_ENV = "FACTORY_PROJECT_ROOT"
MARKER_FILE = "pyproject.toml"
MARKER_TABLE = "mlops-factory"


class ProjectRootError(RuntimeError):
    """Raised when no MLOps Factory project root can be found."""


def _is_marker(pyproject: Path) -> bool:
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    return bool(data.get("tool", {}).get(MARKER_TABLE, {}).get("root") is True)


def find_project_root(start: Path | None = None, *, use_env: bool = True) -> Path:
    """Walk up from `start` (default: cwd) to the pyproject that declares
    `[tool.mlops-factory] root = true`.

    A parent project's pyproject (without the marker) is never accepted, so a
    parent Python environment or lock cannot be picked up by mistake.
    """
    if use_env and (env := os.environ.get(ROOT_ENV)):
        candidate = Path(env).resolve()
        if _is_marker(candidate / MARKER_FILE):
            return candidate
        raise ProjectRootError(f"{ROOT_ENV}={env} is not an MLOps Factory project root")
    here = (start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        if _is_marker(directory / MARKER_FILE):
            return directory
    raise ProjectRootError(
        f"no MLOps Factory project root above {here}; run inside the project or set {ROOT_ENV}"
    )


@dataclass(frozen=True)
class FactoryPaths:
    """All runtime locations. Everything under `factory` is git-ignored."""

    root: Path

    @property
    def factory(self) -> Path:
        return self.root / ".factory"

    def _f(self, *parts: str) -> Path:
        return self.factory.joinpath(*parts)

    @property
    def control_db(self) -> Path:
        return self._f("control.sqlite")

    @property
    def mlflow(self) -> Path:
        return self._f("mlflow")

    @property
    def data(self) -> Path:
        return self._f("data")

    @property
    def raw(self) -> Path:
        return self._f("data", "raw")

    @property
    def models(self) -> Path:
        return self._f("models")

    @property
    def work(self) -> Path:
        return self._f("work")

    @property
    def objects(self) -> Path:
        return self._f("objects", "sha256")

    @property
    def events(self) -> Path:
        return self._f("events")

    @property
    def lineage(self) -> Path:
        return self._f("lineage")

    @property
    def reports(self) -> Path:
        return self._f("reports")

    @property
    def evidence(self) -> Path:
        return self._f("evidence")

    @property
    def logs(self) -> Path:
        return self._f("logs")

    @property
    def checkpoints(self) -> Path:
        return self._f("checkpoints")

    @property
    def quarantine(self) -> Path:
        return self._f("quarantine")

    @property
    def runtime(self) -> Path:
        return self._f("runtime")

    @property
    def jobs(self) -> Path:
        return self._f("jobs")

    @property
    def locks(self) -> Path:
        return self._f("locks")

    @property
    def backups(self) -> Path:
        return self._f("backups")

    @property
    def operator(self) -> Path:
        # Logical separation only in the native profile (docs/design/10-security.md).
        return self._f("operator")

    @property
    def dvc_cache(self) -> Path:
        return self._f("dvc-cache")

    @property
    def hf_home(self) -> Path:
        return self._f("models", "hf")

    def ensure(self) -> FactoryPaths:
        for p in (
            self.factory,
            self.mlflow,
            self.raw,
            self.models,
            self.work,
            self.objects,
            self.events,
            self.lineage,
            self.reports,
            self.evidence,
            self.logs,
            self.checkpoints,
            self.quarantine,
            self.runtime,
            self.jobs,
            self.locks,
            self.backups,
            self.operator,
        ):
            p.mkdir(parents=True, exist_ok=True)
        return self


def project_paths(start: Path | None = None) -> FactoryPaths:
    return FactoryPaths(find_project_root(start))


def dir_size_bytes(path: Path) -> int:
    """Apparent size of regular files below `path` (symlinks are not followed)."""
    total = 0
    if not path.exists():
        return 0
    for dirpath, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            fp = Path(dirpath, name)
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                continue
    return total
