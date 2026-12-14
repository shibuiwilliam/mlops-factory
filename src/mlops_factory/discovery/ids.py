"""The id and the locations of one discovery: `.factory/discovery/<id>/` (ADR-0088 decision 1).

The id is `{YYYYMMDD}-{uuid4}` like a quick run id (the same generator) and lives only in this namespace, so
it can collide with no case id. Nothing here changes `paths.py`."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from mlops_factory.paths import FactoryPaths
from mlops_factory.quick.ids import is_run_id, new_run_id

_PRIVATE_DIR = 0o700

__all__ = ["DiscoveryPaths", "is_discovery_id", "new_discovery_id"]


def new_discovery_id() -> str:
    return new_run_id()


def is_discovery_id(value: object) -> bool:
    return is_run_id(value)


def _private_dir(path: Path) -> None:
    """Create `path` (mode 0700) if missing; a link or a non-directory in its place is refused."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        os.mkdir(path, _PRIVATE_DIR)
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError("a discovery location is not a plain directory")


def _plain_dir(path: Path) -> bool:
    """A directory that is not a link (a link in its place is refused, not followed)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)


@dataclass(frozen=True)
class DiscoveryPaths:
    factory_paths: FactoryPaths
    discovery_id: str

    def __post_init__(self) -> None:
        if not is_discovery_id(self.discovery_id):
            raise ValueError("not a discovery id")  # a path component built from it cannot leave its parent

    @property
    def discovery_root(self) -> Path:
        return self.factory_paths.factory / "discovery"

    @property
    def directory(self) -> Path:
        return self.discovery_root / self.discovery_id

    @property
    def goal_path(self) -> Path:
        return self.directory / "goal.json"

    @property
    def profile_path(self) -> Path:
        return self.directory / "profile.json"

    @property
    def options_path(self) -> Path:
        return self.directory / "options.json"

    @property
    def decision_path(self) -> Path:
        return self.directory / "decision.json"

    @property
    def project_path(self) -> Path:
        return self.directory / "project.json"

    @property
    def report_path(self) -> Path:
        return self.directory / "report.json"

    @property
    def report_md_path(self) -> Path:
        return self.directory / "report.md"

    @property
    def ranking_directory(self) -> Path:
        """The results of the ranking template's evaluations (`ranking/<run id>.json`, A11)."""
        return self.directory / "ranking"

    def ranking_result_path(self, run_id: str) -> Path:
        if not is_run_id(run_id):
            raise ValueError("not a run id")
        return self.ranking_directory / f"{run_id}.json"

    def exists(self) -> bool:
        """The directory exists and neither it, `.factory/discovery` nor `.factory` is a link. Every entry
        point (`open_discovery`, so `profile` too) asks this, so a link cannot redirect a read or a write."""
        return all(_plain_dir(p) for p in (self.factory_paths.factory, self.discovery_root, self.directory))

    def create(self) -> None:
        """Create the directory (mode 0700); fails if it exists."""
        self.factory_paths.factory.mkdir(parents=True, exist_ok=True)
        if not _plain_dir(self.factory_paths.factory):
            raise NotADirectoryError("a discovery location is not a plain directory")
        _private_dir(self.discovery_root)
        os.mkdir(self.directory, _PRIVATE_DIR)
        os.chmod(self.directory, _PRIVATE_DIR)

    def relative(self, path: Path) -> str:
        """A project-relative posix path, for output."""
        return path.relative_to(self.factory_paths.root).as_posix()
