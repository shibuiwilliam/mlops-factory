"""Run ids and the locations of one run (design 18 section 4).

A run id is `{YYYYMMDD}-{uuid4}` (local date, lower-case standard uuid). It plays the role of a project
name but creates nothing in the ledger. Everything one run owns lives under its own directories, so
deleting one run affects no other.
"""

from __future__ import annotations

import os
import re
import stat
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from mlops_factory.paths import FactoryPaths

RUN_ID_RE = re.compile(r"^\d{8}-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
# the tracking Identifier pattern (contracts/base.py); a test compares the two
TRIAL_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_.:\-]{0,127}$")
_PRIVATE_DIR = 0o700
# the files of a run whose digest the manifest keeps (manifest.RunManifest.artifacts)
ARTIFACT_NAMES: tuple[str, ...] = ("final_predictions", "models", "study_db")


def is_run_id(value: object) -> bool:
    return isinstance(value, str) and RUN_ID_RE.fullmatch(value) is not None


def new_run_id(now: datetime | None = None, uuid_factory: Callable[[], uuid.UUID] | None = None) -> str:
    """`{YYYYMMDD}-{uuid4}`. The date is the local date of `now` (default: the current local time)."""
    moment = now if now is not None else datetime.now()
    if moment.tzinfo is not None:
        moment = moment.astimezone()
    run_id = f"{moment:%Y%m%d}-{(uuid_factory or uuid.uuid4)()}".lower()
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError("generated run id does not match the run id format")
    return run_id


def mlflow_experiment(run_id: str) -> str:
    _require_run_id(run_id)
    return f"quick/{run_id}"


def trial_key(run_id: str, step: str) -> str:
    """`quick-<run_id>-<step>`, lower case, a valid tracking Identifier (at most 128 characters)."""
    _require_run_id(run_id)
    key = f"quick-{run_id}-{step}".lower()
    if not TRIAL_KEY_RE.fullmatch(key):
        raise ValueError("trial key is not a valid tracking identifier (characters or length)")
    return key


def _require_run_id(run_id: str) -> None:
    if not is_run_id(run_id):
        raise ValueError("not a quick run id")


@dataclass(frozen=True)
class QuickPaths:
    """Every location of one run. Nothing here changes paths.py."""

    factory_paths: FactoryPaths
    run_id: str

    def __post_init__(self) -> None:
        _require_run_id(self.run_id)  # a path component built from it can never leave its parent

    @property
    def quick_root(self) -> Path:
        return self.factory_paths.factory / "quick"

    @property
    def run_dir(self) -> Path:
        return self.quick_root / self.run_id

    @property
    def steps_dir(self) -> Path:
        return self.run_dir / "steps"

    @property
    def data_dir(self) -> Path:
        return self.run_dir / "data"

    @property
    def models_dir(self) -> Path:
        return self.run_dir / "models"

    @property
    def logs_dir(self) -> Path:
        return self.run_dir / "logs"  # inside the run, not .factory/logs

    @property
    def request_path(self) -> Path:
        return self.run_dir / "request.json"

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / "manifest.json"

    @property
    def frame_path(self) -> Path:
        return self.data_dir / "frame.parquet"

    @property
    def study_path(self) -> Path:
        return self.run_dir / "study.db"

    @property
    def report_dir(self) -> Path:
        return self.factory_paths.reports / "quick" / self.run_id

    @property
    def lock_path(self) -> Path:
        """The shared lock `quick report` takes so that it does not race `run` (design 18 section 3.3)."""
        return self.factory_paths.locks / f"quick-{self.run_id}.lock"

    def step_path(self, step: str) -> Path:
        return self.steps_dir / f"{step}.json"

    def artifact_path(self, name: str) -> Path:
        """`steps/final_predictions.npz`, the `models/` directory or `study.db` (the digest of `models` is the
        digest of the sorted `{relative name: file digest}` of its files)."""
        if name == "final_predictions":
            return self.steps_dir / "final_predictions.npz"
        if name == "models":
            return self.models_dir
        if name == "study_db":
            return self.study_path
        raise ValueError("unknown artifact")

    def exists(self) -> bool:
        return self.run_dir.is_dir() and not self.run_dir.is_symlink()

    def create_run_dirs(self) -> None:
        """Create the run directory and its subdirectories (mode 0700). Fails if the run exists."""
        self.factory_paths.factory.mkdir(parents=True, exist_ok=True)
        _private_dir(self.quick_root)
        os.mkdir(self.run_dir, _PRIVATE_DIR)  # FileExistsError if a run with this id exists
        os.chmod(self.run_dir, _PRIVATE_DIR)
        for sub in (self.steps_dir, self.data_dir, self.models_dir, self.logs_dir):
            os.mkdir(sub, _PRIVATE_DIR)
            os.chmod(sub, _PRIVATE_DIR)

    def create_report_dir(self) -> Path:
        self.factory_paths.reports.mkdir(parents=True, exist_ok=True)
        _private_dir(self.report_dir.parent)
        _private_dir(self.report_dir)
        return self.report_dir


def _private_dir(path: Path) -> None:
    """Create `path` if missing; refuse a symlink or a non-directory in its place."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        os.mkdir(path, _PRIVATE_DIR)
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError("a run location is not a plain directory")
