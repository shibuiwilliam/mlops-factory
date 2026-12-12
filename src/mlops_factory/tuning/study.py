"""`TuningStudy`: an Optuna study as a WORKING store of one parameter search (N01, ADR-0069).

- Storage: Optuna's `RDBStorage` on SQLite at `.factory/tuning/<case>.db` (the project's own path; any
  other storage URL, a symlink anywhere on the path, or a project path containing `?`, `#` or `%` is
  refused). One DB per case, one study per (case, experiment-contract digest, space digest, request id).
  The DB is never the source of truth: the ledger is. `trial_records` turns the study into typed JSON
  records for the ledger, compatible with `TrialSpecV2.tuning` (`TrialTuning`).
- Concurrency: every read and write of the DB happens under an exclusive file lock
  (`.factory/tuning/<case>.db.lock`), so the guard checks, Optuna's ask and the state write of `ask` are
  one atomic step across processes. Two processes that ask together cannot exceed the cap, and a second
  ask while a trial of the request is outstanding is refused (`trial_outstanding`: parallelism is 1).
- Budget: the trial cap is the profile's `max_trials_per_request` (also bounded by the contract's
  `budgets[profile].max_trials_per_request`, which `tuning.trial_limit` points to). It counts ALL trials of
  (case, request_id) in every study of the DB, so a narrower space does not buy a fresh cap and distinct
  request ids are independent. The DB is only a working store: deleting it would reset its own count, so
  the authoritative per-request count lives in the controller's ledger and is passed to `ask` as
  `used_elsewhere` (N02); `ask` enforces the larger of the two counts. Stopping for any other reason (no
  improvement, cancel) stays with the controller; the study never decides to stop. The wall-time limit of
  a trial is enforced by the caller's activity timeout (N02/J02); `objective.run_next_trial` only checks an
  optional `deadline` before and after the evaluation.
- Space: `open` does not trust the `SearchSpace` it is given. It rebuilds it from the contract, the data
  contract's forbidden columns, TUNABLES and the space's recorded recipe (`space.revalidate`) and
  requires the same digest and the contract's seeds.
- Values: a trial is told only with a sealed `ObjectiveResult` minted by `DevOnlyObjective` (the dev
  primary metric recomputed by the evaluator), or as failed / cancelled. The result's prediction and split
  digests are kept with the trial and returned by `trial_records`. The seal stops accidental raw numbers;
  it is not a security boundary inside one process.
- Determinism: a SEQUENTIAL ask/tell sequence is a pure function of (contract seed, space, the told
  values). The sampler is `TPESampler` re-created for every ask with the seed
  `derive_sampler_seed(contract_seed, trial_number) = int(sha256(f"{seed}:{n}")[:8], 16)`. This DIFFERS from
  the plain `TPESampler(seed)` of the Z01 spike measurement; what is tested here is that two fresh
  processes, and a study resumed in a new process, give the same sequence, and that the sequence can be
  rebuilt from the typed records (`reproduce_params`). `parallelism` is a read-only constant 1 and is
  recorded; nothing is claimed for parallel use.
- Pruner: `none` unless the experiment contract says `median` (allowed only for iterative cases); a
  parameter can only restrict, never enable, a pruner the contract does not allow.
- No pickle: Optuna's SQLite schema stores params as numbers, distributions and attributes as JSON.
  Before the DB is opened it is checked (SQLite header, integrity, a study DB at all, no binary value
  and no pickle header in any table); a DB that fails is refused with a reason code, never repaired.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import sqlite3
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import urlsplit

import optuna
from filelock import FileLock, Timeout
from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.trial import TrialState

from mlops_factory import caseids
from mlops_factory.canonical import digest_json
from mlops_factory.contracts.base import Digest, FactoryModel, RecordCaseId
from mlops_factory.contracts.contracts import (
    ITERATIVE_CASES,
    DataContract,
    EvaluationContract,
    ExperimentContractV2,
)
from mlops_factory.contracts.experiment_diff import tuning_problems
from mlops_factory.contracts.manifests import Scalar, TrialTuning
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import Profile, get_profile
from mlops_factory.tuning.result import ObjectiveResult, is_sealed
from mlops_factory.tuning.space import SearchSpace, SpaceRefusal, revalidate

optuna.logging.set_verbosity(optuna.logging.WARNING)

ATTR_PREFIX = "factory."
SQLITE_MAGIC = b"SQLite format 3\x00"
PICKLE_HEADERS = tuple(bytes([0x80, p]) for p in range(2, 6))
PARALLELISM: Final = 1
LOCK_TIMEOUT_SECONDS: Final = 30.0
Outcome = Literal["failed", "cancelled"]
State = Literal["running", "complete", "failed", "cancelled", "pruned"]
_REASON = re.compile(r"^[a-z0-9_]{1,64}$")
_REQUEST = re.compile(r"^[a-z0-9][a-z0-9_.:\-]{0,127}$")
_UNSAFE_PATH_CHARS = "?#%"


class StudyRefusal(ValueError):
    """The study (or a call on it) is refused. `code` is stable; `detail` names no data values."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class AskedTrial:
    number: int
    params: dict[str, Scalar]
    resumed: bool = False
    """True when this is the trial a previous process asked and never told (re-issued unchanged)."""


class TrialRecord(FactoryModel):
    """One trial of a study as a typed record (what the ledger and the experiment record keep).

    `tuning` is exactly what `TrialSpecV2.tuning` carries. The value is the DEV primary metric of a
    trial a search selected from: it is optimistic once the best trial is picked (ADR-0069 section 8) and
    is never an acceptance result. `prediction_digest` and `split_digest` name the stored dev predictions
    and the dev split the evaluator recomputed the value from."""

    schema_version: Literal["factory.tuning.trial_record/v1"] = "factory.tuning.trial_record/v1"
    case: RecordCaseId
    state: State
    params: dict[str, Scalar]
    value: float | None = None
    outcome_reason: str | None = None
    tuning: TrialTuning
    space_digest: Digest
    experiment_digest: Digest
    prediction_digest: Digest | None = None
    split_digest: Digest | None = None
    objective_split: Literal["dev_validation"] = "dev_validation"
    value_is_optimistic_after_selection: Literal[True] = True


# ------------------------------------------------------------------ storage safety


def study_db_path(paths: FactoryPaths, case: str) -> Path:
    return paths.factory / "tuning" / f"{case}.db"


def _lstat_symlink(p: Path) -> bool:
    return os.path.lexists(p) and p.is_symlink()


def safe_db_path(paths: FactoryPaths, case: str, *, create: bool = False) -> Path:
    """The study DB path of `case`, checked: no `?`, `#` or `%` in the project path (they would corrupt
    the storage URL), and no symlink among `.factory`, `.factory/tuning`, the DB file and its lock.
    With `create`, the two directories are created one by one (never through a link)."""
    db = study_db_path(paths, case)
    for part in (str(paths.root), str(db)):
        if any(c in part for c in _UNSAFE_PATH_CHARS) or "\x00" in part:
            raise StudyRefusal("unsafe_path", "the project path contains '?', '#' or '%': rename the project")
    chain = [paths.factory, paths.factory / "tuning", db, db.with_name(db.name + ".lock")]
    for link in chain:
        if _lstat_symlink(link):
            raise StudyRefusal(
                "symlink_in_path", f"{link.name} is a symlink: the study store is not followed"
            )
    if create:
        paths.root.mkdir(parents=True, exist_ok=True)
        for d in chain[:2]:
            d.mkdir(exist_ok=True)
            if _lstat_symlink(d) or d.resolve() != paths.root.resolve().joinpath(
                *d.relative_to(paths.root).parts
            ):
                raise StudyRefusal("symlink_in_path", f"{d.name} does not resolve inside the project")
    elif (paths.factory / "tuning").exists() and (
        (paths.factory / "tuning").resolve() != paths.factory.resolve() / "tuning"
    ):
        raise StudyRefusal("symlink_in_path", "the tuning directory resolves somewhere else")
    return db


def storage_url_for(db: Path) -> str:
    """The SQLAlchemy URL of an absolute DB path. Refused unless it round-trips to exactly that path."""
    url = f"sqlite:///{db}"
    parts = urlsplit(url)
    if (
        not db.is_absolute()
        or any(c in str(db) for c in _UNSAFE_PATH_CHARS)
        or parts.query
        or parts.fragment
        or parts.path[1:] != str(db)
    ):
        raise StudyRefusal("unsafe_path", "the DB path cannot be written as a storage URL without loss")
    return url


def check_storage_url(url: str, paths: FactoryPaths, case: str) -> Path:
    """The DB path of a storage URL, if it is the project's own study DB of `case`; else refused."""
    if not isinstance(url, str) or not url:
        raise StudyRefusal("storage_url", "the storage URL is empty")
    parts = urlsplit(url)
    if parts.scheme != "sqlite" or parts.netloc or parts.query or parts.fragment:
        raise StudyRefusal("storage_url", "only a plain local sqlite file URL is accepted")
    raw = parts.path
    if not raw.startswith("//"):  # sqlite:///relative or sqlite:// (memory)
        raise StudyRefusal("storage_url", "the storage URL must be an absolute path (no relative, no memory)")
    expected = safe_db_path(paths, case)
    if os.path.normpath(raw[1:]) != os.path.normpath(str(expected)) or "%" in raw:
        raise StudyRefusal("storage_url", f"the storage URL is not this project's own {case} study DB")
    return expected


def _tables(con: sqlite3.Connection) -> list[str]:
    return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]


def inspect_db(db: Path) -> None:
    """Refuse a DB that is not a sound, pickle-free study DB. A missing or empty file is fine (new)."""
    if not db.exists() or db.stat().st_size == 0:
        return
    with db.open("rb") as fh:
        if fh.read(len(SQLITE_MAGIC)) != SQLITE_MAGIC:
            raise StudyRefusal("corrupt_db", "the study DB is not an SQLite database")
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            if [r[0] for r in con.execute("PRAGMA integrity_check")] != ["ok"]:
                raise StudyRefusal("corrupt_db", "the study DB fails the SQLite integrity check")
            tables = _tables(con)
            if tables and "studies" not in tables:
                raise StudyRefusal(
                    "not_a_study_db", "the file is an SQLite database but not an Optuna study DB"
                )
            for table in tables:
                if re.fullmatch(r"[A-Za-z0-9_]+", table) is None:
                    raise StudyRefusal("not_a_study_db", "an unexpected table name")
                for row in con.execute(f'SELECT * FROM "{table}"'):  # noqa: S608 - name checked above
                    for value in row:
                        _check_value(value)
        finally:
            con.close()
    except sqlite3.Error as exc:
        raise StudyRefusal("corrupt_db", f"the study DB cannot be read ({type(exc).__name__})") from None


def _check_value(value: Any) -> None:
    if isinstance(value, bytes):
        code = "pickle_in_db" if value.startswith(PICKLE_HEADERS) else "binary_in_db"
        raise StudyRefusal(
            code, "the study DB holds a binary value (the schema stores numbers and JSON only)"
        )
    if isinstance(value, str) and (
        value.encode("utf-8", "ignore").startswith(PICKLE_HEADERS)
        or value.encode("latin-1", "ignore").startswith(PICKLE_HEADERS)  # a pickle read as text
    ):
        raise StudyRefusal("pickle_in_db", "the study DB holds a pickle header in a text value")


def pickle_free(db: Path) -> bool:
    """Whether `inspect_db` passes (used by tests and by `factory tune status`)."""
    try:
        inspect_db(db)
    except StudyRefusal:
        return False
    return True


# ------------------------------------------------------------------ study


def _distribution(d: Any) -> BaseDistribution:
    if d.kind == "int":
        return IntDistribution(int(d.low), int(d.high), log=d.log)
    if d.kind == "float":
        return FloatDistribution(float(d.low), float(d.high), log=d.log)
    return CategoricalDistribution(tuple(d.choices))


def distributions(space: SearchSpace) -> dict[str, BaseDistribution]:
    return {d.path: _distribution(d) for d in space.dimensions}


def experiment_digest(experiment: ExperimentContractV2) -> str:
    return digest_json(experiment.model_dump(mode="json"))


def check_request_id(request_id: Any) -> str:
    if not isinstance(request_id, str) or _REQUEST.match(request_id) is None:
        raise StudyRefusal("bad_request_id", "request_id is required: an identifier (a-z, 0-9, _ . : -)")
    return request_id


def study_name(case: str, experiment: ExperimentContractV2, space: SearchSpace, request_id: str) -> str:
    """case + experiment-contract digest + space digest + the request id."""
    check_request_id(request_id)
    return ".".join(
        [
            case,
            experiment_digest(experiment)[7:19],
            space.digest[7:19],
            hashlib.sha256(request_id.encode()).hexdigest()[:8],
        ]
    )


def derive_sampler_seed(contract_seed: int, trial_number: int) -> int:
    """The sampler seed of trial `trial_number`: `int(sha256(f"{contract_seed}:{trial_number}")[:8], 16)`.

    A pure function of the contract seed and the trial number, so a sequential run reproduces in any
    process. (The Z01 spike measured a plain `TPESampler(seed)`; this per-ask derivation is the study's
    own and is tested separately.)"""
    return int(hashlib.sha256(f"{contract_seed}:{trial_number}".encode()).hexdigest()[:8], 16)


trial_seed = derive_sampler_seed


def startup_trials(cap: int) -> int:
    """TPE's random start-up trials, derived from the cap (half of it, at most 10, at least 1)."""
    return max(1, min(10, cap // 2))


class TuningStudy:
    """Ask/tell over one Optuna study. Use `TuningStudy.open`; close it (or use it as a context manager)."""

    def __init__(
        self,
        *,
        study: optuna.Study,
        storage: optuna.storages.RDBStorage,
        db: Path,
        lock: FileLock,
        case: str,
        name: str,
        request_id: str,
        space: SearchSpace,
        experiment_digest: str,
        seed: int,
        direction: Literal["maximize", "minimize"],
        metric: str,
        cap: int,
        n_startup: int,
        pruner: Literal["none", "median"],
    ) -> None:
        self._study = study
        self._storage = storage
        self._lock = lock
        self._study_id = storage.get_study_id_from_name(name)
        self.db_path = db
        self.case = case
        self.study_id = name
        self.request_id = request_id
        self.space = space
        self.experiment_digest = experiment_digest
        self.seed = seed
        self.direction = direction
        self.metric = metric
        self.cap = cap
        self.n_startup = n_startup
        self.pruner = pruner
        self._dists = distributions(space)
        self._closed = False

    @property
    def parallelism(self) -> int:
        """Always 1 (one training at a time); read-only and recorded with every trial."""
        return PARALLELISM

    # -- construction

    @classmethod
    def open(
        cls,
        paths: FactoryPaths,
        *,
        experiment: ExperimentContractV2,
        evaluation: EvaluationContract,
        data: DataContract,
        space: SearchSpace,
        profile: Profile | str,
        request_id: str,
        seed: int | None = None,
        pruner: Literal["none", "median"] | None = None,
        storage_url: str | None = None,
    ) -> TuningStudy:
        """Create the study, or resume it when the DB already holds it. Refuses (`StudyRefusal`) anything
        that does not belong to this case, contract and space. The given space is re-validated: it is
        rebuilt from the contract, `data`'s forbidden columns and TUNABLES, and must have the same digest."""
        prof = get_profile(profile) if isinstance(profile, str) else profile
        case = experiment.case
        check_request_id(request_id)
        problems = tuning_problems(experiment, evaluation)
        if problems:
            raise StudyRefusal("tuning_contract", "; ".join(problems))
        if data.case != case:
            raise StudyRefusal(
                "foreign_space", f"the data contract is for {data.case}, the contract for {case}"
            )
        try:
            space = revalidate(space, experiment, data.forbidden_features)
        except SpaceRefusal as exc:
            raise StudyRefusal("forged_space", f"the space is not what the contract allows: {exc}") from None
        used = experiment.seeds[0] if seed is None else seed
        if isinstance(used, bool) or used not in experiment.seeds:
            raise StudyRefusal("seed_not_in_contract", f"the study seed must be one of {experiment.seeds}")
        want_pruner = experiment.tuning.pruner if pruner is None else pruner
        if want_pruner != "none" and (
            caseids.legacy_name(case) not in ITERATIVE_CASES or experiment.tuning.pruner == "none"
        ):
            raise StudyRefusal(
                "pruner_not_allowed", f"a {want_pruner} pruner is not allowed for {case} by its contract"
            )
        budget = experiment.budgets.get(prof.name)  # type: ignore[call-overload]
        if budget is None:
            raise StudyRefusal("tuning_contract", f"the contract has no budget for profile {prof.name}")
        cap = min(prof.max_trials_per_request, budget.max_trials_per_request)
        direction = evaluation.primary_metric.direction

        db = safe_db_path(paths, case)
        if storage_url is not None:
            db = check_storage_url(storage_url, paths, case)
        db = safe_db_path(paths, case, create=True)
        url = storage_url_for(db)
        lock = FileLock(str(db) + ".lock", timeout=LOCK_TIMEOUT_SECONDS)

        name = study_name(case, experiment, space, request_id)
        n_startup = startup_trials(cap)
        expected = {
            "case": case,
            "request_id": request_id,
            "experiment_digest": experiment_digest(experiment),
            "space_digest": space.digest,
            "seed": used,
            "sampler": "tpe",
            "direction": direction,
            "parallelism": PARALLELISM,
            "profile": prof.name,
            "cap": cap,
            "n_startup_trials": n_startup,
            "pruner": want_pruner,
        }
        with _locked(lock):
            inspect_db(db)
            try:
                storage = optuna.storages.RDBStorage(url, engine_kwargs={"connect_args": {"timeout": 30}})
            except Exception as exc:  # noqa: BLE001 - any storage failure is a refusal, never a repair
                raise StudyRefusal(
                    "corrupt_db", f"the study DB cannot be opened ({type(exc).__name__})"
                ) from None
            try:
                _check_foreign(storage, case, name)
                existing = _study_names(storage)
                pr: optuna.pruners.BasePruner = (
                    optuna.pruners.MedianPruner(n_startup_trials=n_startup)
                    if want_pruner == "median"
                    else optuna.pruners.NopPruner()
                )
                study = optuna.create_study(
                    study_name=name,
                    storage=storage,
                    direction=direction,
                    sampler=optuna.samplers.TPESampler(
                        seed=derive_sampler_seed(used, 0), n_startup_trials=n_startup
                    ),
                    pruner=pr,
                    load_if_exists=True,
                )
                if name in existing:
                    _check_study(study, expected)
                else:
                    for k, v in expected.items():
                        study.set_user_attr(ATTR_PREFIX + k, v)
            except StudyRefusal:
                _dispose(storage)
                raise
            except Exception as exc:  # noqa: BLE001 - any storage failure is a refusal, never a repair
                _dispose(storage)
                raise StudyRefusal(
                    "corrupt_db", f"the study DB cannot be used ({type(exc).__name__})"
                ) from None
        return cls(
            study=study,
            storage=storage,
            db=db,
            lock=lock,
            case=case,
            name=name,
            request_id=request_id,
            space=space,
            experiment_digest=experiment_digest(experiment),
            seed=used,
            direction=direction,
            metric=experiment.tuning.objective.metric,
            cap=cap,
            n_startup=n_startup,
            pruner=want_pruner,
        )

    # -- lifecycle

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            _dispose(self._storage)

    def __enter__(self) -> TuningStudy:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _live(self) -> None:
        if self._closed:
            raise StudyRefusal("closed", "the study is closed")

    def _guard(self) -> Any:
        self._live()
        return _locked(self._lock)

    # -- ask / tell

    def _trials(self) -> list[optuna.trial.FrozenTrial]:
        return self._storage.get_all_trials(self._study_id, deepcopy=False)

    def _request_studies(self) -> list[int]:
        """Study ids of every study of this (case, request) in the DB, this one included."""
        out = []
        for s in self._storage.get_all_studies():
            if s.user_attrs.get(ATTR_PREFIX + "request_id") == self.request_id:
                out.append(self._storage.get_study_id_from_name(s.study_name))
        return out

    def outstanding(self) -> AskedTrial | None:
        """This study's trial that was asked and not yet told (e.g. its process died), re-issued unchanged."""
        with self._guard():
            running = [t for t in self._trials() if t.state == TrialState.RUNNING]
            if not running:
                return None
            t = running[-1]
            return AskedTrial(t.number, dict(t.params), resumed=True)

    def asked(self) -> int:
        """Trials asked so far in THIS study (every state)."""
        with self._guard():
            return len(self._trials())

    def request_asked(self) -> int:
        """Trials asked so far in every study of this (case, request_id): what the cap counts."""
        with self._guard():
            return sum(self._storage.get_n_trials(sid) for sid in self._request_studies())

    def ask(self, *, used_elsewhere: int = 0) -> AskedTrial:
        """The next trial's params (one per training), atomically across processes.

        Refused beyond the cap, and while any trial of the request is outstanding (parallelism is 1).
        `used_elsewhere` is the controller's authoritative count of this request's trials (from the
        ledger); the cap is enforced on the larger of it and this DB's own count."""
        if isinstance(used_elsewhere, bool) or not isinstance(used_elsewhere, int) or used_elsewhere < 0:
            raise StudyRefusal("bad_value", "used_elsewhere is a count (a non-negative integer)")
        with self._guard():
            for sid in self._request_studies():
                if self._storage.get_all_trials(sid, deepcopy=False, states=(TrialState.RUNNING,)):
                    raise StudyRefusal(
                        "trial_outstanding", "a trial was asked and not told: tell it or resume it"
                    )
            used = max(self.request_asked(), used_elsewhere)
            if used >= self.cap:
                raise StudyRefusal(
                    "trial_cap_reached",
                    f"{used} trials of this request were asked; the cap is {self.cap} "
                    "(the profile's max_trials_per_request)",
                )
            n = len(self._trials())
            self._study.sampler = optuna.samplers.TPESampler(
                seed=derive_sampler_seed(self.seed, n), n_startup_trials=self.n_startup
            )
            trial = self._study.ask(fixed_distributions=self._dists)
            params = {k: trial.params[k] for k in self._dists}
            bad = self.space.problems(params)
            if bad:  # cannot happen with a sound space; a trial outside the space must never train
                self._storage.set_trial_state_values(self._tid(trial.number), TrialState.FAIL)
                raise StudyRefusal("point_outside_space", "; ".join(f"{r.code}: {r.detail}" for r in bad))
            return AskedTrial(trial.number, params)

    def _tid(self, number: int) -> int:
        return self._storage.get_trial_id_from_study_id_trial_number(self._study_id, number)

    def _running(self, number: int) -> optuna.trial.FrozenTrial:
        self._live()
        if isinstance(number, bool) or not isinstance(number, int) or number < 0:
            raise StudyRefusal("stale_trial", "the trial number is not a trial of this study")
        found = [t for t in self._trials() if t.number == number]
        if not found:
            raise StudyRefusal("stale_trial", f"trial {number} is not a trial of this study")
        if found[0].state != TrialState.RUNNING:
            raise StudyRefusal(
                "stale_trial", f"trial {number} was already told ({found[0].state.name.lower()})"
            )
        return found[0]

    def tell(self, number: int, result: ObjectiveResult) -> None:
        """Finish trial `number` with a sealed `ObjectiveResult` (the evaluator's dev value). A raw
        number, an unsealed or altered result, or one of another case, space or metric is refused."""
        with self._guard():
            t = self._running(number)
            if not isinstance(result, ObjectiveResult) or not is_sealed(result):
                raise StudyRefusal(
                    "unsealed_value", "a trial is told with a sealed ObjectiveResult of DevOnlyObjective"
                )
            if (result.case, result.space_digest) != (self.case, self.space.digest):
                raise StudyRefusal("objective_mismatch", "the result is of another case or search space")
            if (result.metric, result.direction) != (self.metric, self.direction):
                raise StudyRefusal("objective_mismatch", "the result is of another metric or direction")
            if not math.isfinite(result.value):
                raise StudyRefusal("bad_value", "the value of a trial must be a finite number")
            tid = self._tid(t.number)
            self._storage.set_trial_user_attr(
                tid, ATTR_PREFIX + "prediction_digest", result.prediction_digest
            )
            self._storage.set_trial_user_attr(tid, ATTR_PREFIX + "split_digest", result.split_digest)
            self._study.tell(number, float(result.value))

    def fail(self, number: int, reason: str | None = None) -> None:
        """Finish trial `number` as failed (it still uses up the cap)."""
        self._tell(number, "failed", reason)

    def cancel(self, number: int, reason: str | None = None) -> None:
        """Finish trial `number` as cancelled (it still uses up the cap)."""
        self._tell(number, "cancelled", reason)

    def _tell(self, number: int, outcome: Outcome, reason: str | None) -> None:
        with self._guard():
            t = self._running(number)
            if reason is not None and not _REASON.match(reason):
                raise StudyRefusal("bad_reason", "the reason must be a short code (a-z, 0-9, _)")
            if outcome not in ("failed", "cancelled"):
                raise StudyRefusal("bad_value", "an outcome is 'failed' or 'cancelled'")
            tid = self._tid(t.number)
            self._storage.set_trial_user_attr(tid, ATTR_PREFIX + "outcome", outcome)
            if reason:
                self._storage.set_trial_user_attr(tid, ATTR_PREFIX + "reason", reason)
            self._study.tell(number, state=TrialState.FAIL)

    # -- pruner (iterative models only)

    def report(self, number: int, step: int, value: float) -> None:
        """Record an intermediate dev value (only a study with a pruner takes them)."""
        with self._guard():
            t = self._running(number)
            if self.pruner == "none":
                raise StudyRefusal("pruner_not_allowed", "this study has no pruner: no intermediate values")
            if not math.isfinite(value):
                raise StudyRefusal("bad_value", "an intermediate value must be a finite number")
            self._storage.set_trial_intermediate_value(self._tid(t.number), int(step), float(value))

    def should_prune(self, number: int) -> bool:
        with self._guard():
            t = self._running(number)
            if self.pruner == "none":
                return False
            return bool(self._study.pruner.prune(self._study, self._storage.get_trial(self._tid(t.number))))

    def prune(self, number: int) -> None:
        with self._guard():
            self._running(number)
            if self.pruner == "none":
                raise StudyRefusal("pruner_not_allowed", "this study has no pruner")
            self._study.tell(number, state=TrialState.PRUNED)

    # -- records

    def trial_records(self) -> list[TrialRecord]:
        return trial_records(self)


@contextmanager
def _locked(lock: FileLock) -> Generator[None]:
    try:
        with lock:
            yield
    except Timeout:
        raise StudyRefusal("lock_timeout", "another process holds the study lock") from None


def _dispose(storage: Any) -> None:
    try:
        storage.remove_session()
        storage.engine.dispose()
    except Exception:  # noqa: BLE001, S110 - closing must not mask the real error
        pass


def _study_names(storage: optuna.storages.RDBStorage) -> list[str]:
    return [s.study_name for s in storage.get_all_studies()]


def _check_foreign(storage: optuna.storages.RDBStorage, case: str, name: str) -> None:
    for s in storage.get_all_studies():
        attr = s.user_attrs.get(ATTR_PREFIX + "case")
        if attr is None:
            raise StudyRefusal("foreign_study", "the DB holds a study that is not a factory tuning study")
        if attr != case:
            raise StudyRefusal("foreign_case", f"the DB holds a study of another case ({attr}), not {case}")


def _check_study(study: optuna.Study, expected: Mapping[str, Any]) -> None:
    attrs = study.user_attrs
    for key, want in expected.items():
        got = attrs.get(ATTR_PREFIX + key)
        if got != want or type(got) is not type(want):
            raise StudyRefusal(
                "study_mismatch",
                f"the stored study differs from this search in '{key}' (space, contract, seed or profile)",
            )
    extra = sorted(k for k in attrs if k.startswith(ATTR_PREFIX) and k[len(ATTR_PREFIX) :] not in expected)
    if extra:
        raise StudyRefusal("study_mismatch", f"the stored study has unknown attributes: {extra}")


def trial_records(study: TuningStudy) -> list[TrialRecord]:
    """Typed records of every trial of the study, in trial order (the study DB is only a working store)."""
    with study._guard():
        trials = study._trials()
    out: list[TrialRecord] = []
    for t in trials:
        outcome = t.user_attrs.get(ATTR_PREFIX + "outcome")
        state: State
        if t.state == TrialState.COMPLETE:
            state = "complete"
        elif t.state == TrialState.PRUNED:
            state = "pruned"
        elif t.state == TrialState.FAIL:
            state = "cancelled" if outcome == "cancelled" else "failed"
        else:
            state = "running"
        reason = t.user_attrs.get(ATTR_PREFIX + "reason")
        pd = t.user_attrs.get(ATTR_PREFIX + "prediction_digest")
        sd = t.user_attrs.get(ATTR_PREFIX + "split_digest")
        out.append(
            TrialRecord(
                case=study.case,  # ty: ignore[invalid-argument-type]
                state=state,
                params={k: t.params[k] for k in study.space.paths if k in t.params},
                value=float(t.value) if t.state == TrialState.COMPLETE and t.value is not None else None,
                outcome_reason=reason if isinstance(reason, str) else None,
                tuning=TrialTuning(
                    study_id=study.study_id,
                    trial_number=t.number,
                    sampler="tpe",
                    seed=study.seed,
                    direction=study.direction,
                    parallelism=study.parallelism,
                ),
                space_digest=study.space.digest,
                experiment_digest=study.experiment_digest,
                prediction_digest=pd if isinstance(pd, str) else None,
                split_digest=sd if isinstance(sd, str) else None,
            )
        )
    return out


def settle_orphan_trial(
    paths: FactoryPaths,
    case: str,
    study_id: str,
    number: int,
    *,
    outcome: Outcome | None = None,
    reason: str | None = None,
) -> TrialRecord | None:
    """Finish (optionally) and read trial `number` of the study NAMED `study_id`, without the contract or
    the space that opened it (N02). For a loop whose v2 contract was edited after the study was opened: the
    study name carries the contract digest, so `TuningStudy.open` would create a new empty study; this
    reaches the recorded one. The DB is checked as for `open` (path, SQLite, no pickle, a factory study of
    this `case`); the trial is told failed / cancelled only while it is running; a value is never told.
    Returns the record built from what the study stored (None: no such study or trial). Params of the record
    are those the study stored; its sampler fields are the study's recorded ones."""
    if _REQUEST.match(study_id) is None or not study_id.startswith(f"{case}."):
        raise StudyRefusal("bad_study_id", "the study id is not a name this module wrote for this case")
    db = safe_db_path(paths, case)
    if not db.is_file():
        return None
    lock = FileLock(str(db) + ".lock", timeout=LOCK_TIMEOUT_SECONDS)
    with _locked(lock):
        inspect_db(db)
        try:
            storage = optuna.storages.RDBStorage(
                storage_url_for(db), engine_kwargs={"connect_args": {"timeout": 30}}
            )
        except Exception as exc:  # noqa: BLE001 - any storage failure is a refusal, never a repair
            raise StudyRefusal(
                "corrupt_db", f"the study DB cannot be opened ({type(exc).__name__})"
            ) from None
        try:
            _check_foreign(storage, case, study_id)
            if study_id not in _study_names(storage):
                return None
            study = optuna.load_study(study_name=study_id, storage=storage)
            found = [t for t in study.get_trials(deepcopy=False) if t.number == number]
            if not found:
                return None
            t = found[0]
            if outcome is not None and t.state == TrialState.RUNNING:
                if outcome not in ("failed", "cancelled") or (
                    reason is not None and not _REASON.match(reason)
                ):
                    raise StudyRefusal(
                        "bad_value", "an outcome is failed or cancelled with a short reason code"
                    )
                tid = storage.get_trial_id_from_study_id_trial_number(study._study_id, number)
                storage.set_trial_user_attr(tid, ATTR_PREFIX + "outcome", outcome)
                if reason:
                    storage.set_trial_user_attr(tid, ATTR_PREFIX + "reason", reason)
                study.tell(number, state=TrialState.FAIL)
                t = next(x for x in study.get_trials(deepcopy=False) if x.number == number)
            attrs = study.user_attrs
            got = t.user_attrs.get(ATTR_PREFIX + "outcome")
            state: State
            if t.state == TrialState.COMPLETE:
                state = "complete"
            elif t.state == TrialState.PRUNED:
                state = "pruned"
            elif t.state == TrialState.FAIL:
                state = "cancelled" if got == "cancelled" else "failed"
            else:
                state = "running"
            why = t.user_attrs.get(ATTR_PREFIX + "reason")
            return TrialRecord(
                case=case,  # ty: ignore[invalid-argument-type]
                state=state,
                params=dict(t.params),
                value=float(t.value) if t.state == TrialState.COMPLETE and t.value is not None else None,
                outcome_reason=why if isinstance(why, str) else None,
                tuning=TrialTuning(
                    study_id=study_id,
                    trial_number=number,
                    sampler="tpe",
                    seed=int(attrs.get(ATTR_PREFIX + "seed", 0)),
                    direction=attrs.get(ATTR_PREFIX + "direction", "maximize"),
                    parallelism=PARALLELISM,
                ),
                space_digest=str(attrs.get(ATTR_PREFIX + "space_digest")),
                experiment_digest=str(attrs.get(ATTR_PREFIX + "experiment_digest")),
            )
        finally:
            _dispose(storage)


def reproduce_params(
    records: Sequence[TrialRecord], space: SearchSpace, *, cap: int
) -> list[dict[str, Scalar]]:
    """Rebuild the parameter sequence from typed records alone, in memory (no DB, no pickle).

    Replays every record in trial order with the same per-ask sampler seed and the recorded outcomes, and
    returns the params the sampler yields for each record plus one more: the next point. For an
    untampered sequential study the first `len(records)` entries equal the records' params. `cap` is the
    cap the study ran under (it fixes the number of random start-up trials)."""
    if not records:
        raise ValueError("no records")
    ordered = sorted(records, key=lambda r: r.tuning.trial_number)
    if [r.tuning.trial_number for r in ordered] != list(range(len(ordered))):
        raise ValueError("the records are not one study's trials 0..n-1")
    seed, direction = ordered[0].tuning.seed, ordered[0].tuning.direction
    dists = distributions(space)
    study = optuna.create_study(direction=direction)
    out: list[dict[str, Scalar]] = []
    for i in range(len(ordered) + 1):
        study.sampler = optuna.samplers.TPESampler(
            seed=derive_sampler_seed(seed, i), n_startup_trials=startup_trials(cap)
        )
        trial = study.ask(fixed_distributions=dists)
        out.append({k: trial.params[k] for k in dists})
        if i == len(ordered):
            break
        rec = ordered[i]
        if rec.state == "complete" and rec.value is not None:
            study.tell(trial.number, rec.value)
        elif rec.state == "pruned":
            study.tell(trial.number, state=TrialState.PRUNED)
        elif rec.state == "running":
            continue
        else:
            study.tell(trial.number, state=TrialState.FAIL)
    return out


__all__ = [
    "AskedTrial",
    "StudyRefusal",
    "TrialRecord",
    "TuningStudy",
    "check_storage_url",
    "derive_sampler_seed",
    "distributions",
    "experiment_digest",
    "inspect_db",
    "pickle_free",
    "reproduce_params",
    "safe_db_path",
    "settle_orphan_trial",
    "startup_trials",
    "study_db_path",
    "study_name",
    "trial_records",
    "trial_seed",
]
