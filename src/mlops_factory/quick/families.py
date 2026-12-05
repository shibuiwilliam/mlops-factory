"""The model families of Quick modeling as descriptors (task V05, ADR-0079 decision 7, design 19).

One `FamilyDescriptor` declares everything Quick modeling needs to know about a candidate family:

- `name`: the family's word in every record (`FAMILY_NAME_PATTERN`, at most 32 characters): one of the
  five words of M11 (`M11_NAMES`), or a QUALIFIED word of two to four parts joined by `_` (such as
  `torch_mlp`). A new family is qualified so that its word cannot be mistaken for free text: the console
  shows it without a reviewed exception for plain words (`console.schemas`). `dummy`, `linear` and
  `linear_baseline` are reserved for the baselines and the slot of the linear family.
- `tasks`: the tasks it is a candidate for (`binary`, `multiclass`, `regression`).
- `features`: the feature matrix it reads, `tree` (no scaling) or `linear` (standardised numbers).
- `search_space`: the searched parameters (`ParamSpec`: argument name, concept, range). Nothing else is
  accepted as a parameter.
- `execution`: where it runs, and what the registry checks about it. `in_process`: the calling process
  (scikit-learn, and the boosters through `mlops_factory.tabular`, which refuses a process that loaded torch
  first). `child_process`: a fresh Python process the backend starts. `plugin`: a separate process through
  `mlops_factory.plugins.host`, admitted against the human-held allow-list; its backend MUST be a
  `PluginFamilyBackend` (which names its plugin id) and its gate MUST be `plugin:<that id>`. A family that is
  not a plugin may not have a `PluginFamilyBackend` nor a `plugin:` gate. This module starts no process.
- `serialization` and `suffix`: the file format of a saved model and its suffix (never pickle or joblib).
  The format must be one the backend writes and verifies on load (`backend.serializations`); every load of
  a model whose digest is known is checked against that digest before the backend reads it
  (`models.load_model`), and a `child_process` or `plugin` model is never loaded without one.
- `requires` / `probe`: availability. `requires` names a gate the caller may answer (the pipeline answers
  `boosters` once, before anything can load torch); a gate the caller does not answer is asked with
  `probe()`, which must not raise (an exception counts as unavailable). Without `requires` the family is
  always available. The reason of an unavailable family is a code of `UNAVAILABLE_REASONS` (a probe's other
  answer becomes `unavailable`): it is recorded in a warning, never a probe's text.
- `dependencies`: the dependency groups or plugin ids it needs (descriptive, for reports and diagnosis).
- `priority` (the order trials are allocated in, design 18 section 7.2) and `tie_break` (lower is simpler
  and wins a tie on the valid metric, section 7.4). Families sharing a `slot` (logistic and ridge share
  `linear`) share both numbers.
- `backend`: how to prepare, fit, predict, save and load (`FamilyBackend`). Every call receives the
  `FamilyContext` of the run: the stage (`dev` only), the seed, the project root (where the plugin
  allow-list is), a work directory of its own below the run's directory, and the deadline of the call.

`FamilyRegistry` holds the descriptors. Adding a family is adding a descriptor: the search, the final step,
the records (step results, report, MLflow) and the console screens (Quick and Tracking) accept any family by
the shape of its word (`FAMILY_NAME_PATTERN`, the one definition the console uses too). This module imports
no library of machine learning, so importing it costs nothing.
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol

TaskName = Literal["binary", "multiclass", "regression"]
ExecutionForm = Literal["in_process", "child_process", "plugin"]
FeatureInput = Literal["tree", "linear"]
Stage = Literal["dev"]
Purpose = Literal["direct", "trial", "search_stage", "final", "load"]

# the unqualified words of the families of M11; every later family has a qualified word
M11_NAMES: tuple[str, ...] = ("hgb", "lightgbm", "logistic", "ridge", "xgboost")
FAMILY_NAME_MAX = 32
_QUALIFIED = r"[a-z][a-z0-9]{0,15}(?:_[a-z0-9]{1,15}){1,3}"
# the shape of a family word without anchors (to be part of another pattern: a trial key of MLflow)
FAMILY_NAME_BODY = rf"(?:{'|'.join(M11_NAMES)}|{_QUALIFIED})"
FAMILY_NAME_PATTERN = rf"^{FAMILY_NAME_BODY}$"
FAMILY_NAME_RE = re.compile(FAMILY_NAME_PATTERN)
_SLOT_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
# the baselines and the slot of the linear family: words of the records that are not a searched family
RESERVED_NAMES: frozenset[str] = frozenset({"dummy", "linear", "linear_baseline"})
ALL_TASKS: frozenset[str] = frozenset({"binary", "multiclass", "regression"})
EXECUTION_FORMS: frozenset[str] = frozenset({"in_process", "child_process", "plugin"})
_SUFFIX_RE = re.compile(r"^\.[a-z0-9]{1,8}$")
_WORD_RE = re.compile(r"^[a-z][a-z0-9_.:-]{0,79}$")
BOOSTER_GATE = "boosters"  # answered by the pipeline once per execution (`boosters.available_boosters`)
PLUGIN_GATE_PREFIX = "plugin:"
# the shape of a plugin id (`plugins.manifest.PluginId`; a test compares them)
PLUGIN_ID_RE = re.compile(r"^[a-z][a-z0-9-]{1,62}[a-z0-9]$")
# where the human-held plugin allow-list is, below the project root (`plugins.allowlist.ALLOW_LIST_PATH`)
PLUGIN_ALLOW_LIST = PurePosixPath("contracts/plugins/allow-list.yaml")
# the codes an unavailable family may be recorded with (never a probe's text)
UNAVAILABLE_REASONS: frozenset[str] = frozenset(
    {
        "gate_closed",
        "no_probe",
        "probe_failed",
        "unavailable",
        "disabled",
        "not_on_allow_list",
        "plugin_missing",
        "plugin_refused",
        "dependency_missing",
        # the codes of `boosters.available_boosters` (`boosters.KNOWN_REASONS`)
        "group_missing",
        "libomp_missing",
        "import_failed",
        "torch_before_booster",
        "torch_after_booster",
    }
)
_PARAM_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_REFUSED_SUFFIXES = frozenset({".pkl", ".pickle", ".joblib"})


def is_family_name(value: object) -> bool:
    """True for a well-formed family word that is not reserved (the shape every record accepts)."""
    return (
        isinstance(value, str)
        and len(value) <= FAMILY_NAME_MAX
        and bool(FAMILY_NAME_RE.fullmatch(value))
        and value not in RESERVED_NAMES
    )


@dataclass(frozen=True)
class ParamSpec:
    """One searched parameter: the argument name, its concept (design 18 section 7.3) and its range."""

    name: str
    concept: str
    low: float
    high: float
    log: bool = False
    integer: bool = False


@dataclass(frozen=True)
class Availability:
    """The answer of a probe: may this process use the family, and if not, a reason code (no free text)."""

    ok: bool
    reason: str | None = None


@dataclass(frozen=True)
class FamilyContext:
    """What a backend may use besides the arrays, passed to EVERY backend call.

    - `seed`: the run's seed (a backend derives its own with `models.derive_seed`).
    - `stage`: always `dev`: quick is a development sandbox, and a plugin runs for `dev` only until M17
      (`plugins.host.PLUGIN_STAGES`).
    - `purpose`: what the call serves (`trial`, `search_stage`, `final`, `load`, or `direct` outside a run).
    - `project_root`: the project (the plugin allow-list is `allow_list_path`), None outside a run.
    - `work_dir`: a directory of this call's own below the run's directory
      (`.factory/quick/<run id>/work/<family>/<label>`), None outside a run. It is not created here: a backend
      that needs it creates it (a plugin host stages its inputs and outputs there).
    - `deadline`: the `time.monotonic()` value by which the call should end (the trial's time slice), None
      without a limit; `timeout_s()` is what is left of it.
    """

    seed: int
    stage: Stage = "dev"
    purpose: Purpose = "direct"
    project_root: Path | None = None
    work_dir: Path | None = None
    deadline: float | None = None

    def __post_init__(self) -> None:
        if self.stage != "dev":
            raise ValueError("quick families run for the dev stage only")

    @property
    def allow_list_path(self) -> Path | None:
        return None if self.project_root is None else self.project_root / PLUGIN_ALLOW_LIST

    def timeout_s(self, now: float | None = None) -> float | None:
        """The seconds left before `deadline` (never negative), None without a deadline."""
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - (time.monotonic() if now is None else now))

    def require_work_dir(self) -> Path:
        """The work directory, created (a backend that runs another process needs one)."""
        if self.work_dir is None:
            raise ValueError("this call has no work directory (it does not run inside a quick run)")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        return self.work_dir


def run_context(
    *,
    seed: int,
    family: str,
    label: str,
    purpose: Purpose,
    run_dir: Path | None,
    project_root: Path | None,
    deadline: float | None = None,
) -> FamilyContext:
    """The context of one call inside a run (`work_dir` = `<run dir>/work/<family>/<label>`)."""
    if not FAMILY_NAME_RE.fullmatch(family) and family != "dummy":
        raise ValueError("not a family word")
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", label):
        raise ValueError("not a work label")
    work = None if run_dir is None else Path(run_dir) / "work" / family / label
    return FamilyContext(
        seed=int(seed),
        purpose=purpose,
        project_root=None if project_root is None else Path(project_root),
        work_dir=work,
        deadline=deadline,
    )


class FamilyBackend(Protocol):
    """How a family prepares, fits, predicts, saves and loads. `model` is a `models.QuickModel`; `context` is
    the call's `FamilyContext`.

    - `serializations`: the file formats `save` writes and `load` verifies (the descriptor's
      `serialization` must be one of them).
    - `prepare(model, context)`: after the parameters were checked against the search space; validates and
      builds what the library needs (raises `ValueError` naming fields only, never values).
    - `fit(model, X, y, context)`: X float64, y integer labels 0..n_classes-1 or float targets; sets the
      model's state.
    - `predict(model, X, context)`: the score form `metrics` consumes (binary P(class 1) (n,), multiclass
      (n, K), regression values (n,)), float64.
    - `save(model, path, context) -> digest`: writes the file at `path` atomically, returns its SHA-256.
    - `load(model, path, expected_digest, n_classes, context)`: reads the file back into `model` (sets
      `model.n_classes`), refusing a digest mismatch or an untrusted content with `QuickError(run_corrupt)`.
    """

    @property
    def serializations(self) -> frozenset[str]: ...

    def prepare(self, model: Any, context: FamilyContext) -> None: ...

    def fit(self, model: Any, X: Any, y: Any, context: FamilyContext) -> None: ...

    def predict(self, model: Any, X: Any, context: FamilyContext) -> Any: ...

    def save(self, model: Any, path: Path, context: FamilyContext) -> str: ...

    def load(
        self,
        model: Any,
        path: Path,
        expected_digest: str | None,
        n_classes: int | None,
        context: FamilyContext,
    ) -> None: ...


class PluginFamilyBackend(ABC):
    """The base of a backend that runs its family as a plugin, in a separate process admitted against the
    human-held allow-list (`plugins.host.PluginHost`; V06 implements one). A descriptor with
    `execution="plugin"` must have a backend of this class, and its gate must be `plugin:<plugin_id>`.

    What the context gives a plugin backend: `context.stage` for `PluginHost.run(stage=...)`,
    `context.require_work_dir()` for `work_dir`, `context.timeout_s()` for `timeout_s`, and
    `context.allow_list_path` for the `AllowList` the host admits against."""

    serializations: frozenset[str] = frozenset()

    @property
    @abstractmethod
    def plugin_id(self) -> str:
        """The plugin's id (the allow-list entry and the manifest id)."""

    @property
    def gate(self) -> str:
        return f"{PLUGIN_GATE_PREFIX}{self.plugin_id}"

    @abstractmethod
    def prepare(self, model: Any, context: FamilyContext) -> None: ...

    @abstractmethod
    def fit(self, model: Any, X: Any, y: Any, context: FamilyContext) -> None: ...

    @abstractmethod
    def predict(self, model: Any, X: Any, context: FamilyContext) -> Any: ...

    @abstractmethod
    def save(self, model: Any, path: Path, context: FamilyContext) -> str: ...

    @abstractmethod
    def load(
        self,
        model: Any,
        path: Path,
        expected_digest: str | None,
        n_classes: int | None,
        context: FamilyContext,
    ) -> None: ...


@dataclass(frozen=True)
class FamilyDescriptor:
    """The declaration of one model family (see the module text for each field)."""

    name: str
    tasks: frozenset[str]
    features: FeatureInput
    search_space: tuple[ParamSpec, ...]
    execution: ExecutionForm
    serialization: str
    suffix: str
    priority: int
    tie_break: int
    backend: FamilyBackend
    slot: str = ""
    requires: str | None = None
    probe: Callable[[], Availability] | None = None
    dependencies: tuple[str, ...] = ()
    candidate: bool = True  # False only for the `dummy` baseline: it is never searched
    notes: tuple[str, ...] = field(default=())

    @property
    def slot_name(self) -> str:
        return self.slot or self.name

    @property
    def param_names(self) -> frozenset[str]:
        return frozenset(spec.name for spec in self.search_space)


def descriptor_problems(desc: FamilyDescriptor) -> list[str]:
    """What is wrong with a descriptor (field names and rules only, never a value of data)."""
    problems: list[str] = []
    if desc.candidate and not is_family_name(desc.name):
        problems.append("name: not a family word or reserved")
    if not desc.candidate and desc.name != "dummy":
        problems.append("candidate: only the dummy baseline is not a candidate")
    if not desc.tasks or not set(desc.tasks) <= ALL_TASKS:
        problems.append("tasks: a non-empty subset of binary, multiclass, regression")
    if desc.features not in ("tree", "linear"):
        problems.append("features: tree or linear")
    if desc.execution not in EXECUTION_FORMS:
        problems.append("execution: in_process, child_process or plugin")
    if not _SUFFIX_RE.fullmatch(desc.suffix) or desc.suffix in _REFUSED_SUFFIXES:
        problems.append("suffix: a short lower-case suffix, never a pickle or joblib one")
    if not _WORD_RE.fullmatch(desc.serialization) or desc.serialization in ("pickle", "joblib"):
        problems.append("serialization: a format word, never pickle or joblib")
    if desc.requires is not None and not _WORD_RE.fullmatch(desc.requires):
        problems.append("requires: a gate word")
    is_plugin_backend = isinstance(desc.backend, PluginFamilyBackend)
    if desc.execution == "plugin":
        if not is_plugin_backend:
            problems.append("backend: a plugin family needs a PluginFamilyBackend")
        else:
            plugin_id = getattr(desc.backend, "plugin_id", None)
            if not isinstance(plugin_id, str) or not PLUGIN_ID_RE.fullmatch(plugin_id):
                problems.append("backend: the plugin id has not the shape of one")
            elif desc.requires != f"{PLUGIN_GATE_PREFIX}{plugin_id}":
                problems.append("requires: a plugin family's gate is plugin:<its plugin id>")
    else:
        if is_plugin_backend:
            problems.append("execution: a PluginFamilyBackend runs a plugin family only")
        if desc.requires is not None and desc.requires.startswith(PLUGIN_GATE_PREFIX):
            problems.append("requires: the plugin: gates are for plugin families")
    formats = getattr(desc.backend, "serializations", None)
    if not isinstance(formats, frozenset) or desc.serialization not in formats:
        problems.append("serialization: not a format the backend writes and verifies")
    if any(not _WORD_RE.fullmatch(d) for d in desc.dependencies):
        problems.append("dependencies: words")
    if desc.slot and not _SLOT_RE.fullmatch(desc.slot):
        problems.append("slot: a family word")
    if isinstance(desc.priority, bool) or not isinstance(desc.priority, int) or desc.priority < 0:
        problems.append("priority: a non-negative integer")
    if isinstance(desc.tie_break, bool) or not isinstance(desc.tie_break, int) or desc.tie_break < 0:
        problems.append("tie_break: a non-negative integer")
    names = [spec.name for spec in desc.search_space]
    if len(names) != len(set(names)) or any(not _PARAM_RE.fullmatch(n) for n in names):
        problems.append("search_space: unique parameter names")
    for spec in desc.search_space:
        if not spec.low < spec.high or (spec.log and spec.low <= 0):
            problems.append(f"search_space: the range of {spec.name}")
    for method in ("prepare", "fit", "predict", "save", "load"):
        if not callable(getattr(desc.backend, method, None)):
            problems.append(f"backend: no {method}")
    return problems


class FamilyRegistry:
    """The descriptors by name. Registration validates a descriptor and refuses a second one of a name, a
    second family on a slot with other numbers, and a slot whose priority or tie-break another slot uses
    (the order of the search and of a tie must be total)."""

    def __init__(self, descriptors: Iterable[FamilyDescriptor] = ()) -> None:
        self._by_name: dict[str, FamilyDescriptor] = {}
        for desc in descriptors:
            self.register(desc)

    def register(self, desc: FamilyDescriptor) -> None:
        problems = descriptor_problems(desc)
        if desc.name in self._by_name:
            problems.append("name: already registered")
        for other in self._by_name.values():
            if not (desc.candidate and other.candidate):
                continue
            same_slot = other.slot_name == desc.slot_name
            numbers = (other.priority, other.tie_break) == (desc.priority, desc.tie_break)
            if same_slot and not numbers:
                problems.append(f"slot: {desc.slot_name} has other numbers")
            if not same_slot and (other.priority == desc.priority or other.tie_break == desc.tie_break):
                problems.append(f"priority/tie_break: used by the slot {other.slot_name}")
            if same_slot and set(other.tasks) & set(desc.tasks):
                problems.append(f"slot: {desc.slot_name} already has a family for a task")
        if problems:
            raise ValueError(f"family descriptor refused: {sorted(set(problems))}")
        self._by_name[desc.name] = desc

    def unregister(self, name: str) -> None:
        self._by_name.pop(name, None)

    @contextmanager
    def added(self, desc: FamilyDescriptor) -> Generator[FamilyDescriptor]:
        """Register `desc` for the duration of the block (a test's fictional family), then remove it."""
        self.register(desc)
        try:
            yield desc
        finally:
            self.unregister(desc.name)

    def get(self, name: str) -> FamilyDescriptor:
        desc = self._by_name.get(name)
        if desc is None:
            raise ValueError("unknown family")  # the name is not echoed: it can come from a file
        return desc

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._by_name

    def names(self) -> tuple[str, ...]:
        return tuple(self._by_name)

    def candidates(self, task: str | None = None) -> tuple[FamilyDescriptor, ...]:
        """The candidate families (the task's, when given) in allocation order (priority, then name)."""
        found = [d for d in self._by_name.values() if d.candidate and (task is None or task in d.tasks)]
        return tuple(sorted(found, key=lambda d: (d.priority, d.name)))

    def suffixes(self) -> tuple[str, ...]:
        return tuple(sorted({d.suffix for d in self._by_name.values()}))


def resolve_availability(desc: FamilyDescriptor, gates: Mapping[str, bool]) -> Availability:
    """Whether the process may use `desc`: no gate -> yes; a gate the caller answered -> that answer; else the
    descriptor's probe (an exception, or no probe, is unavailable). An unavailable answer carries a code of
    `UNAVAILABLE_REASONS` (any other reason a probe gives becomes `unavailable`)."""
    if desc.requires is None:
        return Availability(True)
    if desc.requires in gates:
        return Availability(True) if gates[desc.requires] else Availability(False, "gate_closed")
    if desc.probe is None:
        return Availability(False, "no_probe")
    try:
        answer = desc.probe()
    except Exception:  # noqa: BLE001 - a probe that fails means "unavailable", its text is never kept
        return Availability(False, "probe_failed")
    if not isinstance(answer, Availability):
        return Availability(False, "probe_failed")
    if answer.ok is True:
        return Availability(True)
    reason = answer.reason if answer.reason in UNAVAILABLE_REASONS else "unavailable"
    return Availability(False, reason)


__all__ = [
    "ALL_TASKS",
    "BOOSTER_GATE",
    "FAMILY_NAME_BODY",
    "FAMILY_NAME_MAX",
    "FAMILY_NAME_PATTERN",
    "FAMILY_NAME_RE",
    "M11_NAMES",
    "PLUGIN_ALLOW_LIST",
    "PLUGIN_GATE_PREFIX",
    "PLUGIN_ID_RE",
    "RESERVED_NAMES",
    "UNAVAILABLE_REASONS",
    "Availability",
    "ExecutionForm",
    "FamilyBackend",
    "FamilyContext",
    "FamilyDescriptor",
    "FamilyRegistry",
    "FeatureInput",
    "ParamSpec",
    "PluginFamilyBackend",
    "descriptor_problems",
    "is_family_name",
    "resolve_availability",
    "run_context",
]
