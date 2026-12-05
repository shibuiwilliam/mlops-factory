"""The torch family of Quick modeling, run as a plugin in a separate process (task V06, design 18 §7.1,
design 19 §4).

`torch_mlp` is a small PyTorch MLP (binary, multiclass, regression; CPU only; deterministic) whose code is
the plugin `torch-tabular` (`plugins/torch_tabular/` of the repository: a data-only manifest and one entry
file). This process never imports torch: every fit and every prediction is one run of the plugin host
(`plugins.host.PluginHost`), a `python -I -S -B` process admitted against the project's human-held
allow-list (`contracts/plugins/allow-list.yaml`), with the manifest's `environment = "project"` (numpy and
torch of the factory's locked environment; the factory's own package is not on the child's path by default,
which is not enforced: see design 19 §4). Inputs are float32 matrices. Inputs and
outputs are files of the call's work directory only (`config.json`, `train.npz` / `rows.npz` / `model.npz`
in, `model.npz` / `scores.npz` out); the host checks every output before this module reads it, and arrays
are read with `allow_pickle=False`. The model is that `.npz` of plain arrays (never `torch.save`, never
pickle); a saved model is loaded only by its digest (`models.load_model` requires one for a plugin family),
and its structure is checked again before it is used.

Enrolment (the warning policy). The descriptor is built in (`TORCH_FAMILY`), but it joins the search only
for a run whose project allow-list NAMES the plugin id (`enrolled_plugin_families`, used by the pipeline for
the duration of an execution). A plugin that is simply not on the list was not asked for: it is not a
candidate and nothing is recorded about it, so every run of a project without the entry keeps the records
it had before V06. A plugin that IS named but cannot be used (another digest, missing files, torch missing,
a host that cannot provide the project environment, a broken list) is a candidate that the process cannot
use: the search leaves it out with the warning `family_unavailable` and a closed reason code
(`plugin_refused`, `plugin_missing`, `dependency_missing`, `not_on_allow_list`).

Cost: each call starts a process that imports torch (about 2 to 4 s on a Mac); a trial is a fit and a
prediction. The final step's permutation importance uses `predict_many`: every permuted matrix of a batch
(`batch_size`, bounded by bytes) is scored in one process, so the number of processes of the final step does
not grow with the number of columns until a batch is full. The trial's time share (`FamilyContext.deadline`)
bounds a call of the search; a call that runs out of time fails as a trial (`PluginFailed`); the final step
gives the importance calls the time left of the run (`final.FinalInputs.deadline`). Only the dev stage is
served (quick), never acceptance, permit, deployment or the Registry.
"""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import zipfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.canonical import digest_bytes
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.families import (
    PLUGIN_ALLOW_LIST,
    Availability,
    FamilyContext,
    FamilyDescriptor,
    ParamSpec,
    PluginFamilyBackend,
)
from mlops_factory.quick.manifest import atomic_write_bytes

TORCH_FAMILY_NAME = "torch_mlp"
TORCH_PLUGIN_ID = "torch-tabular"
TORCH_SERIALIZATION = "torch_mlp_npz"
TORCH_SUFFIX = ".npz"
# the repository's plugin directory (`src/mlops_factory/quick/` -> the repository root -> `plugins/`)
PLUGINS_ROOT = Path(__file__).resolve().parents[3] / "plugins"
TORCH_PLUGIN_ROOT = PLUGINS_ROOT / "torch_tabular"
MODEL_FORMAT_VERSION = 1
TASK_CODES = {"binary": 0, "multiclass": 1, "regression": 2}
# the refusal codes of the host -> the reason recorded for a named plugin that cannot be used
_MISSING_CODES = frozenset({"manifest_missing", "distribution_invalid"})
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
# the plugin's bounds of a model (`plugins/torch_tabular/torch_mlp.py`; a test compares them)
MODEL_BOUNDS: dict[str, tuple[int, int]] = {"hidden": (2, 256), "layers": (1, 3)}
MAX_FEATURES = 100_000
MAX_CLASSES = 50
# the bytes of float32 matrices one batched prediction sends (below the host's 256 MiB input limit and the
# manifest's 64 MiB output limit; a batch is cut to fit both)
PREDICT_BATCH_BYTES = 48 * 1024 * 1024
PREDICT_OUTPUT_BYTES = 48 * 1024 * 1024


# ----------------------------------------------------------------------------------- admission


def _allow_list(project_root: Path | None) -> Any:
    from mlops_factory.plugins import AllowList, load_allow_list

    if project_root is None:
        return AllowList()
    return load_allow_list(Path(project_root) / PLUGIN_ALLOW_LIST)


def _admit(project_root: Path | None) -> tuple[Any, Any]:
    """(host, admitted plugin) for the project's allow-list; `PluginRefused` when it is not admitted."""
    from mlops_factory.plugins import PluginHost

    host = PluginHost(_allow_list(project_root))
    return host, host.admit(TORCH_PLUGIN_ROOT, expected_id=TORCH_PLUGIN_ID)


def plugin_availability(project_root: Path | None) -> Availability:
    """Whether this process may run the torch plugin for the project (a reason code when not, never text)."""
    from mlops_factory.plugins import PluginError

    if not TORCH_PLUGIN_ROOT.is_dir():
        return Availability(False, "plugin_missing")
    if importlib.util.find_spec("torch") is None:  # finds the package without importing it
        return Availability(False, "dependency_missing")
    try:
        _admit(project_root)
    except PluginError as err:
        if err.code == "not_allowed":
            return Availability(False, "not_on_allow_list")
        return Availability(False, "plugin_missing" if err.code in _MISSING_CODES else "plugin_refused")
    return Availability(True)


def plugin_named(project_root: Path | None, plugin_id: str = TORCH_PLUGIN_ID) -> bool:
    """True when the project's allow-list names the plugin id (whatever its digest), or the list is broken
    (a broken list must be noticed, not read as "nothing asked for")."""
    from mlops_factory.plugins import PluginError

    try:
        return _allow_list(project_root).entry(plugin_id) is not None
    except PluginError:
        return True


# ------------------------------------------------------------------------------------- the model


@dataclass(frozen=True)
class TorchModelFile:
    """The model as the plugin wrote it: the `.npz` bytes and their digest (never decoded into torch here)."""

    content: bytes
    digest: str
    n_classes: int | None


def _bad(why: str) -> QuickError:
    return QuickError(Reason.internal_error, step="models", why=why)


def _npz(arrays: Mapping[str, np.ndarray]) -> bytes:
    """An `.npz` of plain arrays (written without pickle) for the plugin's inputs."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(member, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            archive.writestr(zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_EPOCH), member.getvalue())
    return buffer.getvalue()


def _read_arrays(content: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]) for name in archive.files}


def _corrupt(why: str) -> QuickError:
    return QuickError(Reason.run_corrupt, why=why)


def _layer_shapes(n_in: int, n_out: int, hidden: int, layers: int) -> dict[str, tuple[int, ...]]:
    """The shape of every weight and bias of the plugin's network (`layers` hidden layers of `hidden`)."""
    sizes = [n_in, *([hidden] * layers), n_out]
    shapes: dict[str, tuple[int, ...]] = {}
    for i in range(layers + 1):
        shapes[f"w{i}"] = (sizes[i + 1], sizes[i])
        shapes[f"b{i}"] = (sizes[i + 1],)
    return shapes


def check_model_bytes(content: bytes, task: str, n_classes: int | None) -> int | None:
    """The structure of a model file, checked before anything is built from it: `arch` first (its numbers
    within the plugin's bounds), then exactly the members of that architecture, each weight and bias float32
    of its shape in the chain, and `target` float64 (2,) finite. Returns the number of classes it was fitted
    for. `QuickError(run_corrupt)` names the rule, never a value."""
    try:
        with np.load(io.BytesIO(content), allow_pickle=False) as archive:
            names = set(archive.files)
            if "arch" not in names:
                raise _corrupt("model_untrusted_type")
            arch = np.asarray(archive["arch"])
            if arch.dtype != np.int64 or arch.shape != (7,) or int(arch[0]) != MODEL_FORMAT_VERSION:
                raise _corrupt("model_untrusted_type")
            _, n_in, n_out, hidden, layers, task_code, classes = (int(v) for v in arch)
            if task_code != TASK_CODES[task]:
                raise _corrupt("model_task_mismatch")
            stored = None if task == "regression" else classes
            if task != "regression" and not (
                2 <= classes <= MAX_CLASSES and (task != "binary" or classes == 2)
            ):
                raise _corrupt("model_n_classes_mismatch")
            if n_classes is not None and stored != n_classes:
                raise _corrupt("model_n_classes_mismatch")
            bounded = (
                1 <= n_in <= MAX_FEATURES
                and MODEL_BOUNDS["hidden"][0] <= hidden <= MODEL_BOUNDS["hidden"][1]
                and MODEL_BOUNDS["layers"][0] <= layers <= MODEL_BOUNDS["layers"][1]
                and n_out == (classes if task == "multiclass" else 1)
            )
            if not bounded:  # before any set or shape is built from the numbers
                raise _corrupt("model_untrusted_type")
            shapes = _layer_shapes(n_in, n_out, hidden, layers)
            if names != {"arch", "target", *shapes}:
                raise _corrupt("model_untrusted_type")
            target = np.asarray(archive["target"])
            if target.dtype != np.float64 or target.shape != (2,) or not np.isfinite(target).all():
                raise _corrupt("model_untrusted_type")
            for name, shape in shapes.items():
                array = np.asarray(archive[name])
                if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
                    raise _corrupt("model_untrusted_type")
    except QuickError:
        raise
    except Exception:  # noqa: BLE001 - the library text may echo content
        raise _corrupt("model_unreadable") from None
    return stored


# ----------------------------------------------------------------------------------- the backend


def _free_label(work: Path, op: str) -> str:
    """The next unused `NNN-<op>` below the call's work directory (a resume keeps the earlier ones)."""
    number = 0
    while (work / f"{number:03d}-{op}").exists() or (work / f"{number:03d}-{op}-inputs").exists():
        number += 1
    return f"{number:03d}-{op}"


class TorchMlpBackend(PluginFamilyBackend):
    """Fits and predicts `torch_mlp` through the plugin host (see the module text)."""

    serializations = frozenset({TORCH_SERIALIZATION})

    @property
    def plugin_id(self) -> str:
        return TORCH_PLUGIN_ID

    def _config(self, model: Any, op: str, **extra: Any) -> dict[str, Any]:
        from mlops_factory.quick.models import derive_seed

        return {
            "op": op,
            "task": model.task,
            "n_classes": model.n_classes,
            "seed": derive_seed(model.seed, model.family),
            "threads": max(1, int(model.n_jobs)),
            **extra,
        }

    def _call(
        self, context: FamilyContext, op: str, config: dict[str, Any], arrays: Mapping[str, bytes]
    ) -> dict[str, bytes]:
        """One run of the plugin: the inputs are written below the call's work directory, the host copies
        them into its own working directory, and the checked outputs come back as bytes. The copies of the
        inputs are removed afterwards (they hold the feature matrix); the host's log stays on failure."""
        host, admitted = _admit(context.project_root)
        work = context.require_work_dir()
        label = _free_label(work, op)
        staged, run_dir = work / f"{label}-inputs", work / label
        staged.mkdir()
        inputs: dict[str, Path] = {}
        try:
            for name, content in {"config.json": json.dumps(config).encode("utf-8"), **arrays}.items():
                (staged / name).write_bytes(content)
                inputs[name] = staged / name
            run = host.run(
                admitted, inputs, work_dir=run_dir, stage=context.stage, timeout_s=context.timeout_s()
            )
        except BaseException:
            for sub in ("in", "out", "plugin", "home", "tmp"):
                shutil.rmtree(run_dir / sub, ignore_errors=True)
            raise
        else:
            shutil.rmtree(run_dir, ignore_errors=True)
        finally:
            shutil.rmtree(staged, ignore_errors=True)
        return {o.name: o.content for o in run.outputs}

    def prepare(self, model: Any, context: FamilyContext) -> None:
        if model.task not in TASK_CODES:
            raise ValueError("parameters refused for torch_mlp: ['task']")
        model.handle = None

    def fit(self, model: Any, X: Any, y: Any, context: FamilyContext) -> None:
        params = {
            k: (int(v) if k in ("hidden", "layers", "epochs") else float(v)) for k, v in model.params.items()
        }
        full = {
            "hidden": 32,
            "layers": 1,
            "learning_rate": 1e-2,
            "weight_decay": 1e-4,
            "epochs": 50,
            **params,
        }
        target = np.asarray(y, dtype=np.float64 if model.task == "regression" else np.int64)
        outputs = self._call(
            context,
            "fit",
            self._config(model, "fit", params=full),
            {"train.npz": _npz({"X": np.asarray(X, dtype=np.float32), "y": target})},
        )
        content = outputs.get("model.npz")
        if content is None or set(outputs) != {"model.npz"}:
            raise _bad("plugin_outputs")
        stored = check_model_bytes(content, model.task, model.n_classes)
        model.handle = TorchModelFile(content=content, digest=digest_bytes(content), n_classes=stored)

    def _predict_rows(self, model: Any, rows: np.ndarray, context: FamilyContext) -> np.ndarray:
        """One plugin run: `rows` is one float32 matrix (n, d) or a batch (b, n, d); the scores have the
        leading axis of the batch, if any, and are checked for shape, dtype and finiteness."""
        handle: TorchModelFile = model.handle
        outputs = self._call(
            context,
            "predict",
            self._config(model, "predict"),
            {"model.npz": handle.content, "rows.npz": _npz({"X": rows})},
        )
        content = outputs.get("scores.npz")
        if content is None or set(outputs) != {"scores.npz"}:
            raise _bad("plugin_outputs")
        try:
            arrays = _read_arrays(content)
        except Exception:  # noqa: BLE001 - the library text may echo content
            raise _bad("plugin_scores_unreadable") from None
        scores = arrays.get("scores")
        lead = rows.shape[:-1]  # (n,) or (b, n)
        expected = lead if model.task != "multiclass" else (*lead, int(model.n_classes or 0))
        if (
            set(arrays) != {"scores"}
            or scores is None
            or scores.dtype != np.float64
            or scores.shape != expected
            or not np.isfinite(scores).all()
        ):
            raise _bad("plugin_scores_shape")
        return scores

    def predict(self, model: Any, X: Any, context: FamilyContext) -> np.ndarray:
        return self._predict_rows(model, np.asarray(X, dtype=np.float32), context)

    def batch_size(self, n_rows: int, n_columns: int, width: int) -> int:
        """How many (n_rows, n_columns) matrices one `predict_many` call sends (at least 1): the float32
        inputs and the float64 scores (`width` per row) stay below the batch limits."""
        per_input = max(1, n_rows * n_columns * 4)
        per_output = max(1, n_rows * max(1, width) * 8)
        return max(1, min(PREDICT_BATCH_BYTES // per_input, PREDICT_OUTPUT_BYTES // per_output))

    def predict_many(self, model: Any, matrices: Sequence[Any], context: FamilyContext) -> list[np.ndarray]:
        """The scores of several matrices of the same shape in ONE plugin run (the caller keeps a batch
        within `batch_size`); the order of the result is the order of `matrices`."""
        if not matrices:
            return []
        rows = np.stack([np.asarray(m, dtype=np.float32) for m in matrices])
        scores = self._predict_rows(model, rows, context)
        return [np.asarray(scores[i]) for i in range(len(matrices))]

    def save(self, model: Any, path: Path, context: FamilyContext) -> str:
        handle: TorchModelFile = model.handle
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(path, handle.content)
        return handle.digest

    def load(
        self,
        model: Any,
        path: Path,
        expected_digest: str | None,
        n_classes: int | None,
        context: FamilyContext,
    ) -> None:
        if expected_digest is None:
            raise _bad("model_digest_required")  # a model another process wrote is read only by its digest
        try:
            content = Path(path).read_bytes()
        except OSError:
            raise QuickError(Reason.run_corrupt, why="model_unreadable") from None
        if digest_bytes(content) != expected_digest:
            raise QuickError(Reason.run_corrupt, why="model_digest_mismatch")
        stored = check_model_bytes(content, model.task, n_classes)
        model.n_classes = stored
        model.handle = TorchModelFile(content=content, digest=expected_digest, n_classes=stored)


# ------------------------------------------------------------------------------------- the family


def torch_descriptor(project_root: Path | None) -> FamilyDescriptor:
    """The descriptor of `torch_mlp` for a project (its probe asks that project's allow-list)."""
    return FamilyDescriptor(
        name=TORCH_FAMILY_NAME,
        tasks=frozenset({"binary", "multiclass", "regression"}),
        features="linear",  # standardised numbers
        search_space=(
            ParamSpec("hidden", "width", 8, 64, log=True, integer=True),
            ParamSpec("layers", "depth", 1, 2, integer=True),
            ParamSpec("learning_rate", "learning_rate", 1e-4, 1e-1, log=True),
            ParamSpec("weight_decay", "l2", 1e-6, 1e-2, log=True),
            ParamSpec("epochs", "iterations", 10, 100, integer=True),
        ),
        execution="plugin",
        serialization=TORCH_SERIALIZATION,
        suffix=TORCH_SUFFIX,
        priority=10,  # after the families of M11 (allocation order) ...
        tie_break=10,  # ... and after them in a tie (a network is not simpler than a tree)
        backend=TorchMlpBackend(),
        requires=f"plugin:{TORCH_PLUGIN_ID}",
        probe=lambda: plugin_availability(project_root),
        dependencies=("torch", "numpy", TORCH_PLUGIN_ID),
        notes=("dev only: a plugin run in a separate process; never acceptance, permit or deployment",),
    )


@contextmanager
def enrolled_plugin_families(project_root: Path | None) -> Generator[tuple[str, ...]]:
    """Register, for the block, the built-in plugin families whose plugin the project's allow-list names
    (see the module text). Yields the names registered here (a name already registered is left alone)."""
    from mlops_factory.quick import models

    names: list[str] = []
    with ExitStack() as stack:
        if plugin_named(project_root) and TORCH_FAMILY_NAME not in models.REGISTRY:
            stack.enter_context(models.REGISTRY.added(torch_descriptor(project_root)))
            names.append(TORCH_FAMILY_NAME)
        yield tuple(names)


__all__ = [
    "TORCH_FAMILY_NAME",
    "TORCH_PLUGIN_ID",
    "TORCH_PLUGIN_ROOT",
    "TorchMlpBackend",
    "TorchModelFile",
    "check_model_bytes",
    "enrolled_plugin_families",
    "plugin_availability",
    "plugin_named",
    "torch_descriptor",
]
