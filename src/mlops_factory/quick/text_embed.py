"""`factory quick run --text-column <col> --encoder hf:<id>`: a text column becomes numeric features through a
fixed, fetched encoder run by the `text-embed` plugin in a separate process (D07, ADR-0087 decision 5,
design 18, design 19 §4).

What this module does, and what it never does:

- It resolves `hf:<id>` against the human-held Hugging Face allow-list (`contracts/hf/allow-list.yaml`) and
  the tree that `factory fetch --asset hf:<id>` published under `.factory/data/raw/hf-<id>/`. It never
  fetches and never opens a connection; the plugin is declared network-free
  (`network = false` in its manifest) and reviewed: a person reads its code before approving its digest, and
  a dev-time test looks for networking imports. The plugin host does NOT block sockets, so none of this is
  enforced at run time; the controls are the declaration, the review and the digest approval. The entry must
  be a `model` that lists `model.safetensors`, `config.json` and `tokenizer.json` (each at the root; other
  listed files are verified but not used). The encoder formats the plugin supports are stated precisely in
  `plugins/text_embed/text_embed.py`; anything else is refused there (by closed code), never guessed.
- The plugin is admitted against the PROJECT's plugin allow-list (`contracts/plugins/allow-list.yaml`) at the
  start of the run, before a run directory exists: an id that is not listed, another digest (a changed
  listing or a changed file), a missing plugin or a host that cannot provide its environment refuses the run
  (`path_refused`, exit 1) with a `why` of `plugin_<rule>`. Nothing runs without a person's entry. A person
  approves a digest after reading the code; nothing here adds an entry.
- The embedding happens in the intake step, once per run: the text column is replaced in the stored frame
  by `dim` numeric columns (`text_emb_0000` ...), at the column's position, and every later step sees an
  ordinary numeric table. The encoder is fixed and row-wise (a text's embedding does not depend on other
  rows), so the embedding fits nothing on the data and cannot leak across the splits. The raw text is never
  stored by this run (the stored frame has the embeddings instead) and never printed; embedding values are
  stored only in the run's own `data/frame.parquet`.
- The booster libraries are never imported here: the embedding is computed in the plugin's process and
  only float32 arrays come back (the plugin's outputs are checked by the host before they are read here,
  and again here: shape, dtype and finiteness).
- Bounds, all refused and never truncated or skipped: at most `MAX_ROWS` rows, `MAX_TEXT_CHARS` characters
  per text and `MAX_DIM` embedding columns; at most `CHUNK_ROWS` rows per plugin call and the chunk's texts
  (UTF-8 JSON) within what is left of the host's input limit after the encoder's files (so a run makes at
  least `ceil(rows / CHUNK_ROWS)` calls); the model file at most `MAX_MODEL_BYTES`; the plugin's own bounds
  (tokens per text, supported architecture) are reported back as closed codes. The token bound is the
  plugin's: it is found by the call that holds the text, after the earlier calls have run (fail-closed, not
  early; an early check needs a separate op of the plugin, which is a person's decision because it changes
  the digest).
- The staged copies of the texts (`<run>/work/text_embed/`) are removed after every call and in a `finally`.
  A process that is killed (SIGKILL, out of memory, power loss) cannot run a `finally`: so every start of a
  run and every resume removes the leftover `work/text_embed` of every quick run, under the training lease
  and before any data is read (`sweep_stale_texts`). A missing text (an empty
  cell) is embedded as the empty text and counted (`n_missing`), not dropped.
- The provenance (`TextEmbeddingProvenance`) holds the entry as the person registered it (id, repo, commit,
  the three files' sizes and digests, license, approver, date, digest of the entry), the plugin's id, version
  and distribution digest, and the counts of what was embedded. It holds no text, no embedding value and no
  path. It goes into the run manifest, the `started` audit event, the report, the summary and the tracking
  params.

Nothing here connects to acceptance, permits, the holdout, deployment or the Registry: the run is a dev
evaluation like any other run of quick.
"""

from __future__ import annotations

import contextlib
import json
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from mlops_factory.quick.asset import AssetFile, safe_text
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.families import PLUGIN_ALLOW_LIST
from mlops_factory.quick.results import Part

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    from mlops_factory.paths import FactoryPaths
    from mlops_factory.plugins import AdmittedPlugin, PluginHost
    from mlops_factory.quick.limits import Limits

TEXT_PLUGIN_ID = "text-embed"
# the repository's plugin directory (`src/mlops_factory/quick/` -> the repository root -> `plugins/`)
TEXT_PLUGIN_ROOT = Path(__file__).resolve().parents[3] / "plugins" / "text_embed"
REQUIRED_FILES: tuple[str, ...] = ("model.safetensors", "config.json", "tokenizer.json")
EMBED_COLUMN_PREFIX = "text_emb_"
MAX_ROWS = 50_000
CHUNK_ROWS = 2_000  # the plugin's own bound per call is 5000; a call must also fit the plugin's time
MAX_TEXT_CHARS = 4_000  # the plugin's bound (`MAX_TEXT_CHARS`), checked here first
MAX_DIM = 1_024
MAX_MODEL_BYTES = 192 * 1024 * 1024  # the host's input limit is 256 MiB for all of a call's files
MAX_TOKENS_FIELD = 4_096
PLUGIN_TIMEOUT_S = 900.0  # the manifest's `max_seconds`
_DIGEST = r"^sha256:[0-9a-f]{64}$"
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
# the plugin's refusal codes -> the `why` shown (a closed list: anything else is a broken plugin)
PLUGIN_REFUSALS: dict[str, str] = {
    "encoder_config": "encoder_unsupported_config",
    "encoder_weights": "encoder_unsupported_weights",
    "encoder_tokenizer": "encoder_unsupported_tokenizer",
    "too_many_texts": "text_too_many_rows",
    "text_too_long": "text_too_long",
    "text_too_many_tokens": "text_too_many_tokens",
}
# the host's refusal codes -> the `why` shown when the plugin is not admitted
_ADMISSION_WHY: dict[str, str] = {
    "not_allowed": "plugin_not_allowed",
    "digest_mismatch": "plugin_digest_mismatch",
    "manifest_missing": "plugin_missing",
    "distribution_invalid": "plugin_missing",
    "env_not_allowed": "plugin_environment",
}


# ------------------------------------------------------------------------------------ provenance


class EmbeddingCounts(Part):
    """What was embedded (counts; never a text or a value)."""

    n_texts: int = Field(ge=1)
    n_missing: int = Field(ge=0)
    dim: int = Field(ge=1, le=MAX_DIM)
    max_tokens: int = Field(ge=2, le=MAX_TOKENS_FIELD)
    n_calls: int = Field(ge=1)


class TextEmbeddingProvenance(Part):
    """The encoder as the person registered it, the plugin as admitted, and (after intake) the counts."""

    encoder: str = Field(pattern=r"^hf:[a-z0-9][a-z0-9_-]{0,63}$")
    kind: Literal["model"] = "model"
    repo: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    files: tuple[AssetFile, ...] = Field(min_length=3, max_length=3)  # the files that are used
    license: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.+\-]{0,63}$")
    approver: str = Field(min_length=1, max_length=120)
    approved_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    entry_digest: str = Field(pattern=_DIGEST)
    plugin_id: str = Field(pattern=r"^[a-z][a-z0-9-]{1,62}[a-z0-9]$")
    plugin_version: str = Field(pattern=r"^\d{1,6}\.\d{1,6}\.\d{1,6}$")
    plugin_digest: str = Field(pattern=_DIGEST)
    pooling: Literal["mean_l2"] = "mean_l2"
    counts: EmbeddingCounts | None = None

    def without_counts(self) -> TextEmbeddingProvenance:
        """The identity of the encoder and the plugin (what a resume must find again)."""
        return self.model_copy(update={"counts": None})


def audit_detail(provenance: TextEmbeddingProvenance | None) -> dict[str, object]:
    """The provenance fields of the `started` audit event (digests, ids and codes only). Empty without an
    encoder."""
    if provenance is None:
        return {}
    return {
        "encoder": provenance.encoder,
        "encoder_repo": provenance.repo,
        "encoder_commit": provenance.commit,
        "encoder_license": provenance.license,
        "encoder_approver": provenance.approver,
        "encoder_entry_digest": provenance.entry_digest,
        "encoder_file_digests": [f.sha256 for f in provenance.files],
        "text_plugin_id": provenance.plugin_id,
        "text_plugin_version": provenance.plugin_version,
        "text_plugin_digest": provenance.plugin_digest,
    }


# ----------------------------------------------------------------------------------- resolution


def _refused(why: str) -> QuickError:
    """`path_refused` (exit 1) with the rule as `why`; the CLI shows a `why` of this module on stderr."""
    return QuickError(Reason.path_refused, why=why)


@dataclass(frozen=True)
class PreparedEncoder:
    """A verified encoder tree and an admitted plugin, ready to embed (nothing has run yet)."""

    base: Path  # `.factory/data/raw/hf-<id>/`
    provenance: TextEmbeddingProvenance
    host: PluginHost
    admitted: AdmittedPlugin


def _admit_plugin(project_root: Path) -> tuple[PluginHost, AdmittedPlugin]:
    from mlops_factory.plugins import PluginError, PluginHost, load_allow_list

    try:
        host = PluginHost(load_allow_list(Path(project_root) / PLUGIN_ALLOW_LIST))
        return host, host.admit(TEXT_PLUGIN_ROOT, expected_id=TEXT_PLUGIN_ID)
    except PluginError as err:
        raise _refused(_ADMISSION_WHY.get(err.code, "plugin_refused")) from None


def _resolve(ref: str, fpaths: FactoryPaths) -> tuple[Path, Any]:
    """(the published tree, the verified allow-list entry) of `hf:<id>`; offline."""
    from mlops_factory.data.hf import asset_dir, parse_asset_ref, verify_local
    from mlops_factory.data.hf_allowlist import ALLOW_LIST_PATH, HfRefused, check_entry, load_allow_list

    try:
        entry_id = parse_asset_ref(ref)
    except HfRefused:
        raise QuickError(Reason.invalid_argument, field="encoder", why="bad_ref") from None
    try:
        allow = load_allow_list(Path(fpaths.root) / ALLOW_LIST_PATH)
    except HfRefused:
        raise _refused("encoder_allow_list_invalid") from None
    entry = allow.entry(entry_id)
    if entry is None:
        raise _refused("encoder_not_listed")
    if entry.kind != "model":
        raise _refused("encoder_not_a_model")
    try:
        check_entry(entry, allow.allowed_licenses)
    except HfRefused as exc:
        raise _refused(f"encoder_{exc.code}") from None  # the code names the rule (license, gated, ...)
    if ".." in entry.repo:
        raise _refused("encoder_repo")
    by_name = {f.name: f for f in entry.files}
    if any(name not in by_name for name in REQUIRED_FILES):
        raise _refused("encoder_files")  # not safetensors + config + tokenizer: not a supported encoder
    if by_name["model.safetensors"].size > MAX_MODEL_BYTES:
        raise _refused("encoder_too_large")
    base = asset_dir(fpaths, entry.id)
    if not base.exists() and not base.is_symlink():
        raise _refused("encoder_not_fetched")
    for name in REQUIRED_FILES:
        path = base / name
        if path.is_file() and not path.is_symlink() and path.stat().st_nlink > 1:
            raise _refused("encoder_linked")  # a second name for the bytes could change them under the run
    if verify_local(fpaths, entry) is None:
        raise _refused("encoder_changed")
    return base, entry


def prepare(encoder: str, fpaths: FactoryPaths) -> PreparedEncoder:
    """Verify the encoder asset and admit the plugin (both offline); every refusal is `path_refused`.

    The encoder is checked first (its refusals do not depend on a person's plugin decision), then the
    plugin."""
    from mlops_factory.canonical import digest_json

    base, entry = _resolve(encoder, fpaths)
    host, admitted = _admit_plugin(Path(fpaths.root))
    by_name = {f.name: f for f in entry.files}
    provenance = TextEmbeddingProvenance(
        encoder=f"hf:{entry.id}",
        repo=entry.repo,
        commit=entry.commit,
        files=tuple(
            AssetFile(name=n, size=by_name[n].size, sha256=by_name[n].sha256) for n in REQUIRED_FILES
        ),
        license=entry.license,
        approver=safe_text(entry.approver),
        approved_on=entry.date,
        entry_digest=digest_json(entry.model_dump(mode="json")),
        plugin_id=admitted.manifest.id,
        plugin_version=admitted.manifest.version,
        plugin_digest=admitted.digest,
    )
    return PreparedEncoder(base=base, provenance=provenance, host=host, admitted=admitted)


# --------------------------------------------------------------------------------------- embedding


def _npz(arrays: dict[str, np.ndarray]) -> bytes:
    """An `.npz` of plain arrays (written without pickle) for the plugin's inputs."""
    import io
    import zipfile

    import numpy as np

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(member, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            archive.writestr(zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_EPOCH), member.getvalue())
    return buffer.getvalue()


def _read_verified(base: Path, provenance: TextEmbeddingProvenance) -> dict[str, bytes]:
    """The bytes of the three files, each checked against the registered digest (the bytes that are used)."""
    from mlops_factory.canonical import digest_bytes

    out: dict[str, bytes] = {}
    for f in provenance.files:
        try:
            content = (base / f.name).read_bytes()
        except OSError:
            raise _refused("encoder_changed") from None
        if len(content) != f.size or digest_bytes(content) != f.sha256:
            raise _refused("encoder_changed")  # changed between the verification and this read
        out[f.name] = content
    return out


def check_texts(values: Sequence[object]) -> list[str | None]:
    """The texts of the column as the plugin takes them (`None` for a missing cell), within the bounds.
    A cell that is not text is refused (`text_not_text`); nothing is truncated."""
    import pandas as pd

    if len(values) > MAX_ROWS:
        raise _refused("text_too_many_rows")
    texts: list[str | None] = []
    for cell in values:
        if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
            texts.append(None)
        elif isinstance(cell, str):
            if len(cell) > MAX_TEXT_CHARS:
                raise _refused("text_too_long")
            texts.append(cell)
        else:
            raise _refused("text_not_text")
    return texts


def _host_input_limit() -> int:
    """The host's limit on the bytes of all input files of one call (read when asked, never copied)."""
    from mlops_factory.plugins import host

    return int(host.MAX_INPUT_BYTES)


_JSON_FRAME = len(b'{"texts": []}')
MIN_TEXT_BUDGET = (
    64 * 1024
)  # what must be left for texts after the encoder's files, or the encoder is too large


def _piece(text: str | None) -> bytes:
    """One text as a JSON value in UTF-8 (a text that UTF-8 cannot carry, a lone surrogate, in the escaped
    ASCII form: the plugin reads it as the same text)."""
    try:
        return json.dumps(text, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(text, ensure_ascii=True).encode("ascii")


def chunk_texts(texts: Sequence[str | None], budget: int) -> list[tuple[int, bytes]]:
    """(the number of texts, the `texts.json` contents) of each call: consecutive texts, at most `CHUNK_ROWS`
    each and at most `budget` bytes each (UTF-8 JSON, so non-ASCII characters are not inflated by escapes).

    The cut is by the encoded bytes, so a call never exceeds the host's input limit. A text that alone does
    not fit is `text_input_too_large` (it cannot happen within `MAX_TEXT_CHARS` unless the budget is tiny)."""
    out: list[tuple[int, bytes]] = []
    pieces: list[bytes] = []
    size = _JSON_FRAME

    def flush() -> None:
        nonlocal pieces, size
        if pieces:
            out.append((len(pieces), b'{"texts": [' + b", ".join(pieces) + b"]}"))
        pieces, size = [], _JSON_FRAME

    for text in texts:
        piece = _piece(text)
        if _JSON_FRAME + len(piece) > budget:
            raise _refused("text_input_too_large")
        if pieces and (len(pieces) >= CHUNK_ROWS or size + len(piece) + 2 > budget):
            flush()
        pieces.append(piece)
        size += len(piece) + 2
    flush()
    return out


def _plugin_call(
    prepared: PreparedEncoder,
    inputs: dict[str, Path],
    work: Path,
    label: str,
    timeout_s: float,
) -> dict[str, bytes]:
    from mlops_factory.plugins import PluginFailed, PluginRefused

    run_dir = work / label
    try:
        run = prepared.host.run(prepared.admitted, inputs, work_dir=run_dir, stage="dev", timeout_s=timeout_s)
    except BaseException as exc:
        for sub in ("in", "out", "plugin", "home", "tmp"):  # the copy of the texts goes; the log stays
            shutil.rmtree(run_dir / sub, ignore_errors=True)
        if isinstance(exc, PluginRefused):
            if exc.code == "input_refused":
                # the host's input rules: a call that is over the host's byte limit has its own reason
                over = (
                    sum(path.stat().st_size for path in inputs.values() if path.is_file())
                    > _host_input_limit()
                )
                raise _refused("text_input_too_large" if over else "plugin_input_refused") from None
            raise _refused("plugin_refused") from None
        if isinstance(exc, PluginFailed):
            raise QuickError(Reason.internal_error, step="intake", why=f"plugin_failed_{exc.code}") from None
        raise
    shutil.rmtree(run_dir, ignore_errors=True)
    return {o.name: o.content for o in run.outputs}


def _decode_outputs(outputs: dict[str, bytes], n_texts: int, n_missing: int) -> tuple[np.ndarray, int]:
    """(the embeddings, the longest token count) of a plugin call, or a refusal; checked, never trusted."""
    import io

    import numpy as np

    def broken() -> QuickError:
        return QuickError(Reason.internal_error, step="intake", why="plugin_outputs")

    raw = outputs.get("result.json")
    try:
        doc = json.loads(raw.decode("utf-8")) if raw is not None else None
    except (UnicodeDecodeError, ValueError):
        raise broken() from None
    if not isinstance(doc, dict):
        raise broken()
    if doc.get("status") == "refused":
        code = doc.get("code")
        if set(outputs) != {"result.json"} or not isinstance(code, str) or code not in PLUGIN_REFUSALS:
            raise broken()
        raise _refused(PLUGIN_REFUSALS[code])
    dim, longest = doc.get("dim"), doc.get("max_tokens")
    if (
        set(outputs) != {"result.json", "embeddings.npz"}
        or set(doc) != {"status", "n_texts", "dim", "n_missing", "max_tokens"}
        or doc["status"] != "ok"
        or doc["n_texts"] != n_texts
        or doc["n_missing"] != n_missing
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in (dim, longest))
        or not 1 <= dim <= MAX_DIM
        or not 2 <= longest <= MAX_TOKENS_FIELD
    ):
        raise broken()
    try:
        with np.load(io.BytesIO(outputs["embeddings.npz"]), allow_pickle=False) as archive:
            if archive.files != ["embeddings"]:
                raise broken()
            array = np.asarray(archive["embeddings"])
    except QuickError:
        raise
    except Exception:  # noqa: BLE001 - the library text may echo content
        raise broken() from None
    if array.dtype != np.float32 or array.shape != (n_texts, dim) or not np.isfinite(array).all():
        raise broken()
    return array, int(longest)


def embed(
    prepared: PreparedEncoder,
    texts: Sequence[str | None],
    *,
    work: Path,
    threads: int,
    seconds_left: Callable[[], float],
    before_call: Callable[[], None] | None = None,
) -> tuple[np.ndarray, EmbeddingCounts]:
    """The embeddings of `texts` (float32, one row each, in order) and their counts.

    The three files are read and checked against their registered digests once; each call of the plugin
    gets at most `CHUNK_ROWS` texts, and fewer when their UTF-8 JSON would not fit the host's input limit
    next to the encoder's files (`chunk_texts`). The staged copies of the texts are removed after every call,
    also on a failure (not after a kill: `sweep_stale_texts` removes those at the next start).
    `seconds_left()` bounds a call by the run's own time; `before_call()` is the kill switch."""
    import numpy as np

    files = _read_verified(prepared.base, prepared.provenance)
    work.mkdir(parents=True, exist_ok=True)
    staged = work / "inputs"
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir(mode=0o700)
    try:
        static = {
            "config.json": json.dumps({"op": "embed", "threads": max(1, int(threads))}).encode("utf-8"),
            "model.npz": _npz({"blob": np.frombuffer(files["model.safetensors"], dtype=np.uint8)}),
            "model_config.json": files["config.json"],
            "tokenizer.json": files["tokenizer.json"],
        }
        for name, content in static.items():
            (staged / name).write_bytes(content)
        budget = _host_input_limit() - sum(path.stat().st_size for path in staged.iterdir())
        if budget < MIN_TEXT_BUDGET:
            raise _refused("encoder_too_large")  # the encoder's files leave no room for texts
        documents = chunk_texts(texts, budget)
        parts: list[np.ndarray] = []
        dim: int | None = None
        longest = calls = start = 0
        for n_chunk, document in documents:
            if before_call is not None:
                before_call()
            chunk = list(texts[start : start + n_chunk])
            start += n_chunk
            (staged / "texts.json").write_bytes(document)
            inputs = {name: staged / name for name in (*static, "texts.json")}
            timeout = min(PLUGIN_TIMEOUT_S, max(10.0, seconds_left()))
            try:
                outputs = _plugin_call(prepared, inputs, work, f"{calls:03d}-embed", timeout)
            finally:
                (staged / "texts.json").unlink(missing_ok=True)
            array, seen = _decode_outputs(outputs, len(chunk), sum(1 for t in chunk if t is None))
            if dim is not None and array.shape[1] != dim:
                raise QuickError(Reason.internal_error, step="intake", why="plugin_outputs")
            dim = int(array.shape[1])
            longest = max(longest, seen)
            calls += 1
            parts.append(array)
        embeddings = np.concatenate(parts, axis=0)
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    assert dim is not None
    counts = EmbeddingCounts(
        n_texts=len(texts),
        n_missing=sum(1 for t in texts if t is None),
        dim=dim,
        max_tokens=longest,
        n_calls=calls,
    )
    return embeddings, counts


def _declared_width(prepared: PreparedEncoder) -> int | None:
    """`hidden_size` of the encoder's `config.json` (read and checked against its registered digest), or None
    when it is not a plausible width (the plugin refuses such a config with its own code)."""
    from mlops_factory.canonical import digest_bytes

    registered = next(f for f in prepared.provenance.files if f.name == "config.json")
    try:
        content = (prepared.base / "config.json").read_bytes()
    except OSError:
        raise _refused("encoder_changed") from None
    if len(content) != registered.size or digest_bytes(content) != registered.sha256:
        raise _refused("encoder_changed")
    try:
        width = json.loads(content.decode("utf-8")).get("hidden_size")
    except (UnicodeDecodeError, ValueError, AttributeError):
        return None
    if isinstance(width, int) and not isinstance(width, bool) and 1 <= width <= MAX_DIM:
        return width
    return None


# ------------------------------------------------------------------ leftovers of a killed process

WORK_DIR = ("work", "text_embed")


def sweep_stale_texts(quick_root: Path) -> list[str]:
    """Remove `<run>/work/text_embed` of every quick run below `quick_root`; the run ids that had one.

    The staged texts are removed in a `finally`, which a killed process (SIGKILL, out of memory, power loss)
    never reaches, so they can outlive the run. The caller holds the exclusive training lease (no run is
    executing) and calls this at every start and resume, before reading any data, whether or not the new
    run has a text column. A leftover that cannot be removed is `internal_error` `text_work_not_removed`
    (the sentences must not stay; the run does not start). Nothing is read: only removed."""
    swept: list[str] = []
    if not quick_root.is_dir():
        return swept
    for run_dir in sorted(quick_root.iterdir()):
        target = run_dir.joinpath(*WORK_DIR)
        if not (target.exists() or target.is_symlink()):
            continue
        if target.is_symlink() or not target.is_dir():
            target.unlink(missing_ok=True)
        else:
            shutil.rmtree(target, ignore_errors=True)
        if target.exists() or target.is_symlink():
            raise QuickError(Reason.internal_error, step="intake", why="text_work_not_removed")
        with contextlib.suppress(OSError):
            target.parent.rmdir()  # `work/`, when nothing else of the run is in it
        swept.append(run_dir.name)
    return swept


def embedded_column_names(dim: int) -> list[str]:
    return [f"{EMBED_COLUMN_PREFIX}{k:04d}" for k in range(dim)]


def apply(
    frame: pd.DataFrame,
    column: str,
    prepared: PreparedEncoder,
    *,
    limits: Limits,
    work: Path,
    seconds_left: Callable[[], float],
    before_call: Callable[[], None] | None = None,
) -> tuple[pd.DataFrame, EmbeddingCounts]:
    """The frame with `column` replaced, at its position, by the embedding columns (and the counts).

    Refused before the plugin runs: the column is not in the frame, it holds a cell that is not text, the
    bounds (rows, characters), a name collision with an embedding column, or the intake memory rule for the
    wider table (checked with the encoder's `hidden_size` from its verified `config.json`, which is the
    embedding width; the width the plugin reports is checked again). The token bound and the supported
    architecture are the plugin's: they are refused by the call that meets them (see the module docstring).
    The other columns are untouched."""
    import pandas as pd

    if column not in frame.columns:
        raise QuickError(Reason.column_not_found, option="text_column")
    others = [str(c) for c in frame.columns if c != column]
    if any(name.startswith(EMBED_COLUMN_PREFIX) for name in others):
        # a column of the file has the name of an embedding column (or could have, whatever the width)
        raise _refused("encoder_column_name")
    texts = check_texts(frame[column].tolist())
    position = list(frame.columns).index(column)
    declared = _declared_width(prepared)
    if declared is not None:
        limits.check_intake_memory(len(frame), frame.shape[1] - 1 + declared)  # before any call
    embeddings, counts = embed(
        prepared,
        texts,
        work=work,
        threads=limits.cpu_threads,
        seconds_left=seconds_left,
        before_call=before_call,
    )
    names = embedded_column_names(counts.dim)
    limits.check_intake_memory(len(frame), frame.shape[1] - 1 + counts.dim)
    block = pd.DataFrame(embeddings, columns=names, index=frame.index)
    out = pd.concat([frame.iloc[:, :position], block, frame.iloc[:, position + 1 :]], axis=1)
    return out, counts


__all__ = [
    "EMBED_COLUMN_PREFIX",
    "PLUGIN_REFUSALS",
    "REQUIRED_FILES",
    "TEXT_PLUGIN_ID",
    "TEXT_PLUGIN_ROOT",
    "EmbeddingCounts",
    "PreparedEncoder",
    "TextEmbeddingProvenance",
    "apply",
    "audit_detail",
    "check_texts",
    "embed",
    "embedded_column_names",
    "prepare",
    "sweep_stale_texts",
]
