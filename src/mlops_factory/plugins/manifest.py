"""The plugin manifest and the distribution digest (design 19 §4, ADR-0079, P09).

A plugin is a directory (its *root*) holding one manifest file, `factory-plugin.toml` or
`factory-plugin.json`, and the plugin's files. The manifest is data only: it is read as TOML or JSON, never
imported, and validated strictly (unknown fields, wrong types and out-of-range values are refused).

Distribution digest (`factory.plugin-distribution/v1`), defined precisely:

    digest_json({
        "schema_version": "factory.plugin-distribution/v1",
        "manifest": <the validated manifest without `distribution_digest`, as JSON>,
        "files": [
            {"path": <posix path relative to the root>, "sha256": "sha256:<hex>", "size": <bytes>},
            ...
        ],
    })

with `digest_json` the canonical JSON SHA-256 of `mlops_factory.canonical` (ADR-0004) and `files` every
regular file under the root except the manifest file, sorted by path. Covering the manifest's other fields
makes a changed entry, network flag, format list or environment a different distribution; leaving out its
own `distribution_digest` field avoids a circular digest. The field `environment` (V06) is part of the
manifest JSON only when it is not the default `stdlib`: a manifest that does not name it, or names
`stdlib`, has the digest it had before the field existed, and switching a plugin to `project` is a new
distribution that the human allow-list must approve again.

`environment` says what the host puts on the plugin process's import path (design 19 §4, ADR-0083):

- `stdlib` (the default): the standard library only (`python -I -S -B`: no site directory).
- `project`: also the packages of the factory's own locked environment (the site-packages directory of the
  host's virtual environment, resolved by the host from its own interpreter, never from the manifest or
  the environment). The child still runs with `-I -S -B`, so no `.pth` file of that directory runs
  automatically: the factory's own package (installed through a `.pth` file) is not on the path by default.

Both are the DEFAULT path, not an enforced limit: the child is a process of the same user without a sandbox,
and a plugin that runs `site` itself (`site.main()`, `site.addsitedir(...)`) can import whatever the user's
interpreter can, the factory's package included. The control is the person's approval of the reviewed code
on the allow-list (pinned by the digest, which covers `environment`).

A symlink, a non-regular file, too many files or too many bytes make the distribution invalid (refused, not
skipped), and so do a `.pth` file (code that a Python start-up would run from a site directory) and two
names that are equal under NFC + casefold (one would overwrite the other on a case-insensitive file system,
so the digested bytes would not be the ones that run).
"""

from __future__ import annotations

import json
import os
import stat
import tomllib
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from mlops_factory.canonical import CanonicalError, digest_bytes, digest_json, loads_strict
from mlops_factory.plugins.errors import PluginRefused

MANIFEST_SCHEMA = "factory.plugin-manifest/v1"
DISTRIBUTION_SCHEMA = "factory.plugin-distribution/v1"
MANIFEST_NAMES: tuple[str, ...] = ("factory-plugin.toml", "factory-plugin.json")
MAX_MANIFEST_BYTES = 64 * 1024
MAX_DISTRIBUTION_FILES = 256
MAX_DISTRIBUTION_BYTES = 16 * 1024 * 1024
# the plugin API this host speaks (the manifest's `api_version` must be one of these)
SUPPORTED_API_VERSIONS: frozenset[int] = frozenset({1})

# design 19 §4: the kinds of plugin (the ports a plugin may stand behind or the case it adds)
PluginKind = Literal["backend", "case", "storage", "compute", "agent"]
PLUGIN_KINDS: tuple[str, ...] = ("backend", "case", "storage", "compute", "agent")
# design 19 §4: exchange by files only, in these formats
ExchangeFormat = Literal["json", "parquet", "npz"]
EXCHANGE_FORMATS: tuple[str, ...] = ("json", "parquet", "npz")
FORMAT_SUFFIX: dict[str, str] = {"json": ".json", "parquet": ".parquet", "npz": ".npz"}
# what a plugin's process can import (see the module text); `stdlib` is the default
PluginEnvironment = Literal["stdlib", "project"]
PLUGIN_ENVIRONMENTS: tuple[str, ...] = ("stdlib", "project")
DEFAULT_ENVIRONMENT = "stdlib"
# names that ask for code-carrying serialisation; refused by name before validation (a clearer reason)
FORBIDDEN_FORMAT_WORDS: tuple[str, ...] = ("pickle", "pkl", "joblib", "dill", "cloudpickle", "marshal")
# environment variables a plugin may ask the host to pass through (values are the parent's, if set);
# nothing that can carry a secret or redirect Python (PYTHON*, *_KEY, *_TOKEN, HOME of the user)
PLUGIN_ENV_ALLOWED: frozenset[str] = frozenset(
    {"PATH", "LANG", "LC_ALL", "TZ", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"}
)

PluginId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{1,62}[a-z0-9]$")]
Version = Annotated[
    str, StringConstraints(pattern=r"^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})$")
]
Problem = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
# a relative posix path of a `.py` file inside the plugin root (checked again for `..` below)
EntryPath = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_./-]{0,199}\.py$")]


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class IsolationRequirements(_Strict):
    """What the plugin needs from its separate process; the host enforces each value as a limit."""

    process: Literal["separate"]
    max_seconds: int = Field(ge=1, le=3600)
    max_output_bytes: int = Field(ge=1, le=256 * 1024 * 1024)
    env: tuple[EnvName, ...] = Field(default=(), max_length=16)


class ManifestBody(_Strict):
    """Every manifest field but the distribution digest (the part the digest covers)."""

    schema_version: Literal["factory.plugin-manifest/v1"]
    id: PluginId
    version: Version
    api_version: int = Field(ge=1, le=1000)
    kind: PluginKind
    problems: tuple[Problem, ...] = Field(min_length=1, max_length=16)
    formats: tuple[ExchangeFormat, ...] = Field(min_length=1, max_length=3)
    device: Literal["cpu", "mps"]
    network: bool
    deterministic: bool
    isolation: IsolationRequirements
    entry: EntryPath
    environment: PluginEnvironment = "stdlib"


def body_json(body: ManifestBody) -> dict[str, Any]:
    """The JSON of a manifest body that the distribution digest covers: without `distribution_digest`, and
    without `environment` when it is the default (see the module text)."""
    data = body.model_dump(mode="json")
    data.pop("distribution_digest", None)
    if data.get("environment") == DEFAULT_ENVIRONMENT:
        data.pop("environment")
    return data


class PluginManifest(ManifestBody):
    """The manifest as written in the plugin's manifest file."""

    distribution_digest: Digest

    def body(self) -> dict[str, Any]:
        return body_json(self)


@dataclass(frozen=True)
class Distribution:
    """The bytes of a plugin's files as read once (the host stages exactly these bytes)."""

    root: Path
    manifest_name: str
    files: tuple[tuple[str, bytes], ...]  # (relative posix path, content), sorted by path

    def listing(self) -> list[dict[str, Any]]:
        return [{"path": p, "sha256": digest_bytes(b), "size": len(b)} for p, b in self.files]


def manifest_path(root: Path) -> Path:
    """The one manifest file of a plugin root (refused when there is none or more than one)."""
    present = [root / name for name in MANIFEST_NAMES if os.path.lexists(root / name)]
    if not present:
        raise PluginRefused("manifest_missing", f"no {' or '.join(MANIFEST_NAMES)} in the plugin root")
    if len(present) > 1:
        raise PluginRefused("manifest_invalid", "more than one manifest file in the plugin root")
    return present[0]


def _read_limited(path: Path, limit: int, code_too_large: Literal["manifest_too_large"]) -> bytes:
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode):
        raise PluginRefused("manifest_invalid", f"{path.name} is not a regular file (symlinks are refused)")
    if info.st_size > limit:
        raise PluginRefused(code_too_large, f"{path.name} has {info.st_size} bytes (limit {limit})")
    with path.open("rb") as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise PluginRefused(code_too_large, f"{path.name} is larger than {limit} bytes")
    return data


def read_raw_manifest(root: Path) -> tuple[str, dict[str, Any]]:
    """Parse the manifest file as data (TOML or JSON) without validating it; returns (file name, table)."""
    path = manifest_path(root)
    data = _read_limited(path, MAX_MANIFEST_BYTES, "manifest_too_large")
    try:
        text = data.decode("utf-8")
        raw = tomllib.loads(text) if path.suffix == ".toml" else loads_strict(text)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError, CanonicalError, ValueError, RecursionError) as exc:
        # RecursionError: deeply nested arrays or tables (the parsers are recursive)
        raise PluginRefused("manifest_invalid", f"{path.name} does not parse: {type(exc).__name__}") from exc
    if not isinstance(raw, dict):
        raise PluginRefused("manifest_invalid", f"{path.name} is not a table/object")
    return path.name, raw


def _refuse_forbidden_formats(raw: dict[str, Any]) -> None:
    formats = raw.get("formats")
    if isinstance(formats, list):
        for value in formats:
            if isinstance(value, str) and any(w in value.lower() for w in FORBIDDEN_FORMAT_WORDS):
                raise PluginRefused(
                    "forbidden_format",
                    f"format {value!r} carries code (only {', '.join(EXCHANGE_FORMATS)} are exchanged)",
                )


def _validate(model: type[ManifestBody], raw: dict[str, Any], name: str) -> Any:
    try:
        # JSON-mode validation keeps `strict` meaningful for TOML too (arrays for tuples, no coercion);
        # a TOML date or time is not JSON and is refused here
        text = json.dumps(raw, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise PluginRefused("manifest_invalid", f"{name} holds a value that is not JSON data") from exc
    try:
        return model.model_validate_json(text)
    except (ValidationError, RecursionError) as exc:
        if isinstance(exc, RecursionError):
            raise PluginRefused("manifest_invalid", f"{name} is nested too deeply") from exc
        fields = sorted({".".join(str(p) for p in err["loc"]) or "<root>" for err in exc.errors()})
        raise PluginRefused("manifest_invalid", f"{name}: invalid fields {fields}") from exc


def _check_entry(entry: str) -> None:
    parts = PurePosixPath(entry).parts
    if PurePosixPath(entry).is_absolute() or any(p in ("", ".", "..") for p in parts) or "//" in entry:
        raise PluginRefused("entry_invalid", "entry must be a relative path inside the plugin root")


def parse_manifest(root: Path) -> PluginManifest:
    """Read and validate the manifest of a plugin root. Nothing of the plugin is imported or executed."""
    name, raw = read_raw_manifest(root)
    _refuse_forbidden_formats(raw)
    manifest: PluginManifest = _validate(PluginManifest, raw, name)
    _check_entry(manifest.entry)
    return manifest


def name_key(name: str) -> str:
    """The key under which two names are the same file on a case- or normalisation-insensitive volume."""
    return unicodedata.normalize("NFC", name).casefold()


def colliding_names(names: list[str]) -> list[str]:
    """Names that share a `name_key` with an earlier name (sorted)."""
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        key = name_key(name)
        if key in seen:
            out.append(name)
        seen.add(key)
    return sorted(out)


def check_relative_path(rel: str) -> PurePosixPath:
    """A relative posix path with no empty, `.` or `..` part (refused otherwise)."""
    path = PurePosixPath(rel)
    if not rel or path.is_absolute() or "\\" in rel or any(p in ("", ".", "..") for p in rel.split("/")):
        raise PluginRefused("distribution_invalid", "a distribution path leaves the plugin root")
    return path


def read_regular_file(path: Path, limit: int) -> bytes | None:
    """The bytes of a regular file opened without following a link (None: not a regular file);
    PluginRefused when it holds more than `limit` bytes."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        return None
    with os.fdopen(fd, "rb") as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise PluginRefused("distribution_invalid", f"{path.name} is larger than {limit} bytes")
    return data


def read_distribution(root: Path, manifest_name: str) -> Distribution:
    """Read every file of the plugin root once (except the manifest), refusing links and oversize."""
    root_info = os.lstat(root)
    if not stat.S_ISDIR(root_info.st_mode):
        raise PluginRefused(
            "distribution_invalid", "the plugin root is not a directory (symlinks are refused)"
        )
    files: list[tuple[str, bytes]] = []
    total = 0
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(current)
        for d in dirnames:
            if not stat.S_ISDIR(os.lstat(here / d).st_mode):
                raise PluginRefused("distribution_invalid", "the distribution contains a symlink")
        for f in filenames:
            path = here / f
            rel = path.relative_to(root).as_posix()
            if rel == manifest_name:
                continue
            if f.endswith(".pth"):
                raise PluginRefused(
                    "distribution_invalid", f"{rel}: a .pth file runs code at Python start-up"
                )
            if len(files) >= MAX_DISTRIBUTION_FILES:
                raise PluginRefused("distribution_invalid", "the distribution has too many files")
            content = read_regular_file(path, MAX_DISTRIBUTION_BYTES - total)
            if content is None:
                raise PluginRefused(
                    "distribution_invalid", f"{rel} is not a regular file (symlinks are refused)"
                )
            total += len(content)
            files.append((rel, content))
    files.sort(key=lambda item: item[0])
    collisions = colliding_names([p for p, _ in files] + [manifest_name])
    if collisions:
        raise PluginRefused("distribution_invalid", f"names equal under NFC + casefold: {collisions}")
    return Distribution(root=root, manifest_name=manifest_name, files=tuple(files))


def distribution_digest(body: dict[str, Any], distribution: Distribution) -> str:
    """The digest of the module docstring, over a manifest body and the files read once."""
    return digest_json(
        {"schema_version": DISTRIBUTION_SCHEMA, "manifest": body, "files": distribution.listing()}
    )


def digest_plugin_root(root: Path) -> str:
    """Compute the distribution digest of a plugin root from its files and manifest (ignoring the
    manifest's own `distribution_digest`, which may be absent). For the human who writes the manifest and
    the allow-list entry; nothing of the plugin is executed."""
    name, raw = read_raw_manifest(root)
    raw.pop("distribution_digest", None)
    _refuse_forbidden_formats(raw)
    body: ManifestBody = _validate(ManifestBody, raw, name)
    _check_entry(body.entry)
    return distribution_digest(body_json(body), read_distribution(root, name))
