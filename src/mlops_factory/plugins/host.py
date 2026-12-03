"""The plugin host: admission against the allow-list and execution in a separate process (design 19 §4,
ADR-0079, P09).

Admission (`PluginHost.admit`) reads data only, in this order, and refuses at the first failed rule:
manifest present, small, parseable and strictly valid (no code-carrying format) -> the expected id ->
supported API version -> no network -> only allowed environment variables -> the id is on the human-held
allow-list -> the manifest's digest equals the listed one -> the digest of the files read now equals the
listed one -> the entry file is part of the distribution. Nothing of the plugin is imported or executed
before all of them pass.

Execution (`PluginHost.run`) does not trust the `AdmittedPlugin` it is given: it validates the manifest
again, recomputes the digest of the bytes it is about to stage and compares it with the allow-list. It then
writes exactly those bytes into a fresh working directory and runs the entry file with `python -I -S -B`
(isolated: no PYTHON* variables, no user site, no script directory on `sys.path`; `-S`: no `site`, so no
site-packages and no `.pth` file runs; no bytecode written) in its own session, with an environment built
from an allow-list (the parent's environment is not inherited), stdin closed, a time limit (the
manifest's, or less), a size limit per written file (RLIMIT_FSIZE), a limit on the bytes and files under
the working directory (polled), and the working directory as cwd. A plugin therefore runs on the standard
library only until a per-plugin environment exists (M16). When the run ends for any reason, every process
of it that can be found is killed (`processes.ProcessWatch`); only then are the outputs read, once, without
following links, and checked and returned as bytes (no path into the working directory is returned, so a
process that escaped cannot change what was checked). Inputs and outputs are files only: JSON, Parquet or
npz, with size limits; any other output (a `.pkl`, a directory, a symlink, an object array, a compression
bomb) refuses the whole run. The host never unpickles, never decodes array data, never imports a module
named by a plugin or by data. Until M17 a plugin runs for development only (quick), never for acceptance:
`run` takes the stage as a required keyword and refuses any but `dev`.
"""

from __future__ import annotations

import io
import math
import os
import re
import resource
import stat
import subprocess
import sys
import time
import uuid
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from mlops_factory.canonical import CanonicalError, digest_bytes, loads_strict
from mlops_factory.plugins.allowlist import AllowList
from mlops_factory.plugins.discovery import DiscoveredPlugin
from mlops_factory.plugins.errors import PluginFailed, PluginRefused
from mlops_factory.plugins.manifest import (
    FORMAT_SUFFIX,
    PLUGIN_ENV_ALLOWED,
    SUPPORTED_API_VERSIONS,
    Distribution,
    PluginManifest,
    check_relative_path,
    colliding_names,
    distribution_digest,
    manifest_path,
    parse_manifest,
    read_distribution,
)
from mlops_factory.plugins.processes import MARKER_KEY, ProcessWatch

# the stages a plugin may serve until M17 (design 19 §4): development only, never acceptance
PLUGIN_STAGES: tuple[str, ...] = ("dev",)
# variables the host sets itself in the plugin's environment (never taken from the parent)
HOST_SET_ENV: tuple[str, ...] = ("HOME", "TMPDIR", "LC_CTYPE", "FACTORY_PLUGIN_API", MARKER_KEY)
# every key that can appear in a plugin's environment
ENV_ALLOW_LIST: frozenset[str] = frozenset(HOST_SET_ENV) | PLUGIN_ENV_ALLOWED
# added by macOS itself to every new process (a text-encoding hint, not a secret); the host does not pass
# it and cannot withhold it, so a check of the plugin's environment allows it besides ENV_ALLOW_LIST
PLATFORM_ENV: frozenset[str] = frozenset({"__CF_USER_TEXT_ENCODING"})
PYTHON_FLAGS: tuple[str, ...] = ("-I", "-S", "-B")
MAX_INPUT_FILES = 64
MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_OUTPUT_FILES = 64
# per written file of the plugin (RLIMIT_FSIZE): at least this, else the manifest's max_output_bytes
MIN_FILE_SIZE_LIMIT = 1024 * 1024
# bytes and files the plugin may add to its working directory beyond its inputs, code and outputs
WORK_SCRATCH_BYTES = 16 * 1024 * 1024
MAX_WORK_FILES = 4096
POLL_S = 0.02
DISK_POLL_S = 0.1
# decoded size / stored size above which an npz or Parquet output is treated as a compression bomb
MAX_EXPANSION = 1000
MAX_NPZ_MEMBERS = 256
MAX_NPY_HEADER_READ = 64 * 1024
MAX_PARQUET_COLUMNS = 4096
MAX_PARQUET_ROW_GROUPS = 10_000
MAX_PARQUET_ROWS = 100_000_000
_FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")
_SUFFIX_FORMAT = {suffix: fmt for fmt, suffix in FORMAT_SUFFIX.items()}


@dataclass(frozen=True)
class AdmittedPlugin:
    """A plugin that passed admission; `distribution` holds the bytes that were digested. `run` checks it
    again, so a changed copy (`dataclasses.replace`) is refused."""

    manifest: PluginManifest
    distribution: Distribution
    digest: str


@dataclass(frozen=True)
class PluginOutput:
    """An accepted output: its bytes as read once and checked (never a path the plugin could change)."""

    name: str
    format: str
    size: int
    digest: str
    content: bytes = field(repr=False)


@dataclass(frozen=True)
class PluginRun:
    plugin_id: str
    version: str
    distribution_digest: str
    pid: int  # the plugin process (never the host's)
    exit_code: int
    duration_s: float
    outputs: tuple[PluginOutput, ...]
    stderr_bytes: int  # the plugin's stderr stays in the working directory; only its size is reported
    killed_processes: int  # processes of the run still alive at its end (killed by the host)


def _format_of(name: str) -> str | None:
    return _SUFFIX_FORMAT.get(PurePosixPath(name).suffix)


def _check_rules(manifest: PluginManifest) -> None:
    if manifest.api_version not in SUPPORTED_API_VERSIONS:
        raise PluginRefused("api_version_unsupported", f"plugin API {manifest.api_version} is not supported")
    if manifest.network:
        raise PluginRefused("network_required", "plugins run without network access (design 19 §4)")
    extra_env = sorted(set(manifest.isolation.env) - PLUGIN_ENV_ALLOWED)
    if extra_env:
        raise PluginRefused("env_not_allowed", f"environment variables not on the allow-list: {extra_env}")


def _file_size_limit(manifest: PluginManifest) -> int:
    return max(manifest.isolation.max_output_bytes, MIN_FILE_SIZE_LIMIT)


def _child_limits(fsize: int) -> Callable[[], None]:
    """Applied in the child before exec: a size limit per written file, no core dump."""

    def apply() -> None:
        _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        limit = fsize if hard == resource.RLIM_INFINITY else min(fsize, hard)
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


def _work_usage(work_dir: Path, byte_limit: int) -> tuple[int, int]:
    """(bytes, files) under the working directory, without following links; stops past the limits."""
    total = files = 0
    stack = [str(work_dir)]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for entry in entries:
                files += 1
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                total += info.st_size
                if stat.S_ISDIR(info.st_mode):
                    stack.append(entry.path)
                if total > byte_limit or files > MAX_WORK_FILES:
                    return total, files
    return total, files


class PluginHost:
    """Admits plugins against a human-held allow-list and runs them in a separate process."""

    def __init__(self, allow_list: AllowList, *, python: str | None = None) -> None:
        self._allow = allow_list
        self._python = python or sys.executable

    # ------------------------------------------------------------------ admission (data only)

    def admit(self, root: Path, *, expected_id: str | None = None) -> AdmittedPlugin:
        manifest = parse_manifest(root)
        if expected_id is not None and manifest.id != expected_id:
            raise PluginRefused("id_mismatch", "the manifest id differs from the entry point name")
        _check_rules(manifest)
        entry = self._allow.entry(manifest.id)
        if entry is None:
            raise PluginRefused("not_allowed", f"plugin {manifest.id!r} is not on the allow-list")
        if manifest.distribution_digest != entry.distribution_digest:
            raise PluginRefused("digest_mismatch", "the manifest's distribution digest is not the listed one")
        dist = read_distribution(root, manifest_path(root).name)
        actual = distribution_digest(manifest.body(), dist)
        if actual != entry.distribution_digest:
            raise PluginRefused("digest_mismatch", "the plugin's files do not have the listed digest")
        if manifest.entry not in {p for p, _ in dist.files}:
            raise PluginRefused("entry_invalid", "the entry file is not part of the distribution")
        return AdmittedPlugin(manifest=manifest, distribution=dist, digest=actual)

    def admit_discovered(self, found: DiscoveredPlugin) -> AdmittedPlugin:
        if found.root is None:
            raise PluginRefused("distribution_invalid", found.problem or "the entry point names no directory")
        return self.admit(found.root, expected_id=found.name)

    def _verify(self, plugin: AdmittedPlugin) -> PluginManifest:
        """Check an AdmittedPlugin again from its own bytes (it may have been built or replaced by anyone)."""
        try:
            manifest = PluginManifest.model_validate_json(plugin.manifest.model_dump_json())
        except ValueError as exc:
            raise PluginRefused("manifest_invalid", "the admitted manifest does not validate") from exc
        _check_rules(manifest)
        entry = self._allow.entry(manifest.id)
        if entry is None:
            raise PluginRefused("not_allowed", f"plugin {manifest.id!r} is not on the allow-list")
        paths = [rel for rel, _ in plugin.distribution.files]
        for rel in paths:
            check_relative_path(rel)
        if len(set(paths)) != len(paths) or colliding_names(paths):
            raise PluginRefused("distribution_invalid", "the distribution names a file twice")
        actual = distribution_digest(manifest.body(), plugin.distribution)
        if not (actual == entry.distribution_digest == plugin.digest == manifest.distribution_digest):
            raise PluginRefused("digest_mismatch", "the staged bytes do not have the listed digest")
        if manifest.entry not in paths:
            raise PluginRefused("entry_invalid", "the entry file is not part of the distribution")
        return manifest

    # ------------------------------------------------------------------ execution (separate process)

    def run(
        self,
        plugin: AdmittedPlugin,
        inputs: Mapping[str, Path],
        *,
        work_dir: Path,
        stage: str,
        timeout_s: float | None = None,
    ) -> PluginRun:
        if stage not in PLUGIN_STAGES:
            raise PluginRefused("stage_not_allowed", f"plugins serve {PLUGIN_STAGES} only until M17")
        manifest = self._verify(plugin)
        layout = self._prepare(work_dir)
        input_bytes = self._copy_inputs(inputs, layout["in"], manifest)
        self._stage(plugin.distribution, layout["plugin"])
        limit = float(manifest.isolation.max_seconds)
        if timeout_s is not None:
            limit = min(limit, timeout_s)
        fsize = _file_size_limit(manifest)
        code_bytes = sum(len(b) for _, b in plugin.distribution.files)
        work_budget = input_bytes + code_bytes + 2 * manifest.isolation.max_output_bytes + fsize
        work_budget += WORK_SCRATCH_BYTES
        command = [
            self._python,
            *PYTHON_FLAGS,
            str(layout["plugin"] / manifest.entry),
            "--input-dir",
            str(layout["in"]),
            "--output-dir",
            str(layout["out"]),
        ]
        marker = uuid.uuid4().hex
        env = self._environment(manifest, layout, marker)
        # the output directory is held open from now on: a plugin that swaps `out` for a link cannot
        # make the host read another directory
        out_fd = os.open(layout["out"], os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            code, watch, duration = self._execute(command, work_dir, env, fsize, limit, work_budget, marker)
            if code != 0:
                raise PluginFailed("exit_nonzero", f"the plugin exited with code {code}")
            outputs = self._accept_outputs(out_fd, manifest)
        finally:
            os.close(out_fd)
        stderr = work_dir / "stderr.log"
        return PluginRun(
            plugin_id=manifest.id,
            version=manifest.version,
            distribution_digest=plugin.digest,
            pid=watch.leader,
            exit_code=code,
            duration_s=duration,
            outputs=outputs,
            stderr_bytes=stderr.lstat().st_size if stderr.exists() else 0,
            killed_processes=watch.killed,
        )

    def _execute(
        self,
        command: list[str],
        work_dir: Path,
        env: dict[str, str],
        fsize: int,
        limit: float,
        work_budget: int,
        marker: str,
    ) -> tuple[int, ProcessWatch, float]:
        started_wall = time.time()
        started = time.monotonic()
        failure: PluginFailed | None = None
        with (work_dir / "stderr.log").open("wb") as err:
            proc = subprocess.Popen(  # fixed argv; the entry is a digested file of an allowed plugin
                command,
                cwd=work_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err,
                start_new_session=True,
                close_fds=True,
                # only setrlimit runs between fork and exec (no lock is taken, no Python object is shared)
                preexec_fn=_child_limits(fsize),
            )
            watch = ProcessWatch(proc.pid, marker, work_dir, started_wall)
            next_disk = started
            try:
                while True:
                    code = proc.poll()
                    watch.sample()
                    if code is not None:
                        break
                    now = time.monotonic()
                    if now - started > limit:
                        failure = PluginFailed(
                            "timeout", f"the plugin ran longer than {limit:g} s and was killed"
                        )
                        break
                    if now >= next_disk:
                        next_disk = now + DISK_POLL_S
                        used, files = _work_usage(work_dir, work_budget)
                        if used > work_budget or files > MAX_WORK_FILES:
                            failure = PluginFailed(
                                "disk_limit", "the plugin wrote too much into its directory"
                            )
                            break
                    time.sleep(POLL_S)
            finally:
                watch.contain()
                proc.wait()
        if failure is not None:
            raise failure
        returncode: int = proc.returncode
        return returncode, watch, time.monotonic() - started

    @staticmethod
    def _prepare(work_dir: Path) -> dict[str, Path]:
        exists = work_dir.exists() or work_dir.is_symlink()
        if exists and (work_dir.is_symlink() or not work_dir.is_dir() or any(work_dir.iterdir())):
            raise PluginRefused("work_dir_not_empty", "the working directory must be new or empty")
        work_dir.mkdir(parents=True, exist_ok=True)
        layout = {name: work_dir / name for name in ("in", "out", "plugin", "home", "tmp")}
        for path in layout.values():
            path.mkdir(mode=0o700)
        return layout

    @staticmethod
    def _copy_inputs(inputs: Mapping[str, Path], target: Path, manifest: PluginManifest) -> int:
        if len(inputs) > MAX_INPUT_FILES:
            raise PluginRefused("input_refused", f"more than {MAX_INPUT_FILES} input files")
        collisions = colliding_names(sorted(inputs))
        if collisions:
            raise PluginRefused("input_refused", f"input names equal under NFC + casefold: {collisions}")
        total = 0
        for name, source in sorted(inputs.items()):
            fmt = _format_of(name)
            if not _FILE_NAME.match(name) or fmt is None or fmt not in manifest.formats:
                raise PluginRefused("input_refused", f"input {name!r}: only {list(manifest.formats)} by name")
            info = os.lstat(source)
            if not stat.S_ISREG(info.st_mode):
                raise PluginRefused("input_refused", f"input {name!r} is not a regular file")
            total += info.st_size
            if total > MAX_INPUT_BYTES:
                raise PluginRefused("input_refused", f"the inputs exceed {MAX_INPUT_BYTES} bytes")
            (target / name).write_bytes(source.read_bytes())
        return total

    @staticmethod
    def _stage(distribution: Distribution, target: Path) -> None:
        base = target.resolve()
        for rel, content in distribution.files:
            path = (target / check_relative_path(rel)).resolve()
            if base not in path.parents:
                raise PluginRefused("distribution_invalid", "a distribution path leaves the plugin root")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)  # exactly the bytes that were digested and verified

    @staticmethod
    def _environment(manifest: PluginManifest, layout: dict[str, Path], marker: str) -> dict[str, str]:
        env = {
            "HOME": str(layout["home"]),
            "TMPDIR": str(layout["tmp"]),
            "LC_CTYPE": "UTF-8",
            "FACTORY_PLUGIN_API": str(manifest.api_version),
            MARKER_KEY: marker,
        }
        for key in manifest.isolation.env:
            value = os.environ.get(key)
            if key in PLUGIN_ENV_ALLOWED and value is not None:
                env[key] = value
        assert set(env) <= ENV_ALLOW_LIST  # an invariant of this function
        return env

    @staticmethod
    def _accept_outputs(out_fd: int, manifest: PluginManifest) -> tuple[PluginOutput, ...]:
        names = sorted(os.listdir(out_fd))
        if len(names) > MAX_OUTPUT_FILES:
            raise PluginRefused("output_refused", f"more than {MAX_OUTPUT_FILES} output files")
        collisions = colliding_names(names)
        if collisions:
            raise PluginRefused("output_refused", f"output names equal under NFC + casefold: {collisions}")
        limit = manifest.isolation.max_output_bytes
        total = 0
        accepted: list[PluginOutput] = []
        for name in names:
            fmt = _format_of(name)
            content = _read_output(out_fd, name, limit - total)
            if not _FILE_NAME.match(name) or fmt is None or fmt not in manifest.formats:
                raise PluginRefused(
                    "output_refused", f"output {name!r}: only {list(manifest.formats)} files are accepted"
                )
            total += len(content)
            _check_content(name, fmt, content, limit)
            accepted.append(
                PluginOutput(
                    name=name, format=fmt, size=len(content), digest=digest_bytes(content), content=content
                )
            )
        return tuple(accepted)


def _read_output(out_fd: int, name: str, remaining: int) -> bytes:
    """Read one output once, without following a link, refusing a non-regular file and oversize."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=out_fd)
    except OSError as exc:
        raise PluginRefused("output_refused", f"output {name!r} is not a regular file") from exc
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise PluginRefused("output_refused", f"output {name!r} is not a regular file")
    with os.fdopen(fd, "rb") as fh:
        content = fh.read(max(remaining, 0) + 1)
    if len(content) > remaining:
        raise PluginRefused("output_refused", "the outputs exceed the manifest's max_output_bytes")
    return content


def _check_content(name: str, fmt: str, content: bytes, limit: int) -> None:
    """The bytes are what the suffix says; nothing is decoded beyond headers and metadata."""
    if fmt == "json":
        try:
            loads_strict(content.decode("utf-8"))
        except (UnicodeDecodeError, CanonicalError, ValueError, RecursionError) as exc:
            raise PluginRefused("output_refused", f"output {name!r} is not strict JSON") from exc
    elif fmt == "parquet":
        _check_parquet(name, content, limit)
    else:
        _check_npz(name, content, limit)


def _check_parquet(name: str, content: bytes, limit: int) -> None:
    """Magic bytes and the footer metadata (no column data is read): bounded columns, row groups, rows,
    and a decoded size within the output limit and the expansion bound."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if len(content) < 12 or content[:4] != b"PAR1" or content[-4:] != b"PAR1":
        raise PluginRefused("output_refused", f"output {name!r} is not a Parquet file")
    try:
        meta = pq.read_metadata(pa.BufferReader(content))
        groups = meta.num_row_groups
        if meta.num_columns > MAX_PARQUET_COLUMNS or groups > MAX_PARQUET_ROW_GROUPS:
            raise PluginRefused("output_refused", f"output {name!r} has too many columns or row groups")
        if meta.num_rows > MAX_PARQUET_ROWS:
            raise PluginRefused("output_refused", f"output {name!r} has too many rows")
        decoded = sum(meta.row_group(i).total_byte_size for i in range(groups))
    except (pa.ArrowException, OSError, ValueError, IndexError) as exc:
        raise PluginRefused("output_refused", f"output {name!r} has unreadable Parquet metadata") from exc
    if decoded > limit or decoded > MAX_EXPANSION * len(content):
        raise PluginRefused("output_refused", f"output {name!r} decodes to too many bytes")


def _check_npz(name: str, content: bytes, limit: int) -> None:
    """Members are `.npy` arrays whose declared sizes fit the output limit and the expansion bound; only
    each member's header is decompressed and read (dtype, shape), never its data, and no object dtype."""
    import numpy as np

    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
        infos = archive.infolist()
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise PluginRefused("output_refused", f"output {name!r} is not an npz archive") from exc
    names = [i.filename for i in infos]
    if not infos or len(infos) > MAX_NPZ_MEMBERS or len(set(names)) != len(names):
        raise PluginRefused("output_refused", f"output {name!r} has no, too many or repeated members")
    declared = sum(i.file_size for i in infos)
    if declared > limit or declared > MAX_EXPANSION * max(len(content), 1):
        raise PluginRefused("output_refused", f"output {name!r} decompresses to too many bytes")
    for info in infos:
        if not info.filename.endswith(".npy") or "/" in info.filename or info.is_dir():
            raise PluginRefused("output_refused", f"output {name!r} holds members that are not arrays")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise PluginRefused("output_refused", f"output {name!r} uses an unsupported compression")
        try:
            with archive.open(info) as member:
                head = io.BytesIO(member.read(min(info.file_size, MAX_NPY_HEADER_READ)))
            version = np.lib.format.read_magic(head)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(head)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(head)
            else:
                raise PluginRefused("output_refused", f"output {name!r} uses an unsupported .npy version")
        except (ValueError, OSError, zipfile.BadZipFile, EOFError) as exc:
            raise PluginRefused("output_refused", f"output {name!r} holds a member that is not .npy") from exc
        if dtype.hasobject:
            raise PluginRefused("output_refused", f"output {name!r} holds an object array")
        if head.tell() + math.prod(shape) * dtype.itemsize != info.file_size:
            raise PluginRefused("output_refused", f"output {name!r} holds a member of inconsistent size")
