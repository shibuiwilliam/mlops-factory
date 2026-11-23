"""Native-format model files: write, verify and load (M01, ADR-0070, docs/design/16 section 3).

Only these formats exist: XGBoost UBJSON (`.ubj`) or JSON (`.json`), LightGBM text (`.txt`). A model
file is accepted on load only if its extension, first bytes, size and (for JSON) structure match one
of them. Anything else, including pickle, joblib, numpy, zip and gzip containers, is refused with
`ModelFormatError` (a `PredictorLoadError`). Nothing here uses pickle or joblib, and the libraries
parse the verified bytes as data: the file is read once, digested, checked, and the booster is built
from those same bytes (no second read of the path, so no swap between check and use).

The file digest (`model_digest`) is the sha256 of the file bytes, `sha256:<hex>`, the value a
candidate bundle records for the model artifact.
"""

from __future__ import annotations

import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Final

import psutil

from mlops_factory.canonical import digest_bytes
from mlops_factory.tabular.formats import (  # noqa: F401  (re-exported: the file checks live in formats)
    ALLOWED_SUFFIXES,
    LIGHTGBM_SUFFIXES,
    MAX_MODEL_BYTES,
    XGBOOST_SUFFIXES,
    Library,
    ModelFormatError,
    VerifiedModelFile,
    _check_bytes,
    library_for_suffix,
    read_verified,
)
from mlops_factory.tabular.process import ensure_safe_process, lightgbm_module, xgboost_module

PROBE_TIMEOUT_S: Final = 60.0
PROBE_RSS_CAP_BYTES: Final = 1024 * 1024 * 1024
_CHILD_ENV: Final = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "VIRTUAL_ENV")


def model_digest(path: str | os.PathLike[str], *, max_bytes: int = MAX_MODEL_BYTES) -> str:
    """The digest a candidate bundle records for the model file, after the format is verified."""
    return read_verified(path, max_bytes=max_bytes).digest


def model_library(model: Any) -> Library:
    """Which library a native booster belongs to (anything else is refused)."""
    xgb = xgboost_module()
    lgb = lightgbm_module()
    if isinstance(model, xgb.Booster):
        return "xgboost"
    if isinstance(model, lgb.Booster):
        return "lightgbm"
    raise TypeError(f"not a native xgboost.Booster or lightgbm.Booster: {type(model).__name__}")


def _fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_model(model: Any, path: str | os.PathLike[str], *, mode: int = 0o600) -> str:
    """Write `model` in its native format at `path` (suffix picks the format) and return the digest.

    The bytes come from the library's in-memory serialiser (`save_raw` / `model_to_string`), are
    verified, then written to an unpredictably named temporary file created exclusively (O_EXCL) with
    mode 0600, fsynced, renamed into place and the directory fsynced. A refused or failed write never
    leaves a model (or a temporary file) at `path`. The final file is 0600 unless `mode` is given.
    """
    p = Path(path)
    library = model_library(model)
    expected = library_for_suffix(p.suffix)
    if expected != library:
        raise ModelFormatError(
            "extension_library_mismatch", f"a {library} model cannot be saved as {p.suffix!r}"
        )
    if library == "xgboost":
        data = bytes(model.save_raw(raw_format="ubj" if p.suffix.lower() == ".ubj" else "json"))
    else:
        data = model.model_to_string(num_iteration=-1).encode("utf-8")
    if len(data) > MAX_MODEL_BYTES:
        raise ModelFormatError("too_large", f"{len(data)} bytes exceeds the limit {MAX_MODEL_BYTES}")
    _check_bytes(library, p.suffix, data)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{secrets.token_hex(12)}.tmp{p.suffix}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, p)
        _fsync_directory(p.parent)
    finally:
        tmp.unlink(missing_ok=True)
    return digest_bytes(data)


def _native_load(library: Library, data: bytes) -> Any:
    """Hand already-verified bytes to the native parser. Raises `ModelFormatError` on rejection."""
    module = xgboost_module() if library == "xgboost" else lightgbm_module()
    try:
        if library == "xgboost":
            booster = module.Booster()
            booster.load_model(bytearray(data))
            return booster
        return module.Booster(model_str=data.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - XGBoostError/LightGBMError/ValueError: the bytes are bad
        raise ModelFormatError("corrupt", f"the library rejected the file ({type(exc).__name__})") from None


def _probe_failed(detail: str) -> ModelFormatError:
    return ModelFormatError("native_probe_failed", detail)


def probe_in_child(
    verified: VerifiedModelFile,
    *,
    timeout_s: float = PROBE_TIMEOUT_S,
    rss_cap_bytes: int = PROBE_RSS_CAP_BYTES,
) -> None:
    """Load the verified bytes and run one tiny predict in a SACRIFICIAL child process.

    The child is a fresh `python -I` with core dumps off, a CPU-time limit and a best-effort address
    limit (macOS does not enforce RLIMIT_AS), and the parent kills it on a wall-clock timeout or when
    its RSS passes `rss_cap_bytes`. A crash, hang or memory blow-up becomes
    `ModelFormatError('native_probe_failed')` instead of taking this process down. The bytes are passed
    on stdin, so the child parses exactly what was checked.
    """
    command = [sys.executable, "-I", "-m", "mlops_factory.tabular._probe", verified.library]
    env = {k: os.environ[k] for k in _CHILD_ENV if k in os.environ}
    env.update({"OMP_NUM_THREADS": "1", "MLOPS_PROBE_CPU_SECONDS": str(int(timeout_s) + 5)})
    try:
        child = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            close_fds=True,
        )
    except OSError as exc:
        raise _probe_failed(f"the probe process could not start ({type(exc).__name__})") from None

    def feed() -> None:
        try:
            assert child.stdin is not None
            child.stdin.write(verified.data)
            child.stdin.close()
        except (BrokenPipeError, OSError):
            pass  # the child died early; the exit status below explains it

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    watcher: psutil.Process | None
    try:
        watcher = psutil.Process(child.pid)
    except psutil.Error:
        watcher = None
    deadline = time.monotonic() + timeout_s
    reason: str | None = None
    while child.poll() is None:
        if time.monotonic() > deadline:
            reason = f"timed out after {timeout_s:g}s"
        elif watcher is not None:
            try:
                if watcher.memory_info().rss > rss_cap_bytes:
                    reason = f"RSS passed {rss_cap_bytes} bytes"
            except psutil.Error:
                pass
        if reason:
            child.kill()
            break
        time.sleep(0.02)
    child.wait()
    writer.join(timeout=5)
    out = child.stdout.read() if child.stdout else b""
    if child.stdout:
        child.stdout.close()
    if reason:
        raise _probe_failed(reason)
    if child.returncode != 0 or out.strip() != b"probe_ok":
        raise _probe_failed(f"the probe process ended with status {child.returncode}")


def load_model(
    path: str | os.PathLike[str],
    *,
    expected_digest: str | None = None,
    max_bytes: int = MAX_MODEL_BYTES,
    probe_timeout_s: float = PROBE_TIMEOUT_S,
    probe_rss_cap_bytes: int = PROBE_RSS_CAP_BYTES,
) -> Any:
    """Load a native model file into a booster. Refuses anything that is not a native format.

    Trust model (read this before changing it):

    1. `formats.py` parses the bytes in Python first and accepts only the exact structure this
       package writes. It is an allowlist, but a validator can never be proven complete.
    2. Without `expected_digest` the file is untrusted (this package may not have written it): before
       the long-lived process hands it to xgboost or lightgbm, a SACRIFICIAL child process loads it
       and runs one predict (`probe_in_child`). The probe exists because native parsers can abort the
       whole process, and because a process can be left in a poisoned state after a native error was
       "handled" (a LightGBM Fatal error followed by SIGTRAP was observed by a reviewer). So a file
       that has not been probed is never loaded in a long-lived process.
    3. With `expected_digest` equal to the file's digest, the file is the exact bytes a caller pinned
       (the digest `save_model` returned, recorded in a candidate bundle). The probe is skipped: the
       trust comes from whoever recorded the digest. Pin only digests from `save_model` of this
       package or of a file a human reviewed; never a digest computed from an unknown file.
    """
    ensure_safe_process()
    verified = read_verified(path, expected_digest=expected_digest, max_bytes=max_bytes)
    if expected_digest is None:
        probe_in_child(verified, timeout_s=probe_timeout_s, rss_cap_bytes=probe_rss_cap_bytes)
    return _native_load(verified.library, verified.data)
