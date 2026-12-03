"""The local SecretProvider: the operator's secret files behind the SecretProvider port (design 19 §3, P04).

A secret is one file in the operator area, `.factory/operator/secrets/<ref>.json` (`FactoryPaths.operator`;
the agent's hooks refuse the operator area, and in the `native` profile that is logical separation only,
design 10):

    {"schema_version": "factory.operator-secret/v1", "purposes": ["tracking"], "value": "<the secret>"}

The person who keeps the secret writes the file with mode 0600 in a directory with mode 0700; the adapter
reads it on every `get` and keeps nothing in memory. It refuses a directory that is a link, not the user's
own or open to group or others, and a file that is a link, not a regular file, not the user's own, or
readable or writable by group or others (checked before it is opened and again on the opened descriptor).
No error message quotes the file, and the raw bytes are not kept in any frame an error's traceback holds.
The provider reaches nothing outside that directory (a ref is an identifier: no
`/`), so the operator's actor tokens (`operator/tokens`), the record digest key (`operator/keys`) and the
acceptance data stay where they are: the holdout and permit keys are not served to adapters (design 19 §5).

The returned `Secret` masks its value in every repr and serialised form (the port's `SecretStr`) and refuses
to be pickled, so it cannot be sent to another process by `pickle` or `multiprocessing`; the adapter never
puts a secret into the environment or a command line of a child process.

Errors: an unknown ref (or no secrets directory) is `NotFound`; a ref or purpose that is not an identifier, a
purpose the file does not list, an unsafe directory or file, and a file that cannot be opened, read or parsed
are `Refused`; an `OSError` while inspecting the file before it is opened is `PortUnavailable`.
"""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import NoReturn, SupportsIndex

from pydantic import SecretStr

from mlops_factory.adapters.local._calls import BoundedCalls, check_timeout
from mlops_factory.ports.errors import NotFound, PortUnavailable, Refused
from mlops_factory.ports.secrets import Secret

SCHEMA_VERSION = "factory.operator-secret/v1"
SECRETS_DIR = "secrets"  # below FactoryPaths.operator
_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9_.:\-]{0,127}$")  # contracts.base.Identifier
_MAX_BYTES = 64 * 1024


class _UnserialisableSecret(Secret):
    """A `Secret` that cannot be pickled (nor sent to another process through pickle)."""

    def __reduce_ex__(self, protocol: SupportsIndex) -> NoReturn:
        raise TypeError("a secret cannot be serialised; read it at the point of use only")

    def __reduce__(self) -> NoReturn:
        raise TypeError("a secret cannot be serialised; read it at the point of use only")


class LocalSecretProvider:
    """The SecretProvider port over the files in one directory (today `FactoryPaths.operator / "secrets"`)."""

    def __init__(self, directory: Path, *, calls: BoundedCalls | None = None) -> None:
        self.directory = Path(directory)
        self._calls = calls or BoundedCalls()

    def __repr__(self) -> str:
        return f"LocalSecretProvider({str(self.directory)!r})"

    def __reduce_ex__(self, protocol: SupportsIndex) -> NoReturn:
        raise TypeError("a secret provider is not passed to another process")

    def get(self, ref: str, *, purpose: str, timeout_s: float) -> Secret:
        check_timeout("get", timeout_s)
        if not isinstance(ref, str) or not _IDENTIFIER.fullmatch(ref):
            raise Refused(f"not a secret reference: {ref!r}")
        if not isinstance(purpose, str) or not _IDENTIFIER.fullmatch(purpose):
            raise Refused(f"not a purpose: {purpose!r}")
        return self._calls.run("get", lambda stop: self._read(ref, purpose), timeout_s)

    def _read(self, ref: str, purpose: str) -> Secret:
        why = _unsafe_directory(self.directory)
        if why is not None:
            raise (NotFound(f"unknown secret {ref}") if why == "missing" else Refused(f"secret {ref}: {why}"))
        path = self.directory / f"{ref}.json"
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            raise NotFound(f"unknown secret {ref}") from None
        except OSError as exc:
            raise PortUnavailable(f"secret {ref}: {type(exc).__name__}") from None
        if (why := _unsafe_file(st)) is not None:
            raise Refused(f"secret {ref}: {why}")
        parsed = _read_document(path)  # the only frame that holds the raw bytes; it holds no exception
        if isinstance(parsed, str):
            raise (
                NotFound(f"unknown secret {ref}")
                if parsed == "missing"
                else Refused(f"secret {ref}: {parsed}")
            )
        purposes, value = parsed
        del parsed
        if purpose not in purposes:
            del value  # an error raised from here keeps this frame: the value must not be in it
            raise Refused(f"secret {ref} may not be used for {purpose}")
        return _UnserialisableSecret(ref=ref, purpose=purpose, value=value)


def _unsafe_file(st: os.stat_result) -> str | None:
    if not stat.S_ISREG(st.st_mode):
        return "the file is not a regular file (a link or another kind)"
    if st.st_uid != os.getuid() or st.st_mode & 0o077:
        return "the file must be the user's own with mode 0600"
    return None


def _unsafe_directory(directory: Path) -> str | None:
    """Why the secrets directory may not be used: "missing", a link, another user's, or open to group or
    others (mode 0700 is required); None when it is safe."""
    try:
        st = os.lstat(directory)
    except FileNotFoundError:
        return "missing"
    except OSError as exc:
        return f"the secrets directory cannot be inspected ({type(exc).__name__})"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return "the secrets directory is a link or not a directory"
    if st.st_uid != os.getuid() or st.st_mode & 0o077:
        return "the secrets directory must be the user's own with mode 0700"
    return None


def _read_document(path: Path) -> tuple[list[str], SecretStr] | str:
    """(purposes, value) of the secret file, or why it cannot be used ("missing", or a reason that never
    quotes the file). The file is checked again on the opened descriptor (a link swapped in after `lstat` is
    refused by `O_NOFOLLOW`, another file by `fstat`). No exception leaves this function, so no traceback
    keeps its locals (the raw bytes); the value leaves it only inside a `SecretStr`."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return "missing"
    except OSError as exc:
        return f"the file cannot be opened ({type(exc).__name__}; a link is refused)"
    try:
        why = _unsafe_file(os.fstat(fd))
        if why is not None:
            return why
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(_MAX_BYTES + 1)
    except OSError as exc:
        return f"the file cannot be read ({type(exc).__name__})"
    finally:
        os.close(fd)
    body: object = None
    if len(raw) <= _MAX_BYTES:
        try:
            body = json.loads(raw)
        except ValueError:  # its message and `doc` quote the file: dropped here
            body = None
    del raw
    if not (
        isinstance(body, dict)
        and body.get("schema_version") == SCHEMA_VERSION
        and isinstance(body.get("value"), str)
        and isinstance(body.get("purposes"), list)
        and all(isinstance(p, str) for p in body["purposes"])
    ):
        return f"the file is not a {SCHEMA_VERSION} document"
    purposes: list[str] = [str(x) for x in body["purposes"]]
    value = SecretStr(str(body["value"]))
    del body
    return purposes, value
