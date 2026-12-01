"""Reading a file of the project without following a link, without blocking and with a bound (Y35).

A file is read only when every directory from the project root down to it is a real directory, and the file is
a regular file with one name, of at most the caller's bound. Anything else is said to be refused or
unreadable; only a file that is not there is `missing`.

Some files are read by their owners' readers, which open whatever is there and block on a pipe. The console
looks at them first, without opening them (Y38): a record below `.factory` (`record_refused`: no link is
followed) and a contract of the project (`contract_refused`: links are followed, as the owners follow them,
since the contracts are the project's own tracked files). Neither prevents a swap between the look and the
open.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

# a card (Data or Model Card) longer than this is not read: far above what the generators write (some tens of
# KiB), and the one bound of every reader of a card, so that no screen reads what another says it refuses
CARD_LIMIT = 512 * 1024


def directory_state(root: Path, directory: Path) -> tuple[str, str | None]:
    """Whether `directory` and every directory from the project root down to it is a real directory:
    (`present`, None), (`missing`, None), or (`refused` / `unreadable`, the problem). Nothing is followed
    through a link."""
    chain = [root]
    for part in directory.relative_to(root).parts:
        chain.append(chain[-1] / part)
    for path in chain:
        try:
            st = path.lstat()
        except FileNotFoundError:
            return "missing", None
        except OSError:
            return "unreadable", "unreadable"
        if stat.S_ISLNK(st.st_mode):
            return "refused", "symlink_in_path"
        if not stat.S_ISDIR(st.st_mode):
            return "refused", "not_a_directory"
    return "present", None


def there(path: Path) -> bool:
    """Whether something is at `path` (no link followed). What cannot be looked at is not called absent."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def record_refused(factory: Path, path: Path) -> bool:
    """Whether a record below `.factory` is there in a form its reader must not open: a directory on the way
    to it is a link or not a directory, or it is not a plain file (a link, a pipe, a directory, a device), or
    it cannot be looked at. A record that is not there is not refused."""
    state, _problem = directory_state(factory, path.parent)
    if state != "present":
        return state != "missing"
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return not stat.S_ISREG(mode)


def _kind(path: Path) -> int | None:
    """The kind of what `path` leads to (links followed), or None when it leads to nothing or cannot be looked
    at: it cannot be opened either."""
    try:
        return path.stat().st_mode
    except OSError:
        return None


def _not_a_directory(root: Path, directory: Path) -> bool:
    """Whether something that is not a directory stands at `directory` or at a directory between it and the
    project root. Links are followed; what is not there is not refused."""
    chain = [root]
    for part in directory.relative_to(root).parts:
        chain.append(chain[-1] / part)
    return any((mode := _kind(path)) is not None and not stat.S_ISDIR(mode) for path in chain[1:])


def contract_refused(root: Path, path: Path) -> bool:
    """Whether a contract of the project is there in a form its reader must not open: a directory on the way
    from the project root to it is something else, or it leads to something that is not a plain file (a pipe,
    also through a link; a directory; a device). A link to a plain file is read as before; a contract that is
    not there (also a link to nothing) is not refused."""
    if _not_a_directory(root, path.parent):
        return True
    mode = _kind(path)
    return mode is not None and not stat.S_ISREG(mode)


@dataclass(frozen=True)
class FileRead:
    data: bytes | None
    problem: str | None = None  # `missing`, or why the file is not read
    mtime: float | None = None


def file_problem(st: os.stat_result) -> str | None:
    """Why a file of this status is not read, or None."""
    if stat.S_ISLNK(st.st_mode):
        return "symlink_in_path"
    if not stat.S_ISREG(st.st_mode):
        return "not_a_file"
    if st.st_nlink > 1:  # another name of this file may lie in a place that is never read
        return "linked_file"
    return None


def read_file(path: Path, limit: int) -> FileRead:
    """The bytes of a regular file with one name of at most `limit` bytes. A link, a pipe, a directory or a
    device is refused before it is opened (a pipe would block the reader), and so is a longer file. The
    directories above it are the caller's check (`directory_state`)."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return FileRead(None, "missing")
    except OSError:
        return FileRead(None, "unreadable")
    if (why := file_problem(st)) is not None:
        return FileRead(None, why)
    if st.st_size > limit:
        return FileRead(None, "too_large")
    try:
        # (no link is followed and nothing blocks, also if the file is swapped after the check above)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as fh:
            opened = os.fstat(fh.fileno())
            if (why := file_problem(opened)) is not None:
                return FileRead(None, why)
            data = fh.read(limit + 1)
    except OSError:
        return FileRead(None, "unreadable")
    if data is None or len(data) > limit:  # (None: a non-blocking read that has nothing to give yet)
        return FileRead(None, "unreadable" if data is None else "too_large")
    return FileRead(data, None, opened.st_mtime)


__all__ = [
    "CARD_LIMIT",
    "FileRead",
    "contract_refused",
    "directory_state",
    "file_problem",
    "read_file",
    "record_refused",
    "there",
]
