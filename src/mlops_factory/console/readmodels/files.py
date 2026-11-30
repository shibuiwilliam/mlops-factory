"""Reading a file of the project without following a link, without blocking and with a bound (Y35).

A file is read only when every directory from the project root down to it is a real directory, and the file is
a regular file with one name, of at most the caller's bound. Anything else is said to be refused or
unreadable; only a file that is not there is `missing`.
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


__all__ = ["CARD_LIMIT", "FileRead", "directory_state", "file_problem", "read_file"]
