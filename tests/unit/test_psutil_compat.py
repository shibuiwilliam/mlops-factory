"""H02-R2: psutil's SystemError for an unreadable process becomes AccessDenied (macOS, psutil 7.2.2)."""

from __future__ import annotations

import os

import psutil
import pytest

import mlops_factory  # noqa: F401  (installs the compatibility wrapper)
from mlops_factory import _psutil_compat

ERROR = "<built-in function proc_{}> returned a result with an exception set"


@pytest.mark.parametrize("method", _psutil_compat.METHODS)
def test_systemerror_from_an_unreadable_process_is_access_denied(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H02-R2: the platform call fails the way psutil 7.2.2 does on macOS; callers see AccessDenied."""
    impl = type(psutil.Process(os.getpid())._proc)  # the platform implementation psutil calls

    def broken(self: object) -> object:
        raise SystemError(ERROR.format(method))

    monkeypatch.setattr(impl, method, broken)
    p = psutil.Process(os.getpid())
    with pytest.raises(psutil.AccessDenied) as caught:
        getattr(p, method)()
    assert isinstance(caught.value, psutil.Error) and caught.value.pid == os.getpid()
    assert isinstance(caught.value.__cause__, SystemError)


def test_readable_processes_and_other_errors_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    p = psutil.Process(os.getpid())
    assert p.cmdline() and "PATH" in p.environ()  # this process is readable: values pass through
    impl = type(p._proc)

    def other(self: object) -> object:
        raise RuntimeError("not psutil's SystemError")

    monkeypatch.setattr(impl, "cmdline", other)
    with pytest.raises(RuntimeError):
        p.cmdline()
    assert _psutil_compat.install() is True  # idempotent: installing again changes nothing
    assert getattr(psutil.Process, _psutil_compat.PATCHED) is True
