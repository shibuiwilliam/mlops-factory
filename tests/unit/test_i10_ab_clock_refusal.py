"""I10 review fix: starting an online A/B experiment whose plan exists but whose run or store clock cannot be
read is refused with a reason that says so (release/controller.py `start_experiment`).

Before I10 the plan was kept once `ABStore.plan` succeeded, and an `ABError` from `run_info` or `now` (for
example a `ClockError`: the store's clock is ahead of the system clock) left `started`/`now` unbound, so the
start crashed with `UnboundLocalError` instead of a refusal; the I10 fix then reported "no fixed plan ... is
registered", which is wrong when the plan is registered. Here the plan read is replaced by a stand-in with
the fields the checks read before `started` and `now` (the code of 0735158 then fails these tests with
`UnboundLocalError`), and the clock or the run read raises; an unregistered digest still gets "no fixed
plan". Nothing is started: no worker, no process.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from mlops_factory.abtest.store import ABStore, ClockError, PlanNotFound
from mlops_factory.paths import FactoryPaths
from mlops_factory.release.controller import ControllerConfig, ReleaseController, ReleaseRefused

CASE = "fraud_demo"
DIGEST = "sha256:" + "1" * 64


class _NoLauncher:
    """A launcher that must not be used: a refused start launches nothing."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"the refused start used the launcher ({name})")


def _controller(tmp_path: Path) -> ReleaseController:
    paths = FactoryPaths(tmp_path)
    return ReleaseController(
        paths,
        ControllerConfig(case=CASE),
        launcher=_NoLauncher(),
        shadow_source=lambda candidate: None,
    )


def _refusal(ctl: ReleaseController) -> str:
    with pytest.raises(ReleaseRefused) as exc:
        ctl.start_experiment(DIGEST, "permit-none", shadow_records=[])
    return str(exc.value)


def _registered(monkeypatch: pytest.MonkeyPatch) -> None:
    # the fields the plan checks read before they need `started` and `now`
    plan = SimpleNamespace(
        case=CASE,
        experiment_id="stand-in",
        evidence="online",
        pending=lambda: [],
        starts_at=datetime(2026, 1, 1, tzinfo=UTC),
        ends_at=datetime(2027, 1, 1, tzinfo=UTC),
    )
    monkeypatch.setattr(ABStore, "plan", lambda self, digest: plan)


def test_a_clock_that_cannot_be_read_refuses_and_names_the_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _registered(monkeypatch)

    def ahead(self: ABStore) -> object:
        raise ClockError("the store's clock is ahead of the system clock")

    monkeypatch.setattr(ABStore, "now", ahead)
    why = _refusal(_controller(tmp_path))
    assert f"the plan {DIGEST}'s run or the store's clock could not be read" in why
    assert "ClockError: the store's clock is ahead of the system clock" in why
    assert "no fixed plan" not in why


def test_a_run_that_cannot_be_read_refuses_and_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _registered(monkeypatch)

    def unreadable(self: ABStore, digest: str) -> object:
        raise PlanNotFound("stand-in for an unreadable run")

    monkeypatch.setattr(ABStore, "run_info", unreadable)
    why = _refusal(_controller(tmp_path))
    assert f"the plan {DIGEST}'s run or the store's clock could not be read (PlanNotFound:" in why
    assert "no fixed plan" not in why


def test_an_unregistered_plan_is_still_no_fixed_plan(tmp_path: Path) -> None:
    why = _refusal(_controller(tmp_path))
    assert f"no fixed plan {DIGEST} is registered (PlanNotFound:" in why
    assert "could not be read" not in why
