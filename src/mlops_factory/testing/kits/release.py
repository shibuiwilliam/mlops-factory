"""Test helpers for S05: in-process Blue/Green workers and router on a temporary anomaly project.

- `ThreadLauncher` implements `slots.SlotLauncher` with the real serving app (`serving.app`) and
  prediction records (`serving.records.PredictionStore`) under Uvicorn in a thread, on a real
  loopback port. Each slot wraps the verified Predictor in a `Faulty` the test can switch at run
  time (failed warm-up, delay, failures, flipped decisions, another reported schema). `kill()` drops
  a worker abruptly (open connections are closed, nothing is drained), like a crash.
- `RouterThread` is `runtime.router.create_app` with its request records, in a thread.
- `release_world` builds on G03's approval template (`testing.kits.approval`): a copy of the
  synthetic-fixture anomaly project with three candidates that passed the G02 intake, the
  loss-assumption decision and fixture evaluation contract made only in that temporary copy, and
  tokens that exist only in memory. Permits are issued there by the registered model operator
  through the real `PermitDesk`; the agent never approves anything.
- S08: `ReleaseWorld.record_first_release` records the first release as the S04 supervisor does
  (permit checked with the world's clock) without a worker or route, so a supervisor *process*
  started afterwards serves it as the recorded release; `SupervisorProcess` / `start_supervisor`
  run `python -I -m mlops_factory.runtime.supervisor start` on the world (stdout: one JSON object
  per line). The test signals only its own supervisor processes.

Fixture readings are synthetic: structure checks only, never performance evidence.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import uvicorn

from mlops_factory.interfaces.predictor import Predictor, PredictorInfo
from mlops_factory.paths import FactoryPaths
from mlops_factory.release.slots import SlotBusy, upstream_of
from mlops_factory.runtime import releases
from mlops_factory.runtime import router as rt
from mlops_factory.serving.app import create_app
from mlops_factory.serving.loader import LoadedCandidate, load_predictor
from mlops_factory.serving.records import PredictionStore, ReleaseRef, bundle_summary_fields
from mlops_factory.serving.worker import EXIT_WARMUP, bind_listener, build_config
from mlops_factory.tracking.server import port_in_use

LOOPBACK = "127.0.0.1"
CASE = "anomaly_demo"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((LOOPBACK, 0))
        return int(s.getsockname()[1])


def free_ports(n: int) -> list[int]:
    out: list[int] = []
    while len(out) < n:
        p = free_port()
        if p not in out:
            out.append(p)
    return out


class Faulty:
    """A Predictor wrapper whose faults the test switches at run time (nothing is faulty by default)."""

    def __init__(self, inner: Predictor) -> None:
        self.inner = inner
        self.fail_warmup = False
        self.warmup_delay_s = 0.0
        self.delay_s = 0.0
        self.fail_next = 0  # the next n predict calls raise
        self.fail_always = False
        self.flip = False  # invert `review_recommended` (wrong answers)
        self.info_override: dict[str, Any] = {}
        self.calls = 0
        self._hold: threading.Event | None = None
        self.holding = threading.Event()  # set while a held call waits (the request is in flight)

    @property
    def info(self) -> PredictorInfo:
        info = self.inner.info
        return replace(info, **self.info_override) if self.info_override else info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return self.inner.validate(records)

    def hold_next(self) -> threading.Event:
        """The next predict call waits until the returned event is set (an in-flight request)."""
        self._hold = threading.Event()
        self.holding.clear()
        return self._hold

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        self.calls += 1
        hold, self._hold = self._hold, None
        if hold is not None:
            self.holding.set()
            hold.wait(60)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail_always:
            raise RuntimeError("injected failure")
        if self.fail_next > 0:
            self.fail_next -= 1
            raise RuntimeError("injected failure")
        out = self.inner.predict(records)
        if self.flip:
            out = [{**o, "review_recommended": not o["review_recommended"]} for o in out]
        return out

    def warmup(self) -> None:
        if self.warmup_delay_s:
            time.sleep(self.warmup_delay_s)
        if self.fail_warmup:
            raise RuntimeError("injected warm-up failure")
        self.inner.warmup()


class ThreadSlot:
    """One worker app under Uvicorn in a thread (the same app and records as `serving.worker`)."""

    def __init__(
        self,
        paths: FactoryPaths,
        loaded: LoadedCandidate,
        predictor: Faulty,
        port: int,
        *,
        timeout_s: float = 10.0,
        record_timeout_s: float = 2.0,
    ) -> None:
        self.port = port
        self.candidate = loaded.candidate
        self.predictor = predictor
        self.failed: str | None = None
        self.killed = False
        release = ReleaseRef.single(
            loaded.predictor.info,
            artifact_digest=loaded.object_digest,
            bundle=loaded.object_digest,
            summary_fields=bundle_summary_fields(loaded.bundle_dir),
        )
        self.store = PredictionStore.open(
            paths.control_db, release, record_timeout_s=record_timeout_s, timeout_s=timeout_s
        )

        def on_fatal(reason: str) -> None:
            self.failed = reason
            self.server.should_exit = True

        app = create_app(predictor, timeout_s=timeout_s, recorder=self.store, warm_up=True, on_fatal=on_fatal)
        self.sock = bind_listener(LOOPBACK, port)
        self.server = uvicorn.Server(
            build_config(app, LOOPBACK, port, timeout_s=timeout_s, log_level="warning")
        )
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [self.sock]}, name=f"slot-{port}", daemon=True
        )
        self.thread.start()

    @property
    def upstream(self) -> str:
        return upstream_of(self.port)

    def alive(self) -> bool:
        return self.thread.is_alive() and not self.killed and self.failed is None

    def exit_code(self) -> int | None:
        return EXIT_WARMUP if self.failed is not None else None

    def _close(self) -> None:
        self.thread.join(30)
        self.sock.close()
        self.store.close()

    def stop(self, grace_s: float = 15.0) -> str:
        if not self.thread.is_alive():
            self._close()
            return "gone"
        self.server.should_exit = True
        self.thread.join(grace_s)
        if self.thread.is_alive():
            self.server.force_exit = True
        self._close()
        return "stopped"

    def kill(self) -> None:
        """Abruptly: stop accepting, close open connections, do not wait for in-flight requests."""
        self.killed = True
        self.server.force_exit = True
        self.server.should_exit = True
        self.sock.close()
        self.thread.join(30)
        self.store.close()


class ThreadLauncher:
    """`SlotLauncher` with in-process workers (see the module docstring)."""

    def __init__(self, paths: FactoryPaths, *, timeout_s: float = 10.0) -> None:
        self.paths = paths
        self.timeout_s = timeout_s
        self.slots: dict[tuple[str, int], ThreadSlot] = {}
        self.started: list[tuple[str, int]] = []  # (candidate, port), in start order
        self.prepare: dict[str, Callable[[Faulty], object]] = {}  # candidate -> set faults before start
        self.shadow_prepare: dict[str, Callable[[Faulty], object]] = {}  # faults of shadow Predictors
        self.shadow_calls: list[tuple[str, float]] = []  # (candidate, time.time()) per shadow predict
        self._loaded: dict[str, LoadedCandidate] = {}
        self._lock = threading.Lock()

    def loaded(self, candidate: str) -> LoadedCandidate:
        with self._lock:
            if candidate not in self._loaded:
                self._loaded[candidate] = load_predictor(self.paths, candidate, warmup=True)
            return self._loaded[candidate]

    def start(self, case: str, candidate: str, port: int) -> ThreadSlot:
        if port_in_use(LOOPBACK, port):
            raise SlotBusy(f"port {port} is in use; whatever holds it was not touched")
        loaded = self.loaded(candidate)
        faulty = Faulty(loaded.predictor)
        if candidate in self.prepare:
            self.prepare[candidate](faulty)
        slot = ThreadSlot(self.paths, loaded, faulty, port, timeout_s=self.timeout_s)
        self.slots[(case, port)] = slot
        self.started.append((candidate, port))
        return slot

    def shadow_source(self, candidate: str) -> Predictor:
        """A `checks.PredictorSource` for the controller's shadow check: the same verified model,
        wrapped so a test can inject faults and see when the shadow ran (no worker involved)."""
        faulty = Faulty(self.loaded(candidate).predictor)
        if candidate in self.shadow_prepare:
            self.shadow_prepare[candidate](faulty)
        inner_predict = faulty.predict

        def predict(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            self.shadow_calls.append((candidate, time.time()))
            return inner_predict(records)

        faulty.predict = predict  # type: ignore[method-assign]
        return faulty

    def find(self, case: str, port: int) -> ThreadSlot | None:
        slot = self.slots.get((case, port))
        return slot if slot is not None and slot.alive() else None

    def slot_of(self, candidate: str) -> ThreadSlot | None:
        alive = [s for s in self.slots.values() if s.candidate == candidate and s.alive()]
        return alive[-1] if alive else None

    def stop_all(self) -> None:
        for slot in list(self.slots.values()):
            if slot.thread.is_alive():
                slot.stop(2.0)


class RouterThread:
    def __init__(self, paths: FactoryPaths, case: str, port: int, *, timeout_s: float = 15.0) -> None:
        self.port = port
        self.records = rt.RouterRecords(paths.control_db, case)
        self.table = rt.RouteTable(rt.route_path(paths, case), case)
        app = rt.create_app(self.table, timeout_s=timeout_s, records=self.records)
        self.sock = rt.bind_listener(port)
        config = uvicorn.Config(
            app,
            host=LOOPBACK,
            port=port,
            lifespan="on",
            log_level="warning",
            access_log=False,
            timeout_graceful_shutdown=5,
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [self.sock]}, name=f"router-{port}", daemon=True
        )
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://{LOOPBACK}:{self.port}"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(15)
        self.sock.close()
        self.records.close()


# ----------------------------------------------------------------------------- world


@dataclass
class ReleaseWorld:
    approval: Any  # testing.kits.approval.ApprovalWorld
    launcher: ThreadLauncher
    blue_port: int
    green_port: int
    router: RouterThread | None = None
    desk: Any = None
    keys: int = 0
    permits: dict[str, str] = field(default_factory=dict)

    @property
    def paths(self) -> FactoryPaths:
        return FactoryPaths(Path(self.approval.root))

    @property
    def root(self) -> Path:
        return Path(self.approval.root)

    @property
    def candidates(self) -> list[str]:
        return list(self.approval.candidates)

    def records(self, n: int, *, offset: int = 0) -> list[dict[str, Any]]:
        return [r for r, _ in self.labelled(n, offset=offset)]

    def labelled(self, n: int, *, offset: int = 0) -> list[tuple[dict[str, Any], bool]]:
        """Input records of the fixture dev split with their label (the label stays in the test)."""
        import pandas as pd

        from mlops_factory.cases.anomaly_demo import features as ft
        from mlops_factory.testing import anomaly_demo as anomaly_project

        frame = pd.read_parquet(anomaly_project.work(self.root) / "features" / "dev.parquet")
        rows = frame.iloc[offset : offset + n]
        out = []
        for _, row in rows.iterrows():
            rec = {c: (str(row[c]) if c == ft.TYPE_COLUMN else float(row[c])) for c in ft.INPUT_COLUMNS}
            out.append((rec, bool(row[ft.TARGET])))
        return out

    def approve(self, candidate: str) -> str:
        """The model operator reviews and issues a permit against the current release (G03)."""
        from mlops_factory.approval.permits import PermitRequest
        from mlops_factory.testing.kits.approval import TARGET

        self.keys += 1
        report = self.approval.report_of(candidate)
        packet = self.desk.review(evaluation_report=report)
        req = PermitRequest(
            idempotency_key=f"s05-permit-{self.keys:04d}",
            candidate=candidate,
            evaluation_report=report,
            target=TARGET,
            expected_current_release=releases.current_release(self.paths, CASE),
            review=packet.digest,
        )
        rec = self.desk.issue(self.approval.tokens["operator"], req).record
        self.permits[rec.permit.permit_id] = candidate
        return str(rec.permit.permit_id)

    def revoke(self, permit_id: str) -> None:
        self.desk.revoke(self.approval.tokens["operator"], permit_id, reason="s05 test revocation")

    def record_first_release(self, candidate: str) -> releases.ReleaseRecord:
        """The first release recorded as the S04 supervisor records it (G03's `check_permit` against
        no current release, with this world's clock), without a worker or a route: a supervisor
        started afterwards serves it as the case's recorded release."""
        from mlops_factory.approval.permits import check_permit
        from mlops_factory.testing.kits.approval import TARGET

        permit_id = self.approve(candidate)
        chk = check_permit(
            self.paths,
            permit_id,
            candidate=candidate,
            target=TARGET,
            current_release=None,
            now=self.approval.clock(),
        )
        assert chk.allowed and chk.permit_digest is not None, chk.reasons
        return releases.record_release(
            self.paths,
            case=CASE,
            candidate=candidate,
            expected_current=None,
            recorded_by="supervisor",
            permit_id=permit_id,
            permit_digest=chk.permit_digest,
            evaluation_report=chk.permit.evaluation_report if chk.permit else None,
        )

    def establish_blue(self, candidate: str) -> ThreadSlot:
        """The first release, as the S04 supervisor makes it: permit check, record, worker, route."""
        from mlops_factory.approval.permits import check_permit
        from mlops_factory.testing.kits.approval import TARGET

        permit_id = self.approve(candidate)
        slot = self.launcher.start(CASE, candidate, self.blue_port)
        deadline = time.monotonic() + 120
        from mlops_factory.release.checks import get_json

        while get_json(slot.upstream + "/readyz")[0] != 200:
            assert time.monotonic() < deadline, "Blue did not become ready"
            time.sleep(0.05)
        chk = check_permit(
            self.paths,
            permit_id,
            candidate=candidate,
            target=TARGET,
            current_release=None,
            now=self.approval.clock(),
        )
        assert chk.allowed and chk.permit_digest is not None, chk.reasons
        rec = releases.record_release(
            self.paths,
            case=CASE,
            candidate=candidate,
            expected_current=None,
            recorded_by="supervisor",
            permit_id=permit_id,
            permit_digest=chk.permit_digest,
            evaluation_report=chk.permit.evaluation_report if chk.permit else None,
        )
        rt.publish_route(
            self.paths,
            case=CASE,
            generation=rec.route_generation,
            release_id=rec.release_id,
            candidate=candidate,
            upstream=slot.upstream,
            expected_generation=None,
        )
        return slot

    def controller(self, **over: Any) -> Any:
        """A controller on this world; ControllerConfig fields and controller arguments in `over`.
        The shadow check uses the production source (verified bundles) unless `shadow_source` is
        given (e.g. `launcher.shadow_source` to inject faults)."""
        import dataclasses

        from mlops_factory.release.controller import ControllerConfig, ReleaseController

        fields = {f.name for f in dataclasses.fields(ControllerConfig)}
        settings: dict[str, Any] = {
            "case": CASE,
            "ports": (self.blue_port, self.green_port),
            "router_url": None if self.router is None else self.router.url,
            "ready_timeout_s": 120.0,
            "drain_timeout_s": 20.0,
            "grace_s": 2.0,
        }
        settings.update({k: over.pop(k) for k in list(over) if k in fields})
        return ReleaseController(
            self.paths,
            ControllerConfig(**settings),
            launcher=over.pop("launcher", self.launcher),
            registry=over.pop("registry", None),
            clock=self.approval.clock,
            **over,
        )

    def close(self) -> None:
        if self.router is not None:
            self.router.stop()
        self.launcher.stop_all()


def release_world(template: Any, dest: Path, *, router: bool = True) -> ReleaseWorld:
    """A fresh copy of the G03 template with a permit desk (real release provider) and a router."""
    from mlops_factory.approval.permits import PermitDesk
    from mlops_factory.testing.kits.approval import CASE as APPROVAL_CASE
    from mlops_factory.testing.kits.approval import world

    aw = world(template, dest)
    desk = PermitDesk(
        aw.paths,
        tokens=aw.hashes(),
        current_release=releases.provider(aw.paths),
        model_card=lambda candidate, report: f"Model Card of {candidate} (temporary test copy)",
        clock=aw.clock,
    )
    desk.set_settings(aw.tokens["operator"], case=APPROVAL_CASE, default_expiry_hours=24, max_expiry_hours=72)
    blue, green, rport = free_ports(3)
    w = ReleaseWorld(
        approval=aw, launcher=ThreadLauncher(aw.paths), blue_port=blue, green_port=green, desk=desk
    )
    if router:
        w.router = RouterThread(aw.paths, CASE, rport)
    return w


# ----------------------------------------------------------------------------- supervisor process (S08)


class SupervisorProcess:
    """One supervisor process of a test project (stdout: one JSON object per line)."""

    def __init__(self, root: Path, argv: list[str], err: Path) -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("FACTORY_CRASH")}
        env["FACTORY_PROJECT_ROOT"] = str(root)
        self.err = err
        self.lines: list[dict[str, Any]] = []
        self.cond = threading.Condition()
        with err.open("wb") as fh:
            self.proc = subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=fh, env=env, cwd=root, text=True
            )
        self.reader = threading.Thread(target=self._read, name=f"sup-{self.proc.pid}", daemon=True)
        self.reader.start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            with self.cond:
                with contextlib.suppress(ValueError):
                    self.lines.append(json.loads(line))
                self.cond.notify_all()
        with self.cond:
            self.cond.notify_all()

    def stderr(self) -> str:
        try:
            return self.err.read_text(errors="replace")[-6000:]
        except OSError:
            return ""

    def wait_state(self, state: str, timeout: float = 300.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        with self.cond:
            while True:
                for rec in self.lines:
                    if rec.get("state") == state:
                        return rec
                    if rec.get("state") in ("failed", "refused") or (
                        rec.get("state") == "stopped" and state != "stopped"
                    ):
                        raise AssertionError(f"supervisor ended with {rec}; stderr:\n{self.stderr()}")
                left = deadline - time.monotonic()
                if left <= 0 or (self.proc.poll() is not None and not self.reader.is_alive()):
                    raise AssertionError(f"no {state!r} line; got {self.lines}; stderr:\n{self.stderr()}")
                self.cond.wait(min(left, 1.0))

    def last(self) -> dict[str, Any]:
        with self.cond:
            return self.lines[-1] if self.lines else {}

    def alive(self) -> bool:
        return self.proc.poll() is None

    def stop(self, sig: int = signal.SIGTERM, timeout: float = 180.0) -> int:
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
        code = self.proc.wait(timeout)
        self.reader.join(10)
        return code

    def kill(self) -> None:
        """SIGKILL the supervisor only (its children run in their own sessions and survive)."""
        self.stop(signal.SIGKILL, timeout=30)


def start_supervisor(
    paths: FactoryPaths,
    *,
    ports: Mapping[str, int],
    err: Path,
    case: str = CASE,
    poll_s: float = 0.5,
    grace_s: float = 5.0,
    extra: Sequence[str] = (),
) -> SupervisorProcess:
    """`python -I -m mlops_factory.runtime.supervisor start --no-mlflow` with the given review,
    worker (Blue), Green and router ports."""
    argv = [sys.executable, "-I", "-m", "mlops_factory.runtime.supervisor", "start", "--case", case]
    argv += ["--no-mlflow", "--poll-s", str(poll_s), "--grace-s", str(grace_s)]
    for role in ("review", "worker", "router", "green"):
        argv += [f"--{role}-port", str(ports[role])]
    return SupervisorProcess(paths.root, [*argv, *extra], err)
