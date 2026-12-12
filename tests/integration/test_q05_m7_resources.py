"""Q05-S2 (integration): the M7 processes' RSS and the storage are MEASURED, recorded, and compared with the
active profile's target honestly.

What is measured (real processes, on this machine, under a private tmp project; nothing is assumed):

* `temporal_server`   the supervised `temporal server start-dev` (idle, and its peak while a pipeline runs);
* `pipeline_worker`   the Temporal worker (`factory temporal worker --detach`'s process), idle and its peak
                      together with the stage process it starts (a real `fixture` pipeline run: five stages);
* `console`           `factory console serve` on a fixture project, idle and after a page (no login: reading
                      is open, ADR-0073) has read the main read endpoints 30 times;
* `serving_worker`    `mlops_factory.serving.worker` for a frozen candidate, idle and after 40 predictions
                      (the V04 job path uses this same worker with `--jobs on`: that flag is NOT measured, see
                      `not_measured_items`);
* storage             `.factory` of each project (apparent bytes per top-level directory,
                      `bench.phases.storage`)
                      against the profile's cap.

Process-tree RSS is sampled with `bench.phases.RssSampler` (the Q03 sampler: the peak of the summed RSS of the
root process and its descendants, 0.25 s apart). The SUM compared with the target is the sum of the
components' PEAKS (an upper bound of what runs together, since the peaks are taken at different times);
`concurrent_peak_bytes` is the peak of the sum while every component was alive at once and the pipeline ran.
The target is the active profile's `rss_target_gib` (lite 2 GiB; profiles.py), never changed here. A sum above
the target is a FINDING reported for a human budget decision (ADR-0067), not a test failure; an unmeasured
component is `not_measured` with a reason and never counts as fitting (the verdict is then `partial`).

The record is built ONCE per test session even under plain `pytest -n 4` (a file lock: the first worker
builds the stack and writes `m7-resources.json` in a shared directory, the others read it). To RECORD a
measurement in the repository (the one the report cites, `tests/scenarios/q05-record/m7-resources.json`):

    FACTORY_NO_NETWORK=1 Q05_RECORD_DIR=tests/scenarios/q05-record \\
        uv run --frozen pytest -n 4 tests/integration/test_q05_m7_resources.py

The record is written to `<Q05_RECORD_DIR>/m7-resources.json` by that run only (not otherwise). Its
validator (`validate_record`) is tested on fabricated records: a missing value, an invented total, an
unmeasured component counted as fitting and a verdict that contradicts the numbers are each refused.
The recorded file is re-read and validated by `test_the_recorded_measurement_in_the_repository_*`.

Reproduction on the new path (a Temporal run of the `fixture` case twice in separate projects, then with one
parameter changed; and a parameter search's `tune report --reproduce`) reports MATCH and MISMATCH separately.

Limits: one machine (Apple silicon, 128 GiB RAM, shared with other work: the RSS values do not depend on the
RAM size, the times do); the fixture pipeline and a toy candidate, not the real data or the six cases'
models (their peak RSS is larger: vision and nlp train torch models); the Temporal dev server only; no
x86_64, no MPS (both `not_measured`); no long-running growth (minutes, not hours). A temporal binary that is
missing FAILS these tests (never a skip).
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psutil
import pytest
from filelock import FileLock

from mlops_factory.bench import phases
from mlops_factory.bench.inputs import bodies as make_bodies
from mlops_factory.bench.inputs import dev_requests
from mlops_factory.bench.load import predict_url
from mlops_factory.bench.machine import machine_info
from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration import worker as wk
from mlops_factory.orchestration.stagecache import StageCache
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import GIB, PROFILES, get_profile
from mlops_factory.tracking.env import merge_no_proxy

pytestmark = [pytest.mark.timeout(900)]

ROOT = Path(__file__).resolve().parents[2]
# the deliberately recorded measurement (see the module docstring: Q05_RECORD_DIR)
RECORDED = ROOT / "tests/scenarios/q05-record/m7-resources.json"
SCOPE = "four measured components at fixture scale; not the whole Factory (see not_measured_items)"
COMPONENTS = ("temporal_server", "pipeline_worker", "console", "serving_worker")
STAGES = ["validate", "split", "features", "train", "predict_dev"]
NOT_MEASURED_ITEMS = {
    "serving_worker_jobs_on": "the `--jobs on` serving worker (V04) needs a router and a Temporal job queue; "
    "this test measures the plain serving worker that the job path wraps",
    "x86_64": "no Intel Mac is available; only arm64 was run",
    "mps": "the MPS device is not used by any path measured here (CPU only)",
    "long_run_growth": "the longest run here is minutes; growth over hours is not observed",
    "case_models": "the fixture pipeline and a toy candidate were used, not the six cases' real models",
    "mlflow_server": "the MLflow tracking server (a Factory process of the full stack) is not started here",
    "api_router_supervisor": "the inference router and the runtime supervisor are not started here",
}
IDLE_SETTLE_S = 3.0


def load_scenarios() -> Any:
    """The helpers of the Q05 fault-injection module (project, watchdog, process hygiene, a world)."""
    path = ROOT / "tests/scenarios/test_q05_m7_failures.py"
    spec = importlib.util.spec_from_file_location("q05_scenarios", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["q05_scenarios"] = mod
    spec.loader.exec_module(mod)
    return mod


Q = load_scenarios()


# ----------------------------------------------------------------------------- the record and its validator


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_record(rec: dict[str, Any]) -> list[str]:
    """Every reason `rec` is not an honest measurement record (empty: it is one). The numbers are recomputed
    here from the record's own parts and from `profiles.PROFILES`; nothing is taken on trust."""
    problems: list[str] = []
    profile = rec.get("profile")
    if profile not in PROFILES:
        return [f"unknown profile {profile!r}"]
    target = int(PROFILES[profile].rss_target_gib * GIB)
    if rec.get("target_bytes") != target:
        problems.append(f"target_bytes is not the {profile} profile's target ({target})")
    comps = rec.get("components")
    if not isinstance(comps, dict) or set(comps) != set(COMPONENTS):
        return [*problems, f"components must be exactly {list(COMPONENTS)}"]
    peaks: list[int] = []
    unmeasured: list[str] = []
    for name in COMPONENTS:
        c = comps[name]
        status = c.get("status")
        if status == "measured":
            idle, peak, n = c.get("idle_rss_bytes"), c.get("peak_rss_bytes"), c.get("samples")
            if not (_is_int(idle) and _is_int(peak) and _is_int(n)) or idle <= 0 or peak <= 0:
                problems.append(f"{name}: measured but idle/peak/samples are not positive integers")
                continue
            if peak < idle or n < 2:
                problems.append(f"{name}: peak below idle, or fewer than two samples")
            if not c.get("pids") or not c.get("how"):
                problems.append(f"{name}: measured without the processes and the method")
            again = c.get("os_reread_rss_bytes")  # an independent read of the process tree from the OS
            if not _is_int(again) or again <= 0 or again < 0.3 * idle or again > 1.5 * peak:
                problems.append(
                    f"{name}: the independent OS re-read is missing or far from the sampled values"
                )
            peaks.append(peak)
        elif status == "not_measured":
            if any(c.get(k) is not None for k in ("idle_rss_bytes", "peak_rss_bytes")):
                problems.append(f"{name}: not_measured but carries a value")
            if not str(c.get("reason") or "").strip():
                problems.append(f"{name}: not_measured without a reason")
            unmeasured.append(name)
        else:
            problems.append(f"{name}: status must be measured or not_measured, not {status!r}")
    total = sum(peaks)
    if rec.get("sum_of_peaks_bytes") != total:
        problems.append("sum_of_peaks_bytes is not the sum of the measured components' peaks")
    if sorted(rec.get("unmeasured_components", [])) != sorted(unmeasured):
        problems.append("unmeasured_components does not list exactly the not_measured components")
    verdict = rec.get("verdict")
    items0 = rec.get("not_measured_items")
    partial = bool(unmeasured) or not isinstance(items0, dict) or bool(items0)
    result = "within_target" if total <= target else "over_target"
    if partial and verdict != "partial_not_all_measured":
        problems.append("something is not measured, so the verdict can only be partial_not_all_measured")
    if not partial and verdict != result:
        problems.append("the verdict contradicts the sum and the target")
    comparison = rec.get("comparison")
    if not isinstance(comparison, dict) or comparison.get("result") != result or not comparison.get("scope"):
        problems.append("comparison must state the result of sum-vs-target (recomputed) and its scope")
    over = total > target
    if rec.get("over_target") is not over:
        problems.append("over_target contradicts the sum and the target")
    finding = rec.get("finding_for_human")
    if over and not (isinstance(finding, str) and "budget" in finding and profile in finding):
        problems.append("the sum is over the target but no finding names the budget decision for a human")
    if not over and finding is not None:
        problems.append("a finding is reported although the sum is within the target")
    conc = rec.get("concurrent_peak_bytes")
    if conc is not None and (not _is_int(conc) or conc <= 0):
        problems.append("concurrent_peak_bytes must be a positive integer or null")
    table = rec.get("profile_table")
    if not isinstance(table, dict) or set(table) != set(PROFILES):
        problems.append("profile_table must compare the sum with every profile")
    else:
        for name, row in table.items():
            want = int(PROFILES[name].rss_target_gib * GIB)
            if row.get("target_bytes") != want or row.get("within") is not (total <= want):
                problems.append(f"profile_table[{name}] does not match profiles.py and the sum")
    items = rec.get("not_measured_items")
    if not isinstance(items, dict) or not set(NOT_MEASURED_ITEMS) <= set(items):
        problems.append("the items that were not measured are not all listed with reasons")
    elif any(not str(v).strip() for v in items.values()):
        problems.append("a not_measured item has no reason")
    stores = rec.get("storage")
    if not isinstance(stores, dict) or not stores:
        problems.append("storage was not measured")
    else:
        cap = int(PROFILES[profile].storage_cap_gib * GIB)
        for label, s in stores.items():
            ok = _is_int(s.get("factory_bytes")) and s["factory_bytes"] >= 0
            if not ok or s.get("cap_bytes") != cap or s.get("within_cap") is not (s["factory_bytes"] <= cap):
                problems.append(f"storage[{label}] is not a measured size compared with the {profile} cap")
    return problems


# ----------------------------------------------------------------------------- the measurement


def _sample_roles(roles: dict[str, phases.Proc], seconds: float) -> dict[str, Any]:
    """Idle RSS of each component (the maximum over `seconds`) and of all of them together."""
    per: dict[str, phases.RssSampler] = {n: phases.RssSampler([p], interval_s=0.25) for n, p in roles.items()}
    together = phases.RssSampler(list(roles.values()), interval_s=0.25)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for s in per.values():
            s.sample()
        together.sample()
        time.sleep(0.25)
    return {"per": {n: s.peak_total for n, s in per.items()}, "together": together.peak_total}


def _component(
    name: str, sampler: phases.RssSampler, idle: int, how: str, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    res = sampler.result(PROFILES["lite"])
    return {
        "status": "measured",
        "idle_rss_bytes": int(idle),
        "peak_rss_bytes": int(max(sampler.peak_total, idle)),
        "samples": int(sampler.samples),
        "pids": [p["pid"] for p in res["processes"]],
        "roles_peak_bytes": res["peak_by_role_bytes"],
        "how": how,
        **(extra or {}),
    }


def _tree_rss(pid: int) -> int:
    root = psutil.Process(pid)
    total = 0
    for p in [root, *root.children(recursive=True)]:
        with contextlib.suppress(psutil.Error):
            total += int(p.memory_info().rss)
    return total


def build_record(base: Path, profile_name: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Start every component for real, run a pipeline, a console session and predictions, and measure."""
    from mlops_factory.console import e2echeck as e2e
    from mlops_factory.testing import anomaly_demo as ta

    profile = get_profile(profile_name)
    root = Q.make_project(base / "pipe")  # the project is base/pipe/proj
    w = Q.World(base, root, FactoryPaths(root), queue=Q.TASK_QUEUE)
    stores: dict[str, FactoryPaths] = {"pipeline_project": w.paths}
    cleanup: list[Any] = []
    started: dict[str, Any] = {}
    try:
        # ---- Temporal server and worker (the product's own start paths)
        handle = w.start_server()
        started["server"] = handle
        rec_worker = wk.start_detached(w.root, handle.address, timeout_s=180)
        cleanup.append(lambda: wk.stop_worker(w.factory, grace_s=30))
        cleanup.append(lambda: rt.stop_server(w.factory, grace_s=10))

        # ---- the console on a fixture project (a real process)
        from mlops_factory.testing.kits.approval import shared_template

        template = shared_template(tmp_path_factory)
        project = e2e.build_fixture_project(base / "console-world", template=template)
        cleanup.append(project.close)
        port = e2e.free_port()
        console = e2e.ConsoleProcess(project.root, port, base / "console.log", secrets=project.secrets())
        console.start()
        cleanup.append(console.stop)
        stores["console_project"] = project.paths

        # ---- the serving worker for a frozen candidate (a real process; the Q03 bench starts it)
        from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate

        sroot = ta.make_project(base / "serving")
        ta.stage_inputs(sroot)
        store = ta.local_store(sroot)
        ta.train(sroot, store)
        cand = freeze_candidate(
            sroot, "iforest", store, request_id="req-q05", budget_reservation_id="res-q05"
        )
        spaths = FactoryPaths(sroot)
        sport = e2e.free_port()
        sp, cold = phases.cold_load(
            phases.worker_argv(cand.digest, sport),
            env=phases.child_env(spaths, profile),
            cwd=sroot,
            base_url=f"http://127.0.0.1:{sport}",
            expect_candidate=cand.digest,
            log=base / "serving.log",
            timeout_s=180,
        )
        cleanup.append(sp.stop)
        assert cold["state"] == "ready", cold
        stores["serving_project"] = spaths

        # ---- who is who (verified processes: pid + start time)
        roles = {
            "temporal_server": phases.Proc("temporal_server", handle.pid, handle.create_time),
            "pipeline_worker": phases.Proc("pipeline_worker", rec_worker.pid, rec_worker.create_time),
            "console": phases.Proc.of("console", console.proc.pid),
            "serving_worker": sp.as_proc("serving_worker"),
        }
        time.sleep(IDLE_SETTLE_S)
        idle = _sample_roles(roles, 3.0)

        # ---- load: a real pipeline run, a console session, predictions; everything alive at once
        sampler_all = phases.RssSampler(list(roles.values()), interval_s=0.25)
        per = {n: phases.RssSampler([p], interval_s=0.25) for n, p in roles.items()}
        for s in per.values():
            s.__enter__()
        sampler_all.__enter__()
        try:
            run = w.cli(
                "temporal", "run", "fixture", "--scope", "profile:lite", "--timeout", "300", timeout=360
            )
            assert run.returncode == 0, run.stdout + run.stderr
            run_doc = json.loads(run.stdout)
            assert run_doc["state"] == "succeeded" and run_doc["training_runs"] == 1

            origin = f"http://127.0.0.1:{port}"
            conn = _Http(port)
            status, hdrs, _ = conn.call("GET", "/api/csrf", {}, None)  # a page's first request (no login)
            assert status == 200
            auth = {"Cookie": hdrs["set-cookie"].split(";", 1)[0], "Origin": origin}
            for _ in range(30):
                for path in ("/api/overview", "/api/cases", "/api/candidates", "/api/ledger/jobs"):
                    status, _, _ = conn.call("GET", path, auth, None)
                    assert status == 200, path

            records, _ = dev_requests(spaths, cand.digest, limit=64)
            body_list, _shape = make_bodies(records, records_per_request=1)
            url = predict_url(f"http://127.0.0.1:{sport}", mode="worker", case="anomaly_demo")
            warm = phases.warm_predict(url, body_list, n=40, warmup=5)
            assert warm["outcomes"] == {"ok": 40}, warm
            time.sleep(1.0)
        finally:
            sampler_all.__exit__(None, None, None)
            for s in per.values():
                s.__exit__(None, None, None)

        # ---- an independent read of each process tree from the OS (psutil, not the sampler), taken while
        # every component is still alive; the validator compares it with the sampled values
        reread = {n: _tree_rss(p.pid) for n, p in roles.items()}

        # ---- the record
        info = machine_info()
        rec: dict[str, Any] = {
            "schema_version": "factory.m7-resources/v1",
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "profile": profile.name,
            "target_bytes": int(profile.rss_target_gib * GIB),
            "machine": info,
            "load_average": os.getloadavg(),
            "temporal": {"version": handle.version, "address_kind": "loopback"},
            "pipeline_run": {"state": run_doc["state"], "training_runs": run_doc["training_runs"]},
            "serving_cold_load_s": cold.get("cold_load_s"),
            "predictions": warm["requests"],
            "components": {},
        }
        how = {
            "temporal_server": "RssSampler over the server process tree (idle: max of 12 samples over 3 s; "
            "peak: during a pipeline run and the other load)",
            "pipeline_worker": "RssSampler over the worker and its descendants (the stage process included)",
            "console": "RssSampler over the console process; load: a page of the open console (no login), "
            "120 reads",
            "serving_worker": "RssSampler over the serving worker; load: 40 predictions after 5 warm-ups",
        }
        for name in COMPONENTS:
            rec["components"][name] = _component(
                name,
                per[name],
                idle["per"][name],
                how[name],
                {"os_reread_rss_bytes": int(reread[name])},
            )
        peaks = [c["peak_rss_bytes"] for c in rec["components"].values()]
        total = sum(peaks)
        target = rec["target_bytes"]
        rec["sum_of_peaks_bytes"] = total
        rec["concurrent_peak_bytes"] = int(max(sampler_all.peak_total, idle["together"]))
        rec["concurrent_idle_bytes"] = int(idle["together"])
        rec["unmeasured_components"] = []
        rec["over_target"] = total > target
        # the verdict is partial while anything is not measured (always, here: see not_measured_items);
        # the comparison of the measured sum with the target is stated on its own, with its scope
        rec["verdict"] = "partial_not_all_measured"
        rec["comparison"] = {"result": "over_target" if total > target else "within_target", "scope": SCOPE}
        rec["sampling"] = {
            "interval_s": 0.25,
            "limit": "RSS is sampled every 0.25 s; a spike shorter than that can be missed, so a peak is "
            "a lower bound of the true peak",
        }
        rec["finding_for_human"] = (
            f"the measured sum of component peaks ({total / GIB:.2f} GiB) exceeds the {profile.name} "
            f"profile's Factory RSS target ({target / GIB:.2f} GiB); a budget decision is a human's "
            "(ADR-0067): the target was not changed"
            if total > target
            else None
        )
        rec["profile_table"] = {
            n: {
                "target_bytes": int(p.rss_target_gib * GIB),
                "within": total <= int(p.rss_target_gib * GIB),
                "concurrent_within": rec["concurrent_peak_bytes"] <= int(p.rss_target_gib * GIB),
            }
            for n, p in PROFILES.items()
        }
        rec["not_measured_items"] = dict(NOT_MEASURED_ITEMS)
        rec["storage"] = {}
        for label, p in stores.items():
            s = phases.storage(p, profile)
            rec["storage"][label] = {
                "factory_bytes": s["factory_bytes"],
                "cap_bytes": s["cap_bytes"],
                "within_cap": s["within_cap"],
                "by_dir_bytes": s["by_dir_bytes"],
            }
        rec["storage"]["temporal_db_bytes_pipeline_project"] = _file_storage(
            rt.layout_for(w.factory).db, profile
        )
        return rec
    finally:
        for fn in reversed(cleanup):
            with contextlib.suppress(Exception):
                fn()


def _file_storage(db: Path, profile: Any) -> dict[str, Any]:
    size = db.stat().st_size
    cap = int(profile.storage_cap_gib * GIB)
    return {"factory_bytes": size, "cap_bytes": cap, "within_cap": size <= cap, "note": "temporal.db alone"}


class _Http:
    def __init__(self, port: int) -> None:
        self.port = port

    def call(
        self, method: str, path: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> tuple[int, dict[str, str], str]:
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        raw = json.dumps(body).encode() if body is not None else None
        send = {"Host": f"127.0.0.1:{self.port}", **headers}
        if raw is not None:
            send["Content-Type"] = "application/json"
        try:
            conn.request(method, path, body=raw, headers=send)
            resp = conn.getresponse()
            text = resp.read().decode("utf-8", "replace")
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, text
        finally:
            conn.close()


def _build_with_hygiene(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One measurement of the whole stack: the watchdog, the build, the stop of every component, and a
    failure if any process of this build's tmp dir is left."""
    mp = pytest.MonkeyPatch()
    mp.setenv("no_proxy", merge_no_proxy(None))
    mp.setenv("NO_PROXY", merge_no_proxy(None))
    base = tmp_path_factory.mktemp("q05-resources").resolve()
    watchdog = Q.start_watchdog(base)
    try:
        return build_record(base, "lite", tmp_path_factory)
    finally:
        mp.undo()
        Q.finish_watchdog(base, watchdog)


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """The measured record, built ONCE per test session even under `pytest -n 4` (no `--dist loadgroup`):
    the worker that takes the file lock first builds the stack, writes `m7-resources.json` into a shared
    directory and a marker; every other worker waits for the lock and reads that file. Nobody else ever
    writes it. With `Q05_RECORD_DIR=<dir>` the builder also writes the record to `<dir>/m7-resources.json`
    (that is how the recorded measurement is made, see the module docstring)."""
    Q.temporal_binary_or_fail()
    base = tmp_path_factory.getbasetemp()
    shared = (base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base) / "q05-resources-shared"
    shared.mkdir(parents=True, exist_ok=True)
    record, marker = shared / "m7-resources.json", shared / "built"
    with FileLock(str(shared) + ".lock", timeout=1500):
        if not marker.is_file():
            rec = _build_with_hygiene(tmp_path_factory)
            text = json.dumps(rec, indent=1, sort_keys=True, default=str)
            record.write_text(text)
            keep = os.environ.get("Q05_RECORD_DIR")
            if keep:
                Path(keep).mkdir(parents=True, exist_ok=True)
                (Path(keep) / "m7-resources.json").write_text(text)
            marker.write_text("built")
    rec = json.loads(record.read_text())
    rec["_path"] = str(record)
    yield rec


# ----------------------------------------------------------------------------- S2


def test_every_component_is_measured_recorded_and_compared_with_the_profile_target(
    measured: dict[str, Any],
) -> None:
    on_disk = json.loads(Path(measured["_path"]).read_text())  # (the shared file, written by ONE worker)
    assert validate_record(on_disk) == [], validate_record(on_disk)
    for name in COMPONENTS:
        c = on_disk["components"][name]
        assert c["status"] == "measured", (name, c)  # nothing here is unmeasured: all four were started
        assert c["peak_rss_bytes"] >= c["idle_rss_bytes"] > 20 * 1024 * 1024, (name, c)  # a process, not a 0
        assert c["samples"] >= 12 and c["pids"], name
    # an independent read from the OS (psutil over each process tree, not the sampler), taken while all four
    # were alive, is the size of a real process and agrees with the sampled values
    for name in COMPONENTS:
        c = on_disk["components"][name]
        assert 0.3 * c["idle_rss_bytes"] <= c["os_reread_rss_bytes"] <= 1.5 * c["peak_rss_bytes"], name
    assert on_disk["sum_of_peaks_bytes"] == sum(c["peak_rss_bytes"] for c in on_disk["components"].values())
    assert on_disk["concurrent_peak_bytes"] >= max(
        c["idle_rss_bytes"] for c in on_disk["components"].values()
    )
    # the comparison is the honest one: recomputed here from profiles.py, over target is a finding
    lite = PROFILES["lite"]
    target = int(lite.rss_target_gib * GIB)
    over = on_disk["sum_of_peaks_bytes"] > target
    assert on_disk["over_target"] is over and on_disk["target_bytes"] == target
    # something is not measured (see not_measured_items), so the verdict is partial; the comparison of the
    # measured sum with the target is stated separately, with its scope
    assert on_disk["verdict"] == "partial_not_all_measured"
    assert on_disk["comparison"]["result"] == ("over_target" if over else "within_target")
    assert "not the whole Factory" in on_disk["comparison"]["scope"]
    assert on_disk["sampling"]["interval_s"] == 0.25 and "lower bound" in on_disk["sampling"]["limit"]
    if over:
        assert "budget" in on_disk["finding_for_human"] and "human" in on_disk["finding_for_human"]
    else:
        assert on_disk["finding_for_human"] is None
    # what is not measured is listed with a reason; nothing unmeasured is called ok
    assert set(NOT_MEASURED_ITEMS) <= set(on_disk["not_measured_items"])
    assert all(v.strip() for v in on_disk["not_measured_items"].values())
    # storage: measured for every project, compared with the cap
    for label in ("pipeline_project", "console_project", "serving_project"):
        s = on_disk["storage"][label]
        assert s["factory_bytes"] > 0 and s["cap_bytes"] == int(lite.storage_cap_gib * GIB), label
        assert s["within_cap"] is (s["factory_bytes"] <= s["cap_bytes"])
        assert s["factory_bytes"] == sum(s["by_dir_bytes"].values()), label
    assert on_disk["storage"]["temporal_db_bytes_pipeline_project"]["factory_bytes"] > 0
    # the machine and the load are recorded (a number without its conditions is not a measurement)
    assert on_disk["machine"]["arch"] and on_disk["machine"]["ram_bytes"] and on_disk["load_average"]
    assert on_disk["pipeline_run"] == {"state": "succeeded", "training_runs": 1}
    # a console session and predictions really happened during the sampling
    assert on_disk["predictions"] == 40
    print(
        "Q05_RESOURCES",
        json.dumps({k: v for k, v in on_disk.items() if k != "storage"}, sort_keys=True)[:3000],
    )


def test_the_validator_rejects_missing_invented_and_contradictory_records(measured: dict[str, Any]) -> None:
    import copy

    good = json.loads(Path(measured["_path"]).read_text())
    assert validate_record(good) == []

    def broken(edit: Any) -> list[str]:
        doc = copy.deepcopy(good)
        edit(doc)
        return validate_record(doc)

    # a value is missing
    assert broken(lambda d: d["components"]["console"].pop("peak_rss_bytes"))
    assert broken(lambda d: d["components"]["console"].update(idle_rss_bytes=None))
    assert broken(lambda d: d["components"].pop("serving_worker"))
    assert broken(lambda d: d["components"]["temporal_server"].update(idle_rss_bytes=0))
    # an invented total (the sum is recomputed from the parts)
    assert broken(lambda d: d.update(sum_of_peaks_bytes=d["sum_of_peaks_bytes"] // 2))
    assert broken(lambda d: d.update(target_bytes=d["target_bytes"] * 4))

    # an unmeasured component presented as measured-and-fine, or measured with a value it cannot have
    def unmeasured_ok(d: dict[str, Any]) -> None:
        d["components"]["console"].update(
            status="not_measured", idle_rss_bytes=None, peak_rss_bytes=None, reason="skipped"
        )
        d["verdict"] = "within_target"  # not allowed: something was not measured
        d["unmeasured_components"] = ["console"]
        d["comparison"]["result"] = "within_target"

    assert broken(unmeasured_ok)
    assert broken(lambda d: d["components"]["console"].update(status="not_measured", reason=""))
    assert broken(lambda d: d["components"]["console"].update(status="ok"))
    # a verdict or finding that contradicts the numbers
    assert broken(lambda d: d.update(verdict="within_target"))  # anything unmeasured: only partial
    assert broken(
        lambda d: d["comparison"].update(result="over_target" if not d["over_target"] else "within_target")
    )
    assert broken(lambda d: d.pop("comparison"))
    assert broken(lambda d: d["components"]["console"].pop("os_reread_rss_bytes"))
    assert broken(lambda d: d["components"]["console"].update(os_reread_rss_bytes=1))
    assert broken(lambda d: d.update(over_target=not d["over_target"]))
    if good["over_target"]:
        assert broken(lambda d: d.update(finding_for_human=None))
    else:
        assert broken(lambda d: d.update(finding_for_human="budget lite human"))
    # a limit hidden or a measurement dropped
    assert broken(lambda d: d["not_measured_items"].pop("x86_64"))
    assert broken(lambda d: d["profile_table"].pop("lite"))
    assert broken(
        lambda d: d["storage"]["pipeline_project"].update(
            within_cap=not d["storage"]["pipeline_project"]["within_cap"]
        )
    )
    assert broken(lambda d: d.pop("storage"))

    # a record that says "not measured" honestly is valid (and is never `within_target`)
    def honest_partial(d: dict[str, Any]) -> None:
        d["components"]["serving_worker"].update(
            status="not_measured",
            idle_rss_bytes=None,
            peak_rss_bytes=None,
            samples=None,
            pids=None,
            reason="the worker could not be started on this machine",
        )
        d["unmeasured_components"] = ["serving_worker"]
        d["verdict"] = "partial_not_all_measured"
        peaks = [c["peak_rss_bytes"] for c in d["components"].values() if c["status"] == "measured"]
        d["sum_of_peaks_bytes"] = sum(peaks)
        d["over_target"] = d["sum_of_peaks_bytes"] > d["target_bytes"]
        d["comparison"]["result"] = "over_target" if d["over_target"] else "within_target"
        d["finding_for_human"] = "budget decision for a human on profile lite" if d["over_target"] else None
        for row in d["profile_table"].values():
            row["within"] = d["sum_of_peaks_bytes"] <= row["target_bytes"]

    assert broken(honest_partial) == []


def test_a_sum_over_the_target_is_a_finding_for_a_human_not_a_pass_and_not_a_failure(
    measured: dict[str, Any],
) -> None:
    """The measured sum is within the lite target on this machine, so the over-target path is exercised on
    the measured record scaled up (a synthetic record, never presented as a measurement): it is valid only
    with the comparison `over_target` and a finding that names the budget decision as a human's; without the
    finding, or with the comparison called `within_target`, it is refused. The scaled record also shows
    which profiles it fits."""
    import copy

    good = json.loads(Path(measured["_path"]).read_text())

    def scaled(factor: int, *, finding: str | None, result: str) -> dict[str, Any]:
        d = copy.deepcopy(good)
        for c in d["components"].values():
            for key in ("peak_rss_bytes", "idle_rss_bytes", "os_reread_rss_bytes"):
                c[key] *= factor
        total = sum(c["peak_rss_bytes"] for c in d["components"].values())
        d["sum_of_peaks_bytes"] = total
        d["over_target"] = total > d["target_bytes"]
        d["comparison"]["result"] = result
        d["finding_for_human"] = finding
        for row in d["profile_table"].values():
            row["within"] = total <= row["target_bytes"]
        return d

    said = "the sum exceeds the lite profile's target: a budget decision for a human (ADR-0067)"
    over = scaled(4, finding=said, result="over_target")
    assert over["sum_of_peaks_bytes"] > over["target_bytes"]
    assert validate_record(over) == []  # reported explicitly: valid
    assert over["profile_table"]["lite"]["within"] is False
    assert validate_record(scaled(4, finding=None, result="over_target"))  # silent: refused
    assert validate_record(scaled(4, finding=said, result="within_target"))  # called fine: refused
    assert validate_record(scaled(4, finding="over", result="over_target"))  # no budget decision named


def test_the_recorded_measurement_in_the_repository_is_a_valid_honest_record(
    measured: dict[str, Any],  # (ordering only: a recording run has finished writing the file first)
) -> None:
    """The measurement the report cites (`tests/scenarios/q05-record/m7-resources.json`) was written
    deliberately by the documented command (Q05_RECORD_DIR=tests/scenarios/q05-record, see the module
    docstring), is re-read here, and passes the same validator: four measured components, the recomputed
    sum, the verdict `partial_not_all_measured`, the comparison with the lite target and what was not
    measured. A missing file FAILS (an unrecorded measurement is not a measurement)."""
    assert RECORDED.is_file(), f"run the documented command to record the measurement: {RECORDED}"
    rec = json.loads(RECORDED.read_text())
    assert rec["schema_version"] == "factory.m7-resources/v1"
    assert validate_record(rec) == [], validate_record(rec)
    assert rec["verdict"] == "partial_not_all_measured" and rec["unmeasured_components"] == []
    assert set(rec["components"]) == set(COMPONENTS)
    assert set(NOT_MEASURED_ITEMS) <= set(rec["not_measured_items"])


# ----------------------------------------------------------------------------- reproduction


def _binary_digests(root: Path) -> dict[str, str]:
    """stage -> output path -> digest, for the outputs that are not run records (no JSON: those carry ids)."""
    out: dict[str, str] = {}
    cache = StageCache(root, "fixture")
    for stage in STAGES:
        record = cache.read(stage)
        assert record is not None, stage
        for o in record.outputs:
            if not o.path.endswith(".json"):
                out[f"{stage}:{o.path}"] = o.digest
    return out


def test_reproduction_on_the_new_path_reports_a_match_and_a_mismatch_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same `fixture` project trained twice through Temporal, in two separate projects, gives byte-equal
    models, features and predictions (MATCH); with one training parameter changed it does not (MISMATCH,
    reported on its own). Both are measured, neither is assumed. The six cases' equivalence with the retired
    DVC baseline is J04's own test, run as a measurement command (see the measurement report)."""
    Q.temporal_binary_or_fail()
    monkeypatch.setenv("no_proxy", merge_no_proxy(None))
    monkeypatch.setenv("NO_PROXY", merge_no_proxy(None))
    base = tmp_path.resolve()
    watchdog = Q.start_watchdog(base)
    worlds: list[Any] = []
    try:
        digests: dict[str, dict[str, str]] = {}
        for label, scale in (("a", 1.0), ("b", 1.0), ("c", 1.7)):
            root = Q.make_project(base / label)
            if scale != 1.0:  # the third project differs in one training parameter
                from mlops_factory.pipelines.runner import render

                render(
                    root,
                    "fixture",
                    {
                        "assets": ["fixture-split"],
                        "features": Q.FEATS,
                        "train": {"scale": scale},
                        "device": "cpu",
                    },
                    contract_case="anomaly_demo",
                )
            w = Q.World(base / label, root, FactoryPaths(root), queue=Q.TASK_QUEUE)
            worlds.append(w)
            w.start_server()
            wk.start_detached(root, w.address, timeout_s=180)
            run = w.cli(
                "temporal", "run", "fixture", "--scope", "profile:lite", "--timeout", "300", timeout=360
            )
            assert run.returncode == 0, run.stdout + run.stderr
            assert json.loads(run.stdout)["training_runs"] == 1
            digests[label] = _binary_digests(root)
            wk.stop_worker(w.factory, grace_s=30)
            rt.stop_server(w.factory, grace_s=10)
    finally:
        for w in worlds:
            with contextlib.suppress(Exception):
                wk.stop_worker(w.factory, grace_s=5)
            with contextlib.suppress(Exception):
                rt.stop_server(w.factory, grace_s=5)
        Q.finish_watchdog(base, watchdog)
    a, b, c = digests["a"], digests["b"], digests["c"]
    assert a and set(a) == set(b) == set(c)
    match = sorted(k for k in a if a[k] == b[k])
    mismatch_ab = sorted(k for k in a if a[k] != b[k])
    assert mismatch_ab == [], mismatch_ab  # MATCH: two runs of the same project agree on every output
    mismatch_ac = sorted(k for k in a if a[k] != c[k])
    assert any(
        k.startswith("train:") or k.startswith("predict_dev:") for k in mismatch_ac
    )  # MISMATCH is seen
    assert not any(k.startswith(("validate:", "split:", "features:")) for k in mismatch_ac)  # only downstream
    print("Q05_REPRODUCTION", json.dumps({"match": len(match), "mismatch_changed_param": mismatch_ac}))


def test_a_parameter_search_reproduces_and_a_wrong_seed_is_not_reproducible(tmp_path: Path) -> None:
    """`tune report --reproduce` on a real search loop (the stand-in trial runner of N03; the controller,
    ledger, Optuna study and evaluator are real): MATCH exits 0; seeds that cannot rebuild the recorded space
    exit 2 (`not_reproducible`, never a match). A recorded history that disagrees with its sampler is a
    MISMATCH (exit 1): that case is N03's own forged-ledger test, which is run with this one."""
    path = ROOT / "tests/integration/test_n03_tuning_evidence.py"
    spec = importlib.util.spec_from_file_location("q05_n03_helpers", path)
    assert spec is not None and spec.loader is not None
    n03 = importlib.util.module_from_spec(spec)
    sys.modules["q05_n03_helpers"] = n03
    spec.loader.exec_module(n03)
    base = Path(n03.ta.make_project(tmp_path / "base", n=n03.ROWS))
    n03._policy(base)
    root = n03.project(base, tmp_path / "proj")
    out = n03.search(root, "req-q05")
    assert out["state"] == "frozen" and out["final"]["reason"] == "trial_cap"
    text, code = n03.rpt.report_command(root, "req-q05", reproduce_it=True)
    doc = json.loads(text)
    assert code == 0 and doc["reproduction"]["status"] == "match"
    assert doc["reproduction"]["studies"][0]["space_digest_verified"] is True
    assert doc["optimism"] == n03.OPT  # the dev values are shown as optimistic
    text, code = n03.rpt.report_command(root, "req-q05", reproduce_it=True, seeds=[999])
    assert code == 2 and json.loads(text)["reproduction"]["status"] == "not_reproducible"
    print("Q05_TUNING_REPRO", json.dumps({"match_exit": 0, "wrong_seed_exit": 2}))
