"""B01: doctor diagnoses and exit codes under simulated conditions."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from mlops_factory import doctor
from mlops_factory.profiles import GIB, get_profile

PROJECT = Path(__file__).resolve().parents[2]


def _probes(**overrides: object) -> doctor.Probes:
    base: dict[str, object] = dict(
        machine=lambda: "arm64",
        mac_ver=lambda: "27.0",
        ram_bytes=lambda: 64 * GIB,
        cpu_count=lambda: 8,
        disk_free_bytes=lambda p: 500 * GIB,
        port_free=lambda port: True,
        tool_version=lambda exe, args: f"{exe} 1.0",
        mps_status=lambda: {"torch": "x", "mps_available": True},
        git_toplevel=lambda p: p.resolve(),
        git_dirty_count=lambda p: 0,
        load_avg=lambda: (1.0, 1.0, 1.0),
    )
    base.update(overrides)
    return doctor.Probes(**base)  # type: ignore[arg-type]


def _by_name(checks: list[doctor.Check]) -> dict[str, doctor.Check]:
    return {c.name: c for c in checks}


def test_healthy_machine_exits_zero(tmp_path: Path) -> None:
    checks = doctor.diagnose(tmp_path, get_profile("lite"), probes=_probes())
    assert doctor.exit_code(checks) == 0


def test_low_disk_fails_and_names_requirement(tmp_path: Path) -> None:
    checks = doctor.diagnose(
        tmp_path, get_profile("standard"), probes=_probes(disk_free_bytes=lambda p: 6 * GIB)
    )
    disk = _by_name(checks)["disk"]
    assert disk.status == "fail"
    assert disk.detail["required_gib"] == 15.0  # 5 GiB OS reserve + 10 GiB cap
    assert doctor.exit_code(checks) == doctor.EXIT_FAIL


def test_low_but_sufficient_disk_warns_for_setup(tmp_path: Path) -> None:
    checks = doctor.diagnose(
        tmp_path, get_profile("lite"), probes=_probes(disk_free_bytes=lambda p: 10 * GIB)
    )
    assert _by_name(checks)["disk"].status == "warn"
    assert doctor.exit_code(checks) == 0


def test_ram_below_profile_fails(tmp_path: Path) -> None:
    checks = doctor.diagnose(tmp_path, get_profile("extended"), probes=_probes(ram_bytes=lambda: 16 * GIB))
    assert _by_name(checks)["memory"].status == "fail"


def test_port_in_use_fails_without_touching_owner(tmp_path: Path) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        checks = doctor.diagnose(tmp_path, get_profile("lite"), ports={"router": port})
        ports = _by_name(checks)["ports"]
        assert ports.status == "fail" and ports.detail["busy"] == {"router": port}
        # the owner keeps listening: doctor never kills other processes
        s.getsockname()
    owned = doctor.diagnose(
        tmp_path,
        get_profile("lite"),
        probes=_probes(port_free=lambda p: False),
        ports={"router": 1234},
        owned_ports=[1234],
    )
    assert _by_name(owned)["ports"].status == "pass"


def test_mps_absent_is_info_not_failure(tmp_path: Path) -> None:
    checks = doctor.diagnose(
        tmp_path,
        get_profile("lite"),
        probes=_probes(mps_status=lambda: {"torch": None, "mps_available": None}),
    )
    assert _by_name(checks)["device"].status == "info"
    assert doctor.exit_code(checks) == 0


def test_contended_host_warns_measurements_are_upper_bounds(tmp_path: Path) -> None:
    checks = doctor.diagnose(
        tmp_path, get_profile("lite"), probes=_probes(load_avg=lambda: (40.0, 30.0, 20.0))
    )
    assert _by_name(checks)["host_load"].status == "warn"
    assert doctor.exit_code(checks) == 0


def test_intel_is_warned_cpu_only(tmp_path: Path) -> None:
    checks = doctor.diagnose(tmp_path, get_profile("lite"), probes=_probes(machine=lambda: "x86_64"))
    assert _by_name(checks)["platform"].status == "warn"


def test_parent_git_records_dirty_count_only(tmp_path: Path) -> None:
    parent = tmp_path
    root = tmp_path / "proj"
    root.mkdir()
    checks = doctor.diagnose(
        root,
        get_profile("lite"),
        probes=_probes(git_toplevel=lambda p: parent.resolve(), git_dirty_count=lambda p: 7),
    )
    git = _by_name(checks)["git"]
    assert git.status == "warn" and git.detail["parent_dirty_entries"] == 7


def test_missing_uv_is_blocking(tmp_path: Path) -> None:
    probes = _probes(tool_version=lambda exe, args: None if exe == "uv" else "1.0")
    checks = doctor.diagnose(tmp_path, get_profile("lite"), probes=probes)
    assert _by_name(checks)["tool:uv"].status == "fail"


def _run(cwd: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    e = {k: v for k, v in os.environ.items() if k != "FACTORY_PROJECT_ROOT"}
    e["PYTHONPATH"] = str(PROJECT / "src")
    e.update(env or {})
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.doctor", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=e,
        timeout=120,
    )


def test_cli_from_subdirectory_and_outside(tmp_path: Path) -> None:
    sub = _run(PROJECT / "docs", "--json", "--ports", "router=1")
    rep = json.loads(sub.stdout)
    assert rep["project_root_name"] == PROJECT.name
    outside = _run(tmp_path, "--json")
    assert outside.returncode == doctor.EXIT_BOUNDARY


def test_cli_unknown_profile_is_usage_error() -> None:
    assert _run(PROJECT, "--profile", "huge").returncode == doctor.EXIT_USAGE


def test_cli_never_prints_environment_secrets() -> None:
    secret = "sk-test-DO-NOT-PRINT-0123456789"
    out = _run(
        PROJECT,
        "--json",
        "--ports",
        "router=1",
        env={"ANTHROPIC_API_KEY": secret, "AWS_SECRET_ACCESS_KEY": secret},
    )
    assert secret not in out.stdout and secret not in out.stderr


@pytest.mark.parametrize("profile", ["lite", "standard", "extended"])
def test_cli_reports_profile(profile: str) -> None:
    out = _run(PROJECT, "--json", "--profile", profile, "--ports", "router=1")
    assert json.loads(out.stdout)["profile"] == profile


@pytest.mark.parametrize("args", [["--bogus"], ["--ports", "router=70000"], ["--ports", "router=x"]])
def test_cli_bad_arguments_are_usage_errors_not_blocking(args: list[str]) -> None:
    assert _run(PROJECT, *args).returncode == doctor.EXIT_USAGE
