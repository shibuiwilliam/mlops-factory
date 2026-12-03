"""`doctor`: diagnose the Mac, the project boundary and the toolchain (B01).

Stdlib-only so it runs before `make setup`. Never prints environment
variables or anything outside an explicit allowlist of facts.

Exit codes (docs/dev/adr/0001):
  0  no blocking failure (warnings/info allowed)
  2  at least one blocking check failed
  3  project boundary error (no project root)
  64 usage error (unknown profile, bad argument)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.paths import FactoryPaths, ProjectRootError, dir_size_bytes, find_project_root
from mlops_factory.profiles import GIB, Profile, get_profile

EXIT_OK, EXIT_FAIL, EXIT_BOUNDARY, EXIT_USAGE = 0, 2, 3, 64
DEFAULT_PORTS: dict[str, int] = {
    "mlflow": 5001,
    "router": 8000,
    "blue": 8101,
    "green": 8102,
    "ops": 8200,
}
# M7 ports. Information only: the real services come in later tasks and refuse to start on a busy port
# without touching its owner. 8300 is the console (it overlaps none of the ports above). Temporal's
# defaults 7233 (gRPC) and 8233 (UI) were held by Docker on the measured machine (Z01, S1-11), so
# Temporal is started on other ports.
CONSOLE_PORT = 8300
TEMPORAL_DEFAULT_PORTS: dict[str, int] = {"temporal_grpc": 7233, "temporal_ui": 8233}
# Node that the measured frontend toolchain accepts: vitest 5 needs ^22.12 or ^24, vite 8 needs
# ^20.19 or >=22.12, and the pinned ESLint 10 / jsdom 29 need ^22.13 (console/package.json engines, Y03;
# docs/dev/report/m7-spike.md S3-03; the spike ran v22.14.0).
NODE_MIN = (22, 13)
NODE_SUPPORTED_MAJORS = (22, 24)
# Where Homebrew puts the OpenMP runtime that the xgboost and lightgbm wheels load through
# `@rpath/libomp.dylib` and do not bundle (Z01 S2-06..S2-08). Apple Silicon, then Intel.
LIBOMP_DIRS: tuple[str, ...] = ("/opt/homebrew/opt/libomp/lib", "/usr/local/opt/libomp/lib")
LIBOMP_FIX = "brew install libomp"
GUARANTEES = {
    "native": (
        "同一OSユーザーで動くため、ディレクトリ分割・hash・hook・readonly属性は論理分離に留まる。"
        "悪意ある同一ユーザーからの秘匿・改ざん防止は保証しない。"
    ),
    "isolated": (
        "Colima/Lima等のLinux VMと制限された実行主体で候補を動かすCPU評価経路（Q02で検証）。"
        "host管理者は信頼境界の外にある。"
    ),
}


@dataclass
class Check:
    name: str
    status: str  # pass | warn | fail | info
    message: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Probes:
    """Injectable system probes; tests replace these to simulate conditions."""

    machine: Callable[[], str] = platform.machine
    mac_ver: Callable[[], str] = lambda: platform.mac_ver()[0]
    ram_bytes: Callable[[], int | None] = lambda: _sysctl_int("hw.memsize")
    cpu_count: Callable[[], int | None] = os.cpu_count
    disk_free_bytes: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free
    port_free: Callable[[int], bool] = lambda port: _port_free(port)
    tool_version: Callable[[str, Sequence[str]], str | None] = lambda exe, args: _tool_version(exe, args)
    mps_status: Callable[[], dict[str, Any]] = lambda: _mps_status()
    git_toplevel: Callable[[Path], Path | None] = lambda p: _git_toplevel(p)
    git_dirty_count: Callable[[Path], int | None] = lambda p: _git_dirty_count(p)
    load_avg: Callable[[], tuple[float, float, float] | None] = lambda: _load_avg()
    which: Callable[[str], str | None] = lambda exe: shutil.which(exe)
    find_libomp: Callable[[], str | None] = lambda: _find_libomp()


def _sysctl_int(key: str) -> int | None:
    try:
        out = subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
        return int(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            return None


def _load_avg() -> tuple[float, float, float] | None:
    try:
        return os.getloadavg()
    except OSError:
        return None


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


TOOL_TIMEOUT_SECONDS = 15.0
BROKEN = "unavailable:"
"""Prefix of what `tool_version` returns for a tool that is on PATH but gave no usable version
(`unavailable:timeout`, `unavailable:oserror`, `unavailable:exit-<n>`, `unavailable:no-output`). `None`
means the tool is absent. Never the environment, only a reason code."""


def _tool_version(exe: str, args: Sequence[str]) -> str | None:
    path = shutil.which(exe)
    if path is None:
        return None
    try:
        proc = subprocess.run(
            [path, *args],
            capture_output=True,
            text=True,
            timeout=TOOL_TIMEOUT_SECONDS,
            env={"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")},
        )
    except subprocess.TimeoutExpired:
        return BROKEN + "timeout"
    except (OSError, subprocess.SubprocessError):
        return BROKEN + "oserror"
    if proc.returncode != 0:
        return f"{BROKEN}exit-{proc.returncode}"
    text = proc.stdout.strip().splitlines()
    return text[0][:120] if text else BROKEN + "no-output"


def _find_libomp() -> str | None:
    for directory in LIBOMP_DIRS:
        candidate = Path(directory) / "libomp.dylib"
        if candidate.is_file():
            return str(candidate)
    return None


def _display_path(path: str) -> str:
    """A path for the report without the user's home directory name."""
    home = os.path.expanduser("~")
    return "~" + path[len(home) :] if home != "~" and path.startswith(home + os.sep) else path


def _node_version(text: str | None) -> tuple[int, int] | None:
    """(major, minor) of `node --version` output such as `v22.14.0`; None if it does not parse."""
    if text is None:
        return None
    head = text.strip().lstrip("v").split(".")
    try:
        return int(head[0]), int(head[1])
    except (ValueError, IndexError):
        return None


def _node_problem(parsed: tuple[int, int] | None) -> str | None:
    """Why a node version is not supported, or None. The measured constraint is `^22.13 || ^24`
    (vitest 5, docs/dev/report/m7-spike.md S3-03): 23.x and 25+ were not measured, so they are
    unsupported rather than silently accepted."""
    if parsed is None:
        return "unparseable"
    major, minor = parsed
    if major < NODE_MIN[0] or (major == NODE_MIN[0] and minor < NODE_MIN[1]):
        return "too_old"
    if major in NODE_SUPPORTED_MAJORS:
        return None
    return "unsupported_major"


def _mps_status() -> dict[str, Any]:
    try:
        import torch
    except Exception:  # noqa: BLE001 - torch absent or broken: report, never fail
        return {"torch": None, "mps_available": None, "reason": "torch not importable"}
    try:
        return {
            "torch": str(torch.__version__),
            "mps_built": bool(torch.backends.mps.is_built()),
            "mps_available": bool(torch.backends.mps.is_available()),
        }
    except Exception as exc:  # noqa: BLE001
        return {"torch": str(torch.__version__), "mps_available": False, "reason": type(exc).__name__}


def _git(path: Path, *args: str) -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    try:
        proc = subprocess.run([git, "-C", str(path), *args], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _git_toplevel(path: Path) -> Path | None:
    out = _git(path, "rev-parse", "--show-toplevel")
    return Path(out.strip()).resolve() if out else None


def _git_dirty_count(path: Path) -> int | None:
    out = _git(path, "status", "--porcelain", "--untracked-files=normal")
    return None if out is None else len([line for line in out.splitlines() if line.strip()])


def diagnose(
    root: Path,
    profile: Profile,
    *,
    probes: Probes | None = None,
    ports: dict[str, int] | None = None,
    owned_ports: Iterable[int] = (),
) -> list[Check]:
    pr = probes or Probes()
    ports = DEFAULT_PORTS if ports is None else ports
    paths = FactoryPaths(root)
    checks: list[Check] = []

    machine, macos = pr.machine(), pr.mac_ver()
    if machine == "arm64":
        checks.append(
            Check(
                "platform",
                "pass",
                f"Apple Silicon arm64, macOS {macos or 'unknown'}",
                {"machine": machine, "macos": macos},
            )
        )
    elif machine == "x86_64":
        checks.append(
            Check(
                "platform",
                "warn",
                "Intel Mac: CPU経路のみ。vision/nlp groupは未検証（ADR-0003）",
                {"machine": machine, "macos": macos},
            )
        )
    else:
        checks.append(Check("platform", "warn", f"未対象のarchitecture {machine}", {"machine": machine}))

    ram = pr.ram_bytes()
    if ram is None:
        checks.append(Check("memory", "warn", "RAMを測定できない", {}))
    else:
        ok = ram >= profile.min_ram_gib * GIB
        checks.append(
            Check(
                "memory",
                "pass" if ok else "fail",
                f"RAM {ram / GIB:.1f} GiB / {profile.name}は{profile.min_ram_gib} GiB以上が必要",
                {
                    "ram_gib": round(ram / GIB, 2),
                    "required_gib": profile.min_ram_gib,
                    "rss_target_gib": profile.rss_target_gib,
                },
            )
        )

    free = pr.disk_free_bytes(root)
    used = dir_size_bytes(paths.factory)
    remaining_cap = max(profile.storage_cap_gib * GIB - used, 0)
    required = profile.os_reserve_disk_gib * GIB + remaining_cap
    disk_detail = {
        "free_gib": round(free / GIB, 2),
        "required_gib": round(required / GIB, 2),
        "factory_used_gib": round(used / GIB, 3),
        "factory_cap_gib": profile.storage_cap_gib,
        "setup_recommended_free_gib": profile.setup_recommended_free_gib,
    }
    if free < required:
        checks.append(
            Check(
                "disk",
                "fail",
                f"空き{free / GIB:.1f} GiB < 必要{required / GIB:.1f} GiB"
                f"（OS用{profile.os_reserve_disk_gib} GiB + .factory残り枠）。小さいprofileを選ぶ",
                disk_detail,
            )
        )
    elif free < profile.setup_recommended_free_gib * GIB:
        checks.append(
            Check(
                "disk",
                "warn",
                f"空き{free / GIB:.1f} GiB。初回setupは{profile.setup_recommended_free_gib} GiBを推奨",
                disk_detail,
            )
        )
    else:
        checks.append(Check("disk", "pass", f"空き{free / GIB:.1f} GiB", disk_detail))
    if used > profile.storage_cap_gib * GIB:
        checks.append(
            Check(
                "factory_storage",
                "fail",
                f".factoryが上限{profile.storage_cap_gib} GiBを超過。新規実行を止める",
                disk_detail,
            )
        )

    owned = set(owned_ports)
    busy = {name: port for name, port in ports.items() if port not in owned and not pr.port_free(port)}
    if busy:
        checks.append(
            Check(
                "ports",
                "fail",
                "使用中のportがある。他プロセスは停止しない: "
                + ", ".join(f"{n}:{p}" for n, p in busy.items()),
                {"busy": busy, "expected": ports},
            )
        )
    else:
        checks.append(Check("ports", "pass", "loopback portは利用可能", {"expected": ports}))

    checks.extend(_m7_ports(pr, owned))

    py = sys.version_info
    checks.append(
        Check(
            "python",
            "pass" if (py.major, py.minor) == (3, 12) else "warn",
            f"doctor実行Python {platform.python_version()}（project環境は3.12系に固定）",
            {"version": platform.python_version()},
        )
    )
    tools = {
        "uv": pr.tool_version("uv", ["--version"]),
        "git": pr.tool_version("git", ["--version"]),
        "claude": pr.tool_version("claude", ["--version"]),
        "colima": pr.tool_version("colima", ["version"]),
        "limactl": pr.tool_version("limactl", ["--version"]),
        "docker": pr.tool_version("docker", ["--version"]),
    }
    for required_tool in ("uv", "git"):
        if tools[required_tool] is None:
            checks.append(Check(f"tool:{required_tool}", "fail", f"{required_tool}が見つからない", {}))
    checks.append(Check("tools", "info", "toolchain versions", {"versions": tools}))
    if tools["claude"] is None:
        checks.append(
            Check("claude_cli", "warn", "Claude CLIなし。通常の検査・再生デモはClaudeなしで動く", {})
        )

    checks.extend(_m7_tools(pr))

    load, cpus = pr.load_avg(), pr.cpu_count() or 1
    if load is not None:
        busy_host = load[0] > cpus
        checks.append(
            Check(
                "host_load",
                "warn" if busy_host else "pass",
                (
                    f"load average {load[0]:.1f} > CPU {cpus}: 他プロセスと競合中。"
                    "時間・RSSの測定は上限値として扱い、性能測定は排他条件で行う"
                )
                if busy_host
                else f"load average {load[0]:.1f} / CPU {cpus}",
                {"load_avg_1_5_15": [round(x, 2) for x in load], "cpu_count": cpus},
            )
        )

    lock = root / "uv.lock"
    venv = root / ".venv"
    checks.append(
        Check(
            "environment",
            "pass" if lock.exists() and venv.exists() else "warn",
            "uv.lockと.venvあり" if lock.exists() and venv.exists() else "未setup: make setup PROFILE=...",
            {"uv_lock": lock.exists(), "venv": venv.exists()},
        )
    )

    mps = pr.mps_status()
    checks.append(
        Check(
            "device",
            "info",
            "MPS利用可（任意の別実験のみ）" if mps.get("mps_available") else "CPU経路（MPSなし/未検査）",
            {"cpu_count": pr.cpu_count(), "cpu_threads_profile": profile.cpu_threads, **mps},
        )
    )

    top = pr.git_toplevel(root)
    if top is None:
        checks.append(Check("git", "warn", "Git管理外。source digestはsnapshotのみ", {}))
    elif top == root.resolve():
        checks.append(Check("git", "pass", "Git rootはproject自身（親Gitなし）", {"toplevel": "."}))
    else:
        dirty = pr.git_dirty_count(top)
        checks.append(
            Check(
                "git",
                "warn",
                f"親Git配下。親の未コミット変更{dirty}件を記録し、project外へ書き込まない",
                {"parent_toplevel_is_ancestor": True, "parent_dirty_entries": dirty},
            )
        )

    vm = tools["colima"] or tools["limactl"]
    checks.append(
        Check(
            "guarantees",
            "info",
            "native: 論理分離 / isolated: " + ("VM toolあり" if vm else "VM toolなし（未検証）"),
            {"native": GUARANTEES["native"], "isolated": GUARANTEES["isolated"]},
        )
    )
    return checks


def _m7_ports(pr: Probes, owned: set[int]) -> list[Check]:
    """The planned M7 ports, as information (never a failure: nothing listens there yet)."""
    planned = {"console": CONSOLE_PORT, **TEMPORAL_DEFAULT_PORTS}
    busy = {n: p for n, p in planned.items() if p not in owned and not pr.port_free(p)}
    note = (
        f"console用の予定port {CONSOLE_PORT}。Temporalの既定7233・8233は他のprocess（例: Docker）が"
        "使うことがあるため、Temporalは別portで起動する計画。使用中のportの持ち主は停止しない"
    )
    if busy:
        note += "。現在使用中: " + ", ".join(f"{n}:{p}" for n, p in busy.items())
    return [
        Check(
            "m7_ports",
            "info",
            note,
            {"planned": planned, "busy": busy},
        )
    ]


_VERSION_TEXT = re.compile(r"\d+\.\d+")


def _tool_check(
    pr: Probes, name: str, args: Sequence[str], missing: str, broken: str
) -> tuple[Check, str | None]:
    """One shared path for temporal, node and npm: absent, broken (timeout, crash, nonzero exit, no or
    garbage output) and working. Returns the check and the version text when it works."""
    version = pr.tool_version(name, args)
    if version is None:
        return Check(name, "warn", missing, {"found": False}), None
    reason: str | None = None
    if version.startswith(BROKEN):
        reason = version[len(BROKEN) :]
    elif version == "unavailable":  # legacy sentinels of an injected probe
        reason = "unavailable"
    elif version == "unknown":
        reason = "no-output"
    elif not _VERSION_TEXT.search(version):
        reason = "unparseable"
    if reason is not None:
        return Check(name, "warn", broken, {"found": True, "working": False, "reason": reason}), None
    path = pr.which(name)
    detail = {
        "found": True,
        "working": True,
        "version": version,
        "path": _display_path(path) if path else None,
    }
    return Check(name, "pass", version if version.startswith(name) else f"{name} {version}", detail), version


def _m7_tools(pr: Probes) -> list[Check]:
    """temporal, node, npm and libomp: a missing or broken one warns with the remedy (never fails).
    Doctor never installs anything."""
    out: list[Check] = []
    min_node = ".".join(map(str, NODE_MIN))
    no_install = "doctorは導入しない"
    unreadable = "はあるが版を取得できない（timeout・異常終了・出力なし）。人が再導入する。"

    check, _ = _tool_check(
        pr,
        "temporal",
        ["--version"],
        "Temporal CLIなし。pipelineのorchestration（M7）に必要。人が導入する"
        f"（例: brew install temporal）。{no_install}",
        f"Temporal CLI{unreadable}{no_install}",
    )
    out.append(check)

    check, node = _tool_check(
        pr,
        "node",
        ["--version"],
        f"nodeなし。管理コンソールのfrontendに必要（^22.13または^24。実測はv22.14.0）。人が導入する。{no_install}",
        f"node{unreadable}（^22.13または^24）{no_install}",
    )
    check.detail["supported"] = "^22.13 || ^24"
    check.detail["min"] = min_node
    problem = _node_problem(_node_version(node)) if node is not None else None
    if node is None and check.detail.get("reason") == "unparseable":
        problem = "unparseable"
    if problem is not None:
        shown = node or "(版を解釈できない)"
        check.status = "warn"
        check.detail["problem"] = problem
        check.message = {
            "too_old": f"node {shown}: {min_node}未満。^22.13または^24が必要（vitest 5）。人が更新する",
            "unsupported_major": f"node {shown}: 実測した範囲（^22.13または^24）の外。人が合わせる",
            "unparseable": f"node: 版を解釈できない（^22.13または^24が必要）。人が再導入する。{no_install}",
        }[problem]
    out.append(check)

    check, _ = _tool_check(
        pr,
        "npm",
        ["--version"],
        f"npmなし。管理コンソールのfrontendの依存導入・検査に必要（nodeに同梱）。人が導入する。{no_install}",
        f"npm{unreadable}{no_install}",
    )
    out.append(check)

    libomp = pr.find_libomp()
    if libomp is None:
        out.append(
            Check(
                "libomp",
                "warn",
                f"libompなし。xgboost・lightgbmのimportが失敗する。人が実行する: {LIBOMP_FIX}。"
                "doctorは導入しない",
                {"found": False, "remediation": LIBOMP_FIX, "searched": list(LIBOMP_DIRS)},
            )
        )
    else:
        out.append(
            Check(
                "libomp",
                "pass",
                "libompあり（xgboost・lightgbm用のOpenMP runtime）",
                {"found": True, "path": _display_path(libomp)},
            )
        )
    return out


def exit_code(checks: Sequence[Check]) -> int:
    return EXIT_FAIL if any(c.status == "fail" for c in checks) else EXIT_OK


def report(root: Path, profile: Profile, checks: Sequence[Check]) -> dict[str, Any]:
    return {
        "schema_version": "factory.doctor/v1",
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "profile": profile.name,
        "project_root_name": root.name,
        "exit_code": exit_code(checks),
        "checks": [asdict(c) for c in checks],
    }


def _render(checks: Sequence[Check]) -> str:
    icon = {"pass": "ok  ", "warn": "WARN", "fail": "FAIL", "info": "info"}
    return "\n".join(f"[{icon[c.status]}] {c.name:<16} {c.message}" for c in checks)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="factory doctor", description="Diagnose the Mac and project")
    parser.add_argument("--profile", default="lite")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument(
        "--write-evidence", action="store_true", help="save the report under .factory/evidence/env/"
    )
    parser.add_argument("--ports", help="override ports as name=port,... (tests)")

    def _usage(message: str) -> None:
        print(f"usage error: {message}", file=sys.stderr)
        raise SystemExit(EXIT_USAGE)

    parser.error = _usage  # type: ignore[method-assign, assignment]  # ty: ignore[invalid-assignment]  # argparse would exit 2 (= blocking)
    args = parser.parse_args(argv)
    try:
        profile = get_profile(args.profile)
        ports = None
        if args.ports:
            ports = {k: int(v) for k, v in (kv.split("=", 1) for kv in args.ports.split(","))}
            if any(not 1 <= p <= 65535 for p in ports.values()):
                raise ValueError("ports must be in 1..65535")
    except ValueError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        print(f"project boundary error: {exc}", file=sys.stderr)
        return EXIT_BOUNDARY
    checks = diagnose(root, profile, ports=ports)
    rep = report(root, profile, checks)
    if args.write_evidence:
        out_dir = FactoryPaths(root).evidence / "env"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = rep["generated_at"].replace(":", "").replace("-", "")
        (out_dir / f"doctor-{stamp}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    print(json.dumps(rep, ensure_ascii=False, indent=2) if args.json else _render(checks))
    return int(rep["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
