"""The machine a measurement ran on, and whether it was quiet (Q03).

Facts only, from an allowlist: model identifier, CPU brand, architecture, logical/physical/performance
cores, RAM, OS version, Python version and the load average. Nothing from the environment, no host
name, no user name. A sysctl that does not answer is recorded as None (never guessed).

"Quiet" is a recorded condition, not a gate: the 1-minute load average before and after a phase,
against `QUIET_LOAD_PER_CORE` x logical cores. A busy machine does not change an SLO verdict (a miss
stays a miss, a pass under contention still passed); the reports say which runs were not quiet.
"""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Any

QUIET_LOAD_PER_CORE = 0.25


def _sysctl(key: str) -> str | None:
    try:
        out = subprocess.run(
            ["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def _sysctl_int(key: str) -> int | None:
    v = _sysctl(key)
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def load_avg() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def ram_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001 - recorded as unknown
        return _sysctl_int("hw.memsize")


def physical_cores() -> int | None:
    try:
        import psutil

        n = psutil.cpu_count(logical=False)
        return int(n) if n else None
    except Exception:  # noqa: BLE001
        return _sysctl_int("hw.physicalcpu")


def machine_info() -> dict[str, Any]:
    system = platform.system()
    mac = platform.mac_ver()[0] if system == "Darwin" else ""
    return {
        "model": _sysctl("hw.model") if system == "Darwin" else None,
        "cpu": _sysctl("machdep.cpu.brand_string") if system == "Darwin" else None,
        "arch": platform.machine(),
        "cores_logical": os.cpu_count(),
        "cores_physical": physical_cores(),
        "cores_performance": _sysctl_int("hw.perflevel0.physicalcpu") if system == "Darwin" else None,
        "ram_bytes": ram_bytes(),
        "os": f"macOS {mac}" if mac else f"{system} {platform.release()}",
        "python": platform.python_version(),
    }


def quiet(before: list[float] | None, after: list[float] | None, cores: int | None) -> dict[str, Any]:
    """Was the machine quiet around a phase (1-minute load average at most the limit, both times)?"""
    limit = None if not cores else round(QUIET_LOAD_PER_CORE * cores, 2)
    if limit is None or before is None or after is None:
        return {"quiet": None, "limit_load1": limit, "load_before": before, "load_after": after}
    return {
        "quiet": before[0] <= limit and after[0] <= limit,
        "limit_load1": limit,
        "load_before": before,
        "load_after": after,
    }
