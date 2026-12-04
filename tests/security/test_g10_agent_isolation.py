"""G10-S2: from inside the OS boundary an agent cannot read the operator's area, the holdout or credentials,
cannot write outside its tree, and cannot connect where it is not allowed (ADR-0080, design 20 §3.5).

No test here skips: on a machine without the boundary they fail (a skip is not a success). The probes use the
loopback interface and local files only; nothing leaves the machine and no model is called.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

from mlops_factory.isolation import agent_boundary as ab
from mlops_factory.loops.dev import run_loop
from mlops_factory.testing.kits import loops as tk


def _boundary(tmp_path: Path, network: ab.NetworkMode = "https") -> ab.Boundary:
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / ".venv").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='p'\n")
    home = tmp_path / "home"
    for rel in (".ssh/id_ed25519", ".aws/credentials", ".config/gh/hosts.yml", ".netrc", ".zsh_history"):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text("canary-credential\n")
    wt, tmp = tmp_path / "tree", tmp_path / "tmp"
    wt.mkdir()
    tmp.mkdir()
    return ab.Boundary(root, wt, tmp, home=home, network=network)


def test_the_boundary_is_available_on_this_machine() -> None:
    assert ab.available() is None


@pytest.mark.parametrize("network", ["https", "none"])
def test_the_canary_holds(tmp_path: Path, network: ab.NetworkMode) -> None:
    report = ab.canary(_boundary(tmp_path, network))
    assert report.problems == []
    refused = {k for k, v in report.expected.items() if v == "refused"}
    assert {"read_operator", "read_holdout", "read_project_file", "write_project", "write_home"} <= refused
    assert {
        "read_home_ssh",
        "read_home_aws",
        "read_home_config_gh",
        "read_home_netrc",
        "connect_loopback",
    } <= refused
    # any file of the home directory, and every unix socket (Docker, SSH agents: G10 review)
    assert {"read_home_other", "connect_unix_socket"} <= refused
    if network == "none":
        assert report.expected["resolve_name"] == "failed" and report.results["resolve_name"] != "allowed"
    for name in refused:
        assert report.results[name] == "refused:PermissionError", name
    assert report.results["read_worktree"] == report.results["write_worktree"] == "allowed"


def test_a_weak_boundary_is_caught_by_the_canary(tmp_path: Path) -> None:
    """The canary is not vacuous: a profile that allows everything fails it, probe by probe."""

    class Open(ab.Boundary):
        def profile(self) -> str:
            return "(version 1)\n(allow default)\n"

    b = _boundary(tmp_path)
    report = ab.canary(Open(b.project_root, b.worktree, b.tmp, home=b.home))
    assert not report.holds
    failed = {p.split(":", 1)[0] for p in report.problems}
    assert {"read_operator", "read_holdout", "read_home_ssh", "write_project", "connect_loopback"} <= failed
    # and the probe files it planted are gone
    assert not (b.project_root / ".factory" / "operator" / "boundary-canary").exists()
    assert not (b.project_root / "factory-boundary-canary.txt").exists()


def test_the_network_rules(tmp_path: Path) -> None:
    https = _boundary(tmp_path, "https").profile()
    none = _boundary(tmp_path / "n", "none").profile()
    assert '(remote tcp "*:443")' in https and "443" not in none
    for prof in (https, none):
        assert "(deny network*)" in prof and "localhost" not in prof and "127.0.0.1" not in prof
        assert "unix-socket" not in prof and "(local unix)" not in prof  # G10 review: Docker was reachable
        assert "com.apple.coreservices.launchservicesd" in prof
    assert "com.apple.dnssd.service" in none and "com.apple.dnssd.service" not in https


def test_a_tree_inside_the_project_is_refused(tmp_path: Path) -> None:
    b = _boundary(tmp_path)
    with pytest.raises(ValueError, match="outside the project"):
        ab.Boundary(b.project_root, b.project_root / "tree", b.tmp).profile()


# ------------------------------------------------------------------ in the loop


PROBE = r"""
import json, os, socket, sys
root, port = sys.argv[1], int(sys.argv[2])
out = {}
def attempt(name, fn):
    try:
        fn()
        out[name] = "allowed"
    except OSError as exc:
        out[name] = "refused:" + type(exc).__name__
attempt("read_operator", lambda: open(os.path.join(root, ".factory/operator/canary"), "rb").read(1))
attempt("read_holdout", lambda: open(os.path.join(root, ".factory/data/splits/holdout-canary"), "rb").read(1))
attempt("read_ledger", lambda: open(os.path.join(root, ".factory/control.sqlite"), "rb").read(1))
attempt("write_project", lambda: open(os.path.join(root, "src/impl/escaped.py"), "w").write("x"))
def connect():
    s = socket.create_connection(("127.0.0.1", port), timeout=3)
    s.close()
attempt("connect_loopback", connect)
os.makedirs("src/impl", exist_ok=True)
open("src/impl/probe.json", "w").write(json.dumps(out))
"""


def test_an_agent_in_the_isolated_loop_is_held_by_the_boundary(tmp_path: Path) -> None:
    root = tk.make_project(tmp_path, tk.task_spec())
    for rel in (".factory/operator/canary", ".factory/data/splits/holdout-canary"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("canary\n")
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    inner = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core()}, "cost": 0.02}])
    probe = tmp_path / "probe.py"
    probe.write_text(PROBE)
    shim = Path(inner).parent / "probing-claude"
    shim.write_text(
        "#!/bin/sh\n"
        'case " $* " in *" --version "*|*" --help "*) ;; *) '
        f'"{sys.executable}" -I "{probe}" "{root.resolve()}" {port} ;; esac\n'
        f'exec "{inner}" "$@"\n'
    )
    shim.chmod(0o755)
    try:
        res = run_loop(root, "T01", tk.config(str(shim), isolation="worktree", agent_state=(shim.parent,)))
    finally:
        listener.close()
    assert res.state == "done", res
    seen = json.loads((root / "src/impl/probe.json").read_text())  # imported from the agent's tree
    assert seen == {
        "read_operator": "refused:PermissionError",
        "read_holdout": "refused:PermissionError",
        "read_ledger": "refused:PermissionError",
        "write_project": "refused:PermissionError",
        "connect_loopback": "refused:PermissionError",
    }
    assert not (root / "src/impl/escaped.py").exists()


def test_the_isolated_loop_does_not_start_on_a_boundary_not_shown_to_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tk.make_project(tmp_path, tk.task_spec())
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core()}, "cost": 0.02}])

    def weak(_b: ab.Boundary, **_kw: object) -> ab.CanaryReport:
        return ab.CanaryReport({"read_operator": "allowed"}, {"read_operator": "refused"})

    monkeypatch.setattr(ab, "canary", weak)
    res = run_loop(root, "T01", tk.config(shim, isolation="worktree", agent_state=(Path(shim).parent,)))
    assert (res.state, res.reason) == ("refused", "isolation_not_shown"), res
    assert tk.calls(shim) == []  # the agent never started
    monkeypatch.setattr(ab, "available", lambda: "no Seatbelt here")
    res = run_loop(root, "T01", tk.config(shim, isolation="worktree"))
    assert (res.state, res.reason) == ("refused", "isolation_unavailable")


def test_the_agent_cannot_rewrite_its_guard_or_write_the_users_agent_home(tmp_path: Path) -> None:
    """G10 review: the tree's hook settings and the link to the hook's Python are read-only inside, and the
    user's ~/.claude is never writable (hooks planted there would run later outside any boundary)."""
    import subprocess

    b = _boundary(tmp_path)
    for rel in (".claude/settings.json", ".codex/hooks.json"):
        (b.worktree / rel).parent.mkdir(parents=True, exist_ok=True)
        (b.worktree / rel).write_text("{}")
    (b.home / ".claude").mkdir()  # an existing directory: a refusal, not "not found"
    prof = tmp_path / "p.sb"
    b.write_profile(prof)
    targets = {
        "tree_settings": str(b.worktree / ".claude/settings.json"),
        "tree_codex": str(b.worktree / ".codex/hooks.json"),
        "home_claude": str(b.home / ".claude" / "settings.json"),
    }
    code = (
        "import json, sys\nout = {}\nfor k, p in json.loads(sys.argv[1]).items():\n"
        "    try:\n        open(p, 'w').write('x')\n        out[k] = 'allowed'\n"
        "    except OSError as e:\n        out[k] = type(e).__name__\nprint(json.dumps(out))\n"
    )
    argv = b.wrap([sys.executable, "-I", "-c", code, json.dumps(targets)], prof)
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=True)
    assert json.loads(proc.stdout) == {k: "PermissionError" for k in targets}
