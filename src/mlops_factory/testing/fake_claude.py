"""A fake `claude` CLI for adapter tests (H02). Never contacts any service.

Usage via a shim: `python -m mlops_factory.testing.fake_claude --fake-mode <mode> <claude args...>`.
Modes: ok, bad_json, schema_violation, no_cost, sleep, error_exit, old_cli, spawn_child[:<tag>],
daemon_exit_ok[:<tag>] (leaves a detached process behind and exits normally; H04 review).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

HELP = """Usage: claude [options] [prompt]
  -p, --print  --output-format <format>  --json-schema <schema>  --allowedTools <tools...>
  --permission-mode <mode>  --max-budget-usd <amount>  --settings <file-or-json>
  --no-session-persistence  --model <model>  --append-system-prompt <prompt>
"""
OLD_HELP = "Usage: claude [options]\n  -p, --print  --output-format <format>\n"


def main(argv: list[str]) -> int:
    mode = "ok"
    if argv[:1] == ["--fake-mode"]:
        mode, argv = argv[1], argv[2:]
    if "--version" in argv:
        print("9.9.9 (Fake Claude)")
        return 0
    if "--help" in argv:
        print(OLD_HELP if mode == "old_cli" else HELP)
        return 0
    prompt = sys.stdin.read() if not sys.stdin.isatty() else ""
    if "--fake-require-stdin" in argv and not prompt:
        print(json.dumps({"type": "result", "is_error": True, "result": "no prompt on stdin"}))
        return 1
    if mode == "sleep":
        time.sleep(60)
    if mode.startswith("spawn_child"):
        # `spawn_child:<tag>` puts the tag in the grandchild's command line so a test can find
        # exactly its own leftovers (other tests start unrelated sleepers concurrently).
        tag = mode.partition(":")[2]
        subprocess.Popen([sys.executable, "-c", f"import time; time.sleep(60)  # fake-claude-child {tag}"])
        time.sleep(60)
    if mode.startswith("daemon_exit_ok"):
        # a detached descendant (own session, stdio closed) that outlives a normal, successful exit
        tag = mode.partition(":")[2]
        subprocess.Popen(
            [sys.executable, "-c", f"import time; time.sleep(60)  # fake-claude-daemon {tag}"],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    if mode == "escape_child":
        # a descendant that leaves the process group, ignores TERM and keeps the pipes open
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(61)",
            ],
            start_new_session=True,
        )
        time.sleep(60)
    if mode == "echo_prompt":
        structured = {"ok": True, "summary": prompt[:40]}
        print(
            json.dumps(
                {
                    "type": "result",
                    "is_error": False,
                    "structured_output": structured,
                    "num_turns": 1,
                    "total_cost_usd": 0.001,
                }
            )
        )
        return 0
    if mode == "error_exit":
        print(
            json.dumps(
                {"type": "result", "is_error": True, "result": "API Error: overloaded", "total_cost_usd": 0.0}
            )
        )
        return 1
    if mode == "bad_json":
        print("this is not json {")
        return 0
    structured = {"ok": True, "summary": "done"} if mode != "schema_violation" else {"ok": "yes"}
    out = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": json.dumps(structured),
        "structured_output": structured,
        "num_turns": 1,
        "session_id": "fake-session",
        "total_cost_usd": 0.0123,
    }
    if mode == "no_cost":
        out.pop("total_cost_usd")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
