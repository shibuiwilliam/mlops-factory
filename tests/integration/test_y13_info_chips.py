"""Y13-S2 (integration): the chips of the console, against the real backend facts and the real build.

* The whole Vitest suite of the console passes with the chips in every screen (nothing that Y04-Y12 and
  Y22 check was broken by them), and the Y13 test files are asserted BY NAME for every screen of the
  navigation.
* What the operation chips say is checked against the backend: the operations of the glossary are
  exactly those of `console.actions.OPERATIONS`; the roles they name are those the operation policy
  (`contracts/policy/operations.yaml`) allows for the operation, minus the agent and the service, which
  the console refuses; the audit is attributed `via` what `console.auth.VIA` says; the emergency stop is
  the one that is fail-open.
* The production bundle is built on a copy (no registry reachable) and checked: it passes the console's
  static validation (no inline script or style, no outside origin), carries the chip's stylesheet rules
  and the glossary text, and the glossary holds no raw-data word.

Without Node or `console/node_modules` the Vitest and build parts FAIL with that message (never skip).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from filelock import FileLock

from mlops_factory.console import actions, auth
from mlops_factory.console.static import validate_dist
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
ENTRIES = SRC / "glossary" / "entries"
DIGEST_A = "sha256:" + "a1b2c3d4" * 8


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y13 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def no_registry_env() -> dict[str, str]:
    env = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    for name in ("Y04_LIVE_FIXTURES", "Y09_LIVE_FIXTURES", "Y22_LIVE_FIXTURES"):
        env.pop(name, None)
    return env


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=no_registry_env(),
        capture_output=True,
        text=True,
        timeout=580,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    return report


@pytest.fixture(scope="module")
def whole_suite(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Every Vitest test of the console, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y13-whole-vitest.json"
    with FileLock(str(shared / "y13-whole-vitest.lock"), timeout=1200):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y13-whole") / "report.json", [])
            cache.write_text(
                json.dumps(
                    {
                        "exit_code": report["exit_code"],
                        "failed": report["numFailedTests"],
                        "passed": report["numPassedTests"],
                        "tests": report["tests"],
                    }
                ),
                encoding="utf-8",
            )
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_the_whole_console_suite_passes_with_the_chips_in_every_screen(whole_suite: dict[str, Any]) -> None:
    failed = [t for t in whole_suite["tests"] if t["status"] == "failed"]
    assert whole_suite["exit_code"] == 0 and whole_suite["failed"] == 0, failed[:5]
    assert whole_suite["passed"] >= 700, whole_suite["passed"]  # the suite before Y13 had 660 passing tests


def test_every_screen_of_the_navigation_has_a_passing_coverage_test(whole_suite: dict[str, Any]) -> None:
    nav = re.findall(r'\{ path: "([^"]+)", label: "([^"]+)"', (SRC / "nav.ts").read_text(encoding="utf-8"))
    names = {t["name"]: t["status"] for t in whole_suite["tests"] if t["file"] == "chipCoverage.test.tsx"}
    for path, label in nav:
        hits = [s for n, s in names.items() if n.endswith(f"{label} ({path})")]
        assert hits == ["passed"], f"{label} ({path}): {hits}"
    assert [s for n, s in names.items() if n.endswith(f"Candidate detail (/models/{DIGEST_A})")] == ["passed"]
    chips = [t for t in whole_suite["tests"] if t["file"] == "InfoChip.test.tsx"]
    assert len(chips) >= 12 and all(t["status"] == "passed" for t in chips)


# ---------------------------------------------------------------- operation chips against the backend


def entries() -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for path in sorted(ENTRIES.glob("*.json")):
        merged.update(json.loads(path.read_text(encoding="utf-8")))
    return merged


def test_the_operations_of_the_glossary_are_the_operations_of_the_console() -> None:
    in_glossary = {k.removeprefix("operation.") for k in entries() if k.startswith("operation.")}
    assert in_glossary == set(actions.OPERATIONS)


def test_the_roles_an_operation_chip_names_are_the_ones_the_policy_allows() -> None:
    policy = yaml.safe_load((ROOT / "contracts" / "policy" / "operations.yaml").read_text(encoding="utf-8"))[
        "operations"
    ]
    # the policy operation each console operation is decided by (see the docstring of console/actions.py)
    decided_by = {
        "stop": "stop",
        "resume": "stop",
        "cancel_job": "cancel_job",
        "cancel_workflow": "cancel_job",
        "review_decide": "review",
    }
    assert set(decided_by) == set(actions.OPERATIONS)
    for name, policy_operation in decided_by.items():
        who = entries()[f"operation.{name}"]["operation"]["who"]
        allowed = set(policy[policy_operation]["roles"])
        human = allowed - {
            "agent",
            "service",
        }  # the console refuses the agent and the service (read_only_role)
        for role in human:
            assert role in who, f"{name}: the policy lets {role} do it and the chip does not say so"
        for role in {"business_owner", "data_owner", "evaluation_owner"} - human:
            assert not re.search(rf"\b{role}\b", who), (
                f"{name}: the chip names {role}, which the policy does not allow here"
            )
        # an agent's call cannot be told from a person's over HTTP: the chip says so and does not
        # imply protection
        assert "区別できず" in who and "agentのprocessがAPIを呼ぶことは止めない" in who, name
        assert ("agent" in allowed) == (name != "review_decide"), name


def test_the_audit_the_chips_describe_is_the_audit_the_console_writes() -> None:
    all_audit = " ".join(entries()[f"operation.{n}"]["operation"]["audit"] for n in actions.OPERATIONS)
    assert auth.VIA == "console_open" and auth.VIA in all_audit
    assert actions.INTENT_KIND == "console_intent"
    audit_of = {n: entries()[f"operation.{n}"]["operation"]["audit"] for n in actions.OPERATIONS}
    # the intent row comes first and is fail-closed for these four; the emergency stop is fail-open
    for name in ("resume", "cancel_job", "cancel_workflow", "review_decide"):
        assert "意図行を先に監査logへ書き、書けなければ実行しない" in audit_of[name], name
    assert "監査logが書けなくても実行され" in audit_of["stop"]
    assert "意図行" not in audit_of["stop"]
    text = Path(actions.__file__).read_text(encoding="utf-8")
    assert (
        "FAIL-OPEN" in text
        and "Before `cancel_job`, `cancel_workflow`,\n`resume` and `review_decide` act, an intent row" in text
    )


def test_the_operation_chips_say_the_console_is_open_and_never_call_it_safe() -> None:
    for name in actions.OPERATIONS:
        facts = entries()[f"operation.{name}"]["operation"]
        assert "ログインは無く" in facts["who"] and "このMacから" in facts["who"]
        for word in ("安全", "保護", "安心", "セキュア", "承認済み"):
            assert word not in " ".join(facts.values()), (name, word)


# ----------------------------------------------------------------------------- the glossary holds no raw data


RAW_WORDS = re.compile(
    r"(?i)(?:sms|\brawtext\b|\brawbody\b|\braw_text\b|ground_?truth|customer_?history|\bpixels?\b|image_?data|"
    r"image_?url|\by_?true\b|eval_?labels?)"
)


def test_the_glossary_names_no_raw_data_and_holds_no_secret() -> None:
    for path in sorted(ENTRIES.glob("*.json")):
        raw = path.read_text(encoding="utf-8")
        assert not RAW_WORDS.search(raw), f"{path.name}: {RAW_WORDS.search(raw)}"
        assert not re.search(
            r"(?i)sk-[a-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|bearer\s+[a-z0-9._-]{10,}|eyJ[A-Za-z0-9_-]{10,}", raw
        )
        assert not re.search(r"sha256:[0-9a-f]{64}|text-sha256:[0-9a-f]{16}", raw), (
            f"{path.name}: a digest in the glossary"
        )


# ----------------------------------------------------------------------------- the bundle


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y13-build") / "console")
    run = subprocess.run(
        ["npx", "--no-install", "vite", "build"],
        cwd=copy,
        env=no_registry_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, (run.stdout[-800:], run.stderr[-800:])
    return copy / "dist"


def test_the_bundle_with_the_chips_is_acceptable_to_the_console_server(bundle: Path) -> None:
    assert validate_dist(bundle) == []


def test_the_bundle_carries_the_chip_the_stylesheet_and_the_glossary(bundle: Path) -> None:
    scripts = "\n".join(p.read_text(encoding="utf-8") for p in sorted(bundle.rglob("*.js")))
    sheets = "\n".join(p.read_text(encoding="utf-8") for p in sorted(bundle.rglob("*.css")))
    for needed in ("Explain: ", "data-info-chip", "pointerdown", "focusin", "Escape"):
        assert needed in scripts, needed
    assert "意味" in scripts and "出典" in scripts and "docs/design/06-evaluation.md" in scripts
    assert "Average Precision" in scripts and "kill switchを立て" in scripts
    compact = re.sub(r"\s+", "", sheets)
    assert ".info-chip-button" in compact and ".info-popover" in compact and 'content:"ⓘ"' in compact
    # still light only, still no url()
    assert "prefers-color-scheme" not in sheets and "url(" not in sheets and "@import" not in sheets
