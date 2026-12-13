"""Capture the screenshots of the management console for the user guide (K12).

Usage:  uv run --frozen python scripts/dev/capture_console_screenshots.py

It builds the e2e fixture project (SYNTHETIC data: the same one `factory console-e2e` uses), builds a fresh
bundle, starts `factory console serve --as operator` on a free loopback port, and runs
`console/scripts/screenshots.mjs` (Node, the Chromium already in Playwright's cache) against it. Nothing is
downloaded and no network is used.

Before every screenshot the script searches the page's text and HTML for every canary / token / path of the
fixture (`forbidden_needles`); a hit writes no image and the run fails. The images are written to a staging
directory first and replace `docs/user/guides/images/console/` only when every shot succeeded, so a failed run
leaves the committed images as they were. The console process and the temporary project are always removed
(also on an error, SIGTERM or Ctrl-C).

Exit codes: 0 ok; 17 `browser_missing` (and the other toolchain reason codes of `factory console-e2e`:
10..16); 18 fixture_failed; 19 server_failed; 20 a forbidden string was on a page; 21 a page was not the
screen; 1 other.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mlops_factory.console.e2echeck import (
    EXIT_CODES,
    Refusal,
    check_toolchain,
    encoded_forms,
    prepare_stack,
    redact,
    terminated_as_interrupt,
)
from mlops_factory.console.webcheck import offline_env, run_in_group

ROOT = Path(__file__).resolve().parents[2]
CONSOLE_DIR = ROOT / "console"
SCRIPT = CONSOLE_DIR / "scripts" / "screenshots.mjs"
OUT_DIR = ROOT / "docs" / "user" / "guides" / "images" / "console"
WIDTH = 1280
HEIGHT = 800
MIN_ENCODED_LENGTH = 12  # as `redact`: a short string has no encoded form worth searching
LEAK_EXIT = 20
PAGE_EXIT = 21
NODE_TIMEOUT_S = 300.0
KILL_REASON = "maintenance window"  # typed in the stop panel, never confirmed

# the codes of the Node script (console/scripts/screenshots.mjs) that are not in the e2e table
NODE_EXIT_CODES: dict[int, str] = {
    17: "browser_missing",
    LEAK_EXIT: "forbidden_string_on_page",
    PAGE_EXIT: "page_is_not_the_screen",
    2: "usage",
}


@dataclass(frozen=True)
class Shot:
    """One image: where it is taken, what is done on the page first, and what it shows (for the runbook)."""

    name: str
    route: str  # the hash route with its query, e.g. `#/models?project=anomaly_demo&lang=ja`
    screen: str
    state: str
    action: str = "none"  # none | chip | confirm | language | table | follow (see screenshots.mjs)
    height: int = HEIGHT
    panel: str | None = None
    reason: str | None = None
    link: str | None = None  # the kind of the resource link `follow` opens
    require: str | None = None  # a selector that must exist, else the shot is skipped (reported, not failed)
    optional: bool = False  # a skipped optional shot is not an error

    def manifest(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


SHOTS: tuple[Shot, ...] = (
    Shot(
        "01-getting-started.png",
        "#/getting-started?lang=ja",
        "はじめに (Getting Started)",
        "日本語の最初の画面",
        height=720,
    ),
    Shot("02-overview.png", "#/?lang=ja", "概要 (Overview)", "全体の状態（日本語）"),
    Shot("03-cases.png", "#/cases?lang=ja", "ケース", "ケースの一覧"),
    Shot(
        "04-models-project-selected.png",
        "#/models?project=anomaly_demo&lang=ja",
        "モデルと候補",
        "Project に anomaly_demo を選んだ状態（ヘッダの Project と Model の選択）",
    ),
    Shot(
        "05-explanation-chip-open.png",
        "#/operations?lang=ja",
        "操作",
        "停止の説明チップ（ⓘ）をキーボード（Enter）で開いた状態",
        action="chip",
        panel="ops-stop",
    ),
    Shot(
        "06-language-select-en.png",
        "#/?lang=en",
        "Overview",
        "英語の表示。ヘッダの Language / 言語 の選択（閉じた状態）",
        action="language",
        height=360,
    ),
    Shot("07-operations-open.png", "#/operations?lang=ja", "操作", "「操作は開いています」の帯がある状態"),
    Shot(
        "08-operations-confirm.png",
        "#/operations?lang=ja",
        "操作",
        "停止の理由を入力し、確認の段を開いた状態（確認ボタンは押していない）",
        action="confirm",
        panel="ops-stop",
        reason=KILL_REASON,
    ),
    Shot("09-ledger.png", "#/ledger?lang=ja", "台帳", "予算・job・停止の状態"),
    Shot("10-pipelines.png", "#/pipelines?lang=ja", "Pipeline", "workflow の一覧"),
    Shot(
        "11-pipeline-detail.png",
        "#/pipelines?lang=ja",
        "Pipeline の詳細",
        "一覧の最初の workflow の詳細",
        action="follow",
        link="workflow",
    ),
    Shot("12-search.png", "#/search?lang=ja", "探索", "パラメータ探索（experiment と study）"),
    Shot("13-inference.png", "#/inference?lang=ja", "推論", "推論の件数・遅延・エラー"),
    Shot(
        "14-chart-as-table.png",
        "#/search?lang=ja",
        "探索",
        "最初の図を「表で表示」に切り替えた状態",
        action="table",
        require="figure.chart",
        optional=True,
    ),
    Shot(
        "15-empty-state-monitoring.png",
        "#/monitoring?lang=ja",
        "監視とレビュー",
        "データが無いときの表示（fixture に drift 報告が無く「データなし」と示す）",
    ),
)


def shot_names() -> tuple[str, ...]:
    return tuple(shot.name for shot in SHOTS)


def manifest() -> dict[str, Any]:
    """What `screenshots.mjs` is given: the shot list (the viewport is fixed in the script)."""
    return {"width": WIDTH, "height": HEIGHT, "shots": [shot.manifest() for shot in SHOTS]}


def forbidden_needles(secrets: dict[str, str]) -> dict[str, str]:
    """Every string a captured page must not contain: the fixture's secrets (canaries, tokens, the shapes of a
    leak, the project's paths) and, for the long ones, their base64 / hex / escaped forms. Name -> needle."""
    out: dict[str, str] = {}
    for name, needle in secrets.items():
        if not needle:
            continue
        out[name] = needle
        if not name.startswith("generic:") and len(needle) >= MIN_ENCODED_LENGTH:
            for form_name, form in encoded_forms(needle).items():
                out[f"{name}/{form_name}"] = form
    return out


def canary_problems(text: str, needles: dict[str, str]) -> list[str]:
    """The names (never the strings) of the forbidden strings in `text`. Empty means the page is clean."""
    return [name for name, needle in needles.items() if needle and needle in text]


def self_check(needles: dict[str, str]) -> list[str]:
    """The check must be able to fail: a text with a forbidden string is flagged, a plain text is not."""
    if not needles:
        return ["the list of forbidden strings is empty"]
    first = next(iter(needles.values()))
    problems = []
    if not canary_problems(f"before {first} after", needles):
        problems.append("a text with a forbidden string was not flagged")
    if canary_problems("a plain page of the console", needles):
        problems.append("a plain text was flagged")
    return problems


def skipped_unexpectedly(results: list[dict[str, Any]]) -> list[str]:
    """The shots that did not produce an image although they are not optional, or that are missing."""
    by_name = {r.get("name"): r for r in results}
    problems = []
    for shot in SHOTS:
        result = by_name.get(shot.name)
        status = None if result is None else result.get("status")
        if status == "written":
            continue
        if status == "skipped" and shot.optional:
            continue
        problems.append(f"{shot.name}: {status or 'not run'}")
    return problems


def refuse(message: str, code: int) -> int:
    print(f"capture_console_screenshots: {message}", file=sys.stderr)
    return code


def publish(staging: Path, written: list[str], target: Path) -> None:
    """Replace the PNGs of `target` with the staged ones (called only when the whole run succeeded)."""
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("*.png"):
        old.unlink()
    for name in written:
        shutil.copyfile(staging / name, target / name)


def run(out_dir: Path = OUT_DIR) -> int:
    base_env = dict(os.environ)
    problems = self_check(forbidden_needles({"canary:self-check": "CANARY-SELF-CHECK-0000"}))
    if problems:
        return refuse("; ".join(problems), 1)
    tool = check_toolchain(CONSOLE_DIR, base_env)
    if isinstance(tool, Refusal):
        return refuse(f"{tool.reason}: {tool.text()}", tool.exit_code)
    with tempfile.TemporaryDirectory(prefix="console-shots-") as tmp, terminated_as_interrupt():
        work = Path(tmp)
        stack = prepare_stack(CONSOLE_DIR, work, base_env=base_env)
        if isinstance(stack, Refusal):
            return refuse(f"{stack.reason}: {stack.text()}", stack.exit_code)
        project, console = stack
        try:
            secrets = project.secrets()
            needles = forbidden_needles(secrets)
            problems = self_check(needles)
            if problems:
                return refuse("; ".join(problems), 1)
            staging = work / "images"
            staging.mkdir()
            files = {
                "manifest": work / "manifest.json",
                "forbidden": work / "forbidden.json",
                "results": work / "results.json",
            }
            files["manifest"].write_text(json.dumps(manifest()), encoding="utf-8")
            files["forbidden"].write_text(json.dumps(needles), encoding="utf-8")
            files["forbidden"].chmod(0o600)
            env = offline_env(base_env, sys.executable)
            node = shutil.which("node", path=env.get("PATH", "")) or "node"
            result = run_in_group(
                [
                    node,
                    str(SCRIPT),
                    "--base-url",
                    console.base_url,
                    "--out",
                    str(staging),
                    "--manifest",
                    str(files["manifest"]),
                    "--forbidden",
                    str(files["forbidden"]),
                    "--results",
                    str(files["results"]),
                ],
                cwd=CONSOLE_DIR,
                env=env,
                timeout_s=NODE_TIMEOUT_S,
            )
            print(redact(result.output, secrets).rstrip())
            if result.timed_out:
                return refuse(f"the browser run took more than {NODE_TIMEOUT_S:.0f}s", 1)
            if result.returncode != 0:
                reason = NODE_EXIT_CODES.get(result.returncode or 1, "failed")
                code = EXIT_CODES.get(reason, result.returncode or 1)
                return refuse(
                    f"screenshots.mjs ended with {result.returncode} ({reason}); no image was published", code
                )
            report = json.loads(files["results"].read_text(encoding="utf-8"))
            problems = skipped_unexpectedly(report["results"])
            if problems:
                return refuse("shots without an image: " + "; ".join(problems), PAGE_EXIT)
            written = [r["name"] for r in report["results"] if r["status"] == "written"]
            publish(staging, written, out_dir)
            skipped = [
                f"{r['name']} ({r.get('reason', '')})" for r in report["results"] if r["status"] == "skipped"
            ]
            print(f"published {len(written)} images to {out_dir.relative_to(ROOT)}")
            if skipped:
                print("skipped: " + "; ".join(skipped))
            return 0
        finally:
            console.stop()
            project.close()


def main() -> int:
    try:
        return run()
    except KeyboardInterrupt:
        return refuse("interrupted; the console and the temporary project were removed", 130)


if __name__ == "__main__":
    raise SystemExit(main())
