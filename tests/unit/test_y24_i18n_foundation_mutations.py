"""Y24 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y24_i18n_foundation.py`.
Each test copies the console (its `node_modules` linked, not copied), breaks one source in the copy and
runs the console tool (Vitest, the type check, lint or the console check) that must then fail. They are
slow, so they have their own file: a feature verify runs them when its task owns this file, and the
regression runs them all. Test names, parameters and ids are unchanged; the helpers and constants they
need are copied here (pytest's importlib mode: no shared test package). Without Node or
`console/node_modules` they FAIL with the reason (never skip), as in the source file.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]


CONSOLE = ROOT / "console"


FILES = [
    "src/i18n/locale.test.ts",
    "src/i18n/messages.test.ts",
    "src/i18n/scan.test.ts",
    "src/i18n/I18nProvider.test.tsx",
    "src/i18n/links.test.tsx",
    "src/i18n/nav.test.ts",
    "src/components/ViewBoundary.test.tsx",
]


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y24 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y15_LIVE_FIXTURES", "Y24_LIVE_FIXTURES"):
        env.pop(name, None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    return report


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def edit(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to change is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def tsc(cwd: Path) -> subprocess.CompletedProcess[str]:
    env = offline_env(os.environ, sys.executable)
    return subprocess.run(
        ["npx", "--no-install", "tsc", "--noEmit"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_s1_the_key_match_is_a_compile_error(tmp_path_factory: pytest.TempPathFactory) -> None:
    """The compiler, not a test, enforces that `ja` has exactly the keys of `en`."""
    require_toolchain()
    base = copy_console(tmp_path_factory.mktemp("y24-tsc-base") / "console")
    clean = tsc(base)
    assert clean.returncode == 0, clean.stdout[-800:]

    missing = copy_console(tmp_path_factory.mktemp("y24-tsc-missing") / "console")
    edit(missing, "i18n/messages/ja/shell.ts", '  "shell.not_found": "見つかりません",\n', "")
    result = tsc(missing)
    assert result.returncode != 0 and "shell.not_found" in result.stdout, result.stdout[-800:]

    extra = copy_console(tmp_path_factory.mktemp("y24-tsc-extra") / "console")
    edit(
        extra, "i18n/messages/ja/shell.ts", '  "shell.title":', '  "shell.only_in_ja": "x",\n  "shell.title":'
    )
    result = tsc(extra)
    assert result.returncode != 0 and "shell.only_in_ja" in result.stdout, result.stdout[-800:]

    only_en = copy_console(tmp_path_factory.mktemp("y24-tsc-en") / "console")
    edit(
        only_en,
        "i18n/messages/en/shell.ts",
        '  "shell.title":',
        '  "shell.only_in_en": "x",\n  "shell.title":',
    )
    result = tsc(only_en)
    assert result.returncode != 0 and "shell.only_in_en" in result.stdout, result.stdout[-800:]

    area = copy_console(tmp_path_factory.mktemp("y24-tsc-area") / "console")
    edit(
        area,
        "i18n/messages/en/links.ts",
        "export const links = {\n",
        'export const links = {\n  "links.x": "x",\n',
    )
    result = tsc(area)
    assert result.returncode != 0 and "links.x" in result.stdout, result.stdout[-800:]


def test_s1_a_placeholder_must_be_given_and_an_unknown_key_does_not_compile(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """`t("shell.who.operating")` and `t("shell.nope")` are type errors, not only run-time ones."""
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y24-tsc-t") / "console")
    (copy / "src" / "i18n" / "probe.ts").write_text(
        'import type { Translate } from "./translate";\n'
        "export function probe(t: Translate): string[] {\n"
        '  return [t("shell.who.operating"), t("shell.nope")];\n'
        "}\n",
        encoding="utf-8",
    )
    result = tsc(copy)
    assert result.returncode != 0
    assert "probe.ts(3," in result.stdout and result.stdout.count("probe.ts") >= 2, result.stdout[-800:]


BREAKS = [
    (
        "a repeated lang is accepted (the first one is used)",
        "i18n/locale.ts",
        "const only = values.length === 1 ? values[0] : undefined;",
        "const only = values[0];",
        ("locale.test.ts",),
    ),
    (
        "an unknown value is accepted as a language",
        "i18n/locale.ts",
        "return LOCALES.some((l) => l === text);",
        "return typeof text === 'string' && text !== '';",
        ("locale.test.ts",),
    ),
    (
        "withLang drops the other parameters",
        "i18n/locale.ts",
        'const params = new URLSearchParams(search);\n  params.delete("lang");',
        'const params = new URLSearchParams();\n  params.delete("lang");',
        ("locale.test.ts", "I18nProvider.test.tsx"),
    ),
    (
        "a language that only starts with ja is Japanese",
        "i18n/locale.ts",
        "const JAPANESE = /^ja(?:[-_]|$)/i;",
        "const JAPANESE = /^ja/i;",
        ("locale.test.ts",),
    ),
    (
        "an unknown key is answered with the key",
        "i18n/translate.ts",
        "if (!Object.hasOwn(catalog, key)) throw new Error(`unknown message key: ${key}`);",
        "if (!Object.hasOwn(catalog, key)) return key;",
        ("messages.test.ts",),
    ),
    (
        "a missing parameter is answered with nothing",
        "i18n/translate.ts",
        "if (value === undefined) throw new Error(`message ${key} needs the parameter {${name}}`);",
        "if (value === undefined) return '';",
        ("messages.test.ts",),
    ),
    (
        "Japanese is answered with the English text",
        "i18n/translate.ts",
        "= { en, ja };",
        "= { en, ja: en };",
        ("messages.test.ts", "I18nProvider.test.tsx"),
    ),
    (
        "the scanner does not read JSX text",
        "i18n/scan.ts",
        'report(node, "jsx-text", undefined, node.text);',
        "",
        ("scan.test.ts",),
    ),
    (
        "the scanner does not read attributes",
        "i18n/scan.ts",
        "if (isTextAttribute(name)) {",
        "if (false) {",
        ("scan.test.ts",),
    ),
    (
        "the scanner passes every word (anything is an identifier)",
        "i18n/scan.ts",
        "  if (isIdentifierShaped(text)) return",
        "  if (!/\\s/.test(text)) return",
        ("scan.test.ts",),
    ),
    (
        "a directive without a reason allows the line",
        "i18n/scan.ts",
        'if (match === null || reason === "") return;',
        "if (match === null) return;",
        ("scan.test.ts",),
    ),
    (
        "a list link loses the language",
        "links/DetailParts.tsx",
        "selectionSearch({ project }, parseLang(search))",
        "selectionSearch({ project })",
        ("links.test.tsx",),
    ),
    (
        "a model link loses the language",
        "links/resources.ts",
        "selectionSearch({ project: owner, model: id }, parseLang(currentSearch))",
        "selectionSearch({ project: owner, model: id })",
        ("links.test.tsx",),
    ),
    (
        "the navigation links lose the language",
        "scope/scope.ts",
        '  if (lang !== undefined) next.set("lang", lang);\n',
        "",
        ("links.test.tsx", "I18nProvider.test.tsx"),
    ),
    (
        "the provider ignores the address (always English)",
        "i18n/I18nProvider.tsx",
        "const locale = parseLang(search) ?? fallback ?? defaultLocale(languages);",
        "const locale = fallback ?? defaultLocale(languages);",
        ("I18nProvider.test.tsx",),
    ),
    (
        "the select does not write the address",
        "i18n/I18nProvider.tsx",
        "search: withLang(search, next), hash }, { replace: true });\n    },",
        "search, hash }, { replace: true });\n    },",
        ("I18nProvider.test.tsx",),
    ),
    (
        "the select pushes a new history entry that drops the other parameters",
        "i18n/I18nProvider.tsx",
        "search: withLang(search, next), hash }, { replace: true });\n    },",
        'search: withLang("", next), hash }, { replace: true });\n    },',
        ("I18nProvider.test.tsx",),
    ),
    (
        "the page language does not follow",
        "i18n/I18nProvider.tsx",
        "    document.documentElement.lang = locale;\n",
        "",
        ("I18nProvider.test.tsx",),
    ),
    (
        "the document title does not follow",
        "i18n/I18nProvider.tsx",
        '    document.title = translate(locale, "shell.title");\n',
        "",
        ("I18nProvider.test.tsx",),
    ),
    (
        "a request carries the language",
        "api/client.ts",
        "  return { project: q.project, model: q.model };",
        '  return { project: q.project, model: q.model, lang: "ja" };',
        ("I18nProvider.test.tsx",),
    ),
    (
        "the language is written to storage",
        "i18n/I18nProvider.tsx",
        "    document.documentElement.lang = locale;\n",
        '    document.documentElement.lang = locale;\n    window.localStorage.setItem("lang", locale);\n',
        ("I18nProvider.test.tsx",),
    ),
    (
        "the scanner does not read a concatenation",
        "i18n/scan.ts",
        "op === ts.SyntaxKind.QuestionQuestionToken || op === ts.SyntaxKind.PlusToken",
        "op === ts.SyntaxKind.QuestionQuestionToken",
        ("scan.test.ts",),
    ),
    (
        "the scanner does not read call arguments",
        "i18n/scan.ts",
        "for (const arg of node.arguments) resultStrings(arg, out, field);",
        "",
        ("scan.test.ts",),
    ),
    (
        "the scanner does not read what an arrow function returns",
        "i18n/scan.ts",
        "    returnsOf(node, out);\n  } else if (ts.isArrayLiteralExpression",
        "  } else if (ts.isArrayLiteralExpression",
        ("scan.test.ts",),
    ),
    (
        "the scanner does not read object fields",
        "i18n/scan.ts",
        "if (isTextField(name)) resultStrings(property.initializer, out, name);",
        "",
        ("scan.test.ts",),
    ),
    (
        "the scanner reads only a list of prop names again",
        "i18n/scan.ts",
        "  return !NON_TEXT_PROPS.includes(name) && !NON_TEXT_SUFFIX.test(name);",
        '  return ["label", "title", "caption"].includes(name);',
        ("scan.test.ts",),
    ),
    (
        "letters joined by a slash or a dot are an identifier",
        "i18n/scan.ts",
        "  return /[0-9_:#@]/.test(text) || /[a-z][A-Z]/.test(text);",
        "  return true;",
        ("scan.test.ts",),
    ),
    (
        "any sentence that starts with factory is a command",
        "i18n/scan.ts",
        ".test(second) && commandTail(rest);",
        ".test(second) || true;",
        ("scan.test.ts",),
    ),
    (
        "a directive reaches the next line too",
        "i18n/scan.ts",
        "    else allowedLines.add(d.line);",
        "    else {\n      allowedLines.add(d.line);\n      allowedLines.add(d.line + 1);\n    }",
        ("scan.test.ts",),
    ),
    (
        "the words of a JSX text can be a directive",
        "i18n/scan.ts",
        "if (seen.has(range.pos) || inJsxText(range.pos)) return;",
        "if (seen.has(range.pos)) return;",
        ("scan.test.ts",),
    ),
    (
        "a directive finds no next line of code",
        "i18n/scan.ts",
        'if (trimmed === "" ||',
        "if (true ||",
        ("scan.test.ts",),
    ),
    (
        "the error boundary says its text in English only",
        "components/ViewBoundary.tsx",
        '<strong>{t("shell.view_failed.title")}</strong>',
        "<strong>This screen failed to render.</strong>",
        ("ViewBoundary.test.tsx", "scan.test.ts"),
    ),
    (
        "a parameter the message does not use is ignored",
        "i18n/translate.ts",
        "    if (!used.includes(name)) throw new Error(`message ${key} has no parameter {${name}}`);",
        "",
        ("messages.test.ts",),
    ),
    (
        "a Japanese navigation label is left in English",
        "i18n/messages/ja/shell.ts",
        '"shell.nav.ledger": "台帳"',
        '"shell.nav.ledger": "Ledger"',
        ("messages.test.ts", "nav.test.ts"),
    ),
    (
        "a Japanese message loses a placeholder",
        "i18n/messages/ja/shell.ts",
        "操作は {actor} · {role} として実行されます",
        "操作は {actor} として実行されます",
        ("messages.test.ts",),
    ),
]


@pytest.mark.parametrize(("label", "rel", "old", "new", "failing"), BREAKS, ids=[b[0] for b in BREAKS])
def test_the_tests_fail_when_the_language_handling_is_broken(
    tmp_path_factory: pytest.TempPathFactory,
    label: str,
    rel: str,
    old: str,
    new: str,
    failing: tuple[str, ...],
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y24-broken") / "console")
    edit(copy, rel, old, new)
    report = run_vitest(copy, copy.parent / "report.json", FILES)
    failed = {t["file"] for t in report["tests"] if t["status"] == "failed"}
    assert report["exit_code"] != 0, f"{label}: the tests still pass on broken source"
    assert failed & set(failing), f"{label}: expected a failure in {failing}, got {sorted(failed)}"


def test_the_scan_of_the_shell_fails_on_a_text_written_into_app_tsx(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """The scan of this task's area is not vacuous: a hard-coded text in `App.tsx` is found."""
    require_toolchain()
    for label, old, new in (
        (
            "an English text",
            '<span className="brand">{t("shell.brand")}</span>',
            '<span className="brand">MLOps Factory console</span>',
        ),
        (
            "a Japanese text",
            '<span className="brand">{t("shell.brand")}</span>',
            '<span className="brand">コンソール</span>',
        ),
        ("an aria-label", '<nav aria-label={t("shell.nav.aria")}>', '<nav aria-label="Views">'),
    ):
        copy = copy_console(tmp_path_factory.mktemp("y24-scan") / "console")
        edit(copy, "App.tsx", old, new)
        report = run_vitest(copy, copy.parent / "report.json", ["src/i18n/scan.test.ts"])
        failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
        assert report["exit_code"] != 0, f"{label}: the scan of the shell still passes"
        assert any("finds nothing in the files of the shell" in n for n in failed), (label, failed)
