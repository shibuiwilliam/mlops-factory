"""K15 (ADR-0081 decisions 1-2): comments and docstrings are English; user-facing strings stay as they are.

S1: no comment or docstring of a Python or TypeScript file under src/, tests/, scripts/, console/src/ or
console/e2e/ that git tracks or would track (untracked files that are not ignored count too: the tree is
often committed late, and the source snapshot lists them as well) holds Japanese (Hiragana, Katakana, CJK
ideographs, full-width punctuation), except the files in `ALLOWED`, each with its reason and the most lines
it may have.

* Python: the comments are the `COMMENT` tokens of `tokenize`; the docstrings are the string-only expression
  statements found with `ast` (module, class and function docstrings and the attribute docstrings after an
  assignment), matched to their own `STRING` tokens by position. The docstring of a Typer command or a
  FastAPI route (a function decorated with `<app>.command(...)`, `.callback(...)`, `.get(...)`, `.post(...)`
  and the like) is its help text: it is user-facing, so it is not a docstring here (not scanned, and compared
  as code).
* TypeScript: the comments are the comment ranges the TypeScript compiler reports
  (`getLeadingCommentRanges` and `getTrailingCommentRanges` around every node and token of the syntax
  tree, minus anything inside a JSX text), read by one `node` process with `console/node_modules/typescript`.
  Without node or the console's dependencies the tests FAIL (they never skip).

An entry of `ALLOWED` whose file no longer holds Japanese in a comment fails (the list cannot rot), and a
"pinned" entry must name a file that is byte-pinned (a stage `code_deps` path of `pipelines/*/pipeline.yaml`,
an evaluator file, or `src/mlops_factory/cases/**`).

S2: K15 changed only comments and docstrings. Every file K15 edited (`EDITED`) is compared between `BASE` (git
HEAD when K15 started; the test fails if this clone lacks it) and the K15 commit, the oldest commit that added
this test file (before that commit exists, the working tree; so later tasks may change these files once K15 is
committed, and a self-test checks how the commit is found): its code without comments and docstrings (Python:
the token stream without `COMMENT`, `NL` and docstring `STRING` tokens; TypeScript: the text with the comment
ranges removed, blank lines and trailing blanks dropped) is the same. Three of those files also carry
uncommitted type-annotation changes of other M13 tasks (`TYPED_ELSEWHERE`); for them the ordered sequence of
their string literals (`STRING` and f-string parts, docstrings out, help texts in) is the same instead, as
type annotations add no literal. The stripping itself is tested on small sources: a change to a comment or
docstring leaves the stripped code equal, a change to any string literal (a screen text, a CLI message or help
text, a test expectation), JSX text or code does not.

Only git, node (the TypeScript compiler), the file system and the parsers run here.
"""

from __future__ import annotations

import ast
import io
import json
import re
import shutil
import subprocess
import tokenize
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
TYPESCRIPT = ROOT / "console" / "node_modules" / "typescript"
SCANNED_ROOTS = ("src/", "tests/", "scripts/", "console/src/", "console/e2e/")
PYTHON_SUFFIXES = (".py", ".pyi")
TS_SUFFIXES = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")

# git HEAD when K15 started (2026-12-03): the version every edited file is compared with
BASE = "862c934"
# this test file: the commit that added it is the K15 commit
THIS_FILE = "tests/unit/test_k15_comment_language.py"

# Hiragana, Katakana (and its phonetic extensions), CJK ideographs (with extension A and the compatibility
# block), CJK symbols and punctuation (the ideographic comma, full stop and brackets), and the half-width and
# full-width forms (the full-width parentheses, colon and so on). Written as code points so that this file
# holds no such character outside a string literal.
JAPANESE_RANGES: tuple[tuple[int, int], ...] = (
    (0x3000, 0x303F),
    (0x3040, 0x309F),
    (0x30A0, 0x30FF),
    (0x31F0, 0x31FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFF00, 0xFFEF),
)
JAPANESE = re.compile("[" + "".join(f"{chr(lo)}-{chr(hi)}" for lo, hi in JAPANESE_RANGES) + "]")

# decorator methods that turn a function's docstring into user-facing help (Typer, FastAPI)
HELP_DECORATORS = frozenset(
    {"command", "callback", "get", "post", "put", "patch", "delete", "head", "options", "api_route", "route"}
)

PINNED_REASON = "pinned: translate with the version bump in M17 (V11)"
MUTATION_REASON = (
    "mutation tests: tests/unit/test_i03_mutation_split.py pins the SHA-256 of every top-level definition"
)
QUOTED_REASON = "quoted text checked by the test"
EXAMPLE_REASON = (
    "example input: the full-width form of an identifier that NFKC folds, not Japanese prose "
    "(the file is outside K15's paths)"
)
REASONS = frozenset({PINNED_REASON, MUTATION_REASON, QUOTED_REASON, EXAMPLE_REASON})
MUTATION_FILE = re.compile(r"^tests/[a-z]+/test_y\d\d_\w+_mutations\.py$")

# file -> (reason it keeps Japanese in a comment or docstring, the most lines of such comments it may have)
ALLOWED: dict[str, tuple[str, int]] = {
    "src/mlops_factory/cases/nlp/evaldata.py": (PINNED_REASON, 1),
    "src/mlops_factory/evaluation/case_adapters.py": (PINNED_REASON, 1),
    "src/mlops_factory/contracts/experiment_diff.py": (EXAMPLE_REASON, 1),
    # the document tests quote the Japanese words, headings and markers that they look for
    "tests/unit/test_k05_m7_docs.py": (QUOTED_REASON, 9),
    "tests/unit/test_k06_m8_docs.py": (QUOTED_REASON, 13),
    "tests/unit/test_k07_m9_docs.py": (QUOTED_REASON, 15),
    "tests/unit/test_k08_m10_docs.py": (QUOTED_REASON, 17),
    "tests/unit/test_k09_overview_docs.py": (QUOTED_REASON, 8),
    "tests/unit/test_k10_doc_consistency.py": (QUOTED_REASON, 9),
    "tests/unit/test_k11_doc_diagrams.py": (QUOTED_REASON, 3),
    "tests/unit/test_k13_quick_docs.py": (QUOTED_REASON, 3),
    "tests/unit/test_k14_m12_docs.py": (QUOTED_REASON, 1),
    # the console text tests quote the Japanese terms of the screens and the glossary that they check
    "tests/unit/test_y13_glossary_sources.py": (QUOTED_REASON, 2),
    "tests/unit/test_y25_part_texts.py": (QUOTED_REASON, 1),
    "tests/unit/test_y26_view_texts.py": (QUOTED_REASON, 1),
    "tests/unit/test_y27_glossary_en.py": (QUOTED_REASON, 6),
    "tests/unit/test_y29_view_texts.py": (QUOTED_REASON, 7),
    # quotes a Japanese string as an example of a pinned count that the test finds
    "tests/unit/test_i09_derived_facts.py": (QUOTED_REASON, 1),
}

# the files K15 edited (comments and docstrings only)
EDITED: tuple[str, ...] = (
    "console/e2e/m10checks.ts",
    "console/src/charts/charts.i18n.test.ts",
    "console/src/gettingStarted/i18n.test.tsx",
    "console/src/glossary/types.ts",
    "console/src/i18n/messages/ja/scope.ts",
    "console/src/i18n/mixed.ts",
    "console/src/i18n/scan.ts",
    "console/src/scope/parts.i18n.test.tsx",
    "console/src/views/WorkflowDetail.test.tsx",
    "src/mlops_factory/approval/app.py",
    "src/mlops_factory/feedback/rules.py",
    "src/mlops_factory/lineage/model_card.py",
    "src/mlops_factory/loops/experiment/scope.py",
    "src/mlops_factory/obs/dashboard/render.py",
    "src/mlops_factory/report/coverage.py",
    "src/mlops_factory/report/limits.py",
    "src/mlops_factory/report/render.py",
    "tests/integration/test_a07_quick_evaluation.py",
    "tests/integration/test_acceptance.py",
    "tests/integration/test_acceptance_cases.py",
    "tests/integration/test_explain_display.py",
    "tests/integration/test_q04_report.py",
    "tests/integration/test_y31_quick_console.py",
    "tests/integration/test_z01_spike.py",
    "tests/unit/test_a05_quick_report.py",
    "tests/unit/test_h14_m11_foundation.py",
    "tests/unit/test_h15_m12_foundation.py",
    "tests/unit/test_m03_forecast_boosters.py",
    "tests/unit/test_y26_view_texts.py",
)

# edited files that also hold other tasks' uncommitted type-annotation changes (ty, I10/I11) since BASE
TYPED_ELSEWHERE = frozenset(
    {
        "src/mlops_factory/approval/app.py",
        "src/mlops_factory/lineage/model_card.py",
        "src/mlops_factory/report/coverage.py",
    }
)


# ---------------------------------------------------------------------------------------------- Python


def _is_help_function(node: ast.AST) -> bool:
    """A function whose docstring is CLI or HTTP help (`@app.command(...)`, `@router.get(...)`, ...)."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Attribute) and target.attr in HELP_DECORATORS:
            return True
    return False


def _docstring_spans(source: str) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """(start, end) positions, as tokenize gives them, of every string-only expression statement that is not
    the help text of a command or a route."""
    tree = ast.parse(source)
    help_docs: set[int] = set()
    for node in ast.walk(tree):
        if _is_help_function(node):
            assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            first = node.body[0]
            if isinstance(first, ast.Expr):
                help_docs.add(id(first))
    lines = source.split("\n")

    def column(lineno: int, byte_offset: int) -> int:
        return len(lines[lineno - 1].encode("utf-8")[:byte_offset].decode("utf-8", "replace"))

    spans = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and id(node) not in help_docs
        ):
            end_line = node.end_lineno if node.end_lineno is not None else node.lineno
            end_col = node.end_col_offset if node.end_col_offset is not None else 0
            spans.append(
                ((node.lineno, column(node.lineno, node.col_offset)), (end_line, column(end_line, end_col)))
            )
    return spans


def _python_tokens(source: str) -> tuple[list[tokenize.TokenInfo], set[int]]:
    """The tokens of `source` and the indexes of the tokens that belong to a docstring."""
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    spans = _docstring_spans(source)
    docs = {
        index
        for index, token in enumerate(tokens)
        if token.type == tokenize.STRING
        and any(start <= token.start and token.end <= end for start, end in spans)
    }
    return tokens, docs


def python_comments(source: str) -> list[tuple[int, str]]:
    """(line, text) of every comment and docstring of a Python source."""
    tokens, docs = _python_tokens(source)
    return [
        (token.start[0], token.string)
        for index, token in enumerate(tokens)
        if token.type == tokenize.COMMENT or index in docs
    ]


def python_code(source: str) -> str:
    """The token stream of a Python source without comments, non-logical newlines and docstrings."""
    tokens, docs = _python_tokens(source)
    return "\n".join(
        f"{tokenize.tok_name[token.type]} {token.string!r}"
        for index, token in enumerate(tokens)
        if token.type not in (tokenize.COMMENT, tokenize.NL) and index not in docs
    )


_LITERAL_TYPES = frozenset(
    {tokenize.STRING}
    | {
        getattr(tokenize, name)
        for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END")
        if hasattr(tokenize, name)
    }
)


def python_literals(source: str) -> list[str]:
    """The string literals of a Python source in order (f-string parts included, docstrings out)."""
    tokens, docs = _python_tokens(source)
    return [
        token.string
        for index, token in enumerate(tokens)
        if token.type in _LITERAL_TYPES and index not in docs
    ]


# ------------------------------------------------------------------------------------------ TypeScript

# Reads [{name, text}] from stdin and writes [{comments: [[line, text]], code}] for each: the comment ranges
# the compiler reports around every node and token (none inside a JSX text), and the text without them.
_TS_READER = r"""
const ts = require(process.argv[1]);
let input = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => { input += chunk; });
process.stdin.on("end", () => {
  const out = JSON.parse(input).map(({ name, text }) => {
    const jsx = /\.[cm]?[jt]sx$/.test(name);
    const kind = jsx ? ts.ScriptKind.TSX : /\.[cm]?js$/.test(name) ? ts.ScriptKind.JS : ts.ScriptKind.TS;
    const sf = ts.createSourceFile(name, text, ts.ScriptTarget.Latest, true, kind);
    const ranges = new Map();
    const jsxText = [];
    const add = (found) => { for (const r of found ?? []) ranges.set(r.pos, r.end); };
    const visit = (node) => {
      if (node.kind === ts.SyntaxKind.JsxText) { jsxText.push([node.pos, node.end]); return; }
      add(ts.getLeadingCommentRanges(text, node.pos));
      add(ts.getTrailingCommentRanges(text, node.end));
      for (const child of node.getChildren(sf)) visit(child);
    };
    visit(sf);
    const inJsxText = (pos) => jsxText.some(([a, b]) => a <= pos && pos < b);
    const kept = [...ranges.entries()].filter(([pos]) => !inJsxText(pos)).sort((a, b) => a[0] - b[0]);
    const comments = [];
    let code = "";
    let at = 0;
    for (const [pos, end] of kept) {
      if (pos < at) continue;
      comments.push([sf.getLineAndCharacterOfPosition(pos).line + 1, text.slice(pos, end)]);
      code += text.slice(at, pos);
      at = end;
    }
    code += text.slice(at);
    return { comments, code };
  });
  process.stdout.write(JSON.stringify(out));
});
"""


def ts_read(items: list[tuple[str, str]]) -> list[tuple[list[tuple[int, str]], str]]:
    """(comments as (line, text), the code without comments) of each (name, source), by the TS compiler."""
    node = shutil.which("node")
    problems = []
    if node is None:
        problems.append("node is not on PATH")
    if not (TYPESCRIPT / "package.json").is_file():
        problems.append("console/node_modules/typescript is missing (make console-setup)")
    if problems:
        pytest.fail("; ".join(problems))
    assert node is not None
    payload = json.dumps([{"name": name, "text": text} for name, text in items])
    done = subprocess.run(
        [node, "-e", _TS_READER, "--", str(TYPESCRIPT)],
        input=payload.encode("utf-8"),
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return [
        ([(int(line), str(text)) for line, text in entry["comments"]], entry["code"])
        for entry in json.loads(done.stdout.decode("utf-8"))
    ]


def ts_normalize(code: str) -> str:
    """Code without blank lines and trailing blanks (a comment removed from its own line leaves one)."""
    return "\n".join(stripped for raw in code.splitlines() if (stripped := raw.rstrip()))


def ts_code(source: str, name: str = "m.tsx") -> str:
    return ts_normalize(ts_read([(name, source)])[0][1])


def ts_comments(source: str, name: str = "m.tsx") -> list[tuple[int, str]]:
    return ts_read([(name, source)])[0][0]


# ---------------------------------------------------------------------------------------------- files


def _japanese(comments: list[tuple[int, str]]) -> list[int]:
    """Lines of the comments that hold Japanese (each line once)."""
    hits: set[int] = set()
    for start, text in comments:
        for offset, part in enumerate(text.split("\n")):
            if JAPANESE.search(part):
                hits.add(start + offset)
    return sorted(hits)


def japanese_lines(path: str, source: str) -> list[int]:
    """Lines of the comments and docstrings of `source` that hold Japanese."""
    if path.endswith(PYTHON_SUFFIXES):
        return _japanese(python_comments(source))
    return _japanese(ts_comments(source, path))


def _git(*args: str, root: Path = ROOT) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)


def adding_commit(path: str, root: Path = ROOT) -> str | None:
    """The oldest commit that added `path` (the K15 commit for this file), or None before it is committed."""
    log = _git("log", "--diff-filter=A", "--format=%H", "--", path, root=root)
    assert log.returncode == 0, log.stderr.decode("utf-8", "replace")
    commits = log.stdout.decode("utf-8").split()
    return commits[-1] if commits else None


def source_at(revision: str, path: str) -> str:
    shown = _git("show", f"{revision}:{path}")
    assert shown.returncode == 0, f"{path} at {revision}: {shown.stderr.decode('utf-8', 'replace').strip()}"
    return shown.stdout.decode("utf-8")


def scanned_sources() -> list[str]:
    listed = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *SCANNED_ROOTS)
    assert listed.returncode == 0, listed.stderr.decode("utf-8", "replace")
    paths = [p for p in listed.stdout.decode("utf-8").split("\0") if p]
    return sorted(p for p in paths if p.endswith(PYTHON_SUFFIXES + TS_SUFFIXES) and (ROOT / p).is_file())


def pinned_files() -> set[str]:
    """Byte-pinned files: stage code_deps of the pipelines, the evaluator files and the case packages."""
    from mlops_factory.evaluation.bundle import evaluator_files

    pinned: set[str] = set()
    for spec_path in sorted((ROOT / "pipelines").glob("*/pipeline.yaml")):
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        pinned.update(spec.get("common_code_deps") or [])
        for stage in spec.get("stages") or []:
            pinned.update(stage.get("code_deps") or [])
    pinned.update(f"src/mlops_factory/{rel}" for rel in evaluator_files())
    pinned.update(
        p.relative_to(ROOT).as_posix() for p in (ROOT / "src/mlops_factory/cases").rglob("*") if p.is_file()
    )
    return pinned


def scan() -> dict[str, list[int]]:
    """Every scanned source with Japanese in a comment or docstring -> those lines."""
    found: dict[str, list[int]] = {}
    sources = scanned_sources()
    ts_paths = [p for p in sources if not p.endswith(PYTHON_SUFFIXES)]
    ts_results = ts_read([(p, (ROOT / p).read_text(encoding="utf-8")) for p in ts_paths])
    for path, (comments, _) in zip(ts_paths, ts_results, strict=True):
        if lines := _japanese(comments):
            found[path] = lines
    for path in sources:
        if path.endswith(PYTHON_SUFFIXES) and (
            lines := japanese_lines(path, (ROOT / path).read_text(encoding="utf-8"))
        ):
            found[path] = lines
    return found


@pytest.fixture(scope="module")
def found() -> dict[str, list[int]]:
    return scan()


# ---------------------------------------------------------------------------------------------- S1


def test_s1_no_japanese_in_comments_or_docstrings_outside_the_allow_list(found: dict[str, list[int]]) -> None:
    outside = {path: lines for path, lines in found.items() if path not in ALLOWED}
    assert not outside, (
        "Japanese in comments or docstrings (translate them, or allow-list with a reason): "
        + "; ".join(f"{path}:{','.join(map(str, lines))}" for path, lines in sorted(outside.items()))
    )
    over = {
        path: (len(lines), ALLOWED[path][1])
        for path, lines in found.items()
        if path in ALLOWED and len(lines) > ALLOWED[path][1]
    }
    assert not over, f"more lines of Japanese comments than allowed (found, allowed): {over}"


def test_s1_every_allow_list_entry_has_a_valid_reason_and_is_still_needed(
    found: dict[str, list[int]],
) -> None:
    sources = set(scanned_sources())
    pinned = pinned_files()
    for path, (reason, most) in ALLOWED.items():
        assert path in sources, f"{path}: not a source under {SCANNED_ROOTS}"
        assert reason in REASONS, f"{path}: unknown reason {reason!r}"
        assert most >= 1, path
        assert path in found, f"{path}: no Japanese comment or docstring any more; remove the stale entry"
        if reason == PINNED_REASON:
            assert path in pinned, f"{path}: allowed as pinned, but no pipeline, evaluator or case pins it"
        if reason == MUTATION_REASON:
            assert MUTATION_FILE.match(path), f"{path}: allowed as a mutation test file, but it is not one"
        if reason == QUOTED_REASON:
            assert path.startswith("tests/"), f"{path}: only a test checks quoted text"


def test_s1_the_scan_reads_every_scanned_root_and_both_languages() -> None:
    sources = scanned_sources()
    for root in ("src/", "tests/", "console/src/", "console/e2e/"):
        assert any(p.startswith(root) for p in sources), root
    for known in (
        "src/mlops_factory/feedback/rules.py",
        "console/src/i18n/scan.ts",
        "console/e2e/m10checks.ts",
    ):
        assert known in sources, known
    # this file is read too
    assert japanese_lines(Path(__file__).name, Path(__file__).read_text(encoding="utf-8")) == []


def test_s1_the_python_reader_finds_comments_and_docstrings_but_not_strings() -> None:
    source = (
        '"""Module docstring: 日本語."""\n'
        "X = 1  # comment: 未実施\n"
        '"""Attribute docstring: 説明."""\n'
        "def f() -> str:\n"
        '    """Function docstring: 注意。"""\n'
        '    return "string literal: 未計算"\n'
        "class C:\n"
        '    """Class docstring: （注）"""\n'
        '    label = f"{X}: 合格"\n'
        'y = "文字列"; "a docstring-like statement after it: 見方"\n'
    )
    assert japanese_lines("m.py", source) == [1, 2, 3, 5, 8, 10]
    assert [text for _, text in python_comments(source)][-1] == '"a docstring-like statement after it: 見方"'
    english = 'X = "未実施"  # not run\nY = ["合格", f"{X}因果"]\nz = "文字列"; "doc"\n'
    assert japanese_lines("m.py", english) == []
    # full-width punctuation alone counts; dashes and arrows do not
    assert japanese_lines("m.py", "x = 1  # a\uff08b\uff09\n") == [1]
    assert japanese_lines("m.py", "x = 1  # an ASCII comment \u2014 with a dash \u2192 and arrows\n") == []


def test_s1_the_help_text_of_a_command_or_a_route_is_not_a_docstring() -> None:
    source = (
        "@app.command('render')\n"
        "def render() -> None:\n"
        '    """CLI help: 未実施."""\n'
        "@router.get('/x')\n"
        "async def page() -> str:\n"
        '    """Route help: 説明."""\n'
        "def helper() -> None:\n"
        '    """Internal: 注意."""\n'
    )
    assert japanese_lines("m.py", source) == [8]


def test_s1_the_typescript_reader_finds_comments_but_not_literals() -> None:
    source = (
        "// line comment: 日本語\n"
        "/* block\n"
        " * comment: 説明 */\n"
        "const a = '// 未実施 not a comment';\n"
        'const b = "/* 合格 */ not a comment";\n'
        "const c = `template ${a + `/* 因果 */`} // 注意 ${b}`; // trailing: 推定\n"
        "const d = /\\/\\/ 日本 [/*]/.test(a);\n"
        "const e = x / 2; // division then comment: 未計算\n"
        "const f = <p>Don't</p>; // after an apostrophe in JSX text: 一\n"
        "const g = <Foo a={1} />; // after a self-closing element: 二\n"
        "const h = <div><Foo a={1} />{/* after a JSX attribute: 三 */}</div>;\n"
        "const i = <p>a ` lone backtick</p>; // after a backtick in JSX text: 四\n"
        "const j = <p>// 五 is JSX text, http://example /* 六 */</p>;\n"
        "{/* jsx comment: 見方 */}\n"
    )
    assert _japanese(ts_comments(source)) == [1, 3, 6, 8, 9, 10, 11, 12, 14]
    comments = [text for _, text in ts_comments(source)]
    assert comments[0] == "// line comment: 日本語"
    assert comments[1].startswith("/* block") and comments[1].endswith("*/")
    assert "// trailing: 推定" in comments and "/* after a JSX attribute: 三 */" in comments
    code = ts_code(source)
    for literal in (
        "'// 未実施 not a comment'",
        '"/* 合格 */ not a comment"',
        "`/* 因果 */`",
        "// 注意 ${b}`",
        "<p>// 五 is JSX text, http://example /* 六 */</p>",
        "<p>Don't</p>",
    ):
        assert literal in code, literal
    assert "見方" not in code and "推定" not in code and "四" not in code


# ---------------------------------------------------------------------------------------------- S2


def test_s2_the_edited_files_changed_only_comments_and_docstrings() -> None:
    assert _git("cat-file", "-e", f"{BASE}^{{commit}}").returncode == 0, f"commit {BASE} is not in this clone"
    assert set(EDITED) >= TYPED_ELSEWHERE
    problems: list[str] = []
    # once K15 is committed, its commit is what K15 changed; later tasks may change these files freely
    k15 = adding_commit(THIS_FILE)
    where = k15 or "the working tree"
    current = {
        path: source_at(k15, path) if k15 else (ROOT / path).read_text(encoding="utf-8") for path in EDITED
    }
    base = {path: source_at(BASE, path) for path in EDITED}
    for path in EDITED:
        left = japanese_lines(path, current[path])
        if len(left) > (ALLOWED[path][1] if path in ALLOWED else 0):
            problems.append(f"{path}: Japanese comments are left in {where} on lines {left}")
        if len(japanese_lines(path, base[path])) <= len(left):
            problems.append(f"{path}: no Japanese comment was translated between {BASE} and {where}")
    ts_paths = [p for p in EDITED if not p.endswith(PYTHON_SUFFIXES)]
    read = ts_read([(p, base[p]) for p in ts_paths] + [(p, current[p]) for p in ts_paths])
    ts_base, ts_now = read[: len(ts_paths)], read[len(ts_paths) :]
    for path, (_, before), (_, after) in zip(ts_paths, ts_base, ts_now, strict=True):
        if ts_normalize(before) != ts_normalize(after):
            problems.append(f"{path}: the code without comments differs between {BASE} and {where}")
    for path in EDITED:
        if not path.endswith(PYTHON_SUFFIXES):
            continue
        if path in TYPED_ELSEWHERE:
            if python_literals(base[path]) != python_literals(current[path]):
                problems.append(
                    f"{path}: the string literals (help texts included) differ between {BASE} and {where}"
                )
        elif python_code(base[path]) != python_code(current[path]):
            problems.append(
                f"{path}: the code without comments and docstrings differs between {BASE} and {where}"
            )
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    ("before", "after", "same"),
    [
        # comments and docstrings may change, also over more lines
        ('"""一行。"""\nx = 1  # 日本語\n', '"""One line,\nnow two."""\nx = 1  # English\n', True),
        (
            "def f():\n    # 注意\n    return 1\n",
            "def f():\n    # careful\n    # (two lines)\n    return 1\n",
            True,
        ),
        ("class C:\n    '''説明'''\n    a = 1\n", "class C:\n    '''Explanation.'''\n    a = 1\n", True),
        # string literals are what the user or the test sees: any change is a difference
        ('MSG = "未実施"\n', 'MSG = "not run"\n', False),
        ('assert "合格" not in text\n', 'assert "pass" not in text\n', False),
        ('x = f"{a} 未計算"\n', 'x = f"{a} not computed"\n', False),
        (
            'def f():\n    """Doc."""\n    return "説明："\n',
            'def f():\n    """Doc."""\n    return "Explain: "\n',
            False,
        ),
        # a string before a docstring-like statement on the same line is code
        ('x = "未実施"; "doc"\n', 'x = "not run"; "doc"\n', False),
        # the help text of a command or a route is user-facing
        (
            '@app.command()\ndef f():\n    """未実施"""\n',
            '@app.command()\ndef f():\n    """not run"""\n',
            False,
        ),
        (
            '@api.post("/x")\ndef f():\n    """説明"""\n',
            '@api.post("/x")\ndef f():\n    """explanation"""\n',
            False,
        ),
        ("x = 1\n", "x = 2\n", False),
    ],
)
def test_s2_the_python_stripping_keeps_strings_and_drops_comments(
    before: str, after: str, same: bool
) -> None:
    assert (python_code(before) == python_code(after)) is same


@pytest.mark.parametrize(
    ("before", "after", "same"),
    [
        ('x: int = 1\nMSG = f"{x} 件"\n', 'x = 1\nMSG = f"{x} 件"\n', True),
        ('MSG = f"{x} 件"\n', 'MSG = f"{x} items"\n', False),
        (
            '@app.command()\ndef f():\n    """未実施"""\n',
            '@app.command()\ndef f():\n    """not run"""\n',
            False,
        ),
        ('def f():\n    """未実施"""\n', 'def f():\n    """not run"""\n', True),
    ],
)
def test_s2_the_literal_sequence_ignores_annotations_but_not_texts(
    before: str, after: str, same: bool
) -> None:
    assert (python_literals(before) == python_literals(after)) is same


TS_PAIRS: list[tuple[str, str, bool]] = [
    ("// 日本語\nconst a = 1;\n", "// English,\n// over two lines\nconst a = 1;\n", True),
    ("const a = 1; /* 説明 */\n", "const a = 1; /* explanation */\n", True),
    ("/**\n * 見方\n */\nexport const b = 2;\n", "/** How to read it. */\nexport const b = 2;\n", True),
    ("const e = <div>{/* 説明 */}</div>;\n", "const e = <div>{/* explanation */}</div>;\n", True),
    ('const t = "説明：";\n', 'const t = "Explain: ";\n', False),
    ("const t = `${n} 件`;\n", "const t = `${n} items`;\n", False),
    ("expect(x).toBe('未実施');\n", "expect(x).toBe('not run');\n", False),
    ("const r = /説明：/;\n", "const r = /Explain: /;\n", False),
    ("const e = <p>見つかりません</p>;\n", "const e = <p>Not found</p>;\n", False),
    ("const e = <p>// 見方</p>;\n", "const e = <p>// how to read</p>;\n", False),
]


def test_s2_the_typescript_stripping_keeps_literals_and_drops_comments() -> None:
    read = ts_read([("m.tsx", text) for pair in TS_PAIRS for text in pair[:2]])
    for index, (before, after, same) in enumerate(TS_PAIRS):
        code_before, code_after = (ts_normalize(read[2 * index][1]), ts_normalize(read[2 * index + 1][1]))
        assert (code_before == code_after) is same, (before, after)


def test_s2_the_k15_commit_is_the_oldest_commit_that_added_this_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        done = _git(
            "-c",
            "user.name=k15",
            "-c",
            "user.email=k15@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
            root=repo,
        )
        assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
        return done.stdout.decode("utf-8").strip()

    git("init", "-q")
    (repo / "other.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "other.py")
    git("commit", "-q", "--no-verify", "-m", "before K15")
    assert adding_commit(THIS_FILE, root=repo) is None  # not committed yet: S2 reads the working tree

    test_file = repo / THIS_FILE
    test_file.parent.mkdir(parents=True)
    test_file.write_text("# first\n", encoding="utf-8")
    git("add", THIS_FILE)
    git("commit", "-q", "--no-verify", "-m", "K15")
    first = git("rev-parse", "HEAD")
    assert adding_commit(THIS_FILE, root=repo) == first

    test_file.write_text("# changed\n", encoding="utf-8")
    git("commit", "-q", "--no-verify", "-am", "a later change (M, not A)")
    git("rm", "-q", THIS_FILE)
    git("commit", "-q", "--no-verify", "-m", "removed")
    test_file.parent.mkdir(parents=True, exist_ok=True)  # `git rm` removed the empty directories
    test_file.write_text("# added again\n", encoding="utf-8")
    git("add", THIS_FILE)
    git("commit", "-q", "--no-verify", "-m", "added again")
    assert git("rev-parse", "HEAD") != first
    assert adding_commit(THIS_FILE, root=repo) == first  # the oldest of the commits that added it
