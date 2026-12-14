"""D08-S1 (ADR-0087): the documents of the Hugging Face import say what the code does, and say plainly
that the real connection to the hub is unconfirmed until a person confirms it.

What is checked, and against what:

- the documents name the allow-list, the license gate, the formats and the bounds, and every number they give
  is the one in the source (the bounds are imported, not retyped here);
- every `uv run factory ...` command of the guide and of the design sections parses against the real command
  tree (options, required options, sub-commands), without running anything and without a network;
- every option name and every reason code the new text mentions exists in the source, and a reason's exit
  code is the code's;
- a few claims of the text are run against the code (a license `other` is refused even when allowed, an
  unquoted date is refused, the number of plugin calls, the sweep of left-over text copies, the bounds);
- the claim "unconfirmed" is made, and no document says the real connection was made;
- the English editions are fresh by the repository's check (`scripts/dev/doc_i18n.py`);
- no overclaim wording.

No network is used and nothing is skipped.
"""

# ruff: noqa: E501  (long literal rows of the document checks are kept on one line)

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import re
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import httpx
import pytest
import typer
import yaml
from typer.testing import CliRunner

from mlops_factory.data import fetch as data_fetch
from mlops_factory.data import hf_cli
from mlops_factory.data.hf import HF_DOWNLOAD_HOSTS, _manifest_of, _provenance
from mlops_factory.data.hf_allowlist import (
    _FORBIDDEN_SUFFIXES,
    MAX_ENTRY_BYTES,
    MAX_FILE_BYTES,
    MAX_FILES,
    MAX_JSON_SCAN_BYTES,
    HfEntry,
    HfRefused,
    check_entry,
    parse_allow_list,
)
from mlops_factory.plugins import host as plugin_host
from mlops_factory.plugins.errors import FailureCode
from mlops_factory.quick import text_embed
from mlops_factory.quick.asset import AssetProvenance, safe_text
from mlops_factory.quick.errors import DEFAULT_EXIT, QuickError, Reason
from mlops_factory.quick.limits import _SIZE_LIMITS, MINUTES_DEFAULT, limits_for

ROOT = Path(__file__).resolve().parents[2]

GUIDE = "docs/user/guides/huggingface.md"
DESIGN = {
    "04": "docs/design/04-cases-data.md",
    "10": "docs/design/10-security.md",
    "18": "docs/design/18-quick-modeling.md",
}
EN_OF = {
    GUIDE: "docs/en/user/guides/huggingface.md",
    DESIGN["04"]: "docs/en/design/04-cases-data.md",
    DESIGN["10"]: "docs/en/design/10-security.md",
    DESIGN["18"]: "docs/en/design/18-quick-modeling.md",
}
# where the text of D08 begins in each file (it runs to the end of the file, or to section 13 of design 18)
MARKERS = {
    DESIGN["04"]: ("**Hugging Faceのdataset・modelの取込み", "**Import of Hugging Face datasets and models"),
    DESIGN["10"]: (
        "**M21：Hugging Faceの取込みの脅威と境界",
        "**M21: threats and boundaries of the Hugging Face import",
    ),
    DESIGN["18"]: (
        "## 12A. Hugging Faceのdatasetと文章の埋め込み",
        "## 12A. Hugging Face datasets and text embedding",
    ),
    GUIDE: ("# Hugging Faceのdatasetとmodelを取り込んで", "# Guide to importing Hugging Face"),
}
SOURCES = (
    "src/mlops_factory/quick/text_embed.py",
    "src/mlops_factory/quick/asset.py",
    "src/mlops_factory/quick/request.py",
    "src/mlops_factory/data/hf.py",
    "src/mlops_factory/data/hf_allowlist.py",
    "src/mlops_factory/data/hf_cli.py",
    "plugins/text_embed/text_embed.py",
)
MIB, GIB = 1024 * 1024, 1024 * 1024 * 1024


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


END_MARKER = "<!-- D08:end -->"
SECTION_13 = "\n## 13. "  # design 18: the chapter stands before section 13 (the K13 test reads 13 to the end of the file)


def slice_new_text(body: str, marker: str, name: str, *, closed_by_comment: bool) -> str:
    """The text of D08 in `body`: from `marker` to the closing comment (design 04, 10 and the guide) or to
    section 13 (design 18). Text added after the closing comment is not D08's and is not read."""
    assert body.count(marker) == 1, f"{name}: the marker {marker!r} must occur exactly once"
    start = body.index(marker)
    if closed_by_comment:
        assert body.count(END_MARKER) == 1, (
            f"{name}: the closing comment {END_MARKER} must occur exactly once"
        )
        end = body.index(END_MARKER, start)
        return body[start:end]
    end = body.find(SECTION_13, start)
    assert end > start, f"{name}: section 13 must follow the chapter"
    return body[start:end]


def new_text(path: str, *, english: bool = False) -> str:
    """The text D08 added to `path` (or to its English edition)."""
    real = EN_OF[path] if english else path
    return slice_new_text(
        read(real), MARKERS[path][1 if english else 0], real, closed_by_comment=path != DESIGN["18"]
    )


ALL_NEW = [(p, e) for p in EN_OF for e in (False, True)]
IDS = [f"{Path(p).name}{'-en' if e else ''}" for p, e in ALL_NEW]


def source_text() -> str:
    return "\n".join(read(p) for p in SOURCES)


# ------------------------------------------------------------------------------ the command tree


@pytest.fixture(scope="module")
def tree() -> Any:
    from mlops_factory.cli.main import app

    return typer.main.get_command(app)


class CommandProblem(Exception):
    """A command line that the real CLI would not accept (unknown command, unknown option, missing option)."""


def is_usage_error(exc: BaseException) -> bool:
    """Whether `exc` is a click usage error (Typer vendors its own click, so it is found by class name)."""
    return any(c.__name__ in ("UsageError", "MissingParameter", "NoSuchOption") for c in type(exc).__mro__)


def parse_command(root: Any, line: str) -> tuple[str, Any]:
    """Parse `uv run factory ...` against the real command tree and return (the command path, its context).
    Nothing is invoked: a wrong command, a wrong option or a missing required option raises `CommandProblem`."""
    tokens = shlex.split(re.sub(r"<[^>]+>", "X", line))
    assert tokens[:3] == ["uv", "run", "factory"], line
    args = tokens[3:]
    cmd = root
    path: list[str] = []
    while hasattr(cmd, "commands"):  # a group: the next word is a sub-command
        if not args or args[0] not in cmd.commands:
            raise CommandProblem(f"no such command in {' '.join(path) or 'factory'}: {args[:1]}")
        path.append(args[0])
        cmd = cmd.commands[args[0]]
        args = args[1:]
    try:
        return " ".join(path), cmd.make_context(path[-1], args)
    except Exception as exc:
        if is_usage_error(exc):
            raise CommandProblem(str(exc)) from exc
        raise


def factory_lines(text: str) -> list[str]:
    """Every `uv run factory ...` command of a text: code-block lines and whole inline code spans."""
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("uv run factory "):
            out.append(stripped)
    for span in re.findall(r"`(uv run factory [^`]+)`", text):
        out.append(span)
    return out


def hf_related(lines: list[str]) -> list[str]:
    """The commands of the Hugging Face import: `hf inspect`, `fetch --asset`, and `quick run --asset`,
    `--text-column`, `--encoder`."""
    return [
        line
        for line in lines
        if " hf inspect " in line or "--asset" in line or "--text-column" in line or "--encoder" in line
    ]


def test_the_command_parser_rejects_a_wrong_command(tree: Any) -> None:
    for bad in (
        "uv run factory hf inspect X",  # --revision is required
        "uv run factory fetch --asset hf:x --no-such-option",
        "uv run factory hf fetch hf:x",  # not a sub-command
        "uv run factory quick run --assets hf:x --target t",
    ):
        with pytest.raises(CommandProblem):
            parse_command(tree, bad)


@pytest.mark.parametrize("path,english", ALL_NEW, ids=IDS)
def test_every_import_command_parses_against_the_real_cli(tree: Any, path: str, english: bool) -> None:
    lines = hf_related(factory_lines(new_text(path, english=english)))
    for line in lines:
        parse_command(tree, line)
    if path == GUIDE:
        paths = {parse_command(tree, line)[0] for line in lines}
        assert {"hf inspect", "fetch", "quick run"} <= paths
        joined = "\n".join(lines)
        for needed in (
            "hf inspect <owner/name> --revision <commit-sha> --kind dataset",
            "fetch --asset hf:example-table",
            "fetch --asset hf:example-table --offline",
            "quick run --asset hf:example-table --target <target-column>",
            "--text-column <text-column> --encoder hf:example-encoder",
        ):
            assert needed in joined, needed


def test_the_commands_the_guide_states_have_the_options_it_names(tree: Any) -> None:
    _, inspect_ctx = parse_command(
        tree, "uv run factory hf inspect owner/name --revision " + "a" * 40 + " --kind model"
    )
    assert inspect_ctx.params["kind"] == "model"
    _, fetch_ctx = parse_command(tree, "uv run factory fetch --asset hf:x --offline")
    assert fetch_ctx.params["asset"] == "hf:x" and fetch_ctx.params["offline"] is True
    _, run_ctx = parse_command(
        tree, "uv run factory quick run --asset hf:x --target t --text-column c --encoder hf:e"
    )
    assert (run_ctx.params["asset"], run_ctx.params["text_column"], run_ctx.params["encoder"]) == (
        "hf:x",
        "c",
        "hf:e",
    )


# ----------------------------------------------------------------- option names and reason codes


def real_options(tree: Any) -> set[str]:
    out: set[str] = set()
    for line in (
        "uv run factory quick run --target t --data d",
        "uv run factory fetch",
        "uv run factory hf inspect x --revision r",
    ):
        _, ctx = parse_command(tree, line)
        for param in ctx.command.params:
            out.update(o for o in param.opts if o.startswith("--"))
    return out


@pytest.mark.parametrize("path,english", ALL_NEW, ids=IDS)
def test_every_option_name_in_the_new_text_is_a_real_option(tree: Any, path: str, english: bool) -> None:
    real = real_options(tree)
    assert {"--asset", "--text-column", "--encoder", "--revision", "--kind", "--offline", "--data"} <= real
    text = new_text(path, english=english)
    mentioned = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", text))
    assert mentioned, "the text names no option"
    unknown = {m for m in mentioned if m not in real}
    assert not unknown, f"options that no command has: {sorted(unknown)}"


PREFIXED = re.compile(r"`((?:asset|encoder|plugin|text)_[a-z_]+)`")
QUICK_SRC = sorted((ROOT / "src/mlops_factory/quick").glob("*.py"))


def valid_whys() -> dict[str, str]:
    """`why` -> the `reason` under which the source raises it, derived from the raise sites (not from the text):
    the `_refused(...)` calls of asset.py (the prefix `asset_` is added) and of text_embed.py, the gates of
    `check_entry` (`asset_<gate>` and `encoder_<gate>`), the closed tables of text_embed.py, and every
    `QuickError(Reason.path_refused | Reason.internal_error, ..., why=...)` of the quick package."""
    out: dict[str, str] = {}
    gates = set(re.findall(r'HfRefused\(\s*"([a-z_]+)"', inspect.getsource(check_entry)))
    assert {"gated", "license", "personal_data", "file_kind", "file_too_large", "file_collision"} <= gates
    asset_src = read("src/mlops_factory/quick/asset.py")
    for call in re.findall(r"_refused\(([^)]*)\)", asset_src):
        for rule in re.findall(r'"([a-z_]+)"', call):
            out[f"asset_{rule}"] = "path_refused"
    for gate in gates:
        out[f"asset_{gate}"] = "path_refused"  # `_refused(exc.code)` of resolve_asset
        out[f"encoder_{gate}"] = "path_refused"  # `_refused(f"encoder_{exc.code}")` of text_embed._resolve
    embed_src = read("src/mlops_factory/quick/text_embed.py")
    for call in re.findall(r"_refused\(([^)]*)\)", embed_src):
        for why in re.findall(r'"((?:asset|encoder|plugin|text)_[a-z_]+)"', call):
            out[why] = "path_refused"  # a literal code, also one in a conditional: `"a" if over else "b"`
    for why in (*text_embed.PLUGIN_REFUSALS.values(), *text_embed._ADMISSION_WHY.values()):
        out[why] = "path_refused"
    for path in QUICK_SRC:
        text = path.read_text(encoding="utf-8")
        for why in re.findall(r'Reason\.path_refused,\s*why="([a-z_]+)"', text):
            out[why] = "path_refused"
        for why in re.findall(r'Reason\.internal_error,\s*step="intake",\s*why="([a-z_]+)"', text):
            out[why] = "internal_error"
    for code in get_args(FailureCode):
        out[f"plugin_failed_{code}"] = "internal_error"
    return {
        why: reason
        for why, reason in out.items()
        if why.startswith(("asset_", "encoder_", "plugin_", "text_"))
    }


NOT_A_WHY = {"text_column": "an option's field name", "text_emb_": "the prefix of the embedding columns"}


def documented_tokens(text: str) -> set[str]:
    """The prefixed codes of a text; `plugin_failed_<code>` stands for the family (its three codes)."""
    tokens: set[str] = {str(t) for t in PREFIXED.findall(text)} - set(NOT_A_WHY)
    if re.search(r"`plugin_failed_<code>`", text):
        tokens |= {f"plugin_failed_{code}" for code in get_args(FailureCode)}
    return tokens


def test_the_raise_sites_give_the_codes_the_documents_are_checked_against() -> None:
    whys = valid_whys()
    assert text_embed.EMBED_COLUMN_PREFIX == "text_emb_"
    assert "text_column" in read("src/mlops_factory/quick/request.py")
    assert not set(NOT_A_WHY) & set(whys)
    assert whys["plugin_input_refused"] == "path_refused" and whys["text_input_too_large"] == "path_refused"
    assert whys["asset_file_count"] == "path_refused" and whys["encoder_license"] == "path_refused"
    assert whys["text_work_not_removed"] == "internal_error" and whys["plugin_outputs"] == "internal_error"
    assert whys["plugin_failed_timeout"] == "internal_error"
    assert "asset_content" not in whys and "text_too_many_tokens" in whys


@pytest.mark.parametrize("path,english", ALL_NEW, ids=IDS)
def test_every_prefixed_reason_code_in_the_new_text_is_a_raised_code(path: str, english: bool) -> None:
    whys = valid_whys()
    text = new_text(path, english=english)
    tokens = documented_tokens(text)
    missing = sorted(t for t in tokens if t not in whys)
    assert not missing, f"codes that no raise site has: {missing}"
    if path in (DESIGN["18"], GUIDE):
        for needed in (
            "text_input_too_large",
            "plugin_input_refused",
            "text_work_not_removed",
            "encoder_too_large",
        ):
            assert needed in tokens, needed


@pytest.mark.parametrize("english", [False, True], ids=["ja", "en"])
def test_each_why_of_the_reason_table_stands_under_the_reason_that_raises_it(english: bool) -> None:
    whys = valid_whys()
    text = new_text(DESIGN["18"], english=english)
    documented: set[str] = set()
    rows = 0
    for line in text.splitlines():
        m = REASON_ROW.match(line)
        if not m:
            continue
        rows += 1
        cell = line.split("|")[2]
        for token in documented_tokens(cell):
            assert whys[token] == m.group(1), f"{token} is raised under {whys[token]}, not {m.group(1)}"
            documented.add(token)
    assert rows == 7
    assert documented == set(whys), f"raised but not in the table: {sorted(set(whys) - documented)}"


GUIDE_BARE = (
    "unlisted",
    "license",
    "personal_data",
    "gated",
    "file_kind",
    "remote_code",
    "content",
    "host_refused",
)


def test_the_bare_codes_of_the_guides_table_are_codes_of_the_import() -> None:
    source = read("src/mlops_factory/data/hf.py") + read("src/mlops_factory/data/hf_allowlist.py")
    for english in (False, True):
        whole = new_text(GUIDE, english=english)
        start = whole.index("## 7.")
        text = whole[start : whole.index("## 8.", start)]  # the chapter of refusals
        rows = [
            line
            for line in text.splitlines()
            if line.startswith("| `") and not line.startswith("| `--") and "`" in line.split("|")[1]
        ]
        cells = " ".join(line.split("|")[1] for line in rows)
        for code in GUIDE_BARE:
            assert f"`{code}`" in cells, (english, code)
        for code in re.findall(r"`([a-z_]+)`", cells):
            if code == "why" or code.startswith(("asset_", "encoder_", "plugin_", "text_")):
                continue
            assert f'"{code}"' in source, f"{code!r} is not a code of data/hf*.py"
    for code in ("offline", "credentials", "usage", "revision"):
        assert f'"{code}"' in source


REASON_ROW = re.compile(r"^\| `([a-z_]+)`\s*[（(](\d+)[）)]")


@pytest.mark.parametrize("english", [False, True], ids=["ja", "en"])
def test_the_reason_table_of_design_18_gives_the_codes_own_exit_codes(english: bool) -> None:
    text = new_text(DESIGN["18"], english=english)
    seen: dict[str, int] = {}
    for line in text.splitlines():
        m = REASON_ROW.match(line)
        if m:
            seen[m.group(1)] = int(m.group(2))
    assert set(seen) == {"invalid_argument", "column_not_found", "path_refused", "internal_error"}
    for name, code in seen.items():
        assert DEFAULT_EXIT[Reason(name)] == code, name
    # exits the guide states for the commands: hf inspect and fetch use 0, 1, 3 and 64
    from mlops_factory.data import hf_cli

    assert (hf_cli.EXIT_FAIL, hf_cli.EXIT_BOUNDARY, hf_cli.EXIT_USAGE) == (1, 3, 64)


# ------------------------------------------------------------------------- numbers are the code's


def plugin_max_tokens() -> int:
    m = re.search(r"^MAX_TOKENS = (\d+)$", read("plugins/text_embed/text_embed.py"), re.M)
    assert m is not None
    return int(m.group(1))


def has_number(line: str, number: str) -> bool:
    """`number` stands in `line` as a whole number (`512` is not found in `1,512` or `5120`)."""
    return re.search(rf"(?<![\d,.]){re.escape(number)}(?![\d,])", line) is not None


def table_row(text: str, anchor: str) -> str:
    """The one table row whose first cell starts with `anchor`."""
    rows = [ln for ln in text.splitlines() if ln.startswith(f"| {anchor}")]
    assert len(rows) == 1, f"{anchor!r}: {len(rows)} rows"
    return rows[0]


def bullet(text: str, start: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.startswith(start)]
    assert len(lines) == 1, f"{start!r}: {len(lines)} lines"
    return lines[0]


def bound_rows(english: bool) -> list[tuple[str, str, str]]:
    """(the first cell of the row, the number it must carry, a word that is in the row) for design 18's bounds."""
    return [
        (r[1 if english else 0], num, word)
        for r, num, word in (
            (
                ("| 行（文章の件数）", "| Rows (number of texts)"),
                f"{text_embed.MAX_ROWS:,}",
                "text_too_many_rows",
            ),
            (("| 1文の文字数", "| Characters per text"), f"{text_embed.MAX_TEXT_CHARS:,}", "text_too_long"),
            (("| 1文のtoken数", "| Tokens per text"), str(plugin_max_tokens()), "text_too_many_tokens"),
            (
                ("| 埋め込みの幅", "| Embedding width"),
                f"{text_embed.MAX_DIM:,}",
                "encoder_unsupported_config",
            ),
            (
                ("| `model.safetensors`", "| `model.safetensors`"),
                f"{text_embed.MAX_MODEL_BYTES // MIB} MiB",
                "encoder_too_large",
            ),
            (
                ("| 1回のplugin呼び出しの行", "| Rows per plugin call"),
                f"{text_embed.CHUNK_ROWS:,}",
                "分けて呼ぶ|split into several",
            ),
        )
    ]


@pytest.mark.parametrize("english", [False, True], ids=["ja", "en"])
def test_each_bound_of_design_18_stands_in_its_own_row_with_the_sources_number(english: bool) -> None:
    assert plugin_max_tokens() == 512 and text_embed.CHUNK_ROWS == 2000
    text = new_text(DESIGN["18"], english=english)
    for cell, number, word in bound_rows(english):
        row = table_row(text, cell[2:])
        assert has_number(row, number), f"{cell!r}: the row does not carry {number}: {row}"
        assert re.search(word, row), f"{cell!r}: the row does not carry {word!r}"
    # the 512 of the token row is a token count: no other number of that row takes its place
    token_row = table_row(text, bound_rows(english)[2][0][2:])
    assert not has_number(token_row, "256")
    host = f"{plugin_host.MAX_INPUT_BYTES // MIB} MiB"
    assert host == "256 MiB"
    assert has_number(bullet(text, "- `text_input_too_large`"), host.split()[0])
    assert "MiB" in bullet(text, "- `text_input_too_large`")
    assert has_number(bullet(text, "- `encoder_too_large`"), str(text_embed.MAX_MODEL_BYTES // MIB))
    rule = bullet(text, "- **分割の規則**" if not english else "- **Rule for splitting**")
    assert has_number(rule, "256") and has_number(rule, str(text_embed.MIN_TEXT_BUDGET // 1024))
    assert "KiB" in rule and "ceil(rows / 2000)" in rule and "`encoder_too_large`" in rule
    assert has_number(rule, f"{text_embed.CHUNK_ROWS:,}")


def guide_rows(english: bool) -> list[tuple[str, str]]:
    names = (
        ("| datasetの1file", "| One dataset file", f"{MAX_FILE_BYTES['dataset'] // MIB} MiB"),
        ("| modelの1file", "| One model file", f"{MAX_FILE_BYTES['model'] // GIB} GiB"),
        ("| 1項目の合計", "| Total of one entry", f"{MAX_ENTRY_BYTES // GIB} GiB"),
        ("| 1項目のfile数", "| Number of files of one entry", str(MAX_FILES)),
        ("| 中身を検査するjson", "| A json whose content is checked", f"{MAX_JSON_SCAN_BYTES // MIB} MiB"),
        ("| 文章の行数", "| Number of text rows", f"{text_embed.MAX_ROWS:,}"),
        ("| 1文の文字数", "| Characters per text", f"{text_embed.MAX_TEXT_CHARS:,}"),
        ("| 1文のtoken数", "| Tokens per text", str(plugin_max_tokens())),
        ("| 埋め込みの幅", "| Embedding width", f"{text_embed.MAX_DIM:,}"),
        ("| `model.safetensors`", "| `model.safetensors`", f"{text_embed.MAX_MODEL_BYTES // MIB} MiB"),
    )
    return [(ja_en[1 if english else 0], ja_en[2]) for ja_en in names]


@pytest.mark.parametrize("english", [False, True], ids=["ja", "en"])
def test_each_limit_of_the_guide_stands_in_its_own_row_with_the_sources_number(english: bool) -> None:
    assert MAX_FILE_BYTES == {"dataset": 512 * MIB, "model": 2 * GIB}
    assert MAX_ENTRY_BYTES == 4 * GIB and MAX_FILES == 64 and MAX_JSON_SCAN_BYTES == 8 * MIB
    text = new_text(GUIDE, english=english)
    for cell, number in guide_rows(english):
        row = table_row(text, cell[2:])
        assert has_number(row, number), f"{cell!r}: the row does not carry {number}: {row}"
    assert "ceil(rows / 2000)" in text


def profile_pattern(profile: str) -> re.Pattern[str]:
    file_bytes, rows, columns = _SIZE_LIMITS[profile]
    return re.compile(
        rf"`{profile}`[^`]*?(?<![\d,]){file_bytes // MIB:,} MiB[^`]*?(?<![\d,]){rows:,}[^`]*?(?<![\d,]){columns:,}(?![\d,])"
    )


@pytest.mark.parametrize("english", [False, True], ids=["ja", "en"])
def test_the_quick_profile_limits_of_the_text_are_the_sources_per_profile(english: bool) -> None:
    assert _SIZE_LIMITS == {
        "lite": (100 * MIB, 500_000, 300),
        "standard": (500 * MIB, 2_000_000, 500),
        "extended": (1024 * MIB, 5_000_000, 1_000),
    }
    # the guide's table: one row per profile
    guide = new_text(GUIDE, english=english)
    for profile, (file_bytes, rows, columns) in _SIZE_LIMITS.items():
        row = table_row(guide, f"`{profile}`")
        for number in (f"{file_bytes // MIB:,} MiB", f"{rows:,}", f"{columns:,}"):
            assert has_number(row, number.removesuffix(" MiB")), (profile, number, row)
        assert f"{file_bytes // MIB:,} MiB" in row
    # design 04 and design 18: a sentence that names each profile with its three numbers
    sentences = {
        DESIGN["04"]: bullet(
            new_text(DESIGN["04"], english=english),
            "- **Limits when it is used as an input of quick**"
            if english
            else "- **quickの入力にするときの上限**",
        ),
        DESIGN["18"]: bullet(
            new_text(DESIGN["18"], english=english),
            "- **The profile limits of quick, and time**" if english else "- **quickのprofileの上限と時間**",
        ),
    }
    for path, sentence in sentences.items():
        for profile in _SIZE_LIMITS:
            assert profile_pattern(profile).search(sentence), (path, english, profile)
        assert "too_large_for_profile" in sentence
    lite = limits_for("lite")
    design18 = sentences[DESIGN["18"]]
    assert (lite.rss_target_gib, lite.memory_cell_cap) == (2.0, 33_554_432)
    assert f"{lite.memory_cell_cap:,}" in design18 and "2.0 GiB" in design18
    assert "35%" in design18 and "rss_target_gib" in design18


@pytest.mark.parametrize("english", [False, True], ids=["ja", "en"])
def test_the_time_limits_of_the_plugin_calls_are_the_sources(english: bool) -> None:
    assert text_embed.PLUGIN_TIMEOUT_S == 900.0 and "timeout" in get_args(FailureCode)
    assert MINUTES_DEFAULT == 10 and limits_for("lite").max_request_minutes == 30
    assert "min(PLUGIN_TIMEOUT_S, max(10.0, seconds_left()))" in read("src/mlops_factory/quick/text_embed.py")
    pipeline = read("src/mlops_factory/quick/pipeline.py")
    assert (
        "deadline = run.started + run.request.minutes * 60.0" in pipeline
    )  # the run's --minutes bounds a call
    design = bullet(new_text(DESIGN["18"], english=english), "- **Time**" if english else "- **時間**")
    for needed in ("PLUGIN_TIMEOUT_S", "900", "--minutes", "10", "30", "plugin_failed_timeout"):
        assert needed in design, needed
    assert has_number(design, "900")
    guide = new_text(GUIDE, english=english)
    line = bullet(guide, "- The time of one embedding call" if english else "- 埋め込みの1回の呼び出しの時間")
    assert has_number(line, "900") and "plugin_failed_timeout" in line
    assert ("has not been measured" in design) if english else ("測っていない" in design)


@pytest.mark.parametrize("english", [False, True], ids=["ja", "en"])
def test_the_limits_of_an_entry_in_design_04_are_the_sources_in_the_gates_line(english: bool) -> None:
    gates = bullet(new_text(DESIGN["04"], english=english), "- **The gates**" if english else "- **関門**")
    for number in ("512", "2", "4", "64", "8"):
        assert has_number(gates, number), (number, gates)
    for unit in ("512 MiB", "2 GiB", "4 GiB", "8 MiB"):
        assert unit in gates, unit
    assert "64" in gates


@pytest.mark.parametrize("english", [False, True], ids=["ja", "en"])
def test_the_security_text_names_the_hosts_the_redirect_bound_and_the_refused_formats(english: bool) -> None:
    text = new_text(DESIGN["10"], english=english)
    for host in HF_DOWNLOAD_HOSTS:
        assert f"`{host}`" in text, host
    assert data_fetch.MAX_REDIRECTS == 5
    assert ("最大5回" if not english else "at most 5 redirects") in text
    for suffix in (".bin", ".pt", ".py"):
        assert suffix in _FORBIDDEN_SUFFIXES, suffix
        assert f"`{suffix}`" in text or f"`*{suffix}`" in text, suffix
    for key in ("auto_map", "trust_remote_code", "custom_pipelines"):
        assert key in text
    table = new_text(DESIGN["04"], english=english)
    for suffix in (".pkl", ".bin", ".pt", ".joblib", ".py", ".zip"):
        assert suffix in _FORBIDDEN_SUFFIXES and f"`{suffix}`" in table, suffix


# --------------------------------------------------------------------- required statements, in both


STATEMENTS = {
    # file: (Japanese regexes, English regexes) that must all be found in the new text
    DESIGN["04"]: (
        (
            r"contracts/hf/allow-list\.yaml",
            r"allowed_licenses",
            r"commit SHA",
            r"safetensors",
            r"Parquet",
            r"ライセンスの表示は、学習データの権利の確認ではない",
            r"private・gatedのrepo",
            r"実接続は一度も確認していない",
            r"仮定",
        ),
        (
            r"contracts/hf/allow-list\.yaml",
            r"allowed_licenses",
            r"commit SHA",
            r"safetensors",
            r"Parquet",
            r"A license shown is not a check of the rights to the training data",
            r"private and gated repos",
            r"never been confirmed",
            r"unmeasured assumptions",
        ),
    ),
    DESIGN["10"]: (
        (
            r"commit SHAの固定",
            r"ライセンスの関門",
            r"safetensors",
            r"Parquet",
            r"tokenを送らない",
            r"private・gatedのrepo",
            r"redirect先のhost",
            r"network無しと宣言し、codeをレビューしたもの",
            r"強制されていない",
            r"人がcodeを読み、そのdigestを.*承認",
            r"開始と再開のたびに",
            r"text_work_not_removed",
            r"50,000行",
            r"実測していない仮定",
            r"実接続.*一度も確認していない",
        ),
        (
            r"Pinned commit SHA",
            r"License gate",
            r"safetensors",
            r"Parquet",
            r"No token is sent",
            r"Private and gated repos",
            r"Redirect hosts",
            r"declared network-free and reviewed",
            r"It is not enforced",
            r"a person reading the code and approving its digest",
            r"at every start and resume",
            r"text_work_not_removed",
            r"50,000 rows",
            r"unmeasured assumption",
            r"has never been confirmed",
        ),
    ),
    DESIGN["18"]: (
        (
            r"`--asset hf:<id>`",
            r"`--text-column <column>`",
            r"`--encoder hf:<id>`",
            r"`ceil\(rows / 2000\)`",
            r"token数の上限は呼び出しの中で見つかる",
            r"早くは検査しない",
            r"fine-tuning",
            r"画像・音声、入れ子の列",
            r"private・gatedのrepo",
            r"受入評価・permit・配備・Registry",
            r"hubへの実接続は確認していない",
            r"強制ではない",
            r"許可一覧には無い",
        ),
        (
            r"`--asset hf:<id>`",
            r"`--text-column <column>`",
            r"`--encoder hf:<id>`",
            r"`ceil\(rows / 2000\)`",
            r"The token bound is found inside a call",
            r"it is not checked early",
            r"Fine-tuning",
            r"Images and audio, nested columns",
            r"Private and gated repos",
            r"acceptance evaluation, permits, deployment or the Registry",
            r"A real connection to the hub has not been confirmed",
            r"this is not enforced|it is not enforced|not enforced",
            r"is not in the allow-list",
        ),
    ),
    GUIDE: (
        (
            r"許可一覧",
            r"ライセンス",
            r"Parquet",
            r"safetensors",
            r"hubへの実接続は、まだ確認していません",
            r"実測していない仮定",
            r"ライセンスの表示は、学習データの権利の確認ではありません",
            r"\*\*人\*\*",
            r"強制されていません",
            r"## 8\. 実接続の確認（人が行う・未確認）",
            r"この確認は、まだ誰も行っていません",
            r"download_hosts",
            r"host not in allowlist",
            r"HF_DOWNLOAD_HOSTS",
            r"tokenは送りません",
            r"fine-tuning",
        ),
        (
            r"allow-list",
            r"license",
            r"Parquet",
            r"safetensors",
            r"A real connection to the hub has not been confirmed yet",
            r"unmeasured assumptions",
            r"A license label is not a check of the rights to the training data",
            r"\*\*A person\*\*",
            r"it is not enforced",
            r"## 8\. Real connection check \(run by a person, unverified\)",
            r"Nobody has done this check yet",
            r"download_hosts",
            r"host not in allowlist",
            r"HF_DOWNLOAD_HOSTS",
            r"No token is sent",
            r"fine-tuning",
        ),
    ),
}


@pytest.mark.parametrize("path,english", ALL_NEW, ids=IDS)
def test_the_new_text_states_the_gates_the_formats_the_limits_and_that_the_connection_is_unconfirmed(
    path: str, english: bool
) -> None:
    text = new_text(path, english=english)
    for pattern in STATEMENTS[path][1 if english else 0]:
        assert re.search(pattern, text, re.S), f"{EN_OF[path] if english else path}: no match for {pattern!r}"


@pytest.mark.parametrize("path,english", ALL_NEW, ids=IDS)
def test_no_document_says_the_real_connection_was_made(path: str, english: bool) -> None:
    text = new_text(path, english=english)
    claims = (
        r"実接続(を|は|に成功|で).{0,8}(確認した|確認済み|成功した)",
        r"確認済みの実接続",
        r"(confirmed|verified|tested) (against|with) the real hub",
        r"real connection (was|has been) (confirmed|made|verified)",
        r"hub (was|has been) reached",
    )
    for claim in claims:
        assert not re.search(claim, text), f"{path}: {claim!r}"


OVERCLAIMS = (
    r"no network at all",
    r"\bguaranteed\b",
    r"\bfully (secure|safe|isolated|sandboxed)\b",
    r"\bcompletely (secure|safe|blocked|isolated)\b",
    r"\bperfectly\b",
    r"\bproves?\b",
    r"causal(ly)? (effect|impact)",
    r"\b100 ?%",
    r"ネットワークを一切",
    r"一切(通信|接続)しない",
    r"完全に(安全|遮断|防|隔離)",
    r"絶対に(安全|大丈夫)",
    r"安全です",
    r"保証されています",
    r"因果(が|は)ある",
    r"合格(です|した)",
)


@pytest.mark.parametrize("path,english", ALL_NEW, ids=IDS)
def test_no_overclaim_wording(path: str, english: bool) -> None:
    text = new_text(path, english=english)
    for pattern in OVERCLAIMS:
        assert not re.search(pattern, text, re.I), f"{path}: {pattern!r}"


@pytest.mark.parametrize("english", [False, True], ids=["ja", "en"])
def test_the_plugin_is_declared_and_reviewed_and_not_enforced_by_the_host(english: bool) -> None:
    for path in (DESIGN["10"], DESIGN["18"], GUIDE):
        text = new_text(path, english=english)
        if english:
            assert "does not block communication" in text, path
            assert "network-free" in text and "declared" in text, path
        else:
            assert "通信を塞ぎません" in text or "通信を塞がない" in text, path
            assert "network無しと宣言" in text, path
    # the manifest and the plugin file say the same (the claim is the source's)
    manifest = read("plugins/text_embed/factory-plugin.toml")
    assert "network = false" in manifest
    assert re.search(r"not\s+enforced", read("plugins/text_embed/text_embed.py"))


# ---------------------------------------------------------------- claims run against the code


def test_the_synthetic_allow_list_of_the_guide_is_a_valid_list_that_passes_the_gates() -> None:
    blocks = re.findall(r"```yaml\n(.*?)```", new_text(GUIDE), re.S)
    assert len(blocks) == 1
    lst = parse_allow_list(blocks[0])
    assert [e.id for e in lst.entries] == ["example-table", "example-encoder"]
    assert {e.kind for e in lst.entries} == {"dataset", "model"}
    for entry in lst.entries:
        check_entry(entry, lst.allowed_licenses)  # raises HfRefused when a gate refuses it
    encoder = lst.entry("example-encoder")
    assert encoder is not None
    assert {f.name for f in encoder.files} == set(text_embed.REQUIRED_FILES)
    # the guide names this repo as an example; the real list does not hold it
    real = parse_allow_list(read("contracts/hf/allow-list.yaml"))
    assert real.entry("example-table") is None and real.entry("example-encoder") is None


def _entry(**changes: object) -> HfEntry:
    base: dict[str, object] = {
        "id": "x",
        "kind": "dataset",
        "repo": "example-org/example-data",
        "commit": "0" * 40,
        "files": [{"name": "data/train.parquet", "size": 10, "sha256": "sha256:" + "0" * 64}],
        "license": "apache-2.0",
        "purpose": "dev evaluation by quick",
        "personal_data": "no",
        "personal_data_accepted_by": None,
        "gated": False,
        "approver": "a person",
        "date": "2026-12-14",
    }
    base.update(changes)
    return HfEntry.model_validate_json(json.dumps(base))


def test_the_gates_the_text_describes_refuse_what_it_says() -> None:
    allowed = ("apache-2.0", "other", "cc-by-nc-4.0", "llama2")
    check_entry(_entry(), allowed)
    for lic in ("other", "cc-by-nc-4.0", "llama2"):  # in the allowed set, and still refused
        with pytest.raises(HfRefused) as err:
            check_entry(_entry(license=lic), allowed)
        assert err.value.code == "license"
    with pytest.raises(HfRefused) as err:
        check_entry(_entry(), ())  # an empty set passes nothing
    assert err.value.code == "license"
    with pytest.raises(HfRefused) as err:
        check_entry(_entry(gated=True), allowed)
    assert err.value.code == "gated"
    with pytest.raises(HfRefused) as err:
        check_entry(_entry(personal_data="unknown"), allowed)
    assert err.value.code == "personal_data"
    check_entry(_entry(personal_data="unknown", personal_data_accepted_by="a person"), allowed)
    for name in ("m.pkl", "m.bin", "x.py", "d.zip", "d.json"):  # a dataset is Parquet or CSV only
        with pytest.raises(HfRefused) as err:
            check_entry(_entry(files=[{"name": name, "size": 10, "sha256": "sha256:" + "0" * 64}]), allowed)
        assert err.value.code == "file_kind"
    big = _entry(files=[{"name": "d.parquet", "size": 512 * MIB + 1, "sha256": "sha256:" + "0" * 64}])
    with pytest.raises(HfRefused) as err:
        check_entry(big, allowed)
    assert err.value.code == "file_too_large"
    with pytest.raises(HfRefused):
        parse_allow_list("schema_version: factory.hf-allow-list/v1\nentries: []\nallowed_licenses: ~\n")


def test_a_branch_a_tag_and_an_unquoted_date_are_refused_by_the_list() -> None:
    entry = (
        "- id: x\n  kind: dataset\n  repo: o/n\n  commit: {commit}\n  files:\n"
        "    - {{name: d.parquet, size: 5, sha256: 'sha256:{z}'}}\n  license: mit\n  purpose: p\n"
        "  personal_data: 'no'\n  approver: a\n  date: {date}\n"
    )
    head = "schema_version: factory.hf-allow-list/v1\nallowed_licenses: [mit]\nentries:\n"
    good = entry.format(commit="'" + "a" * 40 + "'", z="0" * 64, date="'2026-12-14'")
    assert parse_allow_list(head + good).entries[0].commit == "a" * 40
    for branch in ("main", "v1.0"):
        with pytest.raises(HfRefused) as err:
            parse_allow_list(head + entry.format(commit=branch, z="0" * 64, date="'2026-12-14'"))
        assert "40-hex" in str(err.value)
    with pytest.raises(HfRefused):
        parse_allow_list(head + entry.format(commit="'" + "a" * 40 + "'", z="0" * 64, date="2026-12-14"))


def test_the_number_of_plugin_calls_is_at_least_the_rows_over_2000() -> None:
    texts = ["a"] * 4_500
    assert len(text_embed.chunk_texts(texts, budget=1 << 20)) == math.ceil(4_500 / 2_000)
    # a small byte budget makes more calls, never fewer
    small = text_embed.chunk_texts(texts, budget=2_000)
    assert len(small) > math.ceil(4_500 / 2_000)
    assert sum(n for n, _ in small) == 4_500 and all(len(doc) <= 2_000 for _, doc in small)
    with pytest.raises(QuickError) as err:
        text_embed.chunk_texts(["x" * 100], budget=50)
    assert err.value.detail["why"] == "text_input_too_large"


def test_the_text_bounds_refuse_and_never_truncate() -> None:
    assert text_embed.check_texts(["a", None]) == ["a", None]
    for texts, why in (
        (["x" * (text_embed.MAX_TEXT_CHARS + 1)], "text_too_long"),
        ([1.5], "text_not_text"),
        (["a"] * (text_embed.MAX_ROWS + 1), "text_too_many_rows"),
    ):
        with pytest.raises(QuickError) as err:
            text_embed.check_texts(texts)
        assert (err.value.reason, err.value.exit_code, err.value.detail["why"]) == (
            Reason.path_refused,
            1,
            why,
        )
    assert text_embed.check_texts(["x" * text_embed.MAX_TEXT_CHARS]) == ["x" * text_embed.MAX_TEXT_CHARS]


def test_a_start_removes_the_left_over_text_copies_of_every_run(tmp_path: Path) -> None:
    quick = tmp_path / "quick"
    for run in ("20261214-aaaa", "20261214-bbbb"):
        work = quick / run / "work" / "text_embed" / "000-embed" / "in"
        work.mkdir(parents=True)
        (work / "texts.json").write_text('{"texts": ["a sentence"]}')
    (quick / "20261214-cccc").mkdir()  # a run without a leftover
    assert text_embed.sweep_stale_texts(quick) == ["20261214-aaaa", "20261214-bbbb"]
    assert not list(quick.rglob("texts.json"))
    assert text_embed.sweep_stale_texts(quick) == []


# ----------------------------------------------------------------------- the English editions


def i18n():
    if "k16_doc_i18n" not in sys.modules:
        tool = ROOT / "scripts" / "dev" / "doc_i18n.py"
        spec = importlib.util.spec_from_file_location("k16_doc_i18n", tool)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["k16_doc_i18n"] = module
        spec.loader.exec_module(module)
    return sys.modules["k16_doc_i18n"]


@pytest.mark.parametrize("original", list(EN_OF))
def test_the_english_edition_is_fresh_and_keeps_the_originals_code(original: str) -> None:
    tool = i18n()
    assert tool.edition_of(original) == EN_OF[original]
    report = tool.check(EN_OF[original], ROOT)
    assert (report.state, report.problems) == ("fresh", []), (EN_OF[original], report.state, report.problems)
    assert report.original == original


@pytest.mark.parametrize("original", list(EN_OF))
def test_the_relative_links_of_the_japanese_text_resolve(original: str) -> None:
    tool = i18n()
    assert tool.broken_links(original, read(original), ROOT) == []


def test_the_english_edition_goes_stale_when_the_original_changes(tmp_path: Path) -> None:
    """The freshness check is not a constant: a changed original is reported stale."""
    tool = i18n()
    (tmp_path / "docs/user/guides").mkdir(parents=True)
    (tmp_path / "docs/en/user/guides").mkdir(parents=True)
    original = tmp_path / GUIDE
    original.write_text("# a\n", encoding="utf-8")
    import hashlib

    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    edition = tmp_path / EN_OF[GUIDE]
    edition.write_text(f"<!-- translation-of: {GUIDE} sha256:{digest} -->\n> t\n\n# a\n", encoding="utf-8")
    assert tool.check(EN_OF[GUIDE], tmp_path).state == "fresh"
    original.write_text("# a\n\nmore\n", encoding="utf-8")
    assert tool.check(EN_OF[GUIDE], tmp_path).state == "stale"


def test_the_guide_is_linked_from_the_design_text_and_names_the_chapter_it_depends_on() -> None:
    for path in (DESIGN["04"], DESIGN["10"], DESIGN["18"]):
        for english in (False, True):
            assert "user/guides/huggingface.md" in new_text(path, english=english), (path, english)
    guide = new_text(GUIDE)
    assert "../../design/18-quick-modeling.md" in guide and "(quick-modeling.md)" in guide
    assert "#8-実接続の確認人が行う未確認" in guide


# ------------------------------------------------------------------ what each record holds


def _record_entry() -> HfEntry:
    return _entry(
        purpose="dev evaluation, see <b>this</b> [x](http://a.example)",
        personal_data="yes",
        personal_data_accepted_by="A Person <p@example.org>",
        approver="the *approver* <script>",
    )


def test_the_records_hold_what_the_security_text_says_they_hold() -> None:
    entry = _record_entry()
    prov = _provenance(entry, datetime(2026, 12, 14, tzinfo=UTC), ["huggingface.co"])
    manifest = _manifest_of(entry, datetime(2026, 12, 14, tzinfo=UTC), prov["source_url"])
    # (a) provenance.json: the keys the text names, and the human-written strings are stored as written
    for key in (
        "purpose",
        "personal_data",
        "personal_data_accepted_by",
        "approver",
        "source_url",
        "retrieved_at",
        "download_hosts",
        "anonymous",
        "rights_note",
        "entry_digest",
        "approved_on",
    ):
        assert key in prov, key
    assert prov["purpose"] == entry.purpose and prov["approver"] == entry.approver
    assert prov["personal_data_accepted_by"] == entry.personal_data_accepted_by
    # (b) manifest.json: approver, date, purpose and personal data are in the notes as written
    notes = " ".join(manifest.notes)
    assert entry.approver in notes and entry.purpose in notes and "personal data: yes" in notes
    # (c) quick's record: no purpose and no personal data, and the approver goes through safe_text
    assert (
        "purpose" not in AssetProvenance.model_fields and "personal_data" not in AssetProvenance.model_fields
    )
    assert safe_text(entry.approver) == "<redacted>" and safe_text("a person") == "a person"
    audit = (
        text_embed.audit_detail(None),
        __import__("mlops_factory.quick.asset", fromlist=["x"]).audit_detail(None),
    )
    assert audit == ({}, {})


@pytest.mark.parametrize("english", [False, True], ids=["ja", "en"])
def test_the_security_text_lists_the_keys_of_each_record_and_the_limit_of_the_redaction(
    english: bool,
) -> None:
    text = new_text(DESIGN["10"], english=english)
    out = bullet(text, "- **Output and records**" if english else "- **出力と記録**")
    ia, ib, ic = out.index("(a)"), out.index("(b)"), out.index("(c)")
    assert ia < ib < ic
    a, b, c = out[ia:ib], out[ib:ic], out[ic:]
    for key in (
        "purpose",
        "personal_data",
        "personal_data_accepted_by",
        "source_url",
        "anonymous",
        "rights_note",
    ):
        assert f"`{key}`" in a, key
    assert "`purpose`" in b and "`personal_data`" in b and "`manifest.json`" in b
    assert "`purpose`" in c and "`personal_data`" in c  # named as the two it does not hold
    assert "safe_text" in c
    assert "<redacted>" in out
    stored = "as the string a person wrote" if english else "人が許可一覧に書いた文字列のまま"
    assert stored in out and ("name" if english else "個人名") in out
    four = bullet(new_text(DESIGN["04"], english=english), "- **Fetching**" if english else "- **取得**")
    for key in ("purpose", "personal_data", "personal_data_accepted_by", "source_url", "rights_note"):
        assert f"`{key}`" in four, key
    assert "<redacted>" in four


# ------------------------------------------------ the documented behaviour of the commands, run for real


def _hub(handler: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        hf_cli, "client_factory", lambda: httpx.Client(transport=httpx.MockTransport(handler))
    )


def _invoke(args: list[str], monkeypatch: pytest.MonkeyPatch, cwd: Path = ROOT) -> Any:
    from mlops_factory.cli.main import app

    monkeypatch.chdir(cwd)
    return CliRunner().invoke(app, args)


COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _revision_doc(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "sha": COMMIT,
            "gated": False,
            "cardData": {"license": "apache-2.0"},
            "siblings": [
                {"rfilename": "data/train.parquet", "size": 100, "lfs": {"sha256": "ab" * 32, "size": 100}},
                {"rfilename": "data/small.csv", "size": 20},
                {"rfilename": "load_data.py", "size": 10},
            ],
        },
    )


def test_inspect_prints_the_proposal_the_guide_describes(monkeypatch: pytest.MonkeyPatch) -> None:
    _hub(_revision_doc, monkeypatch)
    result = _invoke(["hf", "inspect", "example-org/example-data", "--revision", COMMIT], monkeypatch)
    assert result.exit_code == 0, result.output
    doc = yaml.safe_load(result.output)
    assert set(doc) == {"note", "entry", "verdicts", "refused_files"}
    entry = doc["entry"]
    assert (entry["id"], entry["purpose"], entry["approver"], entry["date"]) == ("", "", "", "")
    assert entry["personal_data"] == "unknown" and entry["personal_data_accepted_by"] is None
    by_name = {f["name"]: f for f in entry["files"]}
    assert by_name["data/train.parquet"]["sha256"] == "sha256:" + "ab" * 32
    assert by_name["data/small.csv"]["sha256"] is None  # a small file without LFS: a person pins it
    assert [f["name"] for f in doc["refused_files"]] == ["load_data.py"]
    # the guide and design 04 say exactly this about the output
    for english in (False, True):
        for path, start in (
            (GUIDE, "- The output is YAML" if english else "- 出力は、`note`"),
            (DESIGN["04"], "- **Registration proposal**" if english else "- **登録の案**"),
        ):
            line = bullet(new_text(path, english=english), start)
            for key in ("note", "entry", "verdicts", "refused_files", "id", "purpose", "approver", "date"):
                assert f"`{key}`" in line, (path, english, key)
            assert "`unknown`" in line and "`null`" in line and "`personal_data`" in line, (path, english)
    # leaving `unknown` is refused by the gate, as the guide says
    filled = {**entry, "id": "x", "purpose": "p", "approver": "a", "date": "2026-12-14"}
    filled["files"] = [{**f, "sha256": f["sha256"] or "sha256:" + "0" * 64} for f in entry["files"]]
    with pytest.raises(HfRefused) as err:
        check_entry(HfEntry.model_validate_json(json.dumps(filled)), ("apache-2.0",))
    assert err.value.code == "personal_data"


def test_the_exit_codes_and_the_messages_the_guide_states_are_the_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def not_found(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    def server_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    inspect_args = ["hf", "inspect", "example-org/example-data", "--revision", COMMIT]
    seen: dict[str, tuple[int, str]] = {}
    _hub(not_found, monkeypatch)
    r = _invoke(inspect_args, monkeypatch)
    seen["inspect refused"] = (r.exit_code, r.output)
    for name, handler in (("server error", server_error), ("connection failure", down)):
        _hub(handler, monkeypatch)
        r = _invoke(inspect_args, monkeypatch)
        seen[f"inspect {name}"] = (r.exit_code, r.output)
    r = _invoke(["hf", "inspect", "example-org/example-data", "--revision", "main"], monkeypatch)
    seen["inspect revision"] = (r.exit_code, r.output)
    r = _invoke(["fetch", "--asset", "hf:d08-no-such-entry"], monkeypatch)
    seen["fetch unlisted"] = (r.exit_code, r.output)
    r = _invoke(["fetch", "--asset", "hf:x", "--case", "anomaly_demo"], monkeypatch)
    seen["fetch with case"] = (r.exit_code, r.output)
    r = _invoke(["fetch", "--asset", "hf:x"], monkeypatch, cwd=tmp_path)
    seen["fetch outside"] = (r.exit_code, r.output)
    r = _invoke(inspect_args, monkeypatch, cwd=tmp_path)
    seen["inspect outside"] = (r.exit_code, r.output)

    assert seen["inspect refused"][0] == 1 and "refused (not_found)" in seen["inspect refused"][1]
    for name in ("inspect server error", "inspect connection failure"):
        code, out = seen[name]
        assert code == 1 and "FAILED:" in out and "refused (" not in out, (name, out)
    assert seen["inspect revision"][0] == 64 and "refused (revision)" in seen["inspect revision"][1]
    assert seen["fetch unlisted"][0] == 1 and "REFUSED (unlisted)" in seen["fetch unlisted"][1]
    assert seen["fetch with case"][0] == 64
    assert seen["fetch outside"][0] == 3 and seen["inspect outside"][0] == 3
    observed = {code for code, _ in seen.values()}
    assert observed == {1, 3, 64}
    for english in (False, True):
        guide = new_text(GUIDE, english=english)
        for start in ("- 終了コード：", "- Exit codes:"):
            for line in (ln for ln in guide.splitlines() if ln.startswith(start)):
                assert observed | {0} <= {
                    int(n) for n in re.findall(r"(?<![\w-])(\d{1,2})(?= [^\d])", line)
                }, line
        assert ("`FAILED: ...`" in guide) and ("`refused (<code>): ...`" in guide)


def test_new_text_stops_at_the_closing_comment_and_at_section_13() -> None:
    body = "x\n**M21 marker** text\n" + END_MARKER + "\nlater addition `--no-such`\n"
    got = slice_new_text(body, "**M21 marker**", "doc", closed_by_comment=True)
    assert "text" in got and "later addition" not in got
    with pytest.raises(AssertionError):
        slice_new_text("**M21 marker**\ntext", "**M21 marker**", "doc", closed_by_comment=True)
    chapter = "a\n## 12A. chapter\nbody\n## 13. status\n`--status-only`\n"
    got = slice_new_text(chapter, "## 12A. chapter", "doc", closed_by_comment=False)
    assert "body" in got and "status-only" not in got
    for path in (DESIGN["04"], DESIGN["10"], GUIDE):
        for english in (False, True):
            assert read(EN_OF[path] if english else path).count(END_MARKER) == 1
