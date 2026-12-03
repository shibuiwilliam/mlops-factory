"""The console's screen registry (I08, ADR-0078 decision 5): one declaration, generated blocks.

`console/src/screens.json` declares every screen of the navigation once: its path, its view component, the
group of the Getting Started map, the catalog keys and the English and Japanese words of its label and
purpose, its detail screens and the read routes it calls with their Project class (`global`, `scoped`,
`by_id`; `shellApi` holds the routes no screen owns). Everything else that used to repeat those facts by hand
is GENERATED from it, between `@generated screens:<block>` markers, in the literal shape the files had (tests
and the e2e check read those files as text):

* `console/src/nav.ts` (`NAV`, `NAV_KEYS`), `console/src/routes.tsx` (the view imports and `VIEW_ROUTES`);
* `console/src/gettingStarted/content.ts` (`SCREEN_NOTES`) and `console/src/links/resources.ts`
  (`DETAIL_PATTERNS`);
* the catalogs `i18n/messages/{en,ja}/shell.ts` (`shell.nav.*`) and `{en,ja}/gettingStarted.ts`
  (`gettingStarted.screen.*`), and the merge of the view catalogs `{en,ja}/views/index.ts` (a view of the
  declaration is merged when its `views/<View>.ts` catalog exists);
* `console/src/scope/projectQueries.test.tsx` (the frontend tests' copy of the route classes) and
  `console/e2e/helpers.ts` (the English heading of each view and the detail routes, for the browser specs);
* `src/mlops_factory/console/screens_generated.py` (whole file: the backend's route classes, the
  navigation's paths and English labels, the views and the detail routes, for `readmodels/scope.py`,
  `e2echeck.py` and tests).

`uv run python -m mlops_factory.console.screens --write` rewrites the blocks; without `--write` it lists the
files that differ and exits 1. Only the blocks change: text outside the markers is never touched, and a file
whose markers are missing is an error, not a silent skip.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DECLARATION = "console/src/screens.json"
PYTHON_MODULE = "src/mlops_factory/console/screens_generated.py"
WRITE_COMMAND = "uv run python -m mlops_factory.console.screens --write"

GROUPS: tuple[str, ...] = ("guide", "status", "read", "operate", "develop")
ROUTE_KINDS: tuple[str, ...] = ("global", "scoped", "by_id", "not_data")
LANGS: tuple[str, ...] = ("en", "ja")
NAV_KEY = "shell.nav."
PURPOSE_KEY = "gettingStarted.screen."

# the shapes of the fields (matched whole with `fullmatch`: a trailing newline is not accepted)
_KEY = re.compile(r"[a-z][a-z0-9_]*")
_VIEW = re.compile(r"[A-Z][A-Za-z0-9]*")
_PATH = re.compile(r"/(?:[a-z0-9-]+(?:/[a-z0-9-]+)*)?")
_DETAIL = re.compile(r"/[a-z0-9-]+(?:/[a-z0-9-]+)*/:[a-z]+")
_API = re.compile(r"/api/[a-z0-9-]+(?:/(?:[a-z0-9-]+|\{[a-z]+\}))*")
_FIELDS = frozenset(
    ("path", "view", "group", "heading", "navKey", "label", "purposeKey", "purpose", "details", "api")
)

Reader = Callable[[str], str | None]


class DeclarationError(ValueError):
    """The declaration is not a valid list of screens (the message names the entry and the field)."""


@dataclass(frozen=True)
class Detail:
    path: str
    view: str


@dataclass(frozen=True)
class Screen:
    path: str
    view: str
    group: str
    heading: str
    nav_key: str
    label: Mapping[str, str]
    purpose_key: str
    purpose: Mapping[str, str]
    details: tuple[Detail, ...]
    api: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Declaration:
    screens: tuple[Screen, ...]
    shell_api: tuple[tuple[str, str], ...]

    def routes(self) -> list[tuple[str, str]]:
        """(path, view) of every route: each screen, then its detail screens, in navigation order."""
        out: list[tuple[str, str]] = []
        for s in self.screens:
            out.append((s.path, s.view))
            out += [(d.path, d.view) for d in s.details]
        return out

    def details(self) -> list[Detail]:
        return [d for s in self.screens for d in s.details]

    def route_classes(self) -> list[tuple[str, str]]:
        return [*(pair for s in self.screens for pair in s.api), *self.shell_api]


# ----------------------------------------------------------------------------------------- the declaration


def _text(entry: Mapping[str, Any], field: str, where: str, pattern: re.Pattern[str] | None = None) -> str:
    value = entry.get(field)
    if not isinstance(value, str) or not value:
        raise DeclarationError(f"{where}: `{field}` must be a non-empty string")
    if pattern is not None and not pattern.fullmatch(value):
        raise DeclarationError(f"{where}: `{field}` {value!r} does not match {pattern.pattern}")
    return value


def _words(entry: Mapping[str, Any], field: str, where: str) -> dict[str, str]:
    value = entry.get(field)
    if not isinstance(value, dict) or set(value) != set(LANGS):
        raise DeclarationError(f"{where}: `{field}` must give exactly {list(LANGS)}")
    out: dict[str, str] = {}
    for lang in LANGS:
        word = value[lang]
        out[lang] = _line(word, f"{where}: `{field}.{lang}`")
    return out


def _line(word: Any, where: str) -> str:
    """One line of text that needs no escaping in a TypeScript or Python string."""
    if (
        not isinstance(word, str)
        or not word.strip()
        or word != word.strip()
        or any(c in word for c in '"\\`')
        or any(not c.isprintable() for c in word)
    ):
        raise DeclarationError(f"{where} must be one line of text without quotes")
    return word


def _api(value: Any, where: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, dict):
        raise DeclarationError(f"{where}: `api` must be an object of route -> class")
    out: list[tuple[str, str]] = []
    for route, kind in value.items():
        if not isinstance(route, str) or not _API.fullmatch(route):
            raise DeclarationError(f"{where}: the route {route!r} is not a read route of /api")
        if not isinstance(kind, str) or kind not in ROUTE_KINDS:
            raise DeclarationError(f"{where}: {route} has the class {kind!r}, not one of {list(ROUTE_KINDS)}")
        if ("{" in route) != (kind == "by_id"):
            raise DeclarationError(f"{where}: {route}: a route takes an id exactly when its class is by_id")
        out.append((route, kind))
    return tuple(out)


def parse(doc: Mapping[str, Any]) -> Declaration:
    """Validate the declaration: every field present and well formed, no path, key, view or route twice,
    and no two routes of the frontend that one address could match."""
    extra = set(doc) - {"$comment", "screens", "shellApi"}
    if extra:
        raise DeclarationError(f"unknown top-level fields {sorted(extra)}")
    raw = doc.get("screens")
    if not isinstance(raw, list) or not raw:
        raise DeclarationError("`screens` must be a non-empty list")
    screens: list[Screen] = []
    for n, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise DeclarationError(f"screens[{n}] is not an object")
        where = f"screens[{n}] ({entry.get('path')!r})"
        extra = set(entry) - _FIELDS
        if extra:
            raise DeclarationError(f"{where}: unknown fields {sorted(extra)}")
        group = _text(entry, "group", where)
        if group not in GROUPS:
            raise DeclarationError(f"{where}: `group` {group!r} is not one of {list(GROUPS)}")
        details_raw = entry.get("details")
        if not isinstance(details_raw, list):
            raise DeclarationError(f"{where}: `details` must be a list (empty when the screen has none)")
        details: list[Detail] = []
        for i, d in enumerate(details_raw):
            at = f"{where} details[{i}]"
            if not isinstance(d, dict) or set(d) != {"path", "view"}:
                raise DeclarationError(f"{at}: must be an object of `path` and `view`")
            details.append(Detail(_text(d, "path", at, _DETAIL), _text(d, "view", at, _VIEW)))
        screens.append(
            Screen(
                path=_text(entry, "path", where, _PATH),
                view=_text(entry, "view", where, _VIEW),
                group=group,
                heading=_line(entry.get("heading"), f"{where}: `heading`"),
                nav_key=_text(entry, "navKey", where, _KEY),
                label=_words(entry, "label", where),
                purpose_key=_text(entry, "purposeKey", where, _KEY),
                purpose=_words(entry, "purpose", where),
                details=tuple(details),
                api=_api(entry.get("api"), where),
            )
        )
    decl = Declaration(tuple(screens), _api(doc.get("shellApi", {}), "shellApi"))
    for what, values in (
        ("path", [p for p, _ in decl.routes()]),
        ("view", [v for _, v in decl.routes()]),
        ("navKey", [s.nav_key for s in decl.screens]),
        ("purposeKey", [s.purpose_key for s in decl.screens]),
        ("English label", [s.label["en"] for s in decl.screens]),
        ("api route", [r for r, _ in decl.route_classes()]),
    ):
        twice = sorted({v for v in values if values.count(v) > 1})
        if twice:
            raise DeclarationError(f"a {what} is declared twice: {twice}")
    paths = [p for p, _ in decl.routes()]
    for i, a in enumerate(paths):
        for b in paths[i + 1 :]:
            if _overlap(a, b):
                raise DeclarationError(f"the routes {a} and {b} can match the same address")
    return decl


def _overlap(a: str, b: str) -> bool:
    """Whether one address can match both frontend patterns (as many segments, each equal or a parameter).

    The backend's routes are not checked: a literal route next to a parameter one (`/api/evaluations/intakes`
    and `/api/evaluations/{report}`) is how the read API is built, and the app registers the literal first."""
    sa, sb = a.split("/"), b.split("/")
    return len(sa) == len(sb) and all(
        x == y or x.startswith(":") or y.startswith(":") for x, y in zip(sa, sb, strict=True)
    )


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    twice = sorted({k for k in keys if keys.count(k) > 1})
    if twice:
        raise DeclarationError(f"{DECLARATION}: a key is repeated in one object: {twice}")
    return dict(pairs)


def load(read: Reader) -> Declaration:
    text = _read(read, DECLARATION)
    try:
        doc = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise DeclarationError(f"{DECLARATION} is not JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise DeclarationError(f"{DECLARATION} is not a JSON object")
    return parse(doc)


def _read(read: Reader, rel: str) -> str:
    """The text of a file the generator reads: present, and with LF line ends (a CRLF file is refused, not
    silently converted)."""
    text = read(rel)
    if text is None:
        raise DeclarationError(f"{rel} is missing")
    if "\r" in text:
        raise DeclarationError(
            f"{rel} has CR line ends: the generator writes LF only, so it does not touch it"
        )
    return text


# ----------------------------------------------------------------------------------------- the blocks


def _q(value: str) -> str:
    """A TypeScript or Python string literal (JSON's escaping is valid in both; non-ASCII is kept as is)."""
    return json.dumps(value, ensure_ascii=False)


def _catalog_name(view: str) -> str:
    return view[0].lower() + view[1:]


def _view_catalogs(decl: Declaration, read: Reader) -> list[str]:
    """The views of the declaration that have a catalog file (`i18n/messages/en/views/<View>.ts`)."""
    seen: list[str] = []
    for _path, view in decl.routes():
        if view not in seen and read(f"console/src/i18n/messages/en/views/{view}.ts") is not None:
            seen.append(view)
    return seen


def ts_blocks(decl: Declaration, read: Reader) -> dict[str, dict[str, list[str]]]:
    """file -> block name -> the lines of the block (without the indentation of the markers)."""
    screens = decl.screens
    routes = decl.routes()
    views = sorted({v for _, v in routes})
    catalogs = _view_catalogs(decl, read)
    classes = decl.route_classes()
    blocks: dict[str, dict[str, list[str]]] = {
        "console/src/nav.ts": {
            "nav": [f"{{ path: {_q(s.path)}, label: {_q(s.label['en'])}, task: null }}," for s in screens],
            "nav-keys": [f"{_q(s.path)}: {_q(NAV_KEY + s.nav_key)}," for s in screens],
        },
        "console/src/routes.tsx": {
            "imports": [f'import {{ {v} }} from "./views/{v}";' for v in views],
            "routes": [f"{{ path: {_q(p)}, View: {v} }}," for p, v in routes],
        },
        "console/src/gettingStarted/content.ts": {
            "screen-notes": [
                f"{_q(s.path)}: {{ group: {_q(s.group)}, purpose: {_q(PURPOSE_KEY + s.purpose_key)} }},"
                for s in screens
            ],
        },
        "console/src/links/resources.ts": {
            "detail-patterns": [f"{_q(d.path)}," for d in decl.details()],
        },
        "console/src/scope/projectQueries.test.tsx": {
            "route-classes": [f"{_q(r)}: {_q(k)}," for r, k in classes],
        },
        "console/e2e/helpers.ts": {
            "headings": [f"{_q(s.path)}: {_q(s.heading)}," for s in screens],
            "detail-routes": [f"{_q(d.path)}," for d in decl.details()],
        },
    }
    for lang in LANGS:
        blocks[f"console/src/i18n/messages/{lang}/shell.ts"] = {
            "nav-labels": [f"{_q(NAV_KEY + s.nav_key)}: {_q(s.label[lang])}," for s in screens],
        }
        blocks[f"console/src/i18n/messages/{lang}/gettingStarted.ts"] = {
            "purposes": [f"{_q(PURPOSE_KEY + s.purpose_key)}: {_q(s.purpose[lang])}," for s in screens],
        }
        blocks[f"console/src/i18n/messages/{lang}/views/index.ts"] = {
            "imports": [f'import {{ {_catalog_name(v)} }} from "./{v}";' for v in catalogs],
            "spread": [f"...{_catalog_name(v)}," for v in catalogs],
        }
    return blocks


def python_module(decl: Declaration) -> str:
    """The whole of `screens_generated.py` (ruff-formatted as written: one entry per line)."""

    def tuple_of(name: str, values: Sequence[str]) -> list[str]:
        return [f"{name}: tuple[str, ...] = (", *(f"    {_q(v)}," for v in values), ")"]

    def dict_of(name: str, pairs: Sequence[tuple[str, str]]) -> list[str]:
        return [f"{name}: dict[str, str] = {{", *(f"    {_q(k)}: {_q(v)}," for k, v in pairs), "}"]

    lines = [
        '"""The console\'s screens, GENERATED from `console/src/screens.json` (I08, ADR-0078 decision 5).',
        "",
        f"Do not edit: change the declaration and run `{WRITE_COMMAND}`.",
        "tests/unit/test_i08_screen_registry.py keeps this file equal to the declaration.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "# the paths of the navigation, in its order",
        *tuple_of("NAV_PATHS", [s.path for s in decl.screens]),
        "",
        "# path -> the English label of the navigation (`nav.ts` `label`, `shell.nav.*` in English)",
        *dict_of("NAV_LABELS", [(s.path, s.label["en"]) for s in decl.screens]),
        "",
        "# path -> the Getting Started group of the screen",
        *dict_of("GROUPS", [(s.path, s.group) for s in decl.screens]),
        "",
        "# every route of the frontend (screens and detail screens) -> its view component",
        *dict_of("VIEWS", decl.routes()),
        "",
        "# the detail screens (addressed by an id)",
        *tuple_of("DETAIL_ROUTES", [d.path for d in decl.details()]),
        "",
        "# every read route of the backend -> how it treats `project` (`readmodels/scope.py` ROUTE_CLASSES)",
        *dict_of("ROUTE_CLASSES", decl.route_classes()),
        "",
    ]
    return "\n".join(lines)


def _begin(name: str) -> str:
    return f"// @generated screens:{name} begin (from screens.json: {WRITE_COMMAND})"


def _end(name: str) -> str:
    return f"// @generated screens:{name} end"


def replace_blocks(text: str, blocks: Mapping[str, list[str]], where: str) -> str:
    """Put each block between its markers (keeping the markers' indentation); all else is unchanged.

    Each block must have exactly one begin line and one end line, in that order and at the same indentation
    (a second begin, a lost end or a begin with another tail is refused, never resolved by guessing)."""
    for name, lines in blocks.items():
        rows = text.split("\n")
        begins = [
            i for i, row in enumerate(rows) if row.lstrip().startswith(f"// @generated screens:{name} begin")
        ]
        ends = [
            i for i, row in enumerate(rows) if row.lstrip().startswith(f"// @generated screens:{name} end")
        ]
        if len(begins) != 1 or len(ends) != 1:
            raise DeclarationError(
                f"{where}: the block {name!r} has {len(begins)} begin and {len(ends)} end markers"
                " (exactly one of each is needed)"
            )
        first, last = begins[0], ends[0]
        indent = rows[first][: len(rows[first]) - len(rows[first].lstrip())]
        if last < first or rows[first] != indent + _begin(name) or rows[last] != indent + _end(name):
            raise DeclarationError(f"{where}: the markers of the block {name!r} are out of order or altered")
        rows[first + 1 : last] = [f"{indent}{line}" for line in lines]
        text = "\n".join(rows)
    return text


def generate(read: Reader) -> dict[str, str]:
    """Every generated file as the declaration makes it: relative path -> the whole new text."""
    decl = load(read)
    out: dict[str, str] = {}
    for rel, blocks in ts_blocks(decl, read).items():
        out[rel] = replace_blocks(_read(read, rel), blocks, rel)
    out[PYTHON_MODULE] = python_module(decl)
    return out


def generated_files() -> tuple[str, ...]:
    """The files the generator writes (a test lists them as the third class: neither declared nor own)."""
    return (*_TS_FILES, PYTHON_MODULE)


_TS_FILES: tuple[str, ...] = (
    "console/src/nav.ts",
    "console/src/routes.tsx",
    "console/src/gettingStarted/content.ts",
    "console/src/links/resources.ts",
    "console/src/scope/projectQueries.test.tsx",
    "console/e2e/helpers.ts",
    *(f"console/src/i18n/messages/{lang}/shell.ts" for lang in LANGS),
    *(f"console/src/i18n/messages/{lang}/gettingStarted.ts" for lang in LANGS),
    *(f"console/src/i18n/messages/{lang}/views/index.ts" for lang in LANGS),
)


def disk_reader(root: Path) -> Reader:
    def read(rel: str) -> str | None:
        path = root / rel
        if not path.is_file():
            return None
        try:  # bytes, not `read_text`: universal newlines would hide a CRLF file
            return path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DeclarationError(f"{rel} is not UTF-8: {exc.reason} at byte {exc.start}") from exc

    return read


def drift(root: Path) -> list[str]:
    """The generated files that differ from what the declaration makes (empty: in step)."""
    read = disk_reader(root)
    return sorted(rel for rel, text in generate(read).items() if read(rel) != text)


def write(root: Path) -> list[str]:
    read = disk_reader(root)
    changed = []
    for rel, text in sorted(generate(read).items()):
        if read(rel) != text:
            (root / rel).write_bytes(text.encode("utf-8"))
            changed.append(rel)
    return changed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mlops_factory.console.screens", description=__doc__)
    parser.add_argument("--write", action="store_true", help="rewrite the generated blocks")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="the project root (default: here)")
    args = parser.parse_args(argv)
    try:
        if args.write:
            changed = write(args.root)
            print("\n".join(f"wrote {rel}" for rel in changed) or "every generated file is in step")
            return 0
        stale = drift(args.root)
    except DeclarationError as exc:
        print(f"screens: {exc}", file=sys.stderr)
        return 2
    if stale:
        print("\n".join(f"differs from {DECLARATION}: {rel}" for rel in stale), file=sys.stderr)
        print(f"run `{WRITE_COMMAND}`", file=sys.stderr)
        return 1
    print("every generated file is in step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
