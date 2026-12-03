"""I08: the console's screens are declared once (`console/src/screens.json`, ADR-0078 decision 5).

I08-S1: what adding a screen touches, in four classes, checked with a fictional screen added to an in-memory
copy of the declaration:
  1. the declaration (`screens.DECLARATION`), written by hand;
  2. the screen's own new files (`OWN_FILES`: its views, their tests and their catalogs), written by hand;
  3. the GENERATED files (`screens.generated_files()`): the generator changes only their generated blocks;
  4. the INDEPENDENT PINS (`INDEPENDENT_PINS`): files that name every screen, route or id on purpose, kept as
     deliberate guards (the route classes are a security review; the id maps feed real ids to probes) or
     owned by another task (I09). Each listed pin is shown to be in step with the declaration now and out of
     step with the fictional one, so a new screen really needs that hand edit; and every file that names all
     the screens, labels, detail routes or route ids is in one of the classes (or in `OTHER_LISTS` with its
     reason), so the list is not silently incomplete.
The generated files on disk are in step with the declaration, a hand edit of a block is undone, and an
invalid declaration or file is refused with a reason.

I08-S2: the 18 screens of M12 keep their routes, navigation, English and Japanese labels and purposes, view
headings, detail screens, route classes and test targets. The golden is `GOLDEN_JSON` below, derived from the
blobs of the named commit `GOLDEN_COMMIT` (a test re-derives it with git). An approved change of those
facts updates the golden on purpose:
`uv run python tests/unit/test_i08_screen_registry.py --update-golden <commit>`.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console import screens, screens_generated
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"

# A screen that does not exist, with a detail screen, a global list route and a route by id
FICTIONAL: dict[str, Any] = {
    "path": "/lineage",
    "view": "Lineage",
    "group": "develop",
    "heading": "Lineage of candidates",
    "navKey": "lineage",
    "label": {"en": "Lineage", "ja": "系譜"},
    "purposeKey": "lineage",
    "purpose": {"en": "Where a candidate came from", "ja": "候補の由来"},
    "details": [{"path": "/lineage/:node", "view": "LineageNode"}],
    "api": {"/api/lineage": "global", "/api/lineage/{node}": "by_id"},
}
# class 2: what the person adding it writes besides the declaration (none of them exists)
OWN_FILES: tuple[str, ...] = (
    "console/src/views/Lineage.tsx",
    "console/src/views/Lineage.test.tsx",
    "console/src/views/LineageNode.tsx",
    "console/src/views/LineageNode.test.tsx",
    "console/src/i18n/messages/en/views/Lineage.ts",
    "console/src/i18n/messages/ja/views/Lineage.ts",
    "console/src/i18n/messages/en/views/LineageNode.ts",
    "console/src/i18n/messages/ja/views/LineageNode.ts",
)


def _routes(d: screens.Declaration, kinds: set[str] | None = None) -> list[str]:
    return [r for s in d.screens for r, k in s.api if kinds is None or k in kinds]


def _ids(d: screens.Declaration) -> list[str]:
    return sorted({m for r, k in d.route_classes() if k == "by_id" for m in re.findall(r"\{\w+\}", r)})


# what a pin holds for a declaration: True when the file is in step with it
PinCheck = Callable[[screens.Declaration, str], bool]
CHECKS: dict[str, PinCheck] = {
    "every screen route": lambda d, t: all(f'"{r}"' in t for r in _routes(d)),
    "every by_id route": lambda d, t: all(f'"{r}"' in t for r in _routes(d, {"by_id"})),
    "every global route": lambda d, t: all(f'"{r}"' in t for r in _routes(d, {"global"})),
    "a real id for every route parameter": lambda d, t: all(f'"{p}"' in t for p in _ids(d)),
    "one link per kind of detail screen": (
        lambda d, t: len(re.findall(r"await first\(", t)) == len(d.details())
    ),
    "one glossary entry per screen and detail screen": (
        lambda d, t: len(re.findall(r'^  "screen\.', t, re.M)) == len(d.routes())
    ),
    "every English label": lambda d, t: all(f'"{s.label["en"]}"' in t for s in d.screens),
    "every Japanese label": lambda d, t: all(f'"{s.label["ja"]}"' in t for s in d.screens),
}
# class 4: file -> (what it must name, why it is kept by hand)
INDEPENDENT_PINS: dict[str, tuple[str, str]] = {
    "console/src/api/client.ts": ("every screen route", "the typed client: one function per read"),
    "tests/unit/test_y14_project_scope.py": ("every global route", "review of what is not filtered"),
    "tests/unit/test_y18_resource_links.py": ("every by_id route", "review of the routes by id"),
    "tests/integration/test_y02_read_api.py": ("a real id for every route parameter", "probe ids"),
    "tests/integration/test_y08_console_open_read.py": ("every screen route", "the open-read probe list"),
    "tests/integration/test_y09_open_read_ui.py": ("a real id for every route parameter", "probe ids"),
    "tests/integration/test_y11_open_start.py": ("a real id for every route parameter", "probe ids"),
    "tests/integration/test_y15_project_selector.py": ("a real id for every route parameter", "probe ids"),
    "tests/integration/test_y18_resource_links.py": ("every by_id route", "probe ids per detail read"),
    "tests/integration/test_y22_console_open_ui.py": ("a real id for every route parameter", "probe ids"),
    "tests/security/test_y07_console_security.py": ("every screen route", "the security probe list"),
    "tests/security/test_y10_console_open_read.py": ("every by_id route", "the security probe ids"),
    "tests/security/test_y38_console_raw_values.py": ("every by_id route", "the raw-value probe ids"),
    "console/e2e/m10.spec.ts": ("one link per kind of detail screen", "which list screen links each kind"),
    "console/src/glossary/entries/screens.json": (
        "one glossary entry per screen and detail screen",
        "the screen's chip text (Japanese, with its source)",
    ),
    "console/src/glossary/entries/en/screens.json": (
        "one glossary entry per screen and detail screen",
        "the screen's chip text (English)",
    ),
    "tests/unit/test_k05_m7_docs.py": ("every English label", "I09's document check (not I08's path)"),
    "tests/unit/test_k12_console_screenshots.py": ("every Japanese label", "I09's document check"),
}
# lists of every screen that are neither declared, generated nor pins, and why
OTHER_LISTS: dict[str, str] = {
    "console/src/api/generated/schema.d.ts": "generated from the backend by `npm run gen:api` (check:api)",
    "src/mlops_factory/console/routes/read.py": "the backend's routes: the screen's own implementation",
    "src/mlops_factory/console/readmodels/scope.py": "the docstring's decision table (prose; not checked)",
    "tests/unit/test_i08_screen_registry.py": "this test (the golden below)",
}


def tree() -> dict[str, str]:
    """The declaration, every generated file and the view catalogs, as they are on disk."""
    files = {screens.DECLARATION, *screens.generated_files()}
    files |= {p.relative_to(ROOT).as_posix() for p in (SRC / "i18n/messages").glob("*/views/*.ts")}
    return {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in sorted(files)}


def reader(files: dict[str, str]) -> Callable[[str], str | None]:
    return files.get


def strip_blocks(text: str) -> str:
    """The text outside the generated blocks (the markers stay, their bodies go)."""
    return re.sub(
        r"(// @generated screens:(\S+) begin[^\n]*\n).*?(^[ \t]*// @generated screens:\2 end)",
        r"\1\3",
        text,
        flags=re.S | re.M,
    )


def with_fictional() -> dict[str, str]:
    files = tree()
    doc = json.loads(files[screens.DECLARATION])
    doc["screens"].append(copy.deepcopy(FICTIONAL))
    files[screens.DECLARATION] = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    for rel in OWN_FILES:
        assert not (ROOT / rel).exists(), f"{rel} exists: the fictional screen must not be a real one"
        view = Path(rel).stem.removesuffix(".test")
        name = view[0].lower() + view[1:]
        files[rel] = f'export const {name} = {{ "views.{name}.title": "x" }} as const;\n'
    return files


# ----------------------------------------------------------------------------------------------- I08-S1


def test_i08_s1_a_fictional_screen_changes_only_the_declaration_its_own_files_and_generated_blocks() -> None:
    before = tree()
    files = with_fictional()
    after = screens.generate(reader(files))
    changed = {rel for rel, text in after.items() if before[rel] != text}

    hand_edited = {screens.DECLARATION, *OWN_FILES}
    generated = set(screens.generated_files())
    # the classes do not overlap; the generator writes the generated files and nothing else
    assert hand_edited.isdisjoint(generated) and generated.isdisjoint(INDEPENDENT_PINS)
    assert set(after) == generated
    # every generated file names the new screen, and only inside its blocks
    assert changed == generated, sorted(generated - changed)
    for rel in sorted(changed - {screens.PYTHON_MODULE}):
        assert strip_blocks(after[rel]) == strip_blocks(before[rel]), f"{rel}: text outside a block changed"

    def added_lines(rel: str) -> set[str]:
        return {line.strip() for line in after[rel].splitlines()} - {
            line.strip() for line in before[rel].splitlines()
        }

    assert added_lines("console/src/nav.ts") == {
        '{ path: "/lineage", label: "Lineage", task: null },',
        '"/lineage": "shell.nav.lineage",',
    }
    assert added_lines("console/src/routes.tsx") == {
        'import { Lineage } from "./views/Lineage";',
        'import { LineageNode } from "./views/LineageNode";',
        '{ path: "/lineage", View: Lineage },',
        '{ path: "/lineage/:node", View: LineageNode },',
    }
    assert added_lines("console/src/gettingStarted/content.ts") == {
        '"/lineage": { group: "develop", purpose: "gettingStarted.screen.lineage" },'
    }
    assert added_lines("console/src/links/resources.ts") == {'"/lineage/:node",'}
    assert added_lines("console/src/scope/projectQueries.test.tsx") == {
        '"/api/lineage": "global",',
        '"/api/lineage/{node}": "by_id",',
    }
    assert added_lines("console/e2e/helpers.ts") == {
        '"/lineage": "Lineage of candidates",',
        '"/lineage/:node",',
    }
    assert added_lines("console/src/i18n/messages/en/shell.ts") == {'"shell.nav.lineage": "Lineage",'}
    assert added_lines("console/src/i18n/messages/ja/shell.ts") == {'"shell.nav.lineage": "系譜",'}
    assert added_lines("console/src/i18n/messages/en/gettingStarted.ts") == {
        '"gettingStarted.screen.lineage": "Where a candidate came from",'
    }
    assert added_lines("console/src/i18n/messages/ja/gettingStarted.ts") == {
        '"gettingStarted.screen.lineage": "候補の由来",'
    }
    for lang in ("en", "ja"):
        assert added_lines(f"console/src/i18n/messages/{lang}/views/index.ts") == {
            'import { lineage } from "./Lineage";',
            'import { lineageNode } from "./LineageNode";',
            "...lineage,",
            "...lineageNode,",
        }
    # the backend's module, executed: the screen, its detail and its routes, with their classes
    module: dict[str, Any] = {}
    exec(compile(after[screens.PYTHON_MODULE], screens.PYTHON_MODULE, "exec"), module)
    assert module["NAV_PATHS"][-1] == "/lineage" and module["NAV_LABELS"]["/lineage"] == "Lineage"
    assert module["VIEWS"]["/lineage/:node"] == "LineageNode"
    assert module["DETAIL_ROUTES"][-1] == "/lineage/:node"
    assert module["ROUTE_CLASSES"] == {
        **screens_generated.ROUTE_CLASSES,
        "/api/lineage": "global",
        "/api/lineage/{node}": "by_id",
    }


def _fictional_declaration() -> screens.Declaration:
    return screens.load(reader(with_fictional()))


def test_i08_s1_each_independent_pin_is_in_step_now_and_needs_a_hand_edit_for_the_new_screen() -> None:
    """Class 4 is honest: the fictional screen leaves every listed pin out of step (a hand edit is needed),
    while today's declaration leaves every one of them in step (the check is not vacuous)."""
    now = screens.load(screens.disk_reader(ROOT))
    fictional = _fictional_declaration()
    for rel, (what, _why) in INDEPENDENT_PINS.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert CHECKS[what](now, text), f"{rel} does not name {what} of today's screens"
        assert not CHECKS[what](fictional, text), f"{rel} would not need an edit: it is not a pin of {what}"


def _lists_every(text: str, d: screens.Declaration) -> list[str]:
    """Which facts of all the screens a file names in full (a file naming them all enumerates the screens)."""
    tokens = {
        "nav paths": [f'"{s.path}"' for s in d.screens if s.path != "/"],
        "detail routes": [f'"{x.path}"' for x in d.details()],
        "route ids": _ids(d),
        "English labels": [f'"{s.label["en"]}"' for s in d.screens],
        "Japanese labels": [f'"{s.label["ja"]}"' for s in d.screens],
    }
    return [name for name, wanted in tokens.items() if all(t in text for t in wanted)]


def test_i08_s1_every_file_that_lists_all_the_screens_is_in_a_class() -> None:
    """A file that names every screen, label, detail route or route id is declared, generated, a pin or
    an explained other list: a new hand-kept list of the screens fails here until it is classified."""
    now = screens.load(screens.disk_reader(ROOT))
    roots = ("tests", "console/src", "console/e2e", "src/mlops_factory")
    found: dict[str, list[str]] = {}
    for top in roots:
        for path in sorted((ROOT / top).rglob("*")):
            if (
                not path.is_file()
                or "node_modules" in path.parts
                or path.suffix
                not in {
                    ".py",
                    ".ts",
                    ".tsx",
                    ".json",
                }
            ):
                continue
            hits = _lists_every(path.read_text(encoding="utf-8", errors="replace"), now)
            if hits:
                found[path.relative_to(ROOT).as_posix()] = hits
    classified = {screens.DECLARATION, *screens.generated_files(), *INDEPENDENT_PINS, *OTHER_LISTS}
    assert sorted(set(found) - classified) == [], {k: found[k] for k in set(found) - classified}
    # and every listed other list or pin is still found by the scan or the pin check (no stale entry)
    for rel in OTHER_LISTS:
        assert (ROOT / rel).is_file() and rel in found, rel


def test_i08_s1_a_view_without_its_own_catalog_is_not_merged() -> None:
    """The merge of the view catalogs follows the files: a declared view whose catalog is missing is not
    imported (the type check then fails on its keys), and no catalog is invented."""
    files = with_fictional()
    del files["console/src/i18n/messages/en/views/LineageNode.ts"]
    index = screens.generate(reader(files))["console/src/i18n/messages/en/views/index.ts"]
    assert 'import { lineage } from "./Lineage";' in index
    assert "LineageNode" not in index


def test_i08_s1_the_generated_files_on_disk_are_the_declarations() -> None:
    assert screens.drift(ROOT) == [], f"run `{screens.WRITE_COMMAND}`"
    assert ROUTE_CLASSES == screens_generated.ROUTE_CLASSES
    assert e2e.nav_routes(CONSOLE) == screens_generated.NAV_PATHS


def test_i08_s1_a_hand_edit_inside_a_block_is_drift_and_one_outside_is_kept() -> None:
    files = tree()
    nav = files["console/src/nav.ts"]
    line = '  { path: "/ledger", label: "Ledger", task: null },\n'
    assert line in nav
    files["console/src/nav.ts"] = nav.replace(line, line.replace('label: "Ledger"', 'label: "Book"'))
    out = screens.generate(reader(files))
    assert out["console/src/nav.ts"] == nav, "the block is rewritten from the declaration"
    edited = files["console/src/nav.ts"]
    files["console/src/nav.ts"] = edited.replace("interface NavItem", "interface NavItem /* x */")
    assert "/* x */" in screens.generate(reader(files))["console/src/nav.ts"]


def _copy_project(dest: Path) -> Path:
    for rel in tree():
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dest / rel)
    return dest


def test_i08_s1_the_command_checks_and_writes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project = _copy_project(tmp_path)
    assert screens.main(["--root", str(project)]) == 0
    decl = project / screens.DECLARATION
    doc = json.loads(decl.read_text(encoding="utf-8"))
    doc["screens"].append(copy.deepcopy(FICTIONAL))
    decl.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    capsys.readouterr()
    assert screens.main(["--root", str(project)]) == 1
    err = capsys.readouterr().err
    assert "console/src/nav.ts" in err and screens.PYTHON_MODULE in err and screens.WRITE_COMMAND in err
    assert screens.main(["--root", str(project), "--write"]) == 0
    assert screens.main(["--root", str(project)]) == 0
    written = (project / "console/src/nav.ts").read_text(encoding="utf-8")
    assert '{ path: "/lineage", label: "Lineage", task: null },' in written


def _refused(project: Path, capsys: pytest.CaptureFixture[str], reason: str) -> None:
    """`--write` exits 2 with the reason and writes nothing."""
    before = {rel: (project / rel).read_bytes() for rel in tree()}
    capsys.readouterr()
    assert screens.main(["--root", str(project), "--write"]) == 2
    assert reason in capsys.readouterr().err
    assert {rel: (project / rel).read_bytes() for rel in tree()} == before


@pytest.mark.parametrize(
    ("rel", "edit", "reason"),
    [
        (  # a second begin marker: the text between the two must not be eaten
            "console/src/nav.ts",
            lambda t: t.replace("export const NAV_KEYS", screens._begin("nav") + "\nexport const NAV_KEYS"),
            "the block 'nav' has 2 begin and 1 end markers",
        ),
        (
            "console/src/nav.ts",
            lambda t: t.replace("// @generated screens:nav end", ""),
            "the block 'nav' has 1 begin and 0 end markers",
        ),
        (
            "console/src/nav.ts",
            lambda t: t.replace("screens:nav begin (from", "screens:nav begin (by"),
            "the markers of the block 'nav' are out of order or altered",
        ),
        ("console/src/nav.ts", lambda t: t.replace("\n", "\r\n"), "console/src/nav.ts has CR line ends"),
        (screens.DECLARATION, lambda t: t[:-3], "is not JSON"),
        (
            screens.DECLARATION,
            lambda t: t.replace('"view": "Overview",', '"view": "Overview", "view": "Cases",'),
            "a key is repeated in one object: ['view']",
        ),
    ],
)
def test_i08_s1_a_broken_file_is_refused_and_nothing_is_written(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    rel: str,
    edit: Callable[[str], str],
    reason: str,
) -> None:
    project = _copy_project(tmp_path)
    path = project / rel
    path.write_bytes(edit(path.read_bytes().decode("utf-8")).encode("utf-8"))
    _refused(project, capsys, reason)


def test_i08_s1_a_file_that_is_not_utf8_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = _copy_project(tmp_path)
    path = project / "console/src/routes.tsx"
    path.write_bytes(path.read_bytes() + b"\xff\xfe")
    _refused(project, capsys, "console/src/routes.tsx is not UTF-8")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda d: d["screens"].append(copy.deepcopy(d["screens"][2])), "declared twice"),
        (lambda d: d["screens"][1].update(group="admin"), "`group` 'admin'"),
        (lambda d: d["screens"][1]["label"].pop("ja"), "`label` must give exactly ['en', 'ja']"),
        (lambda d: d["screens"][1]["purpose"].update(ja=""), "`purpose.ja` must be one line"),
        (lambda d: d["screens"][1]["label"].update(en="Over\nview"), "`label.en` must be one line"),
        (lambda d: d["screens"][1].update(heading='Over"view'), "`heading` must be one line"),
        (lambda d: d["screens"][1].update(view="Overview\n"), "`view` 'Overview\\n' does not match"),
        (lambda d: d["screens"][1].update(path="/x\n"), "`path` '/x\\n' does not match"),
        (lambda d: d["screens"][2]["api"].update({"/api/cases/{case}": "scoped"}), "exactly when its class"),
        (lambda d: d["screens"][2]["api"].update({"/api/cases": "filtered"}), "the class 'filtered'"),
        (lambda d: d["screens"][2]["api"].update({"/api/cases\n": "scoped"}), "is not a read route"),
        (lambda d: d["screens"][2]["details"].append({"path": "/cases/x", "view": "X"}), "does not match"),
        (lambda d: d["screens"][2].update(extra=1), "unknown fields ['extra']"),
        (lambda d: d.update(more=1), "unknown top-level fields ['more']"),
        (lambda d: d["screens"][3].update(view="CaseDetail"), "a view is declared twice"),
        (  # one address, two screens: /cases/abc would be both the case and the new detail
            lambda d: d["screens"][3]["details"].append({"path": "/cases/:other", "view": "Other"}),
            "the routes /cases/:case and /cases/:other can match the same address",
        ),
    ],
)
def test_i08_s1_an_invalid_declaration_is_refused_with_its_reason(
    change: Callable[[dict[str, Any]], None], reason: str
) -> None:
    doc = json.loads(tree()[screens.DECLARATION])
    change(doc)
    with pytest.raises(screens.DeclarationError, match=re.escape(reason)):
        screens.parse(doc)


# ----------------------------------------------------------------------------------------------- I08-S2


def blob_reader(commit: str) -> Callable[[str], str]:
    """Files as they were at `commit` (fails with the reason when git or the commit is not there: no skip)."""
    assert shutil.which("git") is not None, "I08-S2 derives the golden with git: git is not on PATH"

    def read(rel: str) -> str:
        command = ["git", "show", f"{commit}:{rel}"]
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False, timeout=60)
        assert run.returncode == 0, f"{' '.join(command)} failed (a shallow clone?): {run.stderr[-300:]}"
        return run.stdout

    return read


def facts(read: Callable[[str], str], classes_file: str) -> dict[str, Any]:
    """What the screens are, read from the sources as text (the same parser for the golden and the tree).
    Before I08 the route classes were a literal in `readmodels/scope.py`; now they are generated."""
    nav = read("console/src/nav.ts")
    routes = read("console/src/routes.tsx")
    content = read("console/src/gettingStarted/content.ts")
    resources = read("console/src/links/resources.ts")
    helpers = read("console/e2e/helpers.ts")

    def catalog(lang: str, name: str, prefix: str) -> dict[str, str]:
        text = read(f"console/src/i18n/messages/{lang}/{name}.ts")
        return dict(re.findall(rf'^  "({re.escape(prefix)}\w+)": "([^"]*)",$', text, re.M))

    def merged(lang: str) -> list[str]:
        text = read(f"console/src/i18n/messages/{lang}/views/index.ts")
        return sorted(re.findall(r'^import \{ (\w+) \} from "\./\w+";$', text, re.M))

    def block(text: str, start: str, end: str) -> str:
        part = text[text.index(start) :]
        return part[: part.index(end)]

    notes = re.findall(
        r'^  "(/[^"]*)": \{ group: "(\w+)", purpose: "(gettingStarted\.screen\.\w+)" \},$', content, re.M
    )
    return {
        "nav": [list(p) for p in re.findall(r'\{ path: "([^"]+)", label: "([^"]+)", task: null \}', nav)],
        "nav_keys": dict(re.findall(r'^  "(/[^"]*)": "(shell\.nav\.\w+)",$', nav, re.M)),
        "routes": sorted(list(p) for p in re.findall(r'\{ path: "([^"]+)", View: (\w+) \}', routes)),
        "notes": {p: [g, k] for p, g, k in notes},
        "details": sorted(re.findall(r'^  "(/[^"]+)",$', block(resources, "DETAIL_PATTERNS", "];"), re.M)),
        "headings": dict(re.findall(r'^  "(/[^"]*)": "([^"]+)",$', block(helpers, "HEADINGS", "};"), re.M)),
        "labels": {lang: catalog(lang, "shell", "shell.nav.") for lang in ("en", "ja")},
        "purposes": {
            lang: catalog(lang, "gettingStarted", "gettingStarted.screen.") for lang in ("en", "ja")
        },
        "catalogs": {lang: merged(lang) for lang in ("en", "ja")},
        "classes": dict(re.findall(r'^    "(/api/[^"]+)": "(\w+)",$', read(classes_file), re.M)),
    }


def tree_facts() -> dict[str, Any]:
    return facts(lambda rel: (ROOT / rel).read_text(encoding="utf-8"), screens.PYTHON_MODULE)


def test_i08_s2_the_golden_is_derived_from_its_named_commit() -> None:
    """The golden is not edited by hand: it is what the parser reads at `GOLDEN_COMMIT`."""
    assert facts(blob_reader(GOLDEN_COMMIT), GOLDEN_CLASSES_FILE) == GOLDEN


def test_i08_s2_the_golden_is_the_18_screens_of_m12() -> None:
    """The parser read the golden whole (an empty parse would make every comparison below vacuous)."""
    assert len(GOLDEN["nav"]) == 18 and GOLDEN["nav"][0] == ["/getting-started", "Getting Started"]
    assert len(GOLDEN["routes"]) == 30 and len(GOLDEN["details"]) == 12 and len(GOLDEN["headings"]) == 18
    assert len(GOLDEN["notes"]) == 18 and len(GOLDEN["nav_keys"]) == 18
    for lang in ("en", "ja"):
        assert len(GOLDEN["purposes"][lang]) == 18 and len(GOLDEN["catalogs"][lang]) == 30
        assert len({k: v for k, v in GOLDEN["labels"][lang].items() if k != "shell.nav.aria"}) == 18
    assert len(GOLDEN["classes"]) == 51 and GOLDEN["classes"]["/api/quick/{run}"] == "by_id"


def test_i08_s2_routes_navigation_words_and_classes_of_the_18_screens_are_unchanged() -> None:
    now = tree_facts()
    # the navigation: the same 18 entries in the same order (new screens may only follow them)
    assert now["nav"][: len(GOLDEN["nav"])] == GOLDEN["nav"]
    for key in ("nav_keys", "notes", "headings", "classes"):
        assert {p: now[key].get(p) for p in GOLDEN[key]} == GOLDEN[key], key
    for key in ("routes", "details"):
        assert [r for r in GOLDEN[key] if r not in now[key]] == [], key
    for lang in ("en", "ja"):
        for key in ("labels", "purposes"):
            assert {k: now[key][lang].get(k) for k in GOLDEN[key][lang]} == GOLDEN[key][lang], (key, lang)
        assert set(GOLDEN["catalogs"][lang]) <= set(now["catalogs"][lang]), lang
    # the backend's table is the generated one
    assert now["classes"] == ROUTE_CLASSES


def test_i08_s2_the_declaration_keeps_both_languages_and_claims_nothing() -> None:
    decl = screens.load(screens.disk_reader(ROOT))
    assert [[s.path, s.label["en"]] for s in decl.screens[: len(GOLDEN["nav"])]] == GOLDEN["nav"]
    assert dict(decl.route_classes()) == ROUTE_CLASSES
    for s in decl.screens:
        # both languages, and the Japanese is its own word, not the English copied (the catalogs' parity check
        # `i18n/nav.test.ts` and the language scans stay as they were)
        assert s.label["ja"] != s.label["en"] and s.purpose["ja"] != s.purpose["en"], s.path
        assert re.search(r"[぀-ヿ一-鿿]", s.label["ja"] + s.purpose["ja"]), s.path
        # no word that claims a result the console does not decide (pass, approval, deployable, causal)
        words = " ".join([*s.label.values(), *s.purpose.values(), s.heading]).lower()
        for claim in ("pass", "approved", "deployable", "safe", "合格", "承認済", "配備可", "因果"):
            assert claim not in words, (s.path, claim)


def test_i08_s2_the_test_targets_of_the_screens_are_unchanged() -> None:
    # every routed view still has its page and its test file (tests/unit/test_y04_views.py reads routes.tsx)
    for _path, view in GOLDEN["routes"]:
        assert (SRC / "views" / f"{view}.tsx").is_file(), view
        assert (SRC / "views" / f"{view}.test.tsx").is_file(), view
    # the browser checks read the same navigation, and each M10 spec the same extras besides it
    nav = e2e.nav_routes(CONSOLE)
    assert nav[: len(GOLDEN["nav"])] == tuple(p for p, _ in GOLDEN["nav"])
    required = e2e.required_i18n(CONSOLE)
    details = len(screens_generated.DETAIL_ROUTES)
    # M12: 39 = 18 screens + 12 details + 9 others (m10), 21 = 18 + 3 (m10s), in each language
    assert {k: n - len(nav) - (details if k[0] == "m10" else 0) for k, n in required.items()} == {
        ("m10", "en"): 9,
        ("m10", "ja"): 9,
        ("m10s", "en"): 3,
        ("m10s", "ja"): 3,
    }
    dumps = e2e.required_dumps(CONSOLE)
    assert dumps[("open", "operator")].routes >= {p for p, _ in GOLDEN["nav"]}


# ----------------------------------------------------------------------------------------------- the golden

GOLDEN_MARK = "# golden"  # the block below starts with this word and "begin", and ends with it and "end"


def update_golden(commit: str) -> None:
    """Rewrite the golden block of this file from the blobs of `commit` (an approved change of the facts)."""
    full = subprocess.run(
        ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"], cwd=ROOT, capture_output=True, text=True
    )
    if full.returncode != 0:
        raise SystemExit(f"not a commit: {commit}")
    sha = full.stdout.strip()
    probe = blob_reader(sha)
    classes = screens.PYTHON_MODULE if "ROUTE_CLASSES" in _try(probe, screens.PYTHON_MODULE) else _SCOPE
    body = json.dumps(facts(probe, classes), ensure_ascii=False, indent=1, sort_keys=True)
    me = Path(__file__)
    text = me.read_text(encoding="utf-8")
    start = text.index(f"\n{GOLDEN_MARK} begin") + 1
    end = text.index(f"\n{GOLDEN_MARK} end\n", start) + 1
    command = f"uv run python {Path(__file__).relative_to(ROOT)} --update-golden <commit>"
    block = (
        f"{GOLDEN_MARK} begin (written by `{command}`)\n"
        f'GOLDEN_COMMIT = "{sha}"\n'
        f'GOLDEN_CLASSES_FILE = "{classes}"\n'
        f'GOLDEN_JSON = r"""\n{body}\n"""\n'
    )
    me.write_text(text[:start] + block + text[end:], encoding="utf-8")
    print(f"golden written from {sha}")


_SCOPE = "src/mlops_factory/console/readmodels/scope.py"


def _try(read: Callable[[str], str], rel: str) -> str:
    try:
        return read(rel)
    except AssertionError:
        return ""


# fmt: off
# golden begin (written by `uv run python tests/unit/test_i08_screen_registry.py --update-golden <commit>`)
GOLDEN_COMMIT = "6b42e9aba01257d5324d49cc8ae179c5d599e79a"
GOLDEN_CLASSES_FILE = "src/mlops_factory/console/readmodels/scope.py"
GOLDEN_JSON = r"""
{
 "catalogs": {
  "en": [
   "activity",
   "asyncJobs",
   "candidateDetail",
   "candidates",
   "caseDetail",
   "cases",
   "dataReports",
   "development",
   "evaluationDetail",
   "evaluations",
   "experimentDetail",
   "inference",
   "jobDetail",
   "ledger",
   "loopDetail",
   "monitoring",
   "operations",
   "overview",
   "permitDetail",
   "pipelines",
   "placeholder",
   "quick",
   "quickDetail",
   "releaseDetail",
   "releases",
   "search",
   "tracking",
   "trackingExperiment",
   "trackingRun",
   "workflowDetail"
  ],
  "ja": [
   "activity",
   "asyncJobs",
   "candidateDetail",
   "candidates",
   "caseDetail",
   "cases",
   "dataReports",
   "development",
   "evaluationDetail",
   "evaluations",
   "experimentDetail",
   "inference",
   "jobDetail",
   "ledger",
   "loopDetail",
   "monitoring",
   "operations",
   "overview",
   "permitDetail",
   "pipelines",
   "placeholder",
   "quick",
   "quickDetail",
   "releaseDetail",
   "releases",
   "search",
   "tracking",
   "trackingExperiment",
   "trackingRun",
   "workflowDetail"
  ]
 },
 "classes": {
  "/api/activity": "global",
  "/api/activity/recent": "global",
  "/api/async-jobs": "scoped",
  "/api/batch-jobs": "scoped",
  "/api/candidates": "scoped",
  "/api/candidates/{digest}": "by_id",
  "/api/cases": "scoped",
  "/api/cases/{case}": "by_id",
  "/api/csrf": "not_data",
  "/api/data/cards": "global",
  "/api/data/manifests": "global",
  "/api/data/runs": "global",
  "/api/development": "scoped",
  "/api/development/{loop}": "by_id",
  "/api/devmetrics/{digest}": "by_id",
  "/api/drift": "scoped",
  "/api/evaluations": "scoped",
  "/api/evaluations/intakes": "scoped",
  "/api/evaluations/{report}": "by_id",
  "/api/experiments/{request}": "by_id",
  "/api/feedback": "scoped",
  "/api/health": "not_data",
  "/api/inference": "scoped",
  "/api/inference/by-backend": "scoped",
  "/api/inference/by-candidate": "scoped",
  "/api/inference/by-release": "scoped",
  "/api/inference/explanations": "scoped",
  "/api/inference/job-summary": "scoped",
  "/api/jobs/{job}": "by_id",
  "/api/kill-switch": "global",
  "/api/ledger/budget": "global",
  "/api/ledger/jobs": "scoped",
  "/api/me": "not_data",
  "/api/overview": "global",
  "/api/permits/{permit}": "by_id",
  "/api/pipelines": "scoped",
  "/api/pipelines/{workflow}": "by_id",
  "/api/quick": "global",
  "/api/quick/{run}": "by_id",
  "/api/releases": "scoped",
  "/api/releases/experiments": "scoped",
  "/api/releases/operations": "scoped",
  "/api/releases/permits": "scoped",
  "/api/releases/{release}": "by_id",
  "/api/review-queue": "scoped",
  "/api/tracking": "global",
  "/api/tracking/experiments/{experiment}": "by_id",
  "/api/tracking/models": "global",
  "/api/tracking/runs": "global",
  "/api/tracking/runs/{mlrun}": "by_id",
  "/api/tuning": "scoped"
 },
 "details": [
  "/cases/:case",
  "/development/:loop",
  "/evaluations/:report",
  "/experiments/:request",
  "/jobs/:job",
  "/models/:digest",
  "/permits/:permit",
  "/pipelines/:workflow",
  "/quick/:run",
  "/releases/:release",
  "/tracking/:experiment",
  "/tracking/runs/:run"
 ],
 "headings": {
  "/": "Overview",
  "/activity": "Activity",
  "/async-jobs": "Inference jobs",
  "/cases": "Cases",
  "/data": "Data & Reports",
  "/development": "Development loops",
  "/evaluations": "Evaluations",
  "/getting-started": "Getting Started",
  "/inference": "Inference",
  "/ledger": "Ledger",
  "/models": "Models and candidates",
  "/monitoring": "Monitoring and review",
  "/operations": "Operations",
  "/pipelines": "Pipelines",
  "/quick": "Quick",
  "/release": "Release and deployment",
  "/search": "Parameter search",
  "/tracking": "Tracking"
 },
 "labels": {
  "en": {
   "shell.nav.activity": "Activity",
   "shell.nav.aria": "Views",
   "shell.nav.async_jobs": "Inference jobs",
   "shell.nav.cases": "Cases",
   "shell.nav.data": "Data & Reports",
   "shell.nav.development": "Development",
   "shell.nav.evaluations": "Evaluations",
   "shell.nav.getting_started": "Getting Started",
   "shell.nav.inference": "Inference",
   "shell.nav.ledger": "Ledger",
   "shell.nav.models": "Models",
   "shell.nav.monitoring": "Monitoring and review",
   "shell.nav.operations": "Operations",
   "shell.nav.overview": "Overview",
   "shell.nav.pipelines": "Pipelines",
   "shell.nav.quick": "Quick",
   "shell.nav.release": "Release",
   "shell.nav.search": "Search",
   "shell.nav.tracking": "Tracking"
  },
  "ja": {
   "shell.nav.activity": "活動",
   "shell.nav.aria": "画面の一覧",
   "shell.nav.async_jobs": "推論ジョブ",
   "shell.nav.cases": "ケース",
   "shell.nav.data": "データとレポート",
   "shell.nav.development": "開発",
   "shell.nav.evaluations": "評価",
   "shell.nav.getting_started": "はじめに",
   "shell.nav.inference": "推論",
   "shell.nav.ledger": "台帳",
   "shell.nav.models": "モデル",
   "shell.nav.monitoring": "監視とレビュー",
   "shell.nav.operations": "操作",
   "shell.nav.overview": "概要",
   "shell.nav.pipelines": "パイプライン",
   "shell.nav.quick": "クイック",
   "shell.nav.release": "リリース",
   "shell.nav.search": "検索",
   "shell.nav.tracking": "トラッキング"
  }
 },
 "nav": [
  [
   "/getting-started",
   "Getting Started"
  ],
  [
   "/",
   "Overview"
  ],
  [
   "/cases",
   "Cases"
  ],
  [
   "/models",
   "Models"
  ],
  [
   "/release",
   "Release"
  ],
  [
   "/inference",
   "Inference"
  ],
  [
   "/monitoring",
   "Monitoring and review"
  ],
  [
   "/ledger",
   "Ledger"
  ],
  [
   "/operations",
   "Operations"
  ],
  [
   "/pipelines",
   "Pipelines"
  ],
  [
   "/search",
   "Search"
  ],
  [
   "/development",
   "Development"
  ],
  [
   "/async-jobs",
   "Inference jobs"
  ],
  [
   "/quick",
   "Quick"
  ],
  [
   "/tracking",
   "Tracking"
  ],
  [
   "/evaluations",
   "Evaluations"
  ],
  [
   "/data",
   "Data & Reports"
  ],
  [
   "/activity",
   "Activity"
  ]
 ],
 "nav_keys": {
  "/": "shell.nav.overview",
  "/activity": "shell.nav.activity",
  "/async-jobs": "shell.nav.async_jobs",
  "/cases": "shell.nav.cases",
  "/data": "shell.nav.data",
  "/development": "shell.nav.development",
  "/evaluations": "shell.nav.evaluations",
  "/getting-started": "shell.nav.getting_started",
  "/inference": "shell.nav.inference",
  "/ledger": "shell.nav.ledger",
  "/models": "shell.nav.models",
  "/monitoring": "shell.nav.monitoring",
  "/operations": "shell.nav.operations",
  "/pipelines": "shell.nav.pipelines",
  "/quick": "shell.nav.quick",
  "/release": "shell.nav.release",
  "/search": "shell.nav.search",
  "/tracking": "shell.nav.tracking"
 },
 "notes": {
  "/": [
   "status",
   "gettingStarted.screen.overview"
  ],
  "/activity": [
   "develop",
   "gettingStarted.screen.activity"
  ],
  "/async-jobs": [
   "develop",
   "gettingStarted.screen.async_jobs"
  ],
  "/cases": [
   "read",
   "gettingStarted.screen.cases"
  ],
  "/data": [
   "develop",
   "gettingStarted.screen.data"
  ],
  "/development": [
   "develop",
   "gettingStarted.screen.development"
  ],
  "/evaluations": [
   "develop",
   "gettingStarted.screen.evaluations"
  ],
  "/getting-started": [
   "guide",
   "gettingStarted.screen.guide"
  ],
  "/inference": [
   "read",
   "gettingStarted.screen.inference"
  ],
  "/ledger": [
   "read",
   "gettingStarted.screen.ledger"
  ],
  "/models": [
   "read",
   "gettingStarted.screen.models"
  ],
  "/monitoring": [
   "read",
   "gettingStarted.screen.monitoring"
  ],
  "/operations": [
   "operate",
   "gettingStarted.screen.operations"
  ],
  "/pipelines": [
   "develop",
   "gettingStarted.screen.pipelines"
  ],
  "/quick": [
   "develop",
   "gettingStarted.screen.quick"
  ],
  "/release": [
   "read",
   "gettingStarted.screen.release"
  ],
  "/search": [
   "develop",
   "gettingStarted.screen.search"
  ],
  "/tracking": [
   "develop",
   "gettingStarted.screen.tracking"
  ]
 },
 "purposes": {
  "en": {
   "gettingStarted.screen.activity": "All runs in time order",
   "gettingStarted.screen.async_jobs": "Async and batch jobs",
   "gettingStarted.screen.cases": "6 cases, candidates",
   "gettingStarted.screen.data": "Manifests, cards and runs",
   "gettingStarted.screen.development": "Experiments, dev loops",
   "gettingStarted.screen.evaluations": "Reports and acceptance rows",
   "gettingStarted.screen.guide": "How to use the console",
   "gettingStarted.screen.inference": "Inference counts, latency",
   "gettingStarted.screen.ledger": "Jobs, budget records",
   "gettingStarted.screen.models": "List of fixed candidates",
   "gettingStarted.screen.monitoring": "Drift and review state",
   "gettingStarted.screen.operations": "Stop, cancel, review",
   "gettingStarted.screen.overview": "Overall state, budget",
   "gettingStarted.screen.pipelines": "Workflow stages",
   "gettingStarted.screen.quick": "Quick modeling runs",
   "gettingStarted.screen.release": "Releases, permits (view)",
   "gettingStarted.screen.search": "Optuna searches",
   "gettingStarted.screen.tracking": "MLflow runs and models"
  },
  "ja": {
   "gettingStarted.screen.activity": "全実行の時系列",
   "gettingStarted.screen.async_jobs": "非同期・batch推論job",
   "gettingStarted.screen.cases": "6ケースと現在の候補",
   "gettingStarted.screen.data": "データ・カード・実行",
   "gettingStarted.screen.development": "実験・開発のloop",
   "gettingStarted.screen.evaluations": "評価報告と受付",
   "gettingStarted.screen.guide": "使い方の案内",
   "gettingStarted.screen.inference": "推論の件数と遅延",
   "gettingStarted.screen.ledger": "jobと予算予約の記録",
   "gettingStarted.screen.models": "固定した候補の一覧",
   "gettingStarted.screen.monitoring": "driftとreviewの状態",
   "gettingStarted.screen.operations": "停止・取消・review",
   "gettingStarted.screen.overview": "全体の状態と予算",
   "gettingStarted.screen.pipelines": "workflowのstage",
   "gettingStarted.screen.quick": "quick の実行の一覧",
   "gettingStarted.screen.release": "配備・permitの閲覧",
   "gettingStarted.screen.search": "Optunaの探索",
   "gettingStarted.screen.tracking": "MLflow の記録"
  }
 },
 "routes": [
  [
   "/",
   "Overview"
  ],
  [
   "/activity",
   "Activity"
  ],
  [
   "/async-jobs",
   "AsyncJobs"
  ],
  [
   "/cases",
   "Cases"
  ],
  [
   "/cases/:case",
   "CaseDetail"
  ],
  [
   "/data",
   "DataReports"
  ],
  [
   "/development",
   "Development"
  ],
  [
   "/development/:loop",
   "LoopDetail"
  ],
  [
   "/evaluations",
   "Evaluations"
  ],
  [
   "/evaluations/:report",
   "EvaluationDetail"
  ],
  [
   "/experiments/:request",
   "ExperimentDetail"
  ],
  [
   "/getting-started",
   "GettingStarted"
  ],
  [
   "/inference",
   "Inference"
  ],
  [
   "/jobs/:job",
   "JobDetail"
  ],
  [
   "/ledger",
   "Ledger"
  ],
  [
   "/models",
   "Candidates"
  ],
  [
   "/models/:digest",
   "CandidateDetail"
  ],
  [
   "/monitoring",
   "Monitoring"
  ],
  [
   "/operations",
   "Operations"
  ],
  [
   "/permits/:permit",
   "PermitDetail"
  ],
  [
   "/pipelines",
   "Pipelines"
  ],
  [
   "/pipelines/:workflow",
   "WorkflowDetail"
  ],
  [
   "/quick",
   "Quick"
  ],
  [
   "/quick/:run",
   "QuickDetail"
  ],
  [
   "/release",
   "Releases"
  ],
  [
   "/releases/:release",
   "ReleaseDetail"
  ],
  [
   "/search",
   "Search"
  ],
  [
   "/tracking",
   "Tracking"
  ],
  [
   "/tracking/:experiment",
   "TrackingExperiment"
  ],
  [
   "/tracking/runs/:run",
   "TrackingRun"
  ]
 ]
}
"""
# golden end
# fmt: on
GOLDEN: dict[str, Any] = json.loads(GOLDEN_JSON)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--update-golden":
        raise SystemExit("usage: python tests/unit/test_i08_screen_registry.py --update-golden <commit>")
    update_golden(sys.argv[2])
