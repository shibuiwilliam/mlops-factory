"""K12: the screenshots of the management console and the tool that takes them.

K12-S1  the images exist and are real PNGs (chunks and CRCs read with the stdlib), 1280 wide, each at
        most 250 KB and 3 MB together, named `NN-name.png`, and they are exactly the images the shot list
        of the tool names. The tool and its runbook exist; the tool refuses to run without the cached
        Chromium (it never downloads one); the check that searches a page for the canaries and tokens
        before every screenshot is a pure function that fails on a doctored page (and the Node side does
        the same). `console.md` references every image with an alt text, leaves none unused, and its
        quick-tour section (only that section) says that the images are of a synthetic fixture project and
        that the dates in them are the capture time; the tour follows the numbering of the images (with the
        two images of step 7, and image 11 under 4.5, as the stated exceptions) and the navigation labels it
        names exist in the Japanese message catalog of the console.

Nothing here starts a browser or a console process, and nothing uses the network. The documentation
checks are small pure functions with self-checks on doctored documents; the check of the real
`console.md` fails while the document has no image reference (it is written after the images).
"""

# ruff: noqa: E501  (prose lines and long Japanese literals)

from __future__ import annotations

import base64
import importlib.util
import json
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "dev" / "capture_console_screenshots.py"
MJS = ROOT / "console" / "scripts" / "screenshots.mjs"
RUNBOOK = ROOT / "docs" / "dev" / "runbooks" / "console-screenshots.md"
IMAGES = ROOT / "docs" / "user" / "guides" / "images" / "console"
CONSOLE_DOC = ROOT / "docs" / "user" / "guides" / "console.md"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
WIDTH = 1280
MAX_IMAGE_BYTES = 250 * 1024
MAX_TOTAL_BYTES = 3 * 1024 * 1024
NAME = re.compile(r"^\d\d-[a-z0-9-]+\.png$")


def load_tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("k12_capture_console_screenshots", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # (a dataclass reads its module)
    spec.loader.exec_module(module)
    return module


cap = load_tool()


def images() -> list[Path]:
    return sorted(IMAGES.glob("*.png")) if IMAGES.is_dir() else []


# ------------------------------------------------------------------------------------------------ PNG


def png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    """The (type, data) chunks of a PNG; a bad signature, length or CRC is an AssertionError."""
    assert data[:8] == PNG_SIGNATURE, "not a PNG (signature)"
    chunks: list[tuple[bytes, bytes]] = []
    pos = 8
    while pos < len(data):
        assert pos + 12 <= len(data), "truncated chunk header"
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        assert len(body) == length, f"truncated {kind!r} chunk"
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        assert crc == zlib.crc32(kind + body), f"bad CRC in {kind!r} chunk"
        chunks.append((kind, body))
        pos += 12 + length
    return chunks


def png_size(data: bytes) -> tuple[int, int]:
    chunks = png_chunks(data)
    assert chunks[0][0] == b"IHDR" and len(chunks[0][1]) == 13, "the first chunk is not IHDR"
    assert chunks[-1][0] == b"IEND", "no IEND"
    assert any(kind == b"IDAT" for kind, _ in chunks), "no pixel data"
    width, height = struct.unpack(">II", chunks[0][1][:8])
    return int(width), int(height)


def tiny_png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    rows = b"".join(b"\x00" + b"\xff" * width for _ in range(height))
    return PNG_SIGNATURE + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def test_the_png_reader_reads_a_png_and_rejects_broken_ones() -> None:
    good = tiny_png(1280, 3)
    assert png_size(good) == (1280, 3)
    with pytest.raises(AssertionError, match="signature"):
        png_size(b"GIF89a" + good[6:])
    corrupt = bytearray(good)
    corrupt[20] ^= 0xFF  # inside IHDR: its CRC no longer matches
    with pytest.raises(AssertionError, match="CRC"):
        png_size(bytes(corrupt))
    with pytest.raises(AssertionError, match="truncated"):
        png_size(good[:-5])


def test_the_images_exist_and_are_valid_pngs_of_width_1280() -> None:
    found = images()
    assert found, f"no PNG in {IMAGES.relative_to(ROOT)}: run scripts/dev/capture_console_screenshots.py"
    for path in found:
        width, height = png_size(path.read_bytes())
        assert width == WIDTH, f"{path.name} is {width} wide, not {WIDTH}"
        assert 100 <= height <= 1600, f"{path.name} is {height} high"


def test_the_images_are_small_and_named_in_order() -> None:
    found = images()
    assert found
    for path in found:
        assert NAME.match(path.name), f"{path.name} does not match NN-name.png"
        assert path.stat().st_size <= MAX_IMAGE_BYTES, f"{path.name} is {path.stat().st_size} bytes"
    total = sum(path.stat().st_size for path in found)
    assert total <= MAX_TOTAL_BYTES, f"the images are {total} bytes together"
    numbers = [int(path.name[:2]) for path in found]
    assert len(set(numbers)) == len(numbers), "two images have the same number"


def test_the_images_are_exactly_the_shots_of_the_tool_that_were_taken() -> None:
    names = {path.name for path in images()}
    shots = set(cap.shot_names())
    assert names <= shots, f"images the tool does not name: {sorted(names - shots)}"
    optional = {shot.name for shot in cap.SHOTS if shot.optional}
    assert shots - names <= optional, f"shots without an image: {sorted(shots - names - optional)}"


# ------------------------------------------------------------------------------------------------ the tool


def test_the_tool_the_script_and_the_runbook_exist() -> None:
    for path in (TOOL, MJS, RUNBOOK):
        assert path.is_file(), f"{path.relative_to(ROOT)} is missing"
    runbook = RUNBOOK.read_text(encoding="utf-8")
    assert "uv run --frozen python scripts/dev/capture_console_screenshots.py" in runbook
    for name in cap.shot_names():
        assert name in runbook, f"the runbook does not describe {name}"
    for word in ("合成", "canary", "r1254"):
        assert word in runbook, f"the runbook does not mention {word}"


def test_the_shot_list_is_well_formed() -> None:
    names = cap.shot_names()
    assert len(set(names)) == len(names)
    assert list(names) == sorted(names)
    for index, name in enumerate(names, start=1):
        assert NAME.match(name), name
        assert name.isascii()
        assert int(name[:2]) == index, f"{name} is not number {index}: the shots are numbered without gaps"
    script = MJS.read_text(encoding="utf-8")
    known = set(re.findall(r"^  (\w+): async", script, flags=re.MULTILINE))
    assert {"none", "chip", "confirm", "language", "table", "follow"} <= known
    for shot in cap.SHOTS:
        assert shot.action in known, f"{shot.name}: the script has no action {shot.action}"
        assert shot.route.startswith("#/"), "the console's router is hash based"
        assert 100 <= shot.height <= cap.HEIGHT
        if shot.action == "confirm":
            assert shot.panel and shot.reason, "the confirmation shot needs a panel and a reason"
        if shot.action == "follow":
            assert shot.link
    assert cap.manifest()["shots"][0]["name"] == names[0]
    # the viewport the script uses is the one the tool and the test say
    assert re.search(rf"^const WIDTH = {cap.WIDTH};$", script, flags=re.MULTILINE)
    assert re.search(rf"^const HEIGHT = {cap.HEIGHT};$", script, flags=re.MULTILINE)
    assert cap.WIDTH == WIDTH


def test_every_shot_but_the_confirmation_leaves_the_state_alone() -> None:
    """Nothing the shots do can change the fixture: the one typed value is never confirmed."""
    script = MJS.read_text(encoding="utf-8")
    confirm = script[script.index("confirm: async") : script.index("language: async")]
    assert confirm.count(".click(") == 1, "only the button that opens the confirmation step is pressed"
    assert 'button:not([data-info-chip])").last().click()' in confirm
    assert "button.danger" in confirm and "danger.disabled" in confirm, (
        "the confirm button is only waited for"
    )
    assert "danger" not in script.split("confirm: async")[0]
    assert 'method: "POST"' not in script and "request.post" not in script


# ------------------------------------------------------------------------------ the canary check


SECRETS = {
    "canary:sms": "CANARY-SMS-win-a-free-prize-7f3a9c",
    "token:human": "tok_0123456789abcdefghijkl",
    "generic:home": "/Users/",
    "path:project": "/var/folders/xx/console-shots-abc/project",
}


def test_a_page_with_a_canary_fails_the_check_and_a_plain_page_passes() -> None:
    needles = cap.forbidden_needles(SECRETS)
    assert cap.canary_problems("概要 Overview kill switch: clear", needles) == []
    hit = cap.canary_problems(f"<td>{SECRETS['canary:sms']}</td>", needles)
    assert "canary:sms" in hit
    assert all(SECRETS["canary:sms"] not in name for name in hit), "a name, never the string, is reported"
    assert "token:human" in cap.canary_problems(f"x {SECRETS['token:human']} y", needles)
    assert "generic:home" in cap.canary_problems("opened /Users/someone/file", needles)
    assert "path:project" in cap.canary_problems(f"at {SECRETS['path:project']}", needles)


def test_the_check_also_meets_the_encoded_forms_of_a_secret() -> None:
    needles = cap.forbidden_needles(SECRETS)
    secret = SECRETS["canary:sms"]
    for rendered in (
        secret.encode().hex(),
        "".join(f"\\u{ord(c):04x}" for c in secret),
        "".join(f"&#{ord(c)};" for c in secret),
        base64.b64encode(secret.encode()).decode(),
    ):
        problems = cap.canary_problems(f"page {rendered} page", needles)
        assert any(name.startswith("canary:sms") for name in problems), rendered
    assert any("/" in name for name in needles), "encoded forms are listed under the secret's name"


def test_the_self_check_fails_for_a_check_that_cannot_fail() -> None:
    assert cap.self_check(cap.forbidden_needles(SECRETS)) == []
    assert cap.self_check({}) == ["the list of forbidden strings is empty"]
    assert cap.self_check({"empty": ""}), "an empty needle must not count as a list"
    # a needle that matches every text would flag a plain page: the self-check says so
    assert any("plain" in problem for problem in cap.self_check({"matches": "a"}))


def test_the_script_searches_text_html_and_typed_values_before_the_image_is_written() -> None:
    script = MJS.read_text(encoding="utf-8")
    body = script[script.index("async function capture") : script.index("async function main")]
    assert body.index("assertClean(") < body.index("page.screenshot("), (
        "the leak search (assertClean) must come before the screenshot is taken"
    )
    assert body.index("page.screenshot(") < body.index("writeFileSync("), (
        "the file is written after the screenshot is taken (and so only after the leak search)"
    )
    probe = script[script.index("async function pageText") : script.index("async function assertClean")]
    for part in ("document.title", "innerText", "outerHTML", ".value"):
        assert part in probe, f"the text searched does not include {part}"
    assert "EXIT.leak" in script and "no image written" in script
    # nothing is installed or fetched, and nothing leaves the loopback address
    for forbidden in ("playwright install", "npm install", "fetch(", "https://"):
        assert forbidden not in script, forbidden
    assert "executablePath()" in script and "browserMissing" in script


def test_the_node_side_of_the_check_fails_on_a_doctored_page() -> None:
    node = shutil.which("node")
    assert node is not None, "node is needed (the console is a Node project)"
    assert (ROOT / "console" / "node_modules" / "@playwright" / "test").is_dir(), (
        "console/node_modules is missing"
    )
    code = (
        f"import {{ findLeaks }} from {json.dumps(MJS.as_uri())};"
        "const f = { 'canary:sms': 'CANARY-SMS-1234', 'generic:home': '/Users/' };"
        "console.log(JSON.stringify([findLeaks('plain page', f), findLeaks('a CANARY-SMS-1234 b', f),"
        " findLeaks('/Users/x', f)]));"
    )
    run = subprocess.run(
        [node, "--input-type=module", "-e", code],
        cwd=ROOT / "console",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-300:]
    assert json.loads(run.stdout) == [[], ["canary:sms"], ["generic:home"]]


def test_the_tool_refuses_to_run_without_the_cached_chromium(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "no-browsers"))
    out = tmp_path / "images"
    code = cap.run(out)
    assert code == 17, "browser_missing is exit 17, as `factory console-e2e`"
    err = capsys.readouterr().err
    assert "browser_missing" in err and "never downloads a browser" in err
    assert not out.exists() or not list(out.iterdir()), "nothing is written when the browser is missing"
    assert not (tmp_path / "no-browsers").exists(), "no browser was fetched"


def test_a_failed_run_does_not_replace_the_published_images(tmp_path: Path) -> None:
    published = tmp_path / "images"
    published.mkdir()
    (published / "01-old.png").write_bytes(tiny_png(1280, 2))
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "01-new.png").write_bytes(tiny_png(1280, 3))
    cap.publish(staging, ["01-new.png"], published)
    assert [p.name for p in published.iterdir()] == ["01-new.png"]
    # an unexpected skip or a missing shot is reported as a problem (the run publishes nothing then)
    results = [{"name": shot.name, "status": "written"} for shot in cap.SHOTS]
    assert cap.skipped_unexpectedly(results) == []
    results[3]["status"] = "skipped"
    assert cap.skipped_unexpectedly(results) == [f"{cap.SHOTS[3].name}: skipped"]
    assert cap.skipped_unexpectedly(results[:-1])[-1].endswith("not run")


# ------------------------------------------------------------------------------ the documentation

IMAGE_REF = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<path>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
TOUR_HEADING = "## 画面を見ながら使う（クイックツアー）"
SHELL_JA = ROOT / "console" / "src" / "i18n" / "messages" / "ja" / "shell.ts"


def image_refs(doc: str) -> list[tuple[str, str]]:
    """(alt, path) of every Markdown image of `doc`."""
    return [(m.group("alt"), m.group("path")) for m in IMAGE_REF.finditer(doc)]


def tour_section(doc: str) -> str | None:
    """The quick-tour section: from its '## ' heading up to the next '## ' heading (a '### ' does not end it)."""
    lines = doc.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip() == TOUR_HEADING), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end]) + "\n"


def sentences(text: str) -> list[str]:
    return [part for part in re.split(r"[。\n]", text) if part.strip()]


def tour_statement_problems(tour: str) -> list[str]:
    """The tour itself says what the images are (not another part of the document): one sentence that names the
    images, the fixture and the synthetic data, and one that says that the dates in the images are the capture time."""
    out = []
    if not any(
        "画像" in sentence and re.search("fixture", sentence, re.IGNORECASE) and "合成" in sentence
        for sentence in sentences(tour)
    ):
        out.append(
            "the tour does not say, in one sentence, that its images are of a synthetic (合成) fixture project"
        )
    if not any("画像の日付" in sentence and "撮影" in sentence for sentence in sentences(tour)):
        out.append("the tour does not say that the dates in the images are the time of capture (撮影)")
    return out


def doc_problems(doc: str, doc_dir: Path, present: set[str]) -> list[str]:
    """What is wrong with the way `doc` (in `doc_dir`) uses the images `present` (names in the image dir)."""
    problems: list[str] = []
    refs = image_refs(doc)
    if not refs:
        return ["the document references no image"]
    used: set[str] = set()
    for alt, rel_path in refs:
        name = Path(rel_path).name
        if not alt.strip():
            problems.append(f"{rel_path}: no alt text")
        if not (doc_dir / rel_path).resolve().is_file():
            problems.append(f"{rel_path}: the file does not exist")
        elif (doc_dir / rel_path).resolve().parent != IMAGES.resolve():
            problems.append(f"{rel_path}: not an image of the console directory")
        used.add(name)
    for name in sorted(present - used):
        problems.append(f"{name}: an image no document references")
    tour = tour_section(doc)
    if tour is None:
        problems.append("the document has no quick-tour section")
    else:
        problems += tour_statement_problems(tour)
    return problems


GUIDES = ROOT / "docs" / "user" / "guides"
TOUR_STATEMENTS = (
    "\n## 画面を見ながら使う（クイックツアー）\n\n"
    "この節の画像は、e2e の fixture（小さな**合成データ**のプロジェクト）で動かしたコンソールを撮ったものです。"
    "画像の日付は撮影した時刻です。\n\n"
)


def good_document(real: list[Path]) -> str:
    return (
        TOUR_STATEMENTS
        + "\n".join(f"![{p.stem}](images/console/{p.name})" for p in real)
        + "\n\n## 1. 準備\n\n"
    )


def test_the_documentation_checks_fail_on_doctored_documents_and_accept_a_good_one() -> None:
    # the checks compare with the real image directory, so the doctored documents point at real files
    real = images()
    assert real, "no image to doctor a document with"
    names = {p.name for p in real}
    good = good_document(real)
    assert doc_problems(good, GUIDES, names) == []
    assert doc_problems("no image here", GUIDES, names) == ["the document references no image"]
    first = real[0]
    no_alt = good.replace(f"![{first.stem}]", "![]", 1)
    assert any("no alt text" in p for p in doc_problems(no_alt, GUIDES, names))
    missing = good + "![x](images/console/99-not-there.png)\n"
    assert any("does not exist" in p for p in doc_problems(missing, GUIDES, names))
    unused = good.replace(f"![{first.stem}](images/console/{first.name})", "", 1)
    assert any("no document references" in p for p in doc_problems(unused, GUIDES, names))
    # the statements are in the tour: deleting them fails even when the words are elsewhere in the document
    elsewhere = good.replace(TOUR_STATEMENTS, "\n## 画面を見ながら使う（クイックツアー）\n\n") + (
        "\nこの画像は合成の fixture です。画像の日付は撮影した時刻です。\n"
    )
    assert elsewhere.count("合成") == 1
    assert tour_statement_problems(tour_section(elsewhere) or "") != []
    assert any("synthetic" in p for p in doc_problems(elsewhere, GUIDES, names))
    assert any("撮影" in p for p in doc_problems(elsewhere, GUIDES, names))
    no_fixture = good.replace("fixture（小さな**合成データ**のプロジェクト）", "プロジェクト")
    assert any("synthetic" in p for p in doc_problems(no_fixture, GUIDES, names))
    no_synthetic = good.replace("**合成データ**", "データ")
    assert any("synthetic" in p for p in doc_problems(no_synthetic, GUIDES, names))
    no_date = good.replace("画像の日付は撮影した時刻です。", "")
    assert any("撮影" in p for p in doc_problems(no_date, GUIDES, names))
    assert any("撮影" in p for p in doc_problems(good.replace("撮影した時刻", "更新した時刻"), GUIDES, names))
    no_tour = good.replace("画面を見ながら使う（クイックツアー）", "画面")
    assert any("no quick-tour" in p for p in doc_problems(no_tour, GUIDES, names))


def test_the_tour_section_ends_at_the_next_second_level_heading_only() -> None:
    doc = "# t\n\n## 画面を見ながら使う（クイックツアー）\n\na\n\n### sub\n\nb\n\n## 1. 準備\n\nc\n"
    tour = tour_section(doc)
    assert tour is not None and "b" in tour.split() and "c" not in tour.split()
    assert tour_section("# t\n\n## other\n") is None


def test_console_md_references_every_image_with_alt_text_and_says_they_are_fixture_data() -> None:
    """The quick-tour section (not another part of console.md) states that the images are of a synthetic fixture
    project and that their dates are the capture time; every image is referenced with an alt text."""
    doc = CONSOLE_DOC.read_text(encoding="utf-8")
    assert CONSOLE_DOC.is_file()
    problems = doc_problems(doc, CONSOLE_DOC.parent, {p.name for p in images()})
    assert problems == [], problems
    tour = tour_section(doc)
    assert tour is not None
    assert tour_statement_problems(tour) == []


# the order of the images in the tour as written: the tour follows the steps of a visit, not the numbers, in
# exactly one place: step 7 (switch a chart to its table) shows 03 (a chart) and 14 (a table), which the shot list
# numbers apart. Image 11 (a workflow detail) is under 4.5, outside the tour.
TOUR_IMAGE_ORDER = (1, 2, 4, 5, 6, 3, 14, 7, 8, 9, 10, 12, 13, 15)
STEP_7_IMAGES = (3, 14)
IMAGE_OUTSIDE_TOUR = 11


def image_numbers(section: str) -> list[int]:
    return [int(Path(path).name[:2]) for _alt, path in image_refs(section)]


def tour_order_problems(tour: str) -> list[str]:
    """The numbers of the images in the order of first appearance, compared with the order the tour is known to have,
    and the images that are in step order (all but those of step 7) must increase strictly."""
    out = []
    seen: list[int] = []
    for number in image_numbers(tour):
        if number not in seen:
            seen.append(number)
    if len(seen) != len(image_numbers(tour)):
        out.append("an image appears twice in the tour")
    if tuple(seen) != TOUR_IMAGE_ORDER:
        out.append(f"the tour shows the images in the order {seen}, expected {list(TOUR_IMAGE_ORDER)}")
    in_step_order = [n for n in seen if n not in STEP_7_IMAGES]
    if in_step_order != sorted(set(in_step_order)):
        out.append(f"outside step 7 the images are not in increasing order: {in_step_order}")
    return out


def test_the_tour_follows_the_numbering_of_the_images() -> None:
    doc = CONSOLE_DOC.read_text(encoding="utf-8")
    tour = tour_section(doc)
    assert tour is not None
    assert tour_order_problems(tour) == []
    # every image of the directory is in the tour, except image 11, which stands under 4.5 (and only there)
    numbers = {int(p.name[:2]) for p in images()}
    assert numbers == set(TOUR_IMAGE_ORDER) | {IMAGE_OUTSIDE_TOUR}
    assert IMAGE_OUTSIDE_TOUR not in image_numbers(tour)
    outside = doc.split(TOUR_HEADING, 1)[0] + doc[doc.index(TOUR_HEADING) + len(tour) :]
    assert image_numbers(outside) == [IMAGE_OUTSIDE_TOUR]
    under_45 = re.search(r"^### 4\.5 .*?(?=^##)", doc, re.M | re.S)
    assert under_45 is not None and image_numbers(under_45.group()) == [IMAGE_OUTSIDE_TOUR]


def test_selfcheck_tour_order_fails_on_a_swapped_or_missing_image() -> None:
    def tour_of(order: tuple[int, ...]) -> str:
        return "".join(f"![x](images/console/{n:02d}-a.png)\n" for n in order)

    assert tour_order_problems(tour_of(TOUR_IMAGE_ORDER)) == []
    swapped = list(TOUR_IMAGE_ORDER)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    assert tour_order_problems(tour_of(tuple(swapped)))
    assert tour_order_problems(tour_of(TOUR_IMAGE_ORDER[:-1]))
    assert tour_order_problems(tour_of((*TOUR_IMAGE_ORDER, 1)))
    # an image moved before its neighbours outside step 7 breaks the increasing order even if the list was edited too
    moved = (1, 2, 4, 5, 6, 3, 14, 8, 7, 9, 10, 12, 13, 15)
    assert any("increasing" in p for p in tour_order_problems(tour_of(moved)))


NAV_LABELS_NAMED_IN_THE_TOUR = ("はじめに", "操作", "検索")
NAV_SOURCE = ROOT / "console" / "src" / "nav.ts"


def ja_nav_labels() -> tuple[tuple[str, str], ...]:
    """(key, Japanese label) of the navigation, in its order, DERIVED from the one declaration of the screens
    (`console/src/screens.json`, I08). I09 replaced the hand-written list of 18 pairs; M12 (ADR-0077) added
    the last five, and the images of the tour were taken before them and show none of the five."""
    from mlops_factory.console import screens

    return tuple((s.nav_key, s.label["ja"]) for s in screens.load(screens.disk_reader(ROOT)).screens)


def nav_labels(source: str) -> dict[str, str]:
    """key -> label of the navigation items (shell.nav.<name>, not shell.nav.aria) of the Japanese catalog."""
    found = re.findall(r'^\s*"shell\.nav\.(\w+)":\s*"([^"]*)",?$', source, re.M)
    return {key: label for key, label in found if key != "aria"}


def catalog_problems(source: str, declared: tuple[tuple[str, str], ...]) -> list[str]:
    """The navigation items of the Japanese catalog are the declared ones (key and label), in order."""
    found = list(nav_labels(source).items())
    if found == list(declared):
        return []
    return [f"the catalog's navigation items {found} are not the declared {list(declared)}"]


def nav_problems(tour: str, source: str) -> list[str]:
    catalog = set(nav_labels(source).values())
    out = []
    for label in NAV_LABELS_NAMED_IN_THE_TOUR:
        if label not in catalog:
            out.append(f"the navigation label {label!r} is not in the catalog (renamed?)")
        if f"「{label}」" not in tour:
            out.append(f"the tour does not name the navigation label 「{label}」")
    return out


def test_the_navigation_labels_the_tour_names_exist_in_the_japanese_catalog() -> None:
    source = SHELL_JA.read_text(encoding="utf-8")
    declared = ja_nav_labels()
    assert declared and catalog_problems(source, declared) == []
    keys = re.findall(r'^\s*"/[a-z-]*": "shell\.nav\.(\w+)",$', NAV_SOURCE.read_text(encoding="utf-8"), re.M)
    assert keys == [name for name, _label in declared], "nav.ts names the same items, in the same order"
    tour = tour_section(CONSOLE_DOC.read_text(encoding="utf-8"))
    assert tour is not None
    assert nav_problems(tour, source) == []


def test_selfcheck_nav_labels_fail_when_an_item_is_renamed() -> None:
    source = '  "shell.nav.aria": "画面の一覧",\n  "shell.nav.getting_started": "はじめに",\n  "shell.nav.operations": "操作",\n  "shell.nav.search": "検索",\n'
    tour = "ナビの「はじめに」と「操作」と「検索」"
    assert nav_problems(tour, source) == []
    assert nav_labels(source) == {"getting_started": "はじめに", "operations": "操作", "search": "検索"}
    assert nav_problems(tour, source.replace("検索", "探索"))
    assert nav_problems(tour.replace("「検索」", "検索"), source)
