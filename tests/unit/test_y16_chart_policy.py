"""Y16-S3: the charts keep the console's security and theme contract (ADR-0073 decision 3, ADR-0071).

The CSP is `default-src 'self'` and the dependencies are pinned and audited, so the charts are hand-
written SVG:
 * no inline `style` attribute, no `<style>` element, no `url(`, no external origin, no link element or
   attribute, no script, no raw HTML, in any chart source or in the chart part of the stylesheet (an SVG
   pattern or marker would need `url(#id)`: the charts hatch and draw arrows by arithmetic instead);
 * the chart files import only React, the router's `Link` and the console's own modules, and use only the
   SVG and HTML elements of an allow list;
 * `package.json` and `package-lock.json` keep the dependencies they had at git HEAD (nothing new at
   runtime or for dev);
 * numbers and times are printed only through `console/src/format` (no `toFixed`, `String(n)`,
   `Math.round`, locale format, `Date` in a chart file);
 * the chart CSS uses the tokens of `:root` only (no colour of its own), every token it uses exists, and
   the marks reach 3:1 and the text 4.5:1 on the surfaces they sit on (WCAG 2.x), with the categorical
   colours kept apart under the three kinds of colour-blindness (so, with the shapes and words the
   components add, colour is never the only cue).

The scanners are functions over text, run on the real sources (they must find nothing) and on deliberately
bad snippets (they must find each fault), so a scanner that finds nothing cannot pass for nothing."""

from __future__ import annotations

import itertools
import json
import math
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
CHARTS = CONSOLE / "src" / "charts"
CSS = CONSOLE / "src" / "styles.css"
CSS_MARKER = "/* Y16 charts and diagrams"


def chart_sources() -> list[Path]:
    return [p for p in sorted(CHARTS.glob("*.ts*")) if ".test." not in p.name]


def chart_css(css: str) -> str:
    assert CSS_MARKER in css, "the stylesheet has no chart block"
    return css[css.index(CSS_MARKER) :]


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


# ----------------------------------------------------------------------------- the source scanners

CSP_FORBIDDEN: list[tuple[str, str]] = [
    ("inline style attribute", r"(?<![\w-])style\s*="),
    ("style element", r"<style\b"),
    ("url()", r"url\s*\("),
    ("an external origin", r"(?i)\b(?:https?|wss?|ftp):\/\/|(?<![:\w])\/\/[a-z0-9-]+\.[a-z]{2,}"),
    ("@import", r"@import"),
    ("@font-face", r"@font-face"),
    ("a href attribute (links go through the router's Link)", r"(?<![\w-])href\s*="),
    ("an anchor element", r"<a[\s>]"),
    ("xlink", r"xlink"),
    (
        "an element that loads or embeds",
        r"<(?:foreignObject|image|use|script|link|iframe|object|embed|img|video|audio|canvas|base)\b",
    ),
    ("raw HTML", r"dangerouslySetInnerHTML|innerHTML|outerHTML|insertAdjacentHTML|document\s*\.\s*write"),
    ("a data: or javascript: URL", r"[\"'`]data:|javascript\s*:"),
    (
        "a dynamic code path",
        r"(?<![\w$.])eval\s*\(|new\s+Function\b|\bimport\s*\(|\.setAttribute\s*\(|\bcreateElement\s*\(",
    ),
    (
        "a network or storage call",
        r"(?<![\w.])fetch\s*\(|XMLHttpRequest|WebSocket|sendBeacon|localStorage|sessionStorage",
    ),
]

FORMAT_FORBIDDEN: list[tuple[str, str]] = [
    ("toFixed", r"\.toFixed\("),
    ("toPrecision", r"\.toPrecision\("),
    ("toExponential", r"\.toExponential\("),
    ("a locale format", r"toLocale(?:Date|Time)?String\("),
    ("Intl", r"Intl\.(?:NumberFormat|DateTimeFormat)"),
    ("Math.round", r"Math\.round\("),
    ("String(...) of a number", r"(?<![\w.$])String\("),
    ("toString", r"\.toString\("),
    ("a Date", r"new Date\(|toISOString\(|Date\.parse\("),
]

ALLOWED_TAGS = {
    # SVG
    "svg", "g", "rect", "line", "polyline", "polygon", "path", "circle", "text", "tspan", "title", "desc",
    # HTML
    "figure", "div", "p", "span", "ul", "li", "table", "caption", "thead", "tbody", "tr", "th", "td", "button", "code", "strong", "time",  # noqa: E501
}  # fmt: skip
TS_TYPE_WORDS = {
    "string",
    "number",
    "boolean",
    "unknown",
    "never",
    "void",
    "object",
    "any",
    "null",
    "undefined",
}
ALLOWED_IMPORT = re.compile(r"^(?:react|react-router|\.{1,2}/[\w./-]*)$")


def scan(text: str, name: str, table: list[tuple[str, str]]) -> list[str]:
    clean = strip_comments(text)
    return [f"{name}: {why}" for why, pattern in table if re.search(pattern, clean)]


def jsx_tags(text: str) -> set[str]:
    """Lower-case JSX tags (`<rect `, `<g>`): a TypeScript type argument such as `Set<string>` is not one."""
    clean = strip_comments(text)
    found = set(re.findall(r"(?<![\w)\]])<([a-z][A-Za-z0-9]*)(?=[\s>/])", clean))
    found |= set(re.findall(r"(?:^|[(\s{?:&|])<([a-z][A-Za-z0-9]*)(?=[\s>/])", clean, flags=re.M))
    return {tag for tag in found if tag not in TS_TYPE_WORDS}


def test_no_chart_source_breaks_the_csp_or_loads_anything() -> None:
    names = {p.name for p in chart_sources()}
    for expected in (
        "ChartFrame.tsx",
        "BarCompare.tsx",
        "LineageGraph.tsx",
        "BlueGreenDiagram.tsx",
        "adapters.ts",
        "ui.tsx",
    ):
        assert expected in names, expected
    problems: list[str] = []
    for path in chart_sources():
        problems += scan(path.read_text(encoding="utf-8"), path.name, CSP_FORBIDDEN)
    assert problems == [], "\n".join(problems)


def test_the_charts_import_only_react_the_router_and_the_console_itself() -> None:
    seen: set[str] = set()
    for path in chart_sources():
        for module in re.findall(
            r'(?:from|import)\s+"([^"]+)"', strip_comments(path.read_text(encoding="utf-8"))
        ):
            seen.add(module)
            assert ALLOWED_IMPORT.match(module), f"{path.name}: imports {module!r}"
    assert "react" in seen and "react-router" in seen
    # of the router, only the link (no navigation by script)
    for path in chart_sources():
        for names in re.findall(
            r'import\s*\{([^}]*)\}\s*from\s*"react-router"', path.read_text(encoding="utf-8")
        ):
            assert {n.strip() for n in names.split(",")} <= {"Link"}, path.name


def test_the_charts_use_only_the_allowed_elements() -> None:
    used: set[str] = set()
    for path in chart_sources():
        tags = jsx_tags(path.read_text(encoding="utf-8"))
        assert tags <= ALLOWED_TAGS, f"{path.name}: {sorted(tags - ALLOWED_TAGS)}"
        used |= tags
    assert {
        "svg",
        "g",
        "rect",
        "line",
        "polyline",
        "polygon",
        "path",
        "circle",
        "text",
        "tspan",
        "title",
        "desc",
    } <= used


def test_numbers_and_times_are_printed_only_through_the_format_helpers() -> None:
    problems: list[str] = []
    for path in chart_sources():
        problems += scan(path.read_text(encoding="utf-8"), path.name, FORMAT_FORBIDDEN)
    assert problems == [], "\n".join(problems)
    # and they do use them
    joined = "\n".join(p.read_text(encoding="utf-8") for p in chart_sources())
    assert "formatNumber(" in joined and "formatDateTime(" in joined
    assert "<Num " in joined and "<Time " in joined
    # a time or a number reaches a text node through a format helper, never as a bare field
    for path in chart_sources():
        text = strip_comments(path.read_text(encoding="utf-8"))
        assert not re.search(r"(?<!=)\{\s*[\w.?]*\.(?:amount|low|high|at)\s*\}", text), path.name


@pytest.mark.parametrize(
    "snippet",
    [
        '<rect style={{ fill: "red" }} />',
        "<style>.a{fill:red}</style>",
        '<rect fill="url(#hatch)" />',
        "const u = 'https://cdn.example.com/x.js';",
        "const u = 'wss://events.example.com/s';",
        '<a href="/x">x</a>',
        "<Link href={x} />",
        '<use xlink:href="#a" />',
        "<foreignObject />",
        "<image x={1} />",
        "<div dangerouslySetInnerHTML={{ __html: v }} />",
        "el.innerHTML = v;",
        "go('javascript:alert(1)')",
        "fetch('/api/x')",
        "@import 'a.css';",
        "const t = amount.toFixed(2);",
        "const t = String(amount);",
        "const t = amount.toString();",
        "const t = Math.round(amount * 100) / 100;",
        "const t = new Date(at).toISOString();",
        "const t = amount.toLocaleString();",
        "const t = new Intl.NumberFormat().format(amount);",
    ],
)
def test_the_scanners_catch_what_they_claim_to_catch(snippet: str) -> None:
    assert scan(snippet, "snippet", CSP_FORBIDDEN + FORMAT_FORBIDDEN), f"the scan misses: {snippet}"


@pytest.mark.parametrize(
    "snippet",
    [
        "// style= in a comment, https://example.com in a comment, toFixed too",
        "/* url(#a) is named here only to be refused */ const a = 1;",
        '<rect className="chart-bar" x={1} y={2} width={3} height={4} />',
        "const label = formatNumber(amount);",
        '<Link to={target} className="chart-link">x</Link>',
        "type Points = readonly (readonly [number, number])[]; const s = new Set<string>();",
    ],
)
def test_the_scanners_do_not_flag_safe_code(snippet: str) -> None:
    assert scan(snippet, "snippet", CSP_FORBIDDEN + FORMAT_FORBIDDEN) == [], snippet
    assert jsx_tags(snippet) <= ALLOWED_TAGS, snippet


def test_the_tag_scanner_finds_a_forbidden_element() -> None:
    assert "foreignObject" in jsx_tags("const a = <foreignObject />;")
    assert "image" in jsx_tags("return (\n  <g>\n    <image x={1} />\n  </g>\n);")
    assert "marker" in jsx_tags("<defs><marker id='a' /></defs>")
    assert jsx_tags("const x = new Map<string, number>();") == set()


# ----------------------------------------------------------------------------- the dependencies


def git_show(rel: str) -> str:
    run = subprocess.run(
        ["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, f"git cannot show HEAD:{rel}: {run.stderr.strip()}"
    return run.stdout


def test_package_json_dependencies_are_the_ones_of_git_head() -> None:
    head = json.loads(git_show("console/package.json"))
    now = json.loads((CONSOLE / "package.json").read_text(encoding="utf-8"))
    for group in ("dependencies", "devDependencies"):
        assert now.get(group, {}) == head.get(group, {}), f"{group} changed"
    assert now.get("optionalDependencies", {}) == head.get("optionalDependencies", {})
    assert now.get("peerDependencies", {}) == head.get("peerDependencies", {})
    # the runtime set is the four the CSP and the audit were done for; no chart library among them
    assert set(now["dependencies"]) == {"@tanstack/react-query", "react", "react-dom", "react-router"}
    assert not any(
        re.search(r"chart|d3|recharts|victory|plot|visx|echarts|svg", name)
        for name in {*now["dependencies"], *now["devDependencies"]}
    )


def test_package_lock_holds_the_same_packages_as_git_head() -> None:
    head = json.loads(git_show("console/package-lock.json"))
    now = json.loads((CONSOLE / "package-lock.json").read_text(encoding="utf-8"))

    def versions(lock: dict[str, object]) -> dict[str, str]:
        packages = lock["packages"]
        assert isinstance(packages, dict)
        return {k: str(v.get("version", "")) for k, v in packages.items() if k != "" and isinstance(v, dict)}

    assert versions(now) == versions(head), "a package was added, removed or changed in package-lock.json"
    root_now, root_head = now["packages"][""], head["packages"][""]
    for group in ("dependencies", "devDependencies"):
        assert root_now.get(group, {}) == root_head.get(group, {}), group


# -------------------- the chart CSS: tokens only, readable colours


def parse_hex(text: str) -> tuple[float, float, float]:
    digits = text.strip().lstrip("#")
    assert re.fullmatch(r"[0-9a-fA-F]{6}", digits), f"not a #rrggbb colour: {text!r}"
    return tuple(int(digits[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def luminance(rgb: tuple[float, float, float]) -> float:
    def channel(c: float) -> float:
        s = c / 255
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    la, lb = luminance(a), luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def root_tokens(css: str) -> dict[str, str]:
    root = re.search(r":root\s*\{([^}]*)\}", strip_comments(css))
    assert root
    return dict(re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", root.group(1)))


def css_rules(css: str) -> list[tuple[str, dict[str, str]]]:
    out = []
    for match in re.finditer(r"([^{};]+)\{([^{}]*)\}", strip_comments(css)):
        declarations = {}
        for part in match.group(2).split(";"):
            if ":" in part:
                name, value = part.split(":", 1)
                declarations[name.strip().lower()] = value.strip()
        out.append((" ".join(match.group(1).split()), declarations))
    return out


COLOUR_WORDS = r"\b(?:black|white|red|green|blue|gray|grey|orange|yellow|purple|pink|brown|cyan|magenta|navy|teal|olive|maroon|silver|gold)\b"  # noqa: E501
COLOUR_PROPS = (
    "fill",
    "stroke",
    "color",
    "background",
    "background-color",
    "border",
    "outline",
    "box-shadow",
    "text-shadow",
)
SURFACE_TOKENS = {"--bg-page", "--bg-panel", "--bg-nav", "--bg-table-head", "--bg-code", "--bg-alert"}
# the surfaces a chart's text sits on: the chart panel, and the shapes drawn behind text
TEXT_SURFACES = ("--bg-panel", "--bg-code", "--bg-table-head", "--bg-nav")
TEXT_TOKENS_ALLOWED = {"--text", "--text-muted", "--warn"}


def chart_css_problems(css: str) -> list[str]:
    """Every way the chart part of the stylesheet leaves the tokens, or draws a mark or a word too faintly."""
    out: list[str] = []
    tokens = root_tokens(css)
    block = chart_css(css)
    plain = strip_comments(block)
    for forbidden, why in (
        (r"url\s*\(", "url()"),
        (r"@import", "@import"),
        (r"@font-face", "@font-face"),
        (r"!important", "!important"),
    ):
        if re.search(forbidden, plain):
            out.append(f"{why} in the chart CSS")
    for selector, declarations in css_rules(block):
        for prop, value in declarations.items():
            if prop in COLOUR_PROPS or prop.startswith(("border", "outline")):
                stripped = re.sub(r"var\(\s*--[\w-]+\s*\)", "", value)
                if re.search(
                    r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\bhwb\(|\blab\(|\bcolor\(", stripped
                ) or re.search(COLOUR_WORDS, stripped):
                    out.append(f"{selector}: {prop}: {value!r} writes a colour outside the tokens")
            for token in re.findall(r"var\(\s*(--[\w-]+)\s*\)", value):
                if token not in tokens:
                    out.append(f"{selector}: {prop} uses {token}, which is not a token of :root")
    # the marks: a stroke or fill that is not a surface reaches 3:1 on the chart panel
    panel = parse_hex(tokens["--bg-panel"])
    for selector, declarations in css_rules(block):
        if "fill-opacity" in declarations or "paint-order" in declarations:
            continue  # a see-through band (its edge lines carry the information) and a halo
        for prop in ("fill", "stroke"):
            found = re.fullmatch(r"var\(\s*(--[\w-]+)\s*\)", declarations.get(prop, ""))
            if found is None or found.group(1) in SURFACE_TOKENS:
                continue
            token = found.group(1)
            if token not in tokens:
                continue  # reported above
            if (
                selector.endswith("text")
                or "-text" in selector
                or "word" in selector
                or selector
                == ".chart-svg .chart-condition, .chart-svg .chart-stage-word, .chart-svg .chart-traffic"
            ):
                continue
            if contrast(parse_hex(tokens[token]), panel) < 3.0:
                out.append(
                    f"{selector}: {prop} {token} has contrast {contrast(parse_hex(tokens[token]), panel):.2f} < 3 on the panel"  # noqa: E501
                )
    # the words: SVG text fills and table text colours reach 4.5:1 on each surface behind text
    text_tokens: set[str] = set()
    for selector, declarations in css_rules(block):
        is_text = (
            bool(
                re.search(
                    r"\btext\b|text\b|word|\.chart-gap-cell|\.chart-condition|\.chart-traffic|\.chart-kind",
                    selector,
                )
            )
            and "stroke" not in declarations
        )
        for prop in ("fill", "color"):
            found = re.fullmatch(r"var\(\s*(--[\w-]+)\s*\)", declarations.get(prop, ""))
            if found is not None and is_text and found.group(1) not in SURFACE_TOKENS:
                text_tokens.add(found.group(1))
    if not text_tokens:
        out.append("no text colour found in the chart CSS")
    for token in sorted(text_tokens):
        if token not in TEXT_TOKENS_ALLOWED:
            out.append(
                f"text colour {token} is not one of the checked text tokens {sorted(TEXT_TOKENS_ALLOWED)}"
            )
            continue
        for surface in TEXT_SURFACES:
            ratio = contrast(parse_hex(tokens[token]), parse_hex(tokens[surface]))
            if ratio < 4.5:
                out.append(f"text {token} on {surface}: contrast {ratio:.2f} < 4.5")
    # the chart tokens themselves
    for name in ("--chart-1", "--chart-2", "--chart-3", "--chart-4", "--chart-5", "--chart-6", "--chart-gap"):
        if name not in tokens:
            out.append(f"{name} is missing")
        elif contrast(parse_hex(tokens[name]), panel) < 3.0:
            out.append(f"{name} has contrast {contrast(parse_hex(tokens[name]), panel):.2f} < 3 on the panel")
    return out


def test_the_chart_css_uses_tokens_only_and_its_marks_and_words_are_readable() -> None:
    assert chart_css_problems(CSS.read_text(encoding="utf-8")) == []


def test_the_chart_block_is_the_last_block_of_the_stylesheet_and_has_every_class_the_components_use() -> None:
    css = CSS.read_text(encoding="utf-8")
    block = chart_css(css)
    defined = set(re.findall(r"\.(chart[\w-]*)", strip_comments(block)))
    used: set[str] = set()
    for path in chart_sources():
        text = strip_comments(path.read_text(encoding="utf-8"))
        for value in re.findall(r'className=(?:"([^"]*)"|\{"([^"]*)"\})', text):
            used |= set("".join(value).split())
        for value in re.findall(r'"((?:chart-[\w-]+)(?: chart-[\w-]+)*)"', text):
            used |= set(value.split())
    used = {c for c in used if c.startswith("chart")}
    assert used, "the components use no chart class?"
    missing = sorted(used - defined)
    assert missing == [], f"classes with no rule in the chart CSS: {missing}"


@pytest.mark.parametrize(
    ("label", "old", "new", "expected"),
    [
        (
            "a colour of its own",
            ".chart-line { fill: none; stroke: var(--chart-1);",
            ".chart-line { fill: none; stroke: #123456;",
            "outside the tokens",
        ),
        (
            "a colour name",
            ".chart-zero { stroke: var(--text-muted);",
            ".chart-zero { stroke: black;",
            "outside the tokens",
        ),
        (
            "rgb()",
            ".chart-hatch { stroke: var(--chart-gap);",
            ".chart-hatch { stroke: rgb(1,2,3);",
            "outside the tokens",
        ),
        ("a url()", ".chart-line { fill: none;", ".chart-line { fill: url(#a);", "url()"),
        (
            "an unknown token",
            ".chart-line { fill: none; stroke: var(--chart-1);",
            ".chart-line { fill: none; stroke: var(--chart-9);",
            "not a token",
        ),
        ("a faint mark", "--chart-1: #0072b2;", "--chart-1: #cfe3f1;", "--chart-1"),
        ("faint text", "--text-muted: #4a5159;", "--text-muted: #9aa0a8;", "text --text-muted"),
        ("a faint warn", "--warn: #7a5a00;", "--warn: #c9a000;", "text --warn"),
        (
            "an !important",
            ".chart-bar { stroke: var(--text);",
            ".chart-bar { stroke: var(--text) !important;",
            "!important",
        ),
    ],
)
def test_the_css_checker_finds_each_fault(label: str, old: str, new: str, expected: str) -> None:
    good = CSS.read_text(encoding="utf-8")
    assert old in good, old
    found = chart_css_problems(good.replace(old, new, 1))
    assert found, f"{label}: the checker found nothing"
    assert any(expected in line for line in found), (label, found)


# -------------------- colour-blind safety of the categorical colours


def linear(c: float) -> float:
    c /= 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


# Machado, Oliveira and Fernandes (2009), severity 1.0, applied in linear RGB
CVD = {
    "protanopia": (
        (0.152286, 1.052583, -0.204868),
        (0.114503, 0.786281, 0.099216),
        (-0.003882, -0.048116, 1.051998),
    ),
    "deuteranopia": (
        (0.367322, 0.860646, -0.227968),
        (0.280085, 0.672501, 0.047413),
        (-0.011820, 0.042940, 0.968881),
    ),
    "tritanopia": (
        (1.255528, -0.076749, -0.178779),
        (-0.078411, 0.930809, 0.147602),
        (0.004733, 0.691367, 0.303900),
    ),
}


def lab(rgb_linear: tuple[float, float, float]) -> tuple[float, float, float]:
    r, g, b = rgb_linear
    x = 0.4124 * r + 0.3576 * g + 0.1805 * b
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = 0.0193 * r + 0.1192 * g + 0.9505 * b

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116

    fx, fy, fz = f(x / 0.95047), f(y), f(z / 1.08883)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def seen_as(hex_colour: str, kind: str | None) -> tuple[float, float, float]:
    lin = tuple(linear(c) for c in parse_hex(hex_colour))
    if kind is None:
        return lab(lin)  # type: ignore[arg-type]
    m = CVD[kind]
    mixed = tuple(max(0.0, min(1.0, sum(m[i][j] * lin[j] for j in range(3)))) for i in range(3))
    return lab(mixed)  # type: ignore[arg-type]


def test_the_colours_that_share_a_chart_stay_apart_under_every_kind_of_colour_blindness() -> None:
    tokens = root_tokens(CSS.read_text(encoding="utf-8"))
    # the pairs the components put in one picture: candidate (1) with baseline and reference (2); the meter's
    # within (3), near (5) and over (--danger)
    pairs = [
        ("--chart-1", "--chart-2"),
        ("--chart-3", "--chart-5"),
        ("--chart-3", "--danger"),
        ("--chart-5", "--danger"),
    ]
    for (a, b), kind in itertools.product(pairs, (None, *CVD)):
        distance = math.dist(seen_as(tokens[a], kind), seen_as(tokens[b], kind))
        assert distance >= 20, f"{a} and {b} look alike ({distance:.0f}) to {kind or 'normal vision'}"


def test_the_simulation_is_not_blind() -> None:
    # red and green of a traffic light are one colour to a deuteranope; black and white never are
    assert math.dist(seen_as("#d81e1e", None), seen_as("#1ea23c", None)) > 60
    assert math.dist(seen_as("#d81e1e", "deuteranopia"), seen_as("#1ea23c", "deuteranopia")) < 45
    assert math.dist(seen_as("#000000", "tritanopia"), seen_as("#ffffff", "tritanopia")) > 90
