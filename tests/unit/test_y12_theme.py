"""Y12-S3 (theme): the console is light only, and the colours are tokens that can be checked.

ADR-0073 decision 6: `color-scheme: light` (no dark mode, no black page under an OS dark setting); the colours
live as tokens on `:root`; the page, panel, table and nav backgrounds have a relative luminance of at least
0.8; the body text reaches WCAG AA (4.5:1) on each of them; a status banner (the kill switch) may be strongly
coloured but is never black, and its text reaches AA too. The CSP is `default-src 'self'`: no `url()`, no
`@import`, no `@font-face` (no external font), and no colour written outside the tokens (so the check sees
every colour that is used).

The checker is a function over CSS text (`problems`). It is run on the real `console/src/styles.css` (it must
find nothing) and on deliberately bad CSS (it must find each fault), so a checker that finds nothing cannot
pass for nothing. The numbers it computes are checked against known WCAG values.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
CSS = CONSOLE / "src" / "styles.css"

MIN_SURFACE_LUMINANCE = 0.8
MIN_TEXT_CONTRAST = 4.5
# "near black": a background darker than this is a dark theme (a banner is strongly coloured, not this dark)
NEAR_BLACK = 0.05
# the banners of the kill switch: the one place a strong background is allowed (and still not black)
BANNER_SELECTOR = re.compile(r"^\.killswitch(-[a-z]+)?$")
# tokens that are page/panel/table/nav surfaces (not banner backgrounds)
# (`--bg-alert` is the sticky bar that says the operations are open: Y22; a light amber with dark text)
SURFACES = ("--bg-page", "--bg-panel", "--bg-nav", "--bg-table-head", "--bg-code", "--bg-alert")
TEXT_TOKENS = ("--text", "--text-muted", "--link", "--ok", "--warn", "--danger", "--accent")
STRUCTURAL = ("html", "body", "main", "nav", ".topbar", "table", "thead th", ".notice", "code")


# ----------------------------------------------------------------------------- colour maths (WCAG 2.x)


def parse_hex(text: str) -> tuple[float, float, float, float]:
    """`#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa` as (r, g, b, alpha) with channels in 0..255 and alpha 0..1."""
    digits = text.strip().lstrip("#")
    assert re.fullmatch(r"[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8}", digits), (
        f"not a hex colour: {text!r}"
    )
    if len(digits) in (3, 4):
        digits = "".join(c * 2 for c in digits)
    r, g, b = (int(digits[i : i + 2], 16) for i in (0, 2, 4))
    alpha = int(digits[6:8], 16) / 255 if len(digits) == 8 else 1.0
    return float(r), float(g), float(b), alpha


def luminance(rgb: tuple[float, float, float, float]) -> float:
    def channel(c: float) -> float:
        s = c / 255
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b, _ = rgb
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


# ----------------------------------------------------------------------------- CSS parsing (no dependency)


def strip_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def rules(css: str) -> list[tuple[str, dict[str, str]]]:
    """Every `selector { declarations }` (the inner rules of an at-rule are flattened into the list)."""
    found: list[tuple[str, dict[str, str]]] = []
    for match in re.finditer(r"([^{};]+)\{([^{}]*)\}", strip_comments(css)):
        selector = " ".join(match.group(1).split())
        declarations: dict[str, str] = {}
        for part in match.group(2).split(";"):
            if ":" in part:
                name, value = part.split(":", 1)
                declarations[name.strip().lower()] = value.strip()
        found.append((selector, declarations))
    return found


def tokens(css: str) -> dict[str, str]:
    root: dict[str, str] = {}
    for selector, declarations in rules(css):
        if selector == ":root":
            root.update({k: v for k, v in declarations.items() if k.startswith("--")})
    return root


def resolve(value: str, token_values: dict[str, str]) -> str:
    """Replace `var(--x)` by its token value (tokens may refer to tokens)."""
    for _ in range(8):
        replaced = re.sub(
            r"var\(\s*(--[\w-]+)\s*\)",
            lambda m: token_values.get(m.group(1), m.group(0)),
            value,
        )
        if replaced == value:
            return value
        value = replaced
    return value


def colour_of(value: str, token_values: dict[str, str]) -> tuple[float, float, float, float] | None:
    resolved = resolve(value, token_values).strip()
    # `background: var(--bg) url(..)` and the like: the colour is the hex word in it
    hexes = re.findall(r"#[0-9a-fA-F]{3,8}\b", resolved)
    return parse_hex(hexes[0]) if hexes else None


def problems(css: str) -> list[str]:
    """Every way this CSS breaks the light-theme contract (empty: it keeps it)."""
    out: list[str] = []
    plain = strip_comments(css)
    token_values = tokens(css)
    root: dict[str, str] = {}
    for selector, declarations in rules(css):
        if selector == ":root":
            root.update(declarations)
    if root.get("color-scheme", "").strip() != "light":
        out.append(f":root color-scheme is {root.get('color-scheme')!r}, not 'light'")
    if re.search(r"prefers-color-scheme", plain):
        out.append("a prefers-color-scheme rule exists: the console has no dark mode")
    for selector, declarations in rules(css):
        scheme = declarations.get("color-scheme")
        if scheme is not None and scheme.strip() != "light":
            out.append(f"{selector}: color-scheme {scheme!r}")
    for forbidden in (r"url\(", r"@import", r"@font-face"):
        if re.search(forbidden, plain):
            out.append(f"{forbidden}: the CSP is default-src 'self' (no external or inline resource)")

    # surfaces: bright enough, with no alpha (an alpha background lets whatever is behind decide)
    for name in SURFACES:
        value = token_values.get(name)
        if value is None:
            out.append(f"surface token {name} is missing")
            continue
        rgba = parse_hex(value)
        if rgba[3] != 1.0:
            out.append(f"{name} has an alpha: its luminance depends on what is behind it")
        if luminance(rgba) < MIN_SURFACE_LUMINANCE:
            out.append(
                f"{name} {value} has relative luminance {luminance(rgba):.3f} < {MIN_SURFACE_LUMINANCE}"
            )
    # text: AA on every surface
    for text_name in TEXT_TOKENS:
        text_value = token_values.get(text_name)
        if text_value is None:
            out.append(f"text token {text_name} is missing")
            continue
        for surface in SURFACES:
            if surface not in token_values:
                continue
            ratio = contrast(parse_hex(text_value), parse_hex(token_values[surface]))
            if ratio < MIN_TEXT_CONTRAST:
                out.append(f"{text_name} on {surface}: contrast {ratio:.2f} < {MIN_TEXT_CONTRAST}")
    # banners: strongly coloured allowed, black not, and the words on them readable
    on_banner = token_values.get("--on-banner")
    for name, value in sorted(token_values.items()):
        if not name.startswith("--bg-banner-"):
            continue
        rgba = parse_hex(value)
        if luminance(rgba) < NEAR_BLACK:
            out.append(f"{name} {value} is near black (luminance {luminance(rgba):.3f})")
        if on_banner is None:
            out.append("--on-banner is missing")
        elif contrast(parse_hex(on_banner), rgba) < MIN_TEXT_CONTRAST:
            out.append(f"--on-banner on {name}: contrast {contrast(parse_hex(on_banner), rgba):.2f}")

    # rules: every background is a surface (bright) or a banner (not black); every colour is a token
    for selector, declarations in rules(css):
        if selector == ":root":
            continue
        for prop in ("background", "background-color", "background-image"):
            value = declarations.get(prop)
            if value is None:
                continue
            colour = colour_of(value, token_values)
            if colour is None:
                if re.search(r"\b(black|#000)\b|gradient|rgb|hsl", resolve(value, token_values)):
                    out.append(f"{selector}: {prop}: {value!r} is not a token colour")
                continue
            is_banner = all(BANNER_SELECTOR.fullmatch(s.strip()) for s in selector.split(","))
            lum = luminance(colour)
            if colour[3] != 1.0:
                out.append(f"{selector}: {prop} {value!r} has an alpha")
            if lum < NEAR_BLACK:
                out.append(f"{selector}: {prop} {value!r} is near black")
            elif not is_banner and lum < MIN_SURFACE_LUMINANCE:
                out.append(f"{selector}: {prop} {value!r} has luminance {lum:.3f} < {MIN_SURFACE_LUMINANCE}")
        for prop, value in declarations.items():
            if prop in {
                "color",
                "background",
                "background-color",
                "border-color",
                "outline-color",
            } or prop.startswith("border"):
                if re.search(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(", value):
                    out.append(f"{selector}: {prop}: {value!r} writes a colour outside the tokens")
                if re.search(r"\b(black|white)\b", value) and prop in {
                    "color",
                    "background",
                    "background-color",
                }:
                    out.append(f"{selector}: {prop}: {value!r} names a colour outside the tokens")
    # each structural element has a bright background of its own (a dark OS setting cannot show through)
    by_selector: dict[str, dict[str, str]] = {}
    for selector, declarations in rules(css):
        by_selector.setdefault(selector, {}).update(declarations)
    for selector in STRUCTURAL:
        declarations = next(
            (d for s, d in by_selector.items() if selector in [p.strip() for p in s.split(",")]), None
        )
        if declarations is None or not ({"background", "background-color"} & set(declarations)):
            out.append(f"{selector}: no background of its own")
    # the text colour of the body against the body background
    body = by_selector.get("body", {})
    html = by_selector.get("html", {})
    text = colour_of(body.get("color", html.get("color", "")), token_values)
    back = colour_of(body.get("background-color", body.get("background", "")), token_values)
    if text is None or back is None:
        out.append("body: colour and background-color are not both set (tokens)")
    elif contrast(text, back) < MIN_TEXT_CONTRAST:
        out.append(f"body: text contrast {contrast(text, back):.2f} < {MIN_TEXT_CONTRAST}")
    out.extend(contrast_problems(css))
    return out


# ----------------------------------------------------------------------------- a small cascade

# An element is (tag, classes). A chain is the elements from <html> down to the one that holds text.
Element = tuple[str, frozenset[str]]
SIMPLE_COMPOUND = re.compile(r"^(?:[a-z][a-z0-9]*)?(?:\.[\w-]+)*$")
BANNERS = ("killswitch-set", "killswitch-clear", "killswitch-unknown")


def parse_compound(text: str) -> tuple[str, frozenset[str]] | None:
    if text == ":root":
        return (
            "html",
            frozenset(),
        )  # :root is the root element (specificity of a class, handled by the caller)
    if not text or not SIMPLE_COMPOUND.match(text):
        return None
    tag = re.match(r"^[a-z][a-z0-9]*", text)
    return (tag.group(0) if tag else "", frozenset(re.findall(r"\.([\w-]+)", text)))


def compound_matches(compound: tuple[str, frozenset[str]], element: Element) -> bool:
    tag, classes = compound
    return (tag == "" or tag == element[0]) and classes <= element[1]


def selector_matches(parts: list[tuple[str, frozenset[str]]], chain: list[Element]) -> bool:
    """Descendant combinators only (`.a .b`): the last compound is the element, the rest its ancestors."""
    if not parts or not compound_matches(parts[-1], chain[-1]):
        return False
    remaining = parts[:-1]
    ancestors = chain[:-1]
    index = len(ancestors) - 1
    for compound in reversed(remaining):
        while index >= 0 and not compound_matches(compound, ancestors[index]):
            index -= 1
        if index < 0:
            return False
        index -= 1
    return True


def specificity(selector: str) -> tuple[int, int]:
    classes = len(re.findall(r"\.[\w-]+", selector)) + (1 if ":root" in selector else 0)
    tags = len(re.findall(r"(?:^|\s)[a-z][a-z0-9]*", selector.replace(":root", "")))
    return (classes, tags)


def resolve_vars(value: str, props: dict[str, str]) -> str:
    """`var(--x)` and `var(--x, fallback)`, innermost first (a fallback may itself be a var())."""
    pattern = re.compile(r"var\(\s*(--[\w-]+)\s*(?:,\s*([^()]*?))?\s*\)")
    for _ in range(12):
        replaced = pattern.sub(
            lambda m: props.get(m.group(1), m.group(2) if m.group(2) is not None else m.group(0)), value
        )
        if replaced == value:
            return value
        value = replaced
    return value


def computed(
    css: str, chain: list[Element]
) -> tuple[tuple[float, float, float, float] | None, tuple[float, float, float, float] | None]:
    """The text colour of the chain's last element and the background it is drawn on (None: not decidable)."""
    table = []
    for order, (selector, declarations) in enumerate(rules(css)):
        for single in selector.split(","):
            single = single.strip()
            parts = [parse_compound(p) for p in single.split()]
            if any(p is None for p in parts) or not parts:
                continue  # a selector this checker does not model (attributes, pseudo-classes, combinators)
            table.append((specificity(single), order, [p for p in parts if p is not None], declarations))
    props: dict[str, str] = {}
    colour: str | None = None
    backdrop: str | None = None
    for depth in range(len(chain)):
        sub = chain[: depth + 1]
        winners: dict[str, tuple[tuple[int, int], int, str]] = {}
        for spec, order, parts, declarations in table:
            if not selector_matches(parts, sub):
                continue
            for name, value in declarations.items():
                relevant = name in ("color", "background", "background-color") or name.startswith("--")
                if relevant and (name not in winners or (spec, order) > winners[name][:2]):
                    winners[name] = (spec, order, value)
        declared = {n: v for n, (_, _, v) in winners.items() if n.startswith("--")}
        merged = {**props, **declared}
        for _ in range(4):  # custom properties may refer to each other
            merged = {**merged, **{n: resolve_vars(v, merged) for n, v in declared.items()}}
        props = merged
        if "color" in winners:
            colour = resolve_vars(winners["color"][2], props)
        for name in ("background-color", "background"):
            if name in winners:
                backdrop = resolve_vars(winners[name][2], props)

    def as_rgb(value: str | None) -> tuple[float, float, float, float] | None:
        found = re.findall(r"#[0-9a-fA-F]{3,8}\b", value or "")
        return parse_hex(found[0]) if found else None

    return as_rgb(colour), as_rgb(backdrop)


# the text-bearing components the views render, with the classes they carry; `where`: "all" (also rendered
# inside the kill switch banner: MeasureValue, StateBadge, ErrorPanel ...) or "page" (never in a banner)
COMPONENTS: tuple[tuple[str, str, frozenset[str], str], ...] = (
    ("plain text", "span", frozenset(), "all"),
    ("hint", "span", frozenset({"hint"}), "all"),
    ("measure-n", "span", frozenset({"measure-n"}), "all"),
    ("measure-note", "span", frozenset({"measure-note"}), "all"),
    ("flag", "span", frozenset({"flag"}), "all"),
    ("flag-refused", "span", frozenset({"flag", "flag-refused"}), "all"),
    ("badge", "span", frozenset({"badge"}), "all"),
    ("badge-measured", "span", frozenset({"badge", "badge-measured"}), "all"),
    ("badge-unmeasured", "span", frozenset({"badge", "badge-unmeasured"}), "all"),
    ("badge-refused", "span", frozenset({"badge", "badge-refused"}), "all"),
    ("code", "code", frozenset(), "all"),
    ("notice text", "span", frozenset({"notice"}), "all"),
    ("field-problem", "span", frozenset({"field-problem"}), "page"),
    ("link", "a", frozenset(), "page"),
)
HTML: Element = ("html", frozenset())
BODY: Element = ("body", frozenset())
SHELL: Element = ("div", frozenset({"shell"}))
PAGE_CONTAINERS: tuple[tuple[str, list[Element]], ...] = (
    ("main", [("main", frozenset())]),
    ("panel", [("main", frozenset()), ("section", frozenset({"panel"}))]),
    ("top bar", [SHELL, ("div", frozenset({"topbar"}))]),
    ("nav", [SHELL, ("div", frozenset({"body"})), ("nav", frozenset())]),
    (
        "table head",
        [
            ("main", frozenset()),
            ("table", frozenset()),
            ("thead", frozenset()),
            ("tr", frozenset()),
            ("th", frozenset()),
        ],
    ),
    (
        "table cell",
        [
            ("main", frozenset()),
            ("table", frozenset()),
            ("tbody", frozenset()),
            ("tr", frozenset()),
            ("td", frozenset()),
        ],
    ),
    ("notice", [("main", frozenset()), ("p", frozenset({"notice", "notice-warn"}))]),
    (
        "operations bar",
        [
            SHELL,
            ("div", frozenset({"sticky-status"})),
            ("section", frozenset({"notice", "notice-warn", "operations-bar"})),
        ],
    ),
    (
        "operations bar (read-only)",
        [
            SHELL,
            ("div", frozenset({"sticky-status"})),
            ("section", frozenset({"notice", "notice-info", "operations-bar", "operations-bar-readonly"})),
        ],
    ),
)
BANNER_CONTAINERS: tuple[tuple[str, list[Element]], ...] = tuple(
    (name, [SHELL, ("section", frozenset({"killswitch", name}))]) for name in BANNERS
)


def contrast_problems(css: str) -> list[str]:
    """Every component, in every container it can sit in (a notice nested in a banner too), reads at 4.5:1."""
    out: list[str] = []
    scenarios: list[tuple[str, list[Element], bool]] = [
        *((name, chain, False) for name, chain in PAGE_CONTAINERS),
        *((name, chain, True) for name, chain in BANNER_CONTAINERS),
    ]
    # a notice nested in a banner (KillSwitchBanner's `.notice`, ErrorPanel's `notice notice-error`)
    for name, chain in BANNER_CONTAINERS:
        for notice in ("span", "div"):
            scenarios.append(
                (f"{name} > notice", [*chain, (notice, frozenset({"notice", "notice-stale"}))], True)
            )
    for container, chain, in_banner in scenarios:
        full = [HTML, BODY, *chain]
        # the words of the container itself
        text, back = computed(css, full)
        if text is None or back is None:
            out.append(f"{container}: text colour or background is not decidable")
        elif contrast(text, back) < MIN_TEXT_CONTRAST:
            out.append(
                f"{container}: its own text has contrast {contrast(text, back):.2f} < {MIN_TEXT_CONTRAST}"
            )
        for label, tag, classes, where in COMPONENTS:
            if where == "page" and in_banner:
                continue
            text, back = computed(css, [*full, (tag, classes)])
            if text is None or back is None:
                out.append(f"{label} in {container}: text colour or background is not decidable")
            elif contrast(text, back) < MIN_TEXT_CONTRAST:
                out.append(
                    f"{label} in {container}: contrast {contrast(text, back):.2f} < {MIN_TEXT_CONTRAST}"
                )
    return out


# ----------------------------------------------------------------------------- the real stylesheet


def test_the_stylesheet_keeps_the_light_theme_contract() -> None:
    assert problems(CSS.read_text(encoding="utf-8")) == []


def test_color_scheme_is_light_in_the_stylesheet_and_the_page() -> None:
    css = strip_comments(CSS.read_text(encoding="utf-8"))
    schemes = re.findall(r"color-scheme\s*:\s*([^;}]+)", css)
    assert schemes == ["light"], schemes  # one declaration, on :root
    assert "dark" not in css.lower()
    html = (CONSOLE / "index.html").read_text(encoding="utf-8")
    assert '<meta name="color-scheme" content="light" />' in html


def test_the_tokens_are_where_the_adr_says() -> None:
    css = CSS.read_text(encoding="utf-8")
    found = tokens(css)
    for name in (
        *SURFACES,
        *TEXT_TOKENS,
        "--on-banner",
        "--bg-banner-set",
        "--bg-banner-clear",
        "--bg-banner-unknown",
    ):
        assert name in found, name
    # the numbers the ADR asks for (a change of a token shows up as a failure)
    for name in SURFACES[:4]:
        assert luminance(parse_hex(found[name])) >= MIN_SURFACE_LUMINANCE, name
    assert contrast(parse_hex(found["--text"]), parse_hex(found["--bg-page"])) >= 7.0  # AAA for the body text
    for banner in ("--bg-banner-set", "--bg-banner-clear", "--bg-banner-unknown"):
        assert luminance(parse_hex(found[banner])) >= NEAR_BLACK, banner
        assert contrast(parse_hex(found["--on-banner"]), parse_hex(found[banner])) >= MIN_TEXT_CONTRAST, (
            banner
        )


def test_kill_switch_banners_use_the_banner_tokens_and_state_is_not_colour_only() -> None:
    by_selector = dict(rules(CSS.read_text(encoding="utf-8")))
    for state in ("set", "clear", "unknown"):
        declarations = by_selector[f".killswitch-{state}"]
        assert declarations["background-color"] == f"var(--bg-banner-{state})"
        assert declarations["color"] == "var(--on-banner)"
    # the words are in the component, not in the colour
    banner = (CONSOLE / "src" / "components" / "KillSwitchBanner.tsx").read_text(encoding="utf-8")
    catalog = (CONSOLE / "src" / "i18n" / "messages" / "en" / "components.ts").read_text(encoding="utf-8")
    assert '"components.kill.set"' in banner and '"components.kill.unknown"' in banner
    assert "Kill switch is SET" in catalog and "state UNKNOWN" in catalog


# ----------------------------------------------------------------------------- the checker is not blind


def test_the_colour_maths_matches_known_wcag_values() -> None:
    white, black = parse_hex("#fff"), parse_hex("#000")
    assert luminance(white) == pytest.approx(1.0)
    assert luminance(black) == pytest.approx(0.0)
    assert contrast(white, black) == pytest.approx(21.0)
    assert contrast(parse_hex("#767676"), white) == pytest.approx(4.54, abs=0.01)  # the well-known AA grey
    assert luminance(parse_hex("#808080")) == pytest.approx(0.2159, abs=0.001)
    assert parse_hex("#8884") == (136.0, 136.0, 136.0, 0x44 / 255)


GOOD = CSS.read_text(encoding="utf-8")


def mutate(old: str, new: str) -> str:
    assert old in GOOD, old
    return GOOD.replace(old, new, 1)


@pytest.mark.parametrize(
    ("label", "css", "expected"),
    [
        ("dark color-scheme", mutate("color-scheme: light;", "color-scheme: light dark;"), "color-scheme"),
        (
            "dark media query",
            GOOD + "\n@media (prefers-color-scheme: dark) { :root { --bg-page: #000; } }\n",
            "prefers-color-scheme",
        ),
        ("black page token", mutate("--bg-page: #f6f7f9;", "--bg-page: #101114;"), "--bg-page"),
        ("dim panel token", mutate("--bg-panel: #ffffff;", "--bg-panel: #c0c4cc;"), "--bg-panel"),
        ("low-contrast text", mutate("--text-muted: #4a5159;", "--text-muted: #9aa0a8;"), "--text-muted"),
        ("black banner", mutate("--bg-banner-set: #b3261e;", "--bg-banner-set: #111111;"), "--bg-banner-set"),
        ("unreadable banner text", mutate("--on-banner: #ffffff;", "--on-banner: #cccccc;"), "--on-banner"),
        ("a dark rule", GOOD + "\nnav { background: #111; }\n", "nav"),
        ("a dark rule through a token", GOOD + "\n.hero { background-color: var(--text); }\n", ".hero"),
        ("a colour outside the tokens", GOOD + "\n.x { color: #123456; }\n", "outside the tokens"),
        ("black by name", GOOD + "\n.x { background: black; }\n", ".x"),
        (
            "an external font",
            GOOD + "\n@font-face { font-family: X; src: url(https://example.com/x.woff2); }\n",
            "CSP",
        ),
        ("an @import", "@import 'other.css';\n" + GOOD, "CSP"),
        (
            "no body background",
            mutate(
                "body { margin: 0; background-color: var(--bg-page); color: var(--text); }",
                "body { margin: 0; }",
            ),
            "body",
        ),
        (
            "a notice with its own panel but no text colour (white on white inside a banner)",
            mutate(" color: var(--text); --muted: var(--text-muted); }", " }"),
            "notice",
        ),
        (
            "a badge without a panel of its own (the colour of its state equals the banner)",
            mutate("background-color: var(--bg-panel); color: var(--text); }", "}"),
            "badge-measured in killswitch-clear",
        ),
        (
            "muted hint text that ignores the banner",
            mutate(".hint { color: var(--muted, var(--text-muted));", ".hint { color: var(--text-muted);"),
            "hint in killswitch",
        ),
        (
            "muted sample size that ignores the banner",
            mutate(
                "color: var(--muted, var(--text-muted)); }\n.digest",
                "color: var(--text-muted); }\n.digest",
            ),
            "measure-n in killswitch",
        ),
        (
            "a refused flag without a panel of its own",
            mutate("background-color: var(--bg-panel); padding: 0 0.3em;", "padding: 0 0.3em;"),
            "flag-refused in killswitch-set",
        ),
        (
            "code that inherits the white banner text",
            mutate(
                "code { background-color: var(--bg-code); color: var(--text);",
                "code { background-color: var(--bg-code);",
            ),
            "code in killswitch",
        ),
        ("a see-through nav", GOOD + "\nnav { background-color: #ffffff80; }\n", "alpha"),
    ],
)
def test_the_checker_finds_each_fault(label: str, css: str, expected: str) -> None:
    found = problems(css)
    assert found, f"{label}: the checker found nothing"
    assert any(expected in line for line in found), (label, found)


def test_a_clean_stylesheet_is_not_flagged_by_accident() -> None:
    # the same CSS with a harmless edit (a new bright token used by a new rule) passes
    extra = (
        GOOD.replace("--bg-code: #eceff3;", "--bg-code: #eceff3;\n  --bg-soft: #fafafa;")
        + "\n.soft { background-color: var(--bg-soft); }\n"
    )
    assert problems(extra) == []


def test_the_cascade_model_computes_what_a_browser_would() -> None:
    page = [HTML, BODY, ("main", frozenset())]
    text, back = computed(GOOD, page)
    assert text == parse_hex("#1b1f24") and back == parse_hex("#f6f7f9")
    # a banner: white on its colour; a notice nested in it: dark on the panel; a badge: its own colour on it
    banner = [HTML, BODY, SHELL, ("section", frozenset({"killswitch", "killswitch-clear"}))]
    assert computed(GOOD, banner) == (parse_hex("#ffffff"), parse_hex("#1b5e20"))
    nested = [*banner, ("span", frozenset({"notice"}))]
    assert computed(GOOD, nested) == (parse_hex("#1b1f24"), parse_hex("#ffffff"))
    badge = [*banner, ("span", frozenset({"badge", "badge-measured"}))]
    assert computed(GOOD, badge) == (parse_hex("#1b5e20"), parse_hex("#ffffff"))
    hint = [*banner, ("span", frozenset({"hint"}))]
    assert computed(GOOD, hint)[0] == parse_hex("#ffffff")  # muted text in a banner is the banner text
    hint_in_notice = [*nested, ("span", frozenset({"hint"}))]
    assert computed(GOOD, hint_in_notice)[0] == parse_hex("#4a5159")  # and in a notice inside it, muted again
    assert contrast_problems(GOOD) == []
