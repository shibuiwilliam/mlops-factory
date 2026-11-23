"""Checks of the built frontend bundle `console/dist` (Y03, ADR-0071, docs/design/17-management-console.md).

The console is served by `console.app` with `Content-Security-Policy: default-src 'self'`. A bundle
that needs anything else would load nothing in a browser, or (worse) would ask another origin for
code. `validate_dist` lists every reason a built directory is not acceptable; an empty list means:

* every file has an allowed type (html, js, css, svg and passive images). A web manifest, JSON, wasm,
  a source map or a service worker is refused: the console registers none;
* `index.html` exists and every `src`/`href` it has is a path of this origin that exists in the bundle
  (a leading `//` or `\\\\`, a scheme in any letter case, and tab or newline tricks are refused);
* the HTML has no inline script, no `<style>` block, no `style=` attribute, no `on*=` handler, no
  `<base>`, `<iframe>`, `<object>`, `<embed>`, `<form action=...>` to elsewhere, no meta refresh or
  `http-equiv`, and no manifest, preconnect or prefetch link;
* in html, js, css and svg alike there is no absolute URL (any scheme, any case) and no
  protocol-relative `//host` (a domain, an IP, `localhost`) except the exact inert entries of
  `INERT_URLS`, matched on scheme, exact host and a path prefix with a boundary;
* CSS has no `@import` and no `url()` that is absolute, protocol-relative or `data:`;
* JavaScript has no `eval(`, `new Function(`, `data:`/`blob:` URL, service worker, worker, WebSocket,
  EventSource, `sendBeacon`, `createObjectURL` or WebAssembly;
* SVG has no script, no `on*=` handler, no `<foreignObject>` and nothing else of the above.

Limit: this is a static scan of the files, not a browser. The CSP is what stops a load at runtime;
the scan makes sure the bundle never depends on one. A URL assembled at runtime from pieces
(`"ht" + "tps://..."`) is not found by it.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

# (scheme, exact netloc, path prefix) of URLs that appear in the React and React Router bundles as text
# only: XML namespace identifiers (never fetched), the error-decoder and documentation links inside
# warning messages, and the bases that `new URL(path, "http://localhost")` needs to parse a relative path.
# A path prefix matches the path itself or the prefix followed by `/`; the empty prefix matches only `/`.
INERT_URLS: tuple[tuple[str, str, str], ...] = (
    ("http", "www.w3.org", "/1999/xlink"),
    ("http", "www.w3.org", "/2000/svg"),
    ("http", "www.w3.org", "/XML/1998/namespace"),
    ("http", "www.w3.org", "/1998/Math/MathML"),
    ("http", "www.w3.org", "/1999/xhtml"),
    ("https", "react.dev", "/errors"),
    ("https", "reactrouter.com", "/en/main/routers/picking-a-router"),
    ("http", "localhost", ""),
    ("server", "singlefetch", ""),  # React Router parses relative paths against this, never fetches it
)
CODE_SUFFIXES = {".html", ".js", ".mjs", ".css", ".svg"}
PASSIVE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico"}
_URL_ATTRS = {"src", "href", "poster", "data", "srcset", "action", "formaction", "xlink:href", "manifest"}
_FORBIDDEN_TAGS = {"base", "iframe", "frame", "object", "embed", "applet"}
# a value that is not a path of this origin: a scheme, `//`, or `\\` (browsers read `\` as `/`)
_NOT_LOCAL = re.compile(r"^(?:[a-z][a-z0-9+.\-]*:|[\\/]{2})", re.IGNORECASE)
_SCHEME_URL = re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s\"'`)<>\\]*", re.IGNORECASE)
_HOST = r"(?:(?:[A-Za-z0-9-]+\.)+[A-Za-z][A-Za-z0-9-]*|\d{1,3}(?:\.\d{1,3}){3}|\[[0-9A-Fa-f:.]+\]|localhost)"
_PROTOCOL_RELATIVE = re.compile(rf"(?<![:\w/\\])(?:/|\\)(?:/|\\){_HOST}(?![\w-])")
_DATA_OR_BLOB_URL = re.compile(
    r"""(?:data:(?:[\w.+-]+/[\w.+-]+|[;,])|blob:(?=[A-Za-z0-9/]))""", re.IGNORECASE
)
_CSS_URL = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.IGNORECASE | re.DOTALL)
_CSS_IMPORT = re.compile(r"@import\b", re.IGNORECASE)
_EVAL = re.compile(r"(?<![\w$.])eval\s*\(|\bnew\s+Function\s*\(")
_JS_FORBIDDEN = re.compile(
    r"\bserviceWorker\b|\bimportScripts\b|\bcreateObjectURL\b|\bsendBeacon\b|\bWebAssembly\b"
    r"|\b(?:new\s+)?(?:Worker|SharedWorker|WebSocket|EventSource)\s*\(",
)
_SERVICE_WORKER_NAME = re.compile(r"(?:^|/)(?:sw|service-?worker)[^/]*\.m?js$", re.IGNORECASE)
_EVENT_ATTR = re.compile(r"[\s\"'/]on[a-z]+\s*=", re.IGNORECASE)


def _is_inert(url: str) -> bool:
    """True only for an `INERT_URLS` entry: same scheme, the same host exactly, a path inside the prefix."""
    try:
        parts = urlsplit(url.rstrip(".,;:!?"))
    except ValueError:
        return False
    if parts.query or parts.fragment:
        return False
    for scheme, netloc, prefix in INERT_URLS:
        if parts.scheme.lower() != scheme or parts.netloc.lower() != netloc.lower():
            continue
        if prefix == "":
            if parts.path in ("", "/"):
                return True
        elif parts.path == prefix or parts.path.startswith(prefix + "/"):
            return True
    return False


def _scan_urls(name: str, text: str) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    for match in _SCHEME_URL.finditer(text):
        url = match.group(0)
        if url not in seen and not _is_inert(url):
            seen.add(url)
            problems.append(f"{name}: names the external URL {url[:80]!r}")
    for match in _PROTOCOL_RELATIVE.finditer(text):
        url = match.group(0)
        if url not in seen:
            seen.add(url)
            problems.append(f"{name}: names the protocol-relative URL {url[:80]!r}")
    return problems


class _HtmlAudit(HTMLParser):
    def __init__(self, name: str) -> None:
        super().__init__(convert_charrefs=True)
        self.name = name
        self.problems: list[str] = []
        self.references: list[str] = []

    def _flag(self, message: str) -> None:
        self.problems.append(f"{self.name}: {message}")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        names = {k.lower(): (v or "") for k, v in attrs}
        if tag in _FORBIDDEN_TAGS:
            self._flag(f"<{tag}> is not allowed")
        if tag == "style":
            self._flag("inline <style> block (blocked by the CSP)")
        if tag == "script":
            if "src" not in names:
                self._flag("inline <script> (blocked by the CSP)")
            elif names.get("type", "").lower() not in ("module", "", "text/javascript"):
                self._flag(f"<script type={names['type']!r}> is not a script of this bundle")
        if tag == "meta" and "http-equiv" in names:
            self._flag(f"meta http-equiv={names['http-equiv']!r}")
        if tag == "link":
            rel = names.get("rel", "").lower().split()
            if {"preconnect", "dns-prefetch", "prefetch", "prerender", "preload", "manifest"} & set(rel):
                self._flag(f"<link rel={names['rel']!r}> contacts an origin or registers a manifest")
        for key, value in names.items():
            if key == "style":
                self._flag("inline style= attribute (blocked by the CSP)")
            if key.startswith("on"):
                self._flag(f"inline event handler {key}= (blocked by the CSP)")
            if key in _URL_ATTRS and value != "":
                if key == "srcset":
                    values = [part.strip().split()[0] for part in value.split(",") if part.strip()]
                else:
                    values = [value]
                for item in values:
                    cleaned = re.sub(r"[\t\n\r]", "", item)
                    if _NOT_LOCAL.match(cleaned.lstrip()):
                        self._flag(f"{key}={item[:60]!r} is not a path of this origin")
                    else:
                        self.references.append(cleaned.strip())


def _audit_js(name: str, text: str) -> list[str]:
    problems = _scan_urls(name, text)
    for match in _DATA_OR_BLOB_URL.finditer(text):
        before = text[max(0, match.start() - 1) : match.start()]
        if before in ("'", '"', "`", "(", " ", "=", ":", ","):
            problems.append(f"{name}: names the data or blob URL {match.group(0)[:30]!r}")
            break
    if _EVAL.search(text):
        problems.append(f"{name}: uses eval( or new Function( (blocked by the CSP)")
    found = sorted({m.group(0).strip() for m in _JS_FORBIDDEN.finditer(text)})
    if found:
        problems.append(f"{name}: uses {', '.join(found)} (the console has no worker, socket or beacon)")
    if _SERVICE_WORKER_NAME.search(name):
        problems.append(f"{name}: is a service worker")
    return problems


def _audit_css(name: str, text: str) -> list[str]:
    problems = _scan_urls(name, text)
    if _CSS_IMPORT.search(text):
        problems.append(f"{name}: @import")
    for match in _CSS_URL.finditer(text):
        target = match.group(2).strip()
        if _NOT_LOCAL.match(target) or target.lower().startswith(("data:", "blob:")):
            problems.append(f"{name}: url({target[:60]!r}) is absolute or inline")
    return problems


def _audit_svg(name: str, text: str) -> list[str]:
    problems = _scan_urls(name, text)
    if re.search(r"<\s*script\b", text, re.IGNORECASE):
        problems.append(f"{name}: <script> in an SVG")
    if re.search(r"<\s*foreignObject\b", text, re.IGNORECASE):
        problems.append(f"{name}: <foreignObject> in an SVG")
    if _EVENT_ATTR.search(text):
        problems.append(f"{name}: an on*= event handler in an SVG")
    for block in re.findall(r"<\s*style\b[^>]*>(.*?)<\s*/\s*style\s*>", text, re.IGNORECASE | re.DOTALL):
        problems.extend(_audit_css(f"{name} <style>", block))
    for match in re.finditer(r"(?:href|src)\s*=\s*[\"']([^\"']*)[\"']", text, re.IGNORECASE):
        if _NOT_LOCAL.match(re.sub(r"[\t\n\r]", "", match.group(1)).lstrip()):
            problems.append(f"{name}: references {match.group(1)[:60]!r}")
    return problems


def validate_dist(dist: Path) -> list[str]:
    """Every reason `dist` is not an acceptable console bundle (empty: acceptable)."""
    if not dist.is_dir():
        return [f"{dist.name}: no such directory (run the build)"]
    index = dist / "index.html"
    if not index.is_file():
        return ["index.html is missing"]
    problems: list[str] = []
    files = sorted(p for p in dist.rglob("*") if p.is_file() or p.is_symlink())
    for path in files:
        rel = path.relative_to(dist).as_posix()
        suffix = path.suffix.lower()
        if path.is_symlink():
            problems.append(f"{rel}: a symbolic link (the bundle is plain files)")
            continue
        if suffix not in CODE_SUFFIXES | PASSIVE_SUFFIXES:
            problems.append(
                f"{rel}: the file type {suffix or '(none)'!r} is not allowed in the bundle "
                "(no manifest, JSON, wasm, source map or font: the console registers none)"
            )
            continue
        if suffix in PASSIVE_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            problems.append(f"{rel}: cannot be read as text ({type(exc).__name__})")
            continue
        if suffix == ".html":
            audit = _HtmlAudit(rel)
            audit.feed(text)
            audit.close()
            problems.extend(audit.problems)
            problems.extend(_scan_urls(rel, text))
            for ref in audit.references:
                target = ref.split("#", 1)[0].split("?", 1)[0].lstrip("/")
                if target and not (dist / target).resolve().is_relative_to(dist.resolve()):
                    problems.append(f"{rel}: {ref!r} leaves the bundle")
                elif target and not (dist / target).is_file():
                    problems.append(f"{rel}: {ref!r} is not in the bundle")
        elif suffix in (".js", ".mjs"):
            problems.extend(_audit_js(rel, text))
        elif suffix == ".css":
            problems.extend(_audit_css(rel, text))
        else:
            problems.extend(_audit_svg(rel, text))
    return problems
