import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { watch } from "./helpers";
import { chartProblems, chipProblems, colourProblems, formatProblems } from "./m9checks";

/**
 * The checks of `m9.spec.ts` on pages that are broken ON PURPOSE (and on a good page each, as the control). A check
 * that cannot fail proves nothing: here each one is shown to fail on the fault it is meant to find and to pass on the
 * page without it. The pages are written by the test into a blank page; nothing leaves the machine (every request is
 * aborted before it is sent, and the one name used for an "external" request cannot resolve: `.invalid`).
 */

async function blank(page: Page, html: string): Promise<void> {
  await page.route("**/*", (route) => route.abort());
  await page.goto("about:blank");
  await page.setContent(html);
}

test("the light-theme check fails on a black page, a black panel and a dark colour scheme, and passes on a light page", async ({ page }) => {
  await blank(page, `<body style="margin:0;background:#f6f7f9;color:#1b1f24"><nav style="background:#eef1f5">n</nav><main style="background:#f6f7f9"><table><thead><tr><th style="background:#e9edf2">h</th></tr></thead></table><section class="killswitch killswitch-clear" style="background:#1b5e20;color:#fff">status band</section></main></body>`);
  expect(await colourProblems(page, "light control")).toEqual([]);

  await blank(page, `<body style="margin:0;background:#000;color:#fff"><main>x</main></body>`);
  const blackPage = await colourProblems(page, "black page");
  expect(blackPage.some((p) => p.includes("black background"))).toBe(true);
  expect(blackPage.some((p) => p.includes("not a light surface"))).toBe(true);

  await blank(page, `<body style="margin:0;background:#f6f7f9"><main style="background:#fff"><div class="chart" style="background:#101418">panel</div><table style="background:#2b2f36"></table></main></body>`);
  const darkPanel = await colourProblems(page, "dark panel");
  expect(darkPanel.some((p) => p.includes("not a light surface: table"))).toBe(true);
  expect(darkPanel.some((p) => p.includes("not a light surface: div.chart"))).toBe(true);

  await blank(page, `<html style="color-scheme: dark"><body style="margin:0"><main>x</main></body></html>`);
  expect((await colourProblems(page, "dark scheme")).some((p) => p.includes("dark colour scheme"))).toBe(true);

  // a dark surface that is not one of the listed ones (a div, a pre, a button, an input), a dark gradient and a black
  // translucent overlay each fail; a light translucent overlay, a faint dark shade and a light gradient do not
  const bodyOf = (inner: string): string => `<body style="margin:0;background:#f6f7f9"><main style="background:#fff">${inner}</main></body>`;
  await blank(page, bodyOf(`<div style="background:#444;color:#fff">dark div</div>`));
  expect((await colourProblems(page, "div")).some((p) => p.includes("not a light surface: div"))).toBe(true);
  await blank(page, bodyOf(`<pre style="background:#1e1e1e;color:#ddd">code</pre><button style="background:#222;color:#fff">b</button><input style="background:#333">`));
  const tags = await colourProblems(page, "tags");
  for (const tag of ["pre", "button", "input"]) expect(tags.some((p) => p.includes(`not a light surface: ${tag}`)), tag).toBe(true);
  await blank(page, bodyOf(`<section style="background-image:linear-gradient(#000,#333)">gradient</section>`));
  expect((await colourProblems(page, "gradient")).some((p) => p.includes("dark gradient: section"))).toBe(true);
  await blank(page, bodyOf(`<div style="position:fixed;inset:0;background:rgba(0,0,0,0.6)">overlay</div>`));
  const overlay = await colourProblems(page, "overlay");
  expect(overlay.some((p) => p.includes("black background: div"))).toBe(true);
  expect(overlay.some((p) => p.includes("not a light surface: div"))).toBe(true);
  await blank(page, bodyOf(`<div style="position:fixed;inset:0;background:rgba(255,255,255,0.6)">light overlay</div><div style="background:rgba(0,0,0,0.2)">faint shade</div><section style="background-image:linear-gradient(#fff,#eee)">light gradient</section><svg width="20" height="20"><rect width="20" height="20" fill="#000"></rect></svg>`));
  expect(await colourProblems(page, "allowed")).toEqual([]);

  // a status band is allowed to be strong, but not black
  await blank(page, `<body style="margin:0;background:#fff"><section class="killswitch" style="background:#000;color:#fff">band</section></body>`);
  expect((await colourProblems(page, "black band")).some((p) => p.includes("black background"))).toBe(true);
});

test("the format check fails on a long decimal, an ISO time and a date without its time and zone, and passes on the console's own forms", () => {
  const good = "p 0.612 and 3 and 12.5 and <0.001 and 2026-11-26 19:45:29 (JST) and 2026-11-26 10:45:29 (UTC+09:00) and sha256:0123456789abcdef and v1.2.3";
  expect(formatProblems(good, "good")).toEqual([]);
  expect(formatProblems("score 0.6123456 here", "decimal")).toEqual(["decimal: long decimal 0.6123456"]);
  expect(formatProblems("at 2026-11-26T10:45:29Z end", "iso")).toEqual(["iso: ISO time 2026-11-26T10:45:29Z"]);
  expect(formatProblems("at 2026-11-26 10:45:29 end", "no zone")).toHaveLength(1);
  expect(formatProblems("on 2026-11-26 end", "date only")).toHaveLength(1);
  expect(formatProblems("at 2026-11-26 10:45:29 () end", "empty zone")).toHaveLength(1);
  expect(formatProblems("1234.5678 and 0.0004321", "two")).toHaveLength(2);
  // a decimal that ends a sentence, sits in brackets or before a comma is still a long decimal; a version is not one
  expect(formatProblems("best 0.6123456.", "sentence")).toEqual(["sentence: long decimal 0.6123456"]);
  expect(formatProblems("(0.6123456)", "brackets")).toEqual(["brackets: long decimal 0.6123456"]);
  expect(formatProblems("0.6123456, then", "comma")).toEqual(["comma: long decimal 0.6123456"]);
  expect(formatProblems("a 0.6123456.\nnext line", "line end")).toEqual(["line end: long decimal 0.6123456"]);
  for (const version of ["1.2.3", "1.2345.6", "v1.2.3.4", "see 3.12.9 and 1.2.", "0.61"]) expect(formatProblems(version, version), version).toEqual([]);
});

const CHIP_PAGE = (script: string): string => `<main><h2>Overview <button id="chip" type="button" aria-expanded="false" aria-label="Explain: Overview">i</button><span id="slot"></span></h2><script>${script}</script></main>`;
/** A chip that works: a real button (Enter and Space click it), a note it points at, Escape closes it and returns the focus. */
const GOOD_CHIP = `
const chip = document.getElementById("chip"); const slot = document.getElementById("slot");
const close = () => { chip.setAttribute("aria-expanded", "false"); chip.removeAttribute("aria-describedby"); slot.innerHTML = ""; };
chip.addEventListener("click", () => { if (chip.getAttribute("aria-expanded") === "true") return close(); chip.setAttribute("aria-expanded", "true"); chip.setAttribute("aria-describedby", "note"); slot.innerHTML = '<span id="note" role="note">意味 a note</span>'; });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { close(); chip.focus(); } });`;

test("the chip check fails on a chip that opens on hover, ignores the keyboard, does not close on Escape or names no note, and passes on a working one", async ({ page }) => {
  const chip = page.locator("#chip");
  await blank(page, CHIP_PAGE(GOOD_CHIP));
  expect(await chipProblems(page, chip, "working chip")).toEqual([]);

  const hoverOnly = `const chip = document.getElementById("chip"); chip.addEventListener("mouseenter", () => chip.setAttribute("aria-expanded", "true")); chip.addEventListener("mouseleave", () => chip.setAttribute("aria-expanded", "false"));`;
  await blank(page, CHIP_PAGE(hoverOnly));
  const hover = await chipProblems(page, chip, "hover chip");
  expect(hover.some((p) => p.includes("hover alone opened"))).toBe(true);

  await blank(page, CHIP_PAGE(`/* a chip that does nothing */`));
  const dead = await chipProblems(page, chip, "dead chip");
  expect(dead.some((p) => p.includes("Enter did not open"))).toBe(true);
  expect(dead.some((p) => p.includes("Space did not open"))).toBe(true);

  await blank(page, CHIP_PAGE(GOOD_CHIP.replace('e.key === "Escape"', 'e.key === "Never"')));
  expect((await chipProblems(page, chip, "no-escape chip")).some((p) => p.includes("Escape did not close"))).toBe(true);

  await blank(page, CHIP_PAGE(GOOD_CHIP.replace('"aria-describedby", "note"', '"aria-describedby", "nowhere"')));
  expect((await chipProblems(page, chip, "unnamed note")).some((p) => p.includes("aria-describedby names no note"))).toBe(true);
});

const SHAPES = `<rect x="0" y="0" width="40" height="20"></rect><circle cx="60" cy="10" r="5"></circle>`;
const CHART_PAGE = (figure: string): string => `<main>${figure}</main>`;
const GOOD_CHART = `<figure id="c" data-chart="demo" data-view="chart"><button type="button" id="t">Show as table</button><div id="v"><svg role="img" width="300" height="80" viewBox="0 0 300 80"><title>t</title><desc>d</desc>${SHAPES}</svg></div></figure>
<script>
const c = document.getElementById("c"); const v = document.getElementById("v"); const t = document.getElementById("t");
const svg = v.innerHTML;
t.addEventListener("click", () => { if (c.getAttribute("data-view") === "chart") { c.setAttribute("data-view", "table"); v.innerHTML = '<div data-chart-table="true"><table><tbody><tr><th>a</th><td>1</td></tr></tbody></table></div>'; t.textContent = "Show as chart"; } else { c.setAttribute("data-view", "chart"); v.innerHTML = svg; t.textContent = "Show as table"; } });
</script>`;

test("the chart check fails on a picture with no table switch, no title, no shapes, an empty table or no way back, and passes on a working chart", async ({ page }) => {
  const chart = page.locator("#c");
  await blank(page, CHART_PAGE(GOOD_CHART));
  expect(await chartProblems(chart, "working chart")).toEqual([]);

  await blank(page, CHART_PAGE(`<figure id="c" data-chart="demo"><svg role="img" width="300" height="80"><title>t</title><desc>d</desc>${SHAPES}</svg></figure>`));
  expect(await chartProblems(chart, "no switch")).toEqual(['no switch: no "Show as table" switch']);

  await blank(page, CHART_PAGE(GOOD_CHART.replace("<title>t</title>", "").replace("<desc>d</desc>", "")));
  const untitled = await chartProblems(chart, "untitled");
  expect(untitled.some((p) => p.includes("no <title>"))).toBe(true);
  expect(untitled.some((p) => p.includes("no <desc>"))).toBe(true);

  await blank(page, CHART_PAGE(GOOD_CHART.replace(SHAPES, "")));
  expect((await chartProblems(chart, "empty picture")).some((p) => p.includes("draws no shapes"))).toBe(true);

  await blank(page, CHART_PAGE(GOOD_CHART.replace("<tr><th>a</th><td>1</td></tr>", "")));
  expect((await chartProblems(chart, "empty table")).some((p) => p.includes("the table has no rows"))).toBe(true);

  await blank(page, CHART_PAGE(GOOD_CHART.replace('t.textContent = "Show as chart";', 't.textContent = "Show as table";')));
  expect((await chartProblems(chart, "no way back")).some((p) => p.includes("no way back to the picture"))).toBe(true);
});

test("the browser watch records a request to another origin, a console error, a script error and a dialog, and nothing on a quiet page", async ({ page }) => {
  const seen = await watch(page);
  await blank(page, `<main><p>quiet</p></main>`);
  await page.waitForTimeout(200);
  expect([seen.external, seen.consoleErrors, seen.pageErrors, seen.dialogs]).toEqual([[], [], [], []]);

  await page.setContent(`<img src="http://example.invalid/x.png">`);
  await expect.poll(() => seen.external.length).toBeGreaterThan(0);
  expect(seen.external[0]).toBe("http://example.invalid/x.png");

  await page.evaluate(() => {
    console.error("a console error");
    setTimeout(() => {
      throw new Error("a script error");
    }, 0);
    window.alert("a dialog");
  });
  await expect.poll(() => seen.pageErrors.length).toBeGreaterThan(0);
  expect(seen.consoleErrors).toContain("a console error");
  expect(seen.dialogs).toEqual(["a dialog"]);
});
