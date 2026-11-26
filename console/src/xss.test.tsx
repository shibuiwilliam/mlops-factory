import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ME, createApiClient, json, renderApp, scriptedFetch } from "./testing";
import {
  DIGEST_A,
  budget,
  candidate,
  candidateItem,
  candidates,
  cases,
  dashboardRows,
  jobs,
  killSwitch,
  measured,
  notMeasured,
  overview,
  readRoutes,
  releases,
  row,
  rowsPage,
  type Routes,
} from "./testFixtures";

const IMG = "<img src=x onerror=window.pwned=1>";
const SCRIPT = "<script>window.pwned=1</script>";
const JS = "javascript:window.pwned=1";
const ATTR = '" onmouseover="window.pwned=1';
const SVG = "<svg onload=window.pwned=1>";

function hostileRow(id: string) {
  return row(id, {
    dimensions: { [IMG]: JS, case: SCRIPT, scope: ATTR },
    values: [
      measured(`${SVG}_metric`, IMG, JS, { note: JS }),
      notMeasured(SCRIPT, "unknown", ATTR),
    ],
  });
}
const SOURCES = [
  { id: IMG, kind: "file", table: SCRIPT, path: JS, digest: ATTR, where: { [SVG]: IMG }, present: true, note: JS },
] as const;

function hostileRoutes(): Routes {
  const hostileMeasure = measured("kill_switch", IMG, JS, { note: SCRIPT });
  return readRoutes({
    "GET /api/me": () => json(200, { ...ME, actor_id: IMG }),
    "GET /api/overview": () =>
      json(200, { ...overview({ running: [hostileRow("row-000000000001")], jobs: [hostileRow("row-000000000002")], requests: [hostileRow("row-000000000003")] }), sources: SOURCES }),
    "GET /api/cases": () => json(200, { ...cases({ truncated: true, truncation_note: IMG }), sources: SOURCES }),
    "GET /api/candidates": () =>
      json(
        200,
        candidates([candidateItem({ model_id: IMG, schema_version: SCRIPT, created_at: JS, registry_model: measured("registry_model", SVG, "model_name") })], {
          truncated: true,
          truncation_note: ATTR,
          sources: SOURCES,
        }),
      ),
    [`GET /api/candidates/${DIGEST_A}`]: () =>
      json(200, { ...candidate(candidateItem({ model_id: IMG, schema_version: SCRIPT, created_at: JS })), sources: SOURCES }),
    "GET /api/releases": () => json(200, { ...releases({ items: [hostileRow("row-000000000004")], routes: [hostileRow("row-000000000005")] }), sources: SOURCES }),
    "GET /api/releases/permits": () => json(200, { ...rowsPage([hostileRow("row-000000000006")]), sources: SOURCES }),
    "GET /api/inference": () => json(200, dashboardRows([hostileRow("row-000000000007")])),
    "GET /api/drift": () => json(200, dashboardRows([hostileRow("row-000000000008")])),
    "GET /api/feedback": () => json(200, dashboardRows([hostileRow("row-000000000009")])),
    "GET /api/review-queue": () => json(200, dashboardRows([hostileRow("row-00000000000a")])),
    "GET /api/ledger/jobs": () => json(200, jobs([hostileRow("row-00000000000b")])),
    "GET /api/ledger/budget": () => json(200, budget({ items: [hostileRow("row-00000000000c")] })),
    "GET /api/kill-switch": () => json(200, { ...killSwitch("set"), set_by: hostileMeasure, since: measured("since", JS, "time") }),
  });
}

/** Nothing the API said became markup: no element, handler, link target or style came from it. */
function assertInert(path: string) {
  const w = window as unknown as { pwned?: number };
  expect(w.pwned, path).toBeUndefined();
  for (const tag of ["img", "script", "iframe", "object", "embed", "form", "style", "link", "base"]) {
    expect(document.body.querySelector(tag), `${path}: <${tag}>`).toBeNull();
  }
  // Y16/Y17: the one place an `<svg>` may be is the picture of a chart, drawn by the chart frame (the console's own
  // component, from numbers and escaped text); an `<svg>` anywhere else would be markup that came from somewhere else
  for (const svg of document.body.querySelectorAll("svg")) {
    const own = svg.closest("figure.chart[data-chart]") !== null && svg.classList.contains("chart-svg");
    expect(own, `${path}: an <svg> that is not the picture of a chart`).toBe(true);
  }
  for (const el of document.body.querySelectorAll("*")) {
    for (const attr of el.getAttributeNames()) {
      expect(attr.startsWith("on"), `${path}: ${attr}`).toBe(false);
      expect(attr, `${path}: style attribute`).not.toBe("style");
      expect(["src", "srcdoc", "srcset", "action", "formaction", "poster"], `${path}: ${attr}`).not.toContain(attr);
    }
    const href = el.getAttribute("href");
    if (href !== null) {
      expect(href.startsWith("javascript:")).toBe(false);
      for (const hostile of [IMG, SCRIPT, JS, ATTR, SVG]) expect(href, `${path}: a hostile string in an address`).not.toContain(hostile);
      if (el.closest("nav") === null) {
        // a link outside the navigation is a resource link (Y18): an address of this console built from an id that has the shape
        // of one (an id that has not is text); it is never an address the API wrote
        expect(
          el.hasAttribute("data-resource-kind") || el.hasAttribute("data-list-link") || el.classList.contains("chart-link"),
          `${path}: a link that is not a resource link`,
        ).toBe(true);
        expect(href, `${path}: not an address of this console`).toMatch(/^\/[a-z]/);
        expect(href.includes("//") || href.includes(":") && !href.startsWith("/models/sha256:"), `${path}: ${href}`).toBe(false);
      }
    }
  }
}

const PAGES: [string, string][] = [
  ["/", IMG],
  ["/cases", IMG],
  ["/models", IMG],
  [`/models/${DIGEST_A}`, IMG],
  ["/release", IMG],
  ["/inference", IMG],
  ["/monitoring", IMG],
  ["/ledger", IMG],
];

describe("every string the API sends is rendered as text", () => {
  it.each(PAGES)("%s: markup, script, javascript: and attribute breakouts stay text", async (path, needle) => {
    const { fetch } = scriptedFetch(hostileRoutes());
    renderApp(createApiClient(fetch), path);
    await waitFor(() => {
      expect(document.body.textContent).toContain(needle);
    });
    // wait for the lists of the page to settle (every request answered)
    await waitFor(() => {
      expect(screen.queryByText(/^Loading/)).toBeNull();
    });
    assertInert(path);
  });

  it("the kill switch banner shows a hostile actor name as text", async () => {
    const { fetch } = scriptedFetch(hostileRoutes());
    renderApp(createApiClient(fetch), "/cases");
    const banner = await screen.findByRole("status", { name: "Kill switch" });
    await waitFor(() => {
      expect(banner.textContent).toContain("Kill switch is SET.");
    });
    expect(banner.textContent).toContain(IMG);
    expect(banner.textContent).toContain(JS);
    assertInert("banner");
  });

  it("each hostile literal appears as text where it was put, and nowhere as an element", async () => {
    const { fetch } = scriptedFetch(hostileRoutes());
    renderApp(createApiClient(fetch), "/ledger");
    await screen.findByRole("table", { name: "Jobs" });
    const text = document.body.textContent;
    for (const hostile of [IMG, SCRIPT, JS, ATTR, SVG]) expect(text, hostile).toContain(hostile);
    assertInert("/ledger");
  });

  it("a copied digest control and titles never use the API string as a link or handler", async () => {
    const { fetch } = scriptedFetch(hostileRoutes());
    renderApp(createApiClient(fetch), "/models");
    await screen.findByRole("table", { name: "Candidates" });
    for (const button of document.querySelectorAll("button")) {
      expect(button.getAttribute("type")).toBe("button");
    }
    assertInert("/models");
  });

  it("the failure to read who operations run as shows a hostile reason as text", async () => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(503, { error: "x_y", reasons: [IMG, JS] }) }));
    renderApp(createApiClient(fetch), "/operations");
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain(IMG);
    expect(alert.textContent).toContain(JS);
    assertInert("error");
  });
});
