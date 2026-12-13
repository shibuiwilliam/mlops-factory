import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import {
  DIGEST_A,
  DIGEST_B,
  DIGEST_C,
  candidateItem,
  candidates,
  measured,
  notMeasured,
  readRoutes,
  refused,
} from "../testFixtures";

function open(over = {}, path = "/models") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}

describe("Candidates", () => {
  it("lists digest, case, registry version, Model Card, explanation and inference backend", async () => {
    open();
    await screen.findByRole("table", { name: "Candidates" });
    const rowEl = document.querySelector(`tr[data-integrity='verified']`) as HTMLElement;
    expect(rowEl.querySelector("code")?.getAttribute("title")).toBe(DIGEST_A);
    expect(rowEl.textContent).toContain("anomaly_demo");
    expect(rowEl.textContent).toContain("isolation-forest");
    expect(rowEl.querySelector("[data-metric='registry_version']")?.textContent).toContain("3");
    expect(rowEl.querySelector("[data-metric='model_card'] code")?.getAttribute("title")).toBe(DIGEST_B);
    expect(rowEl.querySelector("[data-metric='explanation_status']")?.textContent).toContain("faithful");
    expect(rowEl.querySelector("[data-metric='inference_backend']")?.textContent).toContain("legacy");
    expect(rowEl.textContent).toContain("frozen before backends were recorded");
  });

  it("a candidate with no backend, Model Card or explanation says not measured with the reason", async () => {
    open({
      "GET /api/candidates": () =>
        json(
          200,
          candidates([
            candidateItem({
              inference_backend: notMeasured("inference_backend", "not_recorded", "backend"),
              model_card: notMeasured("model_card", "unavailable", "digest"),
              explanation: notMeasured("explanation_status", "not_recorded", "status"),
              registry_version: notMeasured("registry_version", "not_recorded", "version"),
            }),
          ]),
        ),
    });
    await screen.findByRole("table", { name: "Candidates" });
    for (const metric of ["inference_backend", "model_card", "explanation_status", "registry_version"]) {
      const m = document.querySelector(`[data-metric='${metric}']`);
      expect(m?.getAttribute("data-state")).toBe("not_measured");
      expect(m?.textContent).toContain("not measured");
      expect(m?.querySelector(".measure-value")).toBeNull();
    }
  });

  it("a candidate whose bytes do not match its digest is shown refused, with refused values", async () => {
    open({
      "GET /api/candidates": () =>
        json(
          200,
          candidates([
            candidateItem({
              candidate: DIGEST_C,
              integrity: "digest_mismatch",
              case: null,
              model_id: null,
              schema_version: null,
              created_at: null,
              registry_model: refused("registry_model", "integrity_mismatch", "model_name"),
            }),
          ]),
        ),
    });
    await screen.findByRole("table", { name: "Candidates" });
    const rowEl = document.querySelector("tr[data-integrity='digest_mismatch']") as HTMLElement;
    expect(rowEl.textContent).toContain("refused: the stored bytes do not match the digest");
    expect(rowEl.textContent).toContain("case: not provided");
    expect(rowEl.querySelector("[data-metric='registry_model']")?.getAttribute("data-state")).toBe("refused");
  });

  it("shows the truncation notice and the scanned count when the scan was cut short", async () => {
    open({
      "GET /api/candidates": () =>
        json(200, candidates([candidateItem()], { truncated: true, truncation_note: "scan limit reached", scanned: measured("scanned", 200) })),
    });
    const notice = await screen.findByRole("note");
    expect(notice.getAttribute("data-truncated")).toBe("true");
    expect(notice.textContent).toContain("Truncated");
    expect(notice.textContent).toContain("scan limit reached");
    expect(screen.getByText(/Candidate files scanned/).textContent).toContain("200");
  });

  it("no truncation notice when the scan was complete", async () => {
    open();
    await screen.findByRole("table", { name: "Candidates" });
    expect(document.querySelector("[data-truncated]")).toBeNull();
  });

  it("an empty page says so in words, not an empty table", async () => {
    open({ "GET /api/candidates": () => json(200, candidates([])) });
    await screen.findByText("No candidates on this page.");
    expect(document.querySelector("table.rows")).toBeNull();
  });

  it("pages through the list with limit and offset (never above 100)", async () => {
    const calls = open({
      "GET /api/candidates": () => json(200, candidates([candidateItem()], { total: measured("total", 120), limit: 50 })),
    });
    await screen.findByRole("table", { name: "Candidates" });
    expect(calls.find((c) => c.url.startsWith("/api/candidates"))?.url).toBe("/api/candidates?limit=50&offset=0");
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/candidates?limit=50&offset=50");
    });
    fireEvent.change(await screen.findByLabelText(/Rows per page/), { target: { value: "100" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/candidates?limit=100&offset=0");
    });
    expect(calls.every((c) => !/limit=(\d{3,})/.test(c.url) || c.url.includes("limit=100&"))).toBe(true);
  });

  it("an address asking for limit=500 is not sent; the page says why", async () => {
    const calls = open({}, "/models?limit=500");
    await screen.findByRole("table", { name: "Candidates" });
    expect(document.querySelector("[data-invalid-page]")?.textContent).toContain("limit must be a whole number from 1 to 100");
    expect(calls.some((c) => c.url.includes("limit=500"))).toBe(false);
  });

  it("a 422 from the console is shown as a refused request, with its reasons", async () => {
    open({
      "GET /api/candidates": () => json(422, { error: "invalid_query", reasons: ["limit"] }),
    });
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("invalid");
    expect(alert.textContent).toContain("HTTP 422");
    expect(alert.textContent).toContain("limit");
    expect(document.querySelector("table.rows")).toBeNull();
  });

  it("filters by case in the request and in the address", async () => {
    const calls = open();
    await screen.findByRole("table", { name: "Candidates" });
    fireEvent.change(screen.getByLabelText("Case"), { target: { value: "fraud_demo" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/candidates?limit=50&offset=0&case=fraud_demo");
    });
  });

  it("the digest is a link that opens the candidate page", async () => {
    open();
    await screen.findByRole("table", { name: "Candidates" });
    fireEvent.click(document.querySelector("table.rows a[data-resource-kind='candidate']") as HTMLElement);
    await screen.findByRole("heading", { name: "Candidate" });
    await screen.findByText(/verified: the stored bytes match the digest/);
  });

  it.each([
    [503, "unavailable"],
    [500, "server"],
    [403, "forbidden"],
    [408, "timeout"],
  ])("HTTP %i is named (%s) and no list is shown", async (status, kind) => {
    open({ "GET /api/candidates": () => json(status, { error: "some_code", reasons: [] }) });
    await waitFor(() => {
      expect(document.querySelector(`[role='alert'][data-kind='${kind}']`)).not.toBeNull();
    });
    expect(document.querySelector("table.rows")).toBeNull();
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const never = () => new Promise<Response>(() => undefined);
const states: readonly ScreenState[] = [
  {
    name: "a candidate listed",
    routes: fx.readRoutes(),
    ready: ["tr[data-integrity='verified']"],
    expected: [
      "views.candidates.title",
      "views.candidates.case",
      "views.candidates.all_cases",
      "views.candidates.scanned",
      "views.candidates.caption",
      "views.candidates.col_candidate",
      "views.candidates.col_case_and_model",
      "views.candidates.col_registry",
      "views.candidates.col_backend",
      "views.candidates.col_model_card",
      "views.candidates.col_explanation",
      "views.candidates.col_integrity",
      "views.candidates.cell_case",
      "views.candidates.cell_model",
      "views.candidates.cell_schema",
      "views.candidates.pager",
    ],
  },
  {
    name: "the scan was cut short",
    routes: fx.readRoutes({
      "GET /api/candidates": () =>
        json(200, fx.candidates([fx.candidateItem()], { truncated: true, truncation_note: "scan limit reached" })),
    }),
    ready: ["[data-truncated='true']"],
    expected: ["views.candidates.truncated"],
  },
  {
    name: "an empty page",
    routes: fx.readRoutes({ "GET /api/candidates": () => json(200, fx.candidates([])) }),
    ready: ["[data-empty='true']"],
    expected: ["views.candidates.none"],
  },
  {
    name: "nothing has answered yet",
    routes: fx.readRoutes({ "GET /api/candidates": never }),
    ready: ["[role='status']"],
    expected: ["views.candidates.loading"],
  },
];

fx.describeScreenTexts({
  view: "Candidates",
  sources: ["src/views/Candidates.tsx"],
  prefix: "views.candidates.",
  path: "/models",
  states,
});
