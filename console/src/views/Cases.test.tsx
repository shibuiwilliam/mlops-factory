import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { DIGEST_A, cases, readRoutes } from "../testFixtures";

function open(over = {}) {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), "/cases");
  return calls;
}
const article = (name: string) => document.querySelector(`[data-case='${name}']`) as HTMLElement;

describe("Cases", () => {
  it("shows the six cases with contract versions, models and the current candidate", async () => {
    open();
    await screen.findByRole("heading", { name: "anomaly_demo" });
    expect([...document.querySelectorAll("article")].map((a) => a.getAttribute("data-case"))).toEqual([
      "anomaly_demo",
      "fraud_demo",
      "forecast_demo",
      "recommendation_demo",
      "vision_demo",
      "nlp_demo",
    ]);
    const anomaly = article("anomaly_demo");
    expect(anomaly.textContent).toContain("anomaly_demo-baseline");
    expect(anomaly.textContent).toContain("anomaly_demo-linear");
    expect(anomaly.textContent).toContain("factory.data/v1");
    expect(anomaly.querySelector("[data-metric='current_candidate'] code")?.getAttribute("title")).toBe(DIGEST_A);
    expect(anomaly.textContent).toContain("Route generation");
  });

  it("a case without a current candidate says not measured with the reason (never blank or 0)", async () => {
    open();
    await screen.findByRole("heading", { name: "fraud_demo" });
    const current = article("fraud_demo").querySelector("[data-metric='current_candidate']");
    expect(current?.getAttribute("data-state")).toBe("not_measured");
    expect(current?.textContent).toContain("not recorded");
    const count = article("fraud_demo").querySelector("[data-metric='candidate_count']");
    expect(count?.getAttribute("data-state")).toBe("measured"); // a real zero is a measured zero
    expect(count?.querySelector(".measure-value")?.textContent).toBe("0");
  });

  it("a refused contract digest is shown as refused", async () => {
    open();
    await screen.findByRole("heading", { name: "anomaly_demo" });
    const refusedDigest = article("anomaly_demo").querySelector("[data-metric='contract_digest'][data-state='refused']");
    expect(refusedDigest?.textContent).toContain("refused");
    expect(refusedDigest?.textContent).toContain("unreadable");
  });

  it("shows the truncation notice when the scan was cut short", async () => {
    open({ "GET /api/cases": () => json(200, cases({ truncated: true, truncation_note: "scan limit reached" })) });
    const notice = await screen.findByRole("note");
    expect(notice.getAttribute("data-truncated")).toBe("true");
    expect(notice.textContent).toContain("Truncated");
    expect(notice.textContent).toContain("scan limit reached");
  });

  it("shows no truncation notice when nothing was cut", async () => {
    open();
    await screen.findByRole("heading", { name: "anomaly_demo" });
    expect(document.querySelector("[data-truncated]")).toBeNull();
  });

  it("the current candidate is a link that opens the candidate page", async () => {
    open();
    await screen.findByRole("heading", { name: "anomaly_demo" });
    fireEvent.click(article("anomaly_demo").querySelector("[data-metric='current_candidate'] a[data-resource-kind='candidate']") as HTMLElement);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Candidate" })).toBeTruthy();
    });
  });

  it("names a 503 and shows no case", async () => {
    open({ "GET /api/cases": () => json(503, { error: "dashboard_unavailable", reasons: [] }) });
    await screen.findByText(/dashboard_unavailable/);
    expect(document.querySelector("article")).toBeNull();
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const never = () => new Promise<Response>(() => undefined);
const states: readonly ScreenState[] = [
  {
    name: "the six cases",
    routes: fx.readRoutes(),
    ready: ["[data-case='anomaly_demo']", "[data-not-charted='Cases']"],
    expected: ["views.cases.title", "views.cases.scanned"],
  },
  {
    name: "the scan was cut short",
    routes: fx.readRoutes({
      "GET /api/cases": () => json(200, fx.cases({ truncated: true, truncation_note: "scan limit reached" })),
    }),
    ready: ["[data-truncated='true']"],
    expected: ["views.cases.truncated"],
  },
  {
    name: "no case listed",
    routes: fx.readRoutes({ "GET /api/cases": () => json(200, fx.cases({ items: [] })) }),
    ready: ["[data-empty='true']"],
    expected: ["views.cases.none"],
  },
  {
    name: "nothing has answered yet",
    routes: fx.readRoutes({ "GET /api/cases": never }),
    ready: ["[role='status']"],
    expected: ["views.cases.loading"],
  },
];

fx.describeScreenTexts({ view: "Cases", sources: ["src/views/Cases.tsx"], prefix: "views.cases.", path: "/cases", states });
