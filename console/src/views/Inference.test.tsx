import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { dashboardRows, measured, notMeasured, readRoutes, row } from "../testFixtures";

function open(over = {}) {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), "/inference");
  return calls;
}

describe("Inference", () => {
  it("shows counts, latency and error aggregates from the API", async () => {
    const calls = open({
      "GET /api/inference": () =>
        json(
          200,
          dashboardRows([
            row("row-0000000000e1", { section: "requests", dimensions: { case: "anomaly" }, values: [measured("requests", 120), measured("errors", 0)] }),
            row("row-0000000000e2", { section: "latency", dimensions: { case: "anomaly" }, values: [measured("latency_p95", 12.5, "ms", { n: 120 })] }),
            row("row-0000000000e3", { section: "errors", dimensions: { case: "fraud" }, values: [notMeasured("error_rate", "not_measured", "ratio")] }),
          ]),
        ),
    });
    await screen.findByRole("table", { name: "Counts, latency and errors" });
    expect(calls.map((c) => c.url)).toContain("/api/inference?limit=50&offset=0");
    expect(document.querySelector("[data-metric='requests']")?.textContent).toContain("120");
    expect(document.querySelector("[data-metric='latency_p95']")?.textContent).toContain("12.5 ms");
    expect(document.querySelector("[data-metric='latency_p95']")?.textContent).toContain("n=120");
    // a measured zero error count stays a measured zero ...
    const errors = document.querySelector("[data-metric='errors']");
    expect(errors?.getAttribute("data-state")).toBe("measured");
    expect(errors?.querySelector(".measure-value")?.textContent).toBe("0");
    // ... and an unmeasured rate is not a zero
    const rate = document.querySelector("[data-metric='error_rate']");
    expect(rate?.getAttribute("data-state")).toBe("not_measured");
    expect(rate?.querySelector(".measure-value")).toBeNull();
  });

  it("says it shows aggregates only", async () => {
    open();
    await screen.findByRole("table", { name: "Counts, latency and errors" });
    expect(screen.getByText(/no request input and no prediction is shown/)).toBeTruthy();
  });

  it("an empty answer says so", async () => {
    open({ "GET /api/inference": () => json(200, dashboardRows([])) });
    await screen.findByText("No rows on this page.");
  });

  it.each([
    [503, "unavailable"],
    [500, "server"],
    [408, "timeout"],
    [403, "forbidden"],
    [422, "invalid"],
  ])("HTTP %i is named (%s)", async (status, kind) => {
    open({ "GET /api/inference": () => json(status, { error: "some_code", reasons: ["why"] }) });
    await waitFor(() => {
      expect(document.querySelector(`[role='alert'][data-kind='${kind}']`)).not.toBeNull();
    });
    expect(document.querySelector("table.rows")).toBeNull();
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const states: readonly ScreenState[] = [
  {
    name: "aggregates listed",
    routes: fx.readRoutes(),
    ready: ["table.rows"],
    expected: ["views.inference.title", "views.inference.rows_title", "views.inference.note"],
  },
];

fx.describeScreenTexts({
  view: "Inference",
  sources: ["src/views/Inference.tsx"],
  prefix: "views.inference.",
  path: "/inference",
  states,
});
