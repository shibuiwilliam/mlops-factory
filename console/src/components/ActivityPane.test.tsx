import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ActivityNow } from "../api/client";
import { createApiClient, json, renderUi, scriptedFetch, type Handler } from "../testing";
import { activityNow, activityNowItem, activityNowStore, measured, notMeasured, QUICK_RUN_A, WORKFLOW_ID } from "../testFixtures";
import { ActivityPane } from "./ActivityPane";

const RELEASE = `rel-${"7".repeat(64)}`;
const FAST = { defaultMs: 25, killSwitchMs: 25 };
const pane = () => document.querySelector<HTMLElement>("[data-activity-pane]") as HTMLElement;
const headline = () => pane().querySelector("[data-pane-headline]")?.textContent ?? "";

afterEach(() => {
  vi.restoreAllMocks();
});

function render(answer: ActivityNow | Handler, options: { path?: string; polling?: { defaultMs: number; killSwitchMs: number } } = {}) {
  const handler: Handler = typeof answer === "function" ? answer : () => json(200, answer);
  const { fetch, calls } = scriptedFetch({ "GET /api/activity/now": handler });
  const result = renderUi(<ActivityPane />, { api: createApiClient(fetch), ...options });
  return { calls, ...result };
}
const loaded = async () => {
  await waitFor(() => {
    expect(pane().getAttribute("data-activity")).not.toBe("reading");
  });
};

const running = () =>
  activityNow({
    activity: "running",
    running: [
      activityNowItem({ kind: "quick", resource_kind: "quick", resource_id: QUICK_RUN_A }),
      activityNowItem({ kind: "release_operation", run_state: "switching", resource_kind: "release", resource_id: RELEASE, case: "fraud_demo" }),
      activityNowItem({ kind: "acceptance", run_state: "admitted", resource_kind: null, resource_id: "eval-0123456789abcdef" }),
    ],
    running_count: measured("running_count", 3),
  });

describe("what is running now (Y40-S1)", () => {
  it("lists the running items, each linking to its resource's screen, and says it is read from records", async () => {
    const { calls } = render(running());
    await loaded();
    expect(calls.map((c) => c.url)).toEqual(["/api/activity/now"]);
    expect(pane().getAttribute("data-activity")).toBe("running");
    expect(headline()).toMatch(/^Recorded as running: .*3$/);
    const items = [...pane().querySelectorAll("li[data-pane-item]")];
    expect(items.map((li) => li.getAttribute("data-kind"))).toEqual(["quick", "release_operation", "acceptance"]);
    // a quick run and a release open their screens; the case is a link too
    expect(within(items[0] as HTMLElement).getByRole("link").getAttribute("href")).toBe(`/quick/${QUICK_RUN_A}`);
    const release = within(items[1] as HTMLElement).getAllByRole("link");
    expect(release.map((a) => a.getAttribute("href"))).toEqual([`/releases/${RELEASE}`, "/cases/fraud_demo"]);
    // a kind with no detail screen is plain text with its id, never a link
    const plain = items[2] as HTMLElement;
    expect(within(plain).queryByRole("link")).toBeNull();
    expect(plain.querySelector("[data-no-detail]")?.textContent).toContain("eval-0123456789abcdef");
    expect(plain.textContent).toContain("no detail screen");
    // running items show a start and no end
    expect(items[0]?.textContent).toContain("started");
    expect(items[0]?.textContent).not.toContain("ended");
    // the basis and the refresh are stated, in the visible part
    const basis = pane().querySelector("[data-pane-basis]")?.textContent ?? "";
    expect(basis).toContain("not on a live look at processes");
    expect(basis).toContain("Temporal is not asked");
    expect(basis).toMatch(/Re-read automatically while this tab is visible \(normally every \d+ s/);
    expect(basis).toContain("Records read at");
    // while something runs, no latest failure or completion is shown
    expect(pane().querySelector("[data-latest]")).toBeNull();
  });

  it("with nothing running shows the latest failure and the latest completion with their end times and links", async () => {
    render(
      activityNow({
        latest_failure: activityNowItem({ kind: "pipeline", phase: "failed", run_state: "failed", ended_at: "2026-11-21T06:00:00Z", resource_kind: "workflow", resource_id: WORKFLOW_ID, case: "forecast_demo" }),
        latest_completion: activityNowItem({ phase: "completed", run_state: "succeeded", ended_at: "2026-11-21T05:00:00Z" }),
      }),
    );
    await loaded();
    expect(pane().getAttribute("data-activity")).toBe("idle");
    expect(headline()).toBe("Nothing is recorded as running.");
    const failure = pane().querySelector("[data-latest='failure']") as HTMLElement;
    const completion = pane().querySelector("[data-latest='completion']") as HTMLElement;
    expect(failure.textContent).toContain("Latest failure");
    expect(failure.textContent).toContain("failed");
    expect(failure.textContent).toContain("ended");
    expect(failure.querySelector("time[data-raw='2026-11-21T06:00:00Z']")).not.toBeNull();
    expect(within(failure).getAllByRole("link").map((a) => a.getAttribute("href"))).toEqual([`/pipelines/${WORKFLOW_ID}`, "/cases/forecast_demo"]);
    expect(completion.textContent).toContain("Latest completion");
    expect(completion.querySelector("time[data-raw='2026-11-21T05:00:00Z']")).not.toBeNull();
    expect(within(completion).getByRole("link").getAttribute("href")).toBe(`/quick/${QUICK_RUN_A}`);
  });

  it("an end time the record does not give is said as not recorded, never invented", async () => {
    render(activityNow({ latest_failure: activityNowItem({ phase: "failed", run_state: "failed", ended_at: null }) }));
    await loaded();
    const failure = pane().querySelector("[data-latest='failure']") as HTMLElement;
    expect(failure.textContent).toContain("ended not recorded");
  });

  it("a result that is not found says 'none' only when the read was complete, else 'not found in what was read'", async () => {
    const complete = render(activityNow({ results_complete: true }));
    await loaded();
    expect(pane().querySelector("[data-latest='failure']")?.textContent).toContain("No failure is recorded in the records read.");
    expect(pane().querySelector("[data-latest='completion']")?.textContent).toContain("No completion is recorded in the records read.");
    complete.unmount();
    render(activityNow({ results_complete: false, stores: [activityNowStore("quick", { final_cut: true })] }));
    await loaded();
    for (const which of ["failure", "completion"]) {
      const text = pane().querySelector(`[data-latest='${which}']`)?.textContent ?? "";
      expect(text).toContain("Not found in what was read");
      expect(text).not.toContain("is recorded in the records read");
    }
  });

  it("unknown: says it is not established, never 'nothing', and the count that is not measured is not shown as a number", async () => {
    render(
      activityNow({
        activity: "unknown",
        running_count: notMeasured("running_count", "unavailable"),
        results_complete: false,
        stores: [activityNowStore("async_job", { store: "unreadable", problem: "not_a_database", cut: null, final_cut: null, unreadable_count: null })],
      }),
    );
    await loaded();
    expect(pane().getAttribute("data-activity")).toBe("unknown");
    expect(headline()).toContain("not established");
    expect(headline()).not.toContain("Nothing is recorded");
    expect(headline()).not.toMatch(/\b0\b/);
    expect(pane().querySelector("[data-metric='running_count']")).toBeNull();
    // the unreadable source is named with its reason (never a count of 0 for it)
    const line = pane().querySelector("[data-source-problem]")?.textContent ?? "";
    expect(line).toContain("asynchronous inference job");
    expect(line).toContain("not read (could not be read;");
    expect(line).toContain("it is not a database");
    expect(pane().textContent).not.toMatch(/Recorded as running: 0/);
  });

  it("unknown with running items found so far: they are listed and the total is not claimed", async () => {
    render(
      activityNow({
        activity: "unknown",
        running: [activityNowItem()],
        running_count: notMeasured("running_count", "unavailable"),
        results_complete: false,
      }),
    );
    await loaded();
    expect(headline()).toContain("At least 1 recorded as running");
    expect(pane().querySelectorAll("li[data-pane-item]")).toHaveLength(1);
  });

  it("running with a total that is not measured shows the listed count and says so", async () => {
    render(activityNow({ activity: "running", running: [activityNowItem(), activityNowItem({ resource_id: "20261122-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d" })], running_count: notMeasured("running_count", "unavailable") }));
    await loaded();
    expect(headline()).toMatch(/^Recorded as running: .*not measured.*· 2 listed$/);
    expect(pane().querySelector("[data-metric='running_count'][data-state='not_measured']")).not.toBeNull();
  });

  it("stale items are listed apart, with their own explanation, and are not counted as running", async () => {
    render(
      activityNow({
        activity: "unknown",
        running: [],
        stale: [activityNowItem({ kind: "pipeline", resource_kind: "workflow", resource_id: WORKFLOW_ID, run_state: "running" })],
        running_count: notMeasured("running_count", "unavailable"),
        results_complete: false,
      }),
    );
    await loaded();
    const stale = pane().querySelector("[data-pane-stale]") as HTMLElement;
    expect(stale.textContent).toContain("not counted as running");
    expect(stale.querySelectorAll("li[data-pane-item]")).toHaveLength(1);
    // the running list holds none of it, and the headline does not count it
    expect(pane().querySelectorAll("li[data-pane-item]")).toHaveLength(1);
    expect(headline()).not.toMatch(/Recorded as running: [1-9]/);
    expect(headline()).not.toContain("At least");
  });

  it("names a source whose window was cut, a final result that may lie beyond it, and rows that could not be used", async () => {
    // the backend answers unknown (not idle) when a window is cut: this is the shape it sends
    render(
      activityNow({
        activity: "unknown",
        running_count: notMeasured("running_count", "unavailable"),
        results_complete: false,
        stores: [
          activityNowStore("batch", { cut: true, read_bound: 20 }),
          activityNowStore("pipeline", { final_cut: true }),
          activityNowStore("loop", { unreadable_count: 2 }),
          activityNowStore("quick"),
        ],
      }),
    );
    await loaded();
    const lines = [...pane().querySelectorAll("[data-source-problem]")].map((li) => li.textContent);
    expect(lines).toHaveLength(3);
    expect(lines[0]).toContain("more running runs may exist than were read (at most 20 rows are read)");
    expect(lines[1]).toContain("a newer failure or completion may lie beyond what was read");
    expect(lines[2]).toContain("rows whose end time or id cannot be used: 2");
  });

  it("idle with one unreadable row (the backend's real combination) does not say that nothing is running", async () => {
    render(
      activityNow({
        activity: "idle",
        running_count: measured("running_count", 0),
        results_complete: false,
        stores: [activityNowStore("quick", { unreadable_count: 1 }), activityNowStore("batch")],
      }),
    );
    await loaded();
    expect(pane().getAttribute("data-activity")).toBe("idle");
    // the headline itself is hedged, and the warning is outside the details (visible when they are hidden)
    expect(headline()).toBe("No running run was found in the records that could be read.");
    expect(headline()).not.toContain("Nothing is recorded");
    const warning = pane().querySelector("[data-pane-partial]") as HTMLElement;
    expect(warning.textContent).toContain("could not be read");
    expect(warning.closest("[data-pane-details]")).toBeNull();
    expect(pane().querySelector("[data-source-problem]")?.textContent).toContain("rows whose end time or id cannot be used: 1");
    fireEvent.click(within(pane()).getByRole("button", { name: "Hide details" }));
    expect(pane().querySelector("[data-pane-partial]")).not.toBeNull();
  });

  it("idle with a result that may lie beyond what was read, or with a cut source, is hedged too; a clean idle is not", async () => {
    const final = render(activityNow({ results_complete: false, stores: [activityNowStore("quick", { final_cut: true })] }));
    await loaded();
    expect(headline()).toContain("No running run was found in the records that could be read");
    final.unmount();
    const clean = render(activityNow());
    await loaded();
    expect(headline()).toBe("Nothing is recorded as running.");
    expect(pane().querySelector("[data-pane-partial]")).toBeNull();
    clean.unmount();
    render(activityNow({ activity: "idle", stores: [activityNowStore("quick", { store: "unreadable", problem: "locked", cut: null, final_cut: null, unreadable_count: null })] }));
    await loaded();
    expect(headline()).toContain("No running run was found in the records that could be read");
    expect(pane().querySelector("[data-pane-partial]")).not.toBeNull();
  });

  it("running with a total that is not measured and a source that could not be read says so beside the headline", async () => {
    render(
      activityNow({
        activity: "running",
        running: [activityNowItem()],
        running_count: notMeasured("running_count", "unavailable"),
        results_complete: false,
        stores: [activityNowStore("batch", { store: "unreadable", problem: "locked", cut: null, final_cut: null, unreadable_count: null })],
      }),
    );
    await loaded();
    expect(pane().querySelector("[data-pane-partial]")).not.toBeNull();
    expect(pane().querySelector("[data-pane-headline] [data-state='not_measured']")).not.toBeNull();
  });

  it("when the running list is cut to what the backend lists, says 'showing N of M' (or that more may exist)", async () => {
    const many = Array.from({ length: 20 }, (_unused, i) => activityNowItem({ resource_id: `2026112${String(i % 10)}-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4${String(i % 10)}` }));
    const total = render(activityNow({ activity: "running", running: many, running_count: measured("running_count", 25) }));
    await loaded();
    expect(pane().querySelector("[data-pane-shown]")?.textContent).toBe("Showing 20 of 25.");
    total.unmount();
    const unmeasured = render(activityNow({ activity: "running", running: many, running_count: notMeasured("running_count", "unavailable") }));
    await loaded();
    expect(pane().querySelector("[data-pane-shown]")?.textContent).toBe("Showing the newest 20; there may be more.");
    unmeasured.unmount();
    render(activityNow({ activity: "running", running: many, running_count: measured("running_count", 20) }));
    await loaded();
    expect(pane().querySelector("[data-pane-shown]")).toBeNull();
  });

  it("two items that look alike do not collide in the list (no duplicate React key)", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    const same = activityNowItem();
    render(activityNow({ activity: "running", running: [same, { ...same }], running_count: measured("running_count", 2) }));
    await loaded();
    expect(pane().querySelectorAll("li[data-pane-item]")).toHaveLength(2);
    expect(error.mock.calls.flat().join(" ")).not.toContain("same key");
  });

  it("does not promise a fixed rate of re-reading", async () => {
    render(activityNow());
    await loaded();
    const basis = pane().querySelector("[data-pane-basis]")?.textContent ?? "";
    expect(basis).toContain("normally every");
    expect(basis).toContain("more slowly after a failed read");
    expect(basis).not.toMatch(/about every/);
  });

  it("a source that was read completely and a source with nothing recorded add no line", async () => {
    render(activityNow({ stores: [activityNowStore("quick"), activityNowStore("batch", { store: "missing", cut: false })] }));
    await loaded();
    expect(pane().querySelector("[data-pane-sources]")).toBeNull();
  });

  it("is polled: the answer is read again, and a failed re-read keeps the last answer marked as not current", async () => {
    let n = 0;
    const { calls } = render(
      () => {
        n += 1;
        return n === 1 ? json(200, running()) : json(503, { error: "unavailable" });
      },
      { polling: FAST },
    );
    await loaded();
    await waitFor(() => {
      expect(calls.length).toBeGreaterThan(1);
    });
    await waitFor(() => {
      expect(pane().querySelector("[data-pane-stale-read]")).not.toBeNull();
    });
    expect(pane().querySelector("[data-pane-stale-read]")?.textContent).toContain("not a current one");
    expect(headline()).toMatch(/^Recorded as running: .*3$/);
  });

  it("a read that fails says the status could not be read, not that nothing runs", async () => {
    render(() => json(503, { error: "unavailable" }));
    await waitFor(() => {
      expect(pane().getAttribute("data-activity")).toBe("unread");
    });
    expect(headline()).toContain("could not be read");
    expect(headline()).not.toContain("Nothing is recorded");
  });
});

describe("language, Project and the open state (Y40-S2)", () => {
  it("says everything in Japanese with ?lang=ja, in the same places, and the links keep the language and the Project", async () => {
    render(running(), { path: "/?project=fraud_demo&model=iforest&lang=ja" });
    await loaded();
    expect(pane().getAttribute("aria-label")).toBe("実行状況");
    expect(headline()).toMatch(/^実行中と記録されているもの: .*3$/);
    expect(pane().querySelector("[data-pane-basis]")?.textContent).toContain("動いているprocessを直接確かめたものではありません");
    expect(pane().textContent).not.toMatch(/Recorded as running|not on a live look/);
    const hrefs = [...pane().querySelectorAll("a")].map((a) => String(a.getAttribute("href")));
    expect(hrefs.length).toBeGreaterThan(0);
    for (const href of hrefs) {
      const query = new URLSearchParams(String(href.split("?")[1]));
      expect(query.get("lang"), href).toBe("ja");
      expect(query.get("project"), href).toBe("fraud_demo");
    }
  });

  it("the latest results and the reasons are Japanese too", async () => {
    render(activityNow({ results_complete: false, latest_failure: activityNowItem({ phase: "failed", run_state: "failed", ended_at: "2026-11-21T06:00:00Z" }) }), { path: "/?lang=ja" });
    await loaded();
    expect(pane().querySelector("[data-latest='failure']")?.textContent).toContain("直近の失敗");
    expect(pane().querySelector("[data-latest='completion']")?.textContent).toContain("読んだ範囲には見つかりませんでした");
  });

  it("sends no Project, Model or language to the backend", async () => {
    const { calls } = render(running(), { path: "/?project=fraud_demo&model=iforest&lang=ja" });
    await loaded();
    expect(calls.map((c) => c.url)).toEqual(["/api/activity/now"]);
  });

  it("hides and shows the details with a button, keeps the headline and the basis, and writes nothing to browser storage", async () => {
    const local = vi.spyOn(Storage.prototype, "setItem");
    const session = vi.spyOn(Storage.prototype, "removeItem");
    render(running());
    await loaded();
    const button = within(pane()).getByRole("button", { name: "Hide details" });
    expect(button.getAttribute("aria-expanded")).toBe("true");
    expect(pane().querySelector("[data-pane-details]")).not.toBeNull();
    fireEvent.click(button);
    expect(pane().querySelector("[data-pane-details]")).toBeNull();
    expect(headline()).toMatch(/^Recorded as running: .*3$/);
    expect(pane().querySelector("[data-pane-basis]")).not.toBeNull();
    const shown = within(pane()).getByRole("button", { name: "Show details" });
    expect(shown.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(shown);
    expect(pane().querySelector("[data-pane-details]")).not.toBeNull();
    expect(local).not.toHaveBeenCalled();
    expect(session).not.toHaveBeenCalled();
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
    expect(screen.getByRole("region", { name: "Run status" })).toBe(pane());
  });
});
