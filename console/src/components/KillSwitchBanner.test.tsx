import { screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { createApiClient, json, renderUi, scriptedFetch, type Handler } from "../testing";
import { killSwitch, measured } from "../testFixtures";
import { KillSwitchBanner } from "./KillSwitchBanner";

const banner = () => screen.getByRole("status", { name: "Kill switch" });
const FAST = { defaultMs: 25, killSwitchMs: 25 };

function setVisibility(state: "visible" | "hidden") {
  Object.defineProperty(document, "visibilityState", { value: state, configurable: true });
  document.dispatchEvent(new Event("visibilitychange", { bubbles: true }));
}
afterEach(() => {
  setVisibility("visible");
});

function render(handler: Handler, polling?: { defaultMs: number; killSwitchMs: number }) {
  const { fetch, calls } = scriptedFetch({ "GET /api/kill-switch": handler });
  const result = renderUi(<KillSwitchBanner />, { api: createApiClient(fetch), ...(polling ? { polling } : {}) });
  return { calls, ...result };
}

describe("KillSwitchBanner states", () => {
  it("clear: says clear, reads the state live, and is a polite live region", async () => {
    const { calls } = render(() => json(200, killSwitch("clear")));
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("clear");
    });
    expect(banner().textContent).toContain("Kill switch: clear.");
    expect(banner().getAttribute("aria-live")).toBe("polite");
    expect(banner().getAttribute("aria-atomic")).toBe("true");
    expect(calls[0]?.url).toBe("/api/kill-switch");
  });

  it("set: says it is SET, by whom and since when", async () => {
    render(() => json(200, killSwitch("set")));
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("set");
    });
    expect(banner().textContent).toContain("Kill switch is SET.");
    expect(banner().textContent).toContain("set by");
    expect(banner().textContent).toContain("operator");
    expect(banner().textContent).toContain("since");
  });

  it("not measured: says UNKNOWN with the reason, never 'clear'", async () => {
    render(() => json(200, killSwitch("unmeasured")));
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("unknown");
    });
    expect(banner().textContent).toContain("state UNKNOWN");
    expect(banner().textContent).toContain("not measured");
    expect(banner().textContent).toContain("unavailable");
    expect(banner().textContent).not.toContain("clear");
  });

  it("refused: says UNKNOWN and refused", async () => {
    render(() => json(200, killSwitch("refused")));
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("unknown");
    });
    expect(banner().textContent).toContain("refused");
  });

  it("a measured word that is neither set nor clear is UNKNOWN, not clear", async () => {
    render(() => json(200, { ...killSwitch("clear"), kill_switch: measured("kill_switch", "maybe", "flag") }));
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("unknown");
    });
  });

  it("before the first answer it says it is reading, not clear", () => {
    render(() => new Promise<Response>(() => undefined));
    expect(banner().getAttribute("data-kill-switch")).toBe("unread");
    expect(banner().textContent).toContain("Kill switch: unknown (reading");
    expect(banner().textContent).not.toContain("clear");
  });

  it.each([
    [503, "unavailable"],
    [500, "server"],
    [408, "timeout"],
    [403, "forbidden"],
  ])("HTTP %i with no earlier answer: UNKNOWN and the failure is named", async (status, kind) => {
    render(() => json(status, { error: "some_code", reasons: ["a reason"] }));
    await waitFor(() => {
      expect(screen.getByRole("alert").getAttribute("data-kind")).toBe(kind);
    });
    expect(banner().textContent).toContain("Kill switch: unknown");
    expect(banner().textContent).not.toContain("clear");
    expect(banner().getAttribute("data-kill-switch")).toBe("unread");
    expect(banner().textContent).toContain("(it could not be read)");
    expect(banner().textContent).not.toMatch(/sign in/i);
  });

  it("no answer at all: UNKNOWN and unreachable", async () => {
    render(() => {
      throw new TypeError("Failed to fetch");
    });
    await waitFor(() => {
      expect(screen.getByRole("alert").getAttribute("data-kind")).toBe("network");
    });
    expect(banner().textContent).toContain("Kill switch: unknown (it could not be read)");
  });

  it("an answer that does not match the schema is UNKNOWN (unexpected), not shown as a state", async () => {
    render(() => json(200, { ...killSwitch("clear"), kill_switch: { ...killSwitch("clear").kill_switch, value: null } }));
    await waitFor(() => {
      expect(screen.getByRole("alert").getAttribute("data-kind")).toBe("unexpected");
    });
    expect(banner().textContent).toContain("Kill switch: unknown (it could not be read)");
  });
});

describe("KillSwitchBanner is live", () => {
  it("shows a change made while the page is open (clear to set and back)", async () => {
    let state: "clear" | "set" = "clear";
    render(() => json(200, killSwitch(state)), FAST);
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("clear");
    });
    state = "set";
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("set");
    });
    expect(banner().textContent).toContain("Kill switch is SET.");
    state = "clear";
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("clear");
    });
  });

  it("after a failed refresh the last state is marked STALE with its time, then recovers", async () => {
    let failing = false;
    render(() => (failing ? json(503, { error: "ledger_down", reasons: [] }) : json(200, killSwitch("clear"))), FAST);
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("clear");
    });
    expect(banner().getAttribute("data-stale")).toBe("false");
    failing = true;
    await waitFor(() => {
      expect(banner().getAttribute("data-stale")).toBe("true");
    });
    expect(banner().querySelector("strong")?.textContent).toMatch(
      /^Kill switch: clear as of \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \(UTC\) \(STALE, refresh failed\)\.$/,
    );
    expect(banner().textContent).toContain("unavailable");
    failing = false;
    await waitFor(() => {
      expect(banner().getAttribute("data-stale")).toBe("false");
    });
  });

  it("a refresh that hangs makes the HEADLINE stale (after two poll periods), not a suffix", async () => {
    let n = 0;
    render(() => (n++ === 0 ? json(200, killSwitch("clear")) : new Promise<Response>(() => undefined)), FAST);
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("clear");
    });
    await waitFor(() => {
      expect(banner().getAttribute("data-stale")).toBe("true");
    });
    expect(banner().querySelector("strong")?.textContent).toMatch(
      /^Kill switch: clear as of \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \(UTC\) \(STALE, refreshing\)\.$/,
    );
    expect(n).toBeGreaterThan(1);
  });

  it("is not marked stale while the answers keep coming", async () => {
    render(() => json(200, killSwitch("clear")), { defaultMs: 3_600_000, killSwitchMs: 250 });
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("clear");
    });
    for (let i = 0; i < 8; i++) {
      await new Promise((resolve) => setTimeout(resolve, 100));
      expect(banner().getAttribute("data-stale"), `sample ${String(i)}`).toBe("false");
      expect(banner().querySelector("strong")?.textContent).toBe("Kill switch: clear.");
    }
  });

  it("just after a hidden tab becomes visible, with the refresh in flight, it says STALE, refreshing", async () => {
    let n = 0;
    // slow polling: only the visibility rule (not the age) can make the answer stale here
    const { calls } = render(
      () => (n++ === 0 ? json(200, killSwitch("clear")) : new Promise<Response>(() => undefined)),
      { defaultMs: 3_600_000, killSwitchMs: 3_600_000 },
    );
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("clear");
    });
    expect(banner().getAttribute("data-stale")).toBe("false");
    setVisibility("hidden");
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(banner().getAttribute("data-stale")).toBe("false");
    setVisibility("visible");
    await waitFor(() => {
      expect(calls.length).toBe(2);
    });
    await waitFor(() => {
      expect(banner().getAttribute("data-stale")).toBe("true");
    });
    expect(banner().querySelector("strong")?.textContent).toContain("(STALE, refreshing)");
  });

  it("a set switch is shown prominently, and as stale when it is", async () => {
    let n = 0;
    render(() => (n++ === 0 ? json(200, killSwitch("set")) : new Promise<Response>(() => undefined)), FAST);
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("set");
    });
    await waitFor(() => {
      expect(banner().getAttribute("data-stale")).toBe("true");
    });
    expect(banner().getAttribute("data-kill-switch")).toBe("set");
    expect(banner().className).toContain("killswitch-set");
    expect(banner().querySelector("strong")?.textContent).toMatch(/^Kill switch is SET as of .* \(STALE, refreshing\)\.$/);
  });

  it("does not poll while the tab is hidden, and refreshes when it is visible again", async () => {
    const { calls } = render(() => json(200, killSwitch("clear")), FAST);
    await waitFor(() => {
      expect(calls.length).toBeGreaterThan(1);
    });
    setVisibility("hidden");
    await new Promise((resolve) => setTimeout(resolve, 60)); // let a tick in flight finish
    const before = calls.length;
    await new Promise((resolve) => setTimeout(resolve, 200)); // about eight intervals
    expect(calls.length).toBe(before);
    setVisibility("visible");
    await waitFor(() => {
      expect(calls.length).toBeGreaterThan(before);
    });
  });
});

describe("KillSwitchBanner reads the state even when other fields are unreadable", () => {
  const withBadField = (state: "set" | "clear") => ({
    ...killSwitch(state),
    since: { ...killSwitch("set").since, reason: "a_reason_from_the_future", state: "not_measured", value: null },
  });

  it("a SET switch is shown as SET when another field fails validation", async () => {
    render(() => json(200, withBadField("set")));
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("set");
    });
    expect(banner().textContent).toContain("Kill switch is SET");
    expect(banner().querySelector("[data-details-unreadable]")?.textContent).toContain("Details unreadable");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("a clear switch is shown as clear with a visible 'details unreadable' note", async () => {
    render(() => json(200, withBadField("clear")));
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("clear");
    });
    expect(banner().textContent).toContain("Kill switch: clear");
    expect(banner().querySelector("[data-details-unreadable]")).not.toBeNull();
  });

  it("when the state itself cannot be read, it is unknown", async () => {
    render(() => json(200, { ...withBadField("set"), kill_switch: { ...killSwitch("set").kill_switch, value: "maybe" } }));
    await waitFor(() => {
      expect(screen.getByRole("alert").getAttribute("data-kind")).toBe("unexpected");
    });
    expect(banner().textContent).toContain("Kill switch: unknown");
  });

  it("a fully valid answer has no such note", async () => {
    render(() => json(200, killSwitch("set")));
    await waitFor(() => {
      expect(banner().getAttribute("data-kill-switch")).toBe("set");
    });
    expect(banner().querySelector("[data-details-unreadable]")).toBeNull();
  });
});
