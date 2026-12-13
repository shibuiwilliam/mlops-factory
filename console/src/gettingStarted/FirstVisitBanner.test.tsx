import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createApiClient, renderApp, scriptedFetch } from "../testing";
import { readRoutes } from "../testFixtures";
import { DISMISSED_KEY, DISMISSED_VALUE, readDismissed, rememberDismissed } from "./firstVisit";

async function open(path: string, heading: string) {
  const { fetch } = scriptedFetch(readRoutes());
  const rendered = renderApp(createApiClient(fetch), path);
  await screen.findByRole("heading", { name: heading, level: 2 });
  return rendered;
}
const banner = () => screen.queryByTestId("first-visit");
const close = () => fireEvent.click(screen.getByRole("button", { name: "Close" }));

/** A browser whose storage refuses every access, as one with storage blocked does (the property itself throws). */
function blockStorage() {
  const reads = vi.fn();
  for (const name of ["localStorage", "sessionStorage"] as const) {
    vi.spyOn(window, name, "get").mockImplementation(() => {
      reads(name);
      throw new DOMException("access denied", "SecurityError");
    });
  }
  return reads;
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("the first-visit banner", () => {
  it("is shown on a first visit to any page but the Getting Started page, with a link to it that keeps the Project", async () => {
    await open("/cases?project=fraud_demo", "Cases");
    const shown = banner();
    expect(shown).not.toBeNull();
    const link = shown?.querySelector("a") as HTMLAnchorElement;
    expect(link.getAttribute("href")).toBe("/getting-started?project=fraud_demo");
    expect(shown?.querySelector("[data-info-chip='concept.start_banner']")).not.toBeNull();
    expect(screen.getByRole("button", { name: "Close" })).toBeTruthy();
  });

  it("is not shown on the Getting Started page itself", async () => {
    await open("/getting-started", "Getting Started");
    expect(banner()).toBeNull();
  });

  it("closes, and what is kept is the one constant mark: nothing of the page, the Project or any value", async () => {
    await open("/cases?project=fraud_demo", "Cases");
    close();
    expect(banner()).toBeNull();
    expect(Object.fromEntries(Object.entries(window.localStorage))).toEqual({ [DISMISSED_KEY]: DISMISSED_VALUE });
    expect(DISMISSED_VALUE).toBe("1");
    expect(window.sessionStorage.length).toBe(0);
    expect(document.cookie).toBe("");
  });

  it("moves the focus to the view when it is closed, since the button that had it is gone", async () => {
    await open("/cases", "Cases");
    const button = screen.getByRole("button", { name: "Close" });
    button.focus();
    expect(document.activeElement).toBe(button);
    close();
    expect(banner()).toBeNull();
    expect(document.activeElement).toBe(screen.getByRole("main"));
  });

  it("stays closed on the next visit, on every page, once the mark is kept", async () => {
    const first = await open("/cases", "Cases");
    close();
    first.unmount();
    await open("/ledger", "Ledger");
    expect(banner()).toBeNull();
    expect(readDismissed()).toBe(true);
  });

  it("is a first visit again when the stored value is anything but the mark (a stale or foreign value does not close it)", async () => {
    for (const value of ["", "true", "0", "yes", "11", "fct_" + "a".repeat(20)]) {
      window.localStorage.setItem(DISMISSED_KEY, value);
      expect(readDismissed(), value).toBe(false);
      const { unmount } = await open("/ledger", "Ledger");
      expect(banner(), value).not.toBeNull();
      unmount();
    }
    window.localStorage.setItem("another.key", DISMISSED_VALUE);
    window.localStorage.removeItem(DISMISSED_KEY);
    expect(readDismissed()).toBe(false);
  });

  it("goes on working when the browser's storage refuses everything: shown, closable for this visit, back after a reload", async () => {
    const reads = blockStorage();
    const first = await open("/cases", "Cases");
    expect(banner()).not.toBeNull();
    expect(reads).toHaveBeenCalled();
    expect(() => {
      close();
    }).not.toThrow();
    expect(banner()).toBeNull();
    // it stays closed while the page stays open: a move to another screen of the same page does not bring it back
    fireEvent.click(screen.getByRole("link", { name: "Ledger" }));
    await screen.findByRole("heading", { name: "Ledger", level: 2 });
    expect(banner()).toBeNull();
    expect(screen.getByTestId("operations-bar")).toBeTruthy();
    // a reload (a new page) has no memory, because nothing could be stored
    first.unmount();
    await open("/cases", "Cases");
    await waitFor(() => {
      expect(banner()).not.toBeNull();
    });
  });

  it("reads and writes storage only through its two functions, and neither throws when storage does", () => {
    blockStorage();
    expect(readDismissed()).toBe(false);
    expect(() => {
      rememberDismissed();
    }).not.toThrow();
  });

  it("survives a storage that reads but cannot write (a full or read-only one)", async () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("quota", "QuotaExceededError");
    });
    await open("/cases", "Cases");
    expect(() => {
      close();
    }).not.toThrow();
    expect(banner()).toBeNull();
    expect(window.localStorage.length).toBe(0);
  });

  it("is not the bar of the operations: that one has no way to close, and is there with the banner closed or not", async () => {
    await open("/cases", "Cases");
    close();
    const bar = await screen.findByTestId("operations-bar");
    expect(bar.querySelector("button:not(.info-chip-button)")).toBeNull();
    expect(bar.textContent).not.toContain("Close");
  });
});
