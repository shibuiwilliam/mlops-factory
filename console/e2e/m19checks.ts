import type { Page } from "@playwright/test";

/**
 * The checks of the activity pane and of the links to the MLflow and Temporal screens (Y43, ADR-0085), written as functions
 * that RETURN what is wrong (an empty list: nothing is). `m19.spec.ts` asserts that the lists are empty on the real console;
 * its self-check runs the same functions on pages that are broken on purpose and asserts the lists are NOT empty, so a check
 * that has gone blind (a selector that finds nothing) fails there.
 *
 * Nothing here depends on the wording of the console: the checks read the data attributes of the pane and of the links, and
 * the only text they compare is whether a reason is there (not empty) and whether two reasons differ.
 */

/** The kinds, phases and activities the pane may show (`ActivityNowResponse`); a value outside is a problem. */
const KINDS = ["quick", "pipeline", "loop", "batch", "async_job", "job", "acceptance", "release_operation"];
const PHASES = ["running", "failed", "completed"];
const ACTIVITIES = ["running", "idle", "unknown"];
/** What a link that is not offered says about the one reading of the server (`useMlflowServer`, `useTemporalUi`). */
const SERVER_STATUSES = ["loading", "failed", "down"];

/** A loopback address in one of its three plain forms, a port without leading zeros and a path: nothing else is an external link of the console. */
export const LOOPBACK_ADDRESS = /^(?:http|https):\/\/(?:127\.0\.0\.1|localhost|\[::1\])(?::[1-9][0-9]{0,4})?\/(?:[#A-Za-z0-9._~/-]*)$/;

/**
 * What is wrong with the activity pane of the page: not exactly one, inside `main`, no readable state, no headline or basis,
 * no toggle, a control other than the toggle, an item of an unknown kind or phase, a link that leaves the console, a pane that
 * says idle with a running item (or running with none), or the latest failure and completion shown while something runs.
 */
export async function paneProblems(page: Page, where: string): Promise<string[]> {
  return page.evaluate(
    ([at, kinds, phases, activities]) => {
      const out: string[] = [];
      const panes = [...document.querySelectorAll("[data-activity-pane]")];
      if (panes.length !== 1) return [`${at}: ${String(panes.length)} activity panes (exactly one is expected)`];
      const pane = panes[0] as HTMLElement;
      if (pane.closest("main") !== null) out.push(`${at}: the pane is inside main (it belongs under the header)`);
      const state = pane.getAttribute("data-activity") ?? "";
      if (!(activities).includes(state)) out.push(`${at}: the pane has no settled state (${state})`);
      const text = (selector: string): string => (pane.querySelector(selector)?.textContent ?? "").trim();
      if (text("[data-pane-headline]") === "") out.push(`${at}: the pane has no headline`);
      if (text("[data-pane-basis]") === "") out.push(`${at}: the pane does not say what it is based on`);
      // (an explanation chip is a button of the page too: the one control that starts nothing)
      const toggles = pane.querySelectorAll("button:not([data-info-chip])");
      if (toggles.length !== 1 || toggles[0]?.getAttribute("aria-expanded") === null) out.push(`${at}: the pane has ${String(toggles.length)} buttons, or the toggle has no aria-expanded`);
      for (const control of pane.querySelectorAll("input, select, textarea, form, [role='button'], [contenteditable='true']")) out.push(`${at}: a control in the pane: ${control.tagName.toLowerCase()}`);
      for (const link of pane.querySelectorAll("a")) {
        const href = link.getAttribute("href") ?? "";
        if (!href.startsWith("#/")) out.push(`${at}: a link of the pane leaves the console: ${href.slice(0, 80)}`);
      }
      const items = [...pane.querySelectorAll("[data-pane-item]")];
      for (const item of items) {
        if (!(kinds).includes(item.getAttribute("data-kind") ?? "")) out.push(`${at}: an item of the unknown kind ${item.getAttribute("data-kind") ?? ""}`);
        if (!(phases).includes(item.getAttribute("data-phase") ?? "")) out.push(`${at}: an item of the unknown phase ${item.getAttribute("data-phase") ?? ""}`);
        if ((item.getAttribute("data-activity-state") ?? "") === "") out.push(`${at}: an item with no state`);
        const detail = (item.getAttribute("data-resource-kind") ?? "none") !== "none";
        if (detail && item.querySelector("a[data-resource-kind]") === null) out.push(`${at}: an item says it has a detail screen and has no link to it`);
        if (!detail && item.querySelector("[data-no-detail]") === null) out.push(`${at}: an item with no detail screen does not say so`);
      }
      const running = items.filter((i) => i.getAttribute("data-phase") === "running").length;
      const open = pane.querySelector("[data-pane-details]") !== null;
      // (a closed pane lists no item, so what it lists can be compared with its state only while it is open)
      if (open && state === "idle" && running > 0) out.push(`${at}: the pane says idle with ${String(running)} running items`);
      if (open && state === "running" && running === 0) out.push(`${at}: the pane says running and lists no running item`);
      if (open && running > 0 && pane.querySelector("[data-latest]") !== null) out.push(`${at}: the latest failure and completion are shown while something runs`);
      return out;
    },
    [where, KINDS, PHASES, ACTIVITIES] as const,
  );
}

/**
 * What is wrong with the external links of the page: an anchor that is not an open link of the console's one component, an
 * address that is not a loopback address, a link that does not open a new tab with `noopener noreferrer`, a tool the console
 * does not link to, a frame or embedded object, and a "no link" notice that gives no reason. With `allowRefused` a link the
 * component refused (a base that is not the loopback) is expected and is not a problem; without it, it is.
 */
export async function externalLinkProblems(page: Page, where: string, allowRefused = false): Promise<string[]> {
  return page.evaluate(
    ([at, statuses, refused, loopback]) => {
      const out: string[] = [];
      const address = new RegExp(loopback);
      for (const a of document.querySelectorAll("a")) {
        const href = a.getAttribute("href") ?? "";
        const external = /^[a-z][a-z0-9+.-]*:/i.test(href) || href.startsWith("//") || a.getAttribute("target") === "_blank";
        if (!external) continue;
        if (a.getAttribute("data-external-link") !== "open") out.push(`${at}: an external anchor that is not made by the link component: ${href.slice(0, 80)}`);
        if (!address.test(href)) out.push(`${at}: an external link that is not a loopback address: ${href.slice(0, 80)}`);
        if (a.getAttribute("target") !== "_blank") out.push(`${at}: an external link that does not open a new tab: ${href.slice(0, 80)}`);
        const rel = (a.getAttribute("rel") ?? "").split(/\s+/);
        if (!rel.includes("noopener") || !rel.includes("noreferrer")) out.push(`${at}: an external link without noopener noreferrer: ${href.slice(0, 80)}`);
        if (!["mlflow", "temporal"].includes(a.getAttribute("data-external-tool") ?? "")) out.push(`${at}: a link to an unknown tool: ${href.slice(0, 80)}`);
      }
      for (const frame of document.querySelectorAll("iframe, frame, embed, object")) out.push(`${at}: an embedded document: ${frame.tagName.toLowerCase()}`);
      for (const none of document.querySelectorAll("[data-external-link='none']")) {
        const status = none.getAttribute("data-mlflow-server") ?? none.getAttribute("data-temporal-link-server") ?? "";
        if (!(statuses).includes(status)) out.push(`${at}: a missing link with no recognised server reading (${status})`);
        if (none.textContent.trim() === "") out.push(`${at}: a missing link that gives no reason`);
      }
      if (!refused) for (const r of document.querySelectorAll("[data-external-link='refused']")) out.push(`${at}: a refused address was offered: ${r.textContent.slice(0, 60)}`);
      return out;
    },
    [where, SERVER_STATUSES, allowRefused, LOOPBACK_ADDRESS.source] as const,
  );
}

/** The links the page offers to one tool: the `href` of every open link (a missing link is not in the list). */
export async function openLinks(page: Page, tool: "mlflow" | "temporal"): Promise<string[]> {
  return page.locator(`a[data-external-link='open'][data-external-tool='${tool}']`).evaluateAll((els) => els.map((e) => e.getAttribute("href") ?? ""));
}

/** The reasons the page gives for a link it does not offer (the text of every "no link" notice), in order. */
export async function missingReasons(page: Page): Promise<string[]> {
  return page.locator("[data-external-link='none']").evaluateAll((els) => els.map((e) => e.textContent.trim()));
}
