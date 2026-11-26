/**
 * Y09 (ADR-0072) and Y22 (ADR-0073 decision 9): the console opens without a login, every screen at once. There is no
 * sign-in, no session and no token. `GET /api/me` says who the operations run as (`can_operate`) or why nobody can; the
 * controls are enabled or disabled by that, a permanent bar says the operations are open, and the screens that only
 * read send no write.
 */
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient } from "./api/client";
import { NAV } from "./nav";
import { CSRF, ME, NO_ACTOR, json, pressAction, renderApp, scriptedFetch, settle, type Call, type Handler } from "./testing";
import { readRoutes } from "./testFixtures";

const WRITES = new Set(["POST", "PUT", "PATCH", "DELETE"]);
const writes = (calls: Call[]) => calls.filter((c) => WRITES.has(c.method));
const BAR = () => screen.getByTestId("operations-bar");

/** A console that resolved an operating actor (`who`), or nobody. */
function openConsole(over: Record<string, Handler> = {}, path = "/", who: object = ME) {
  const { fetch, calls } = scriptedFetch(readRoutes(over, who));
  const rendered = renderApp(createApiClient(fetch), path);
  return { calls, ...rendered };
}

describe("Y09-S1: every screen is shown at once, with no login", () => {
  it.each(NAV.map((n) => [n.label, n.path] as const))(
    "%s (%s) renders with no login wall, the open-operations bar, and only reads",
    async (label, path) => {
      const { calls } = openConsole({}, path);
      await screen.findByRole("navigation", { name: "Views" });
      expect(screen.queryByLabelText(/token/i)).toBeNull();
      expect(screen.queryByRole("heading", { name: "MLOps Factory console", level: 1 })).toBeNull();
      expect(screen.queryByRole("button", { name: /sign (in|out)/i })).toBeNull();
      await waitFor(() => {
        expect(BAR().textContent).toContain("Operations are open");
      });
      expect(screen.getByRole("link", { name: label })).toBeTruthy();
      // the main region holds the view, not an error
      const main = screen.getByRole("main", { name: "View" });
      await waitFor(() => {
        expect(main.querySelector("h2")).not.toBeNull();
      });
      expect(screen.queryByRole("alert")).toBeNull();
      expect(writes(calls)).toEqual([]);
      expect(calls.every((c) => c.method === "GET")).toBe(true);
    },
  );

  it.each(NAV.map((n) => [n.label, n.path] as const))(
    "%s (%s) renders for a console that resolved nobody: read-only bar with the reason, GET only",
    async (_label, path) => {
      const { calls } = openConsole({}, path, NO_ACTOR);
      await screen.findByRole("navigation", { name: "Views" });
      await waitFor(() => {
        expect(BAR().getAttribute("data-operations")).toBe("disabled");
      });
      expect(BAR().textContent).toContain("Read-only");
      const main = screen.getByRole("main", { name: "View" });
      await waitFor(() => {
        expect(main.querySelector("h2")).not.toBeNull();
      });
      expect(calls.every((c) => c.method === "GET")).toBe(true);
    },
  );

  it("shows the operating actor and the role on the overview (a null actor is handled)", async () => {
    openConsole();
    await waitFor(() => {
      expect(screen.getByTestId("actor").textContent).toBe("alice");
    });
    expect(screen.getByTestId("role").textContent).toBe("reviewer");
    expect(screen.getByTestId("access").textContent).toContain("open");
    expect(screen.getByTestId("who").textContent).toBe("operations run as alice · reviewer");
  });

  it("shows no actor and no role, and says disabled, when nobody was resolved", async () => {
    openConsole({}, "/", NO_ACTOR);
    await waitFor(() => {
      expect(screen.getByTestId("access").textContent).toContain("disabled");
    });
    expect(screen.getByTestId("actor").textContent).toBe("none");
    expect(screen.getByTestId("role").textContent).toBe("none");
    expect(screen.getByTestId("who").textContent).toBe("read-only · no operating actor");
  });

  it("makes no write call, shows no sign-in form and no token field until an operation is confirmed", async () => {
    const { calls } = openConsole();
    await waitFor(() => {
      expect(BAR().getAttribute("data-operations")).toBe("open");
    });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.queryByLabelText(/token/i)).toBeNull();
    expect(screen.queryByRole("button", { name: /sign (in|out)/i })).toBeNull();
    expect(writes(calls)).toEqual([]);
  });

  it("a 401 on the way in is no login wall: the screen is shown and nobody is asked for a token", async () => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(401, { error: "not_authenticated", reasons: ["x"] }) }));
    renderApp(createApiClient(fetch), "/");
    await screen.findByRole("navigation", { name: "Views" });
    expect(screen.queryByLabelText(/token/i)).toBeNull();
    expect(screen.getByRole("heading", { name: "Overview" })).toBeTruthy();
  });

  it("a failure to read who operations run as is the failure, not a wall and not 'open'", async () => {
    const { fetch } = scriptedFetch(
      readRoutes({ "GET /api/me": () => json(503, { error: "registry_unavailable", reasons: ["down"] }) }),
    );
    renderApp(createApiClient(fetch), "/");
    await screen.findByRole("navigation", { name: "Views" });
    await waitFor(() => {
      expect(BAR().getAttribute("data-operations")).toBe("unknown");
    });
    expect(BAR().textContent).toContain("HTTP 503");
    expect(BAR().textContent).not.toContain("Operations are open");
  });
});

describe("Y22-S2: the operations follow what the console says it can do", () => {
  it("with an operating actor every operation panel is enabled and states who it runs as", async () => {
    openConsole({}, "/operations");
    for (const name of ["Stop", "Cancel a job", "Cancel a workflow", "Hold or reject an item"]) {
      const heading = await screen.findByRole("heading", { name });
      const panel = heading.closest("section") as HTMLElement;
      await waitFor(() => {
        expect(panel.getAttribute("data-locked"), name).toBeNull();
      });
      expect(within(panel).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).hasAttribute("disabled")).toBe(true); // empty form
      for (const control of within(panel).queryAllByRole("textbox")) expect(control.hasAttribute("disabled"), name).toBe(false);
      expect(within(panel).queryByLabelText(/token/i)).toBeNull();
    }
  });

  it("with nobody resolved every panel is shown, disabled, with the reason; clicking sends nothing", async () => {
    const { calls } = openConsole({}, "/operations", NO_ACTOR);
    for (const name of ["Stop", "Cancel a job", "Cancel a workflow", "Hold or reject an item"]) {
      const heading = await screen.findByRole("heading", { name });
      const panel = heading.closest("section") as HTMLElement;
      await waitFor(() => {
        expect(panel.getAttribute("data-locked"), name).toBe("true");
      });
      expect(within(panel).getByText(/no actor is registered/), name).toBeTruthy();
      for (const control of within(panel).queryAllByRole("textbox")) expect(control.hasAttribute("disabled"), name).toBe(true);
      for (const control of within(panel).queryAllByRole("combobox")) expect(control.hasAttribute("disabled"), name).toBe(true);
      // (an explanation chip is documentation, not an operation: it stays usable while the panel is locked)
      for (const button of within(panel).getAllByRole("button").filter((b) => !b.hasAttribute("data-info-chip"))) {
        expect(button.hasAttribute("disabled"), `${name}: ${button.textContent}`).toBe(true);
        fireEvent.click(button);
      }
    }
    expect(writes(calls)).toEqual([]);
  });

  it("locked fields cannot be filled in and the confirmation cannot be reached", async () => {
    const { calls } = openConsole({}, "/operations", NO_ACTOR);
    const panel = (await screen.findByRole("heading", { name: "Cancel a job" })).closest("section") as HTMLElement;
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBe("true");
    });
    fireEvent.change(within(panel).getByLabelText("Job id"), { target: { value: "job-0123456789abcdef" } });
    fireEvent.change(within(panel).getByLabelText("Reason"), { target: { value: "maintenance window" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
    expect(panel.getAttribute("data-phase")).toBe("edit");
    expect(within(panel).queryByRole("button", { name: "Cancel the job" })).toBeNull();
    expect(writes(calls)).toEqual([]);
  });

  it("an operation works end to end with no login: CSRF header, confirmation, no token", async () => {
    const { calls } = openConsole(
      {
        "GET /api/csrf": () => json(200, CSRF),
        "POST /api/operations/jobs/cancel": () =>
          json(200, { operation: "cancel_job", outcome: "done", at: "2026-11-23T09:00:00Z", target: "job-0123456789abcdef", result: "cancelled", jobs_handled: null }),
      },
      "/operations",
    );
    const panel = (await screen.findByRole("heading", { name: "Cancel a job" })).closest("section") as HTMLElement;
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBeNull();
    });
    fireEvent.change(within(panel).getByLabelText("Job id"), { target: { value: "job-0123456789abcdef" } });
    fireEvent.change(within(panel).getByLabelText("Reason"), { target: { value: "maintenance window" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
    await settle();
    expect(writes(calls)).toEqual([]); // not before the confirmation
    await pressAction(panel, "Cancel the job");
    await within(panel).findByText("Done.");
    const call = calls.find((c) => c.url === "/api/operations/jobs/cancel");
    expect(call?.headers["X-CSRF-Token"]).toBe(CSRF.csrf);
    expect(call?.credentials).toBe("same-origin");
    const body = JSON.parse(call?.body ?? "{}") as Record<string, unknown>;
    expect(Object.keys(body).sort()).toEqual(["job_id", "reason", "request_id"]);
    expect(calls.map((c) => c.url).join(" ")).not.toContain("/api/session");
  });

  it("when the actor goes away during a confirmation, the panel is locked again and nothing is sent", async () => {
    let who: object = ME;
    const { fetch, calls } = scriptedFetch(readRoutes({ "GET /api/me": () => json(200, who), "GET /api/csrf": () => json(200, CSRF) }));
    const { queryClient } = renderApp(createApiClient(fetch), "/operations");
    const panel = (await screen.findByRole("heading", { name: "Cancel a job" })).closest("section") as HTMLElement;
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBeNull();
    });
    fireEvent.change(within(panel).getByLabelText("Job id"), { target: { value: "job-0123456789abcdef" } });
    fireEvent.change(within(panel).getByLabelText("Reason"), { target: { value: "maintenance window" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
    expect(panel.getAttribute("data-phase")).toBe("confirm");
    who = { ...NO_ACTOR, reason: "subject_changed" };
    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: ["me"] });
    });
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBe("true");
    });
    expect(within(panel).queryByRole("button", { name: "Cancel the job" })).toBeNull();
    expect(writes(calls)).toEqual([]);
  });

  it("a locked panel that becomes enabled again starts from the edit step, not from the old confirmation", async () => {
    let who: object = ME;
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(200, who), "GET /api/csrf": () => json(200, CSRF) }));
    const { queryClient } = renderApp(createApiClient(fetch), "/operations");
    const panel = (await screen.findByRole("heading", { name: "Cancel a job" })).closest("section") as HTMLElement;
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBeNull();
    });
    fireEvent.change(within(panel).getByLabelText("Job id"), { target: { value: "job-0123456789abcdef" } });
    fireEvent.change(within(panel).getByLabelText("Reason"), { target: { value: "maintenance window" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
    who = NO_ACTOR;
    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: ["me"] });
    });
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBe("true");
    });
    who = ME;
    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: ["me"] });
    });
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBeNull();
    });
    expect(panel.getAttribute("data-phase")).toBe("edit");
    expect(within(panel).queryByRole("button", { name: "Cancel the job" })).toBeNull();
  });

  it("every disabled control of a locked panel is tied to the reason (aria-describedby)", async () => {
    openConsole({}, "/operations", NO_ACTOR);
    const panel = (await screen.findByRole("heading", { name: "Cancel a job" })).closest("section") as HTMLElement;
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBe("true");
    });
    const controls = [...panel.querySelectorAll("input, select, button:not([data-info-chip])")];
    expect(controls.length).toBeGreaterThanOrEqual(3);
    for (const control of controls) {
      expect(control.hasAttribute("disabled")).toBe(true);
      const ids = (control.getAttribute("aria-describedby") ?? "").split(" ");
      const reason = ids.map((id) => document.getElementById(id)).find((el) => el?.textContent.includes("no actor is registered"));
      expect(reason, `${control.outerHTML.slice(0, 60)} is not tied to the reason`).toBeTruthy();
    }
  });
});

describe("Y09-S1: nothing raw and nothing from outside", () => {
  it("renders an actor id from the console as text, never as markup", async () => {
    const { fetch } = scriptedFetch(
      readRoutes({ "GET /api/me": () => json(200, { ...ME, actor_id: "<img src=x onerror=alert(1)>" }) }),
    );
    const { container } = renderApp(createApiClient(fetch), "/");
    await waitFor(() => {
      expect(screen.getByTestId("who").textContent).toContain("<img src=x onerror=alert(1)>");
    });
    expect(BAR().textContent).toContain("<img src=x onerror=alert(1)>");
    expect(container.querySelector("img")).toBeNull();
  });

  it("calls only same-origin /api paths", async () => {
    const { calls } = openConsole();
    await waitFor(() => {
      expect(BAR().getAttribute("data-operations")).toBe("open");
    });
    for (const path of ["/models", "/inference", "/monitoring"]) fireEvent.click(screen.getByRole("link", { name: new RegExp(path === "/models" ? "Models" : path === "/inference" ? "^Inference$" : "Monitoring") }));
    await waitFor(() => {
      expect(calls.length).toBeGreaterThan(3);
    });
    expect(calls.every((c) => c.url.startsWith("/api/"))).toBe(true);
  });

  it("keeps nothing of the operations in the browser's storage or cookies", async () => {
    openConsole({}, "/operations");
    await waitFor(() => {
      expect(BAR().getAttribute("data-operations")).toBe("open");
    });
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
    expect(document.cookie).toBe("");
  });
});
