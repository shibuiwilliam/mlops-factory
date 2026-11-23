import { expect, test } from "@playwright/test";
import { heading, ORIGIN, getJson, go, openAnonymous, signIn, watch } from "./helpers";
import { TOKEN_AGENT, TOKEN_HUMAN } from "./env";

test("the agent role reads everything and is offered no operation; a write is refused by the server", async ({
  page,
}) => {
  const seen = await watch(page);
  await signIn(page, TOKEN_AGENT);
  await expect(page.getByTestId("who")).toContainText("agent");
  await expect(page.getByTestId("who")).toContainText("read-only");
  await expect(page.getByTestId("anonymous-notice")).toHaveCount(0); // signed in as the agent: not anonymous

  await go(page, "/models", heading("/models"));
  expect(await page.locator("main tr[data-integrity]").count()).toBeGreaterThanOrEqual(3);

  await go(page, "/operations", heading("/operations"));
  await expect(page.locator('[data-read-only="true"]')).toBeVisible();
  await expect(page.getByRole("button", { name: "Review and confirm" })).toHaveCount(0);
  await expect(page.locator(".action-panel")).toHaveCount(0);

  // the browser is the agent's: it holds a valid session, the CSRF value and a same-origin Origin. Only the
  // server's role check stands between it and the ledger.
  const refused = await page.evaluate(async (token) => {
    const csrf = ((await (await fetch("/api/csrf")).json()) as { csrf: string }).csrf;
    const write = async (path: string, body: unknown) => {
      const r = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
        body: JSON.stringify(body),
      });
      return { status: r.status, body: (await r.json()) as { error: string } };
    };
    return [
      await write("/api/operations/kill-switch/stop", { token, request_id: "e2e-agent-stop-0001", reason: "agent tries" }),
      await write("/api/operations/kill-switch/resume", { token, request_id: "e2e-agent-resume-0001", reason: "agent tries" }),
    ];
  }, TOKEN_AGENT);
  for (const r of refused) {
    expect(r.status).toBe(403);
    expect(r.body.error).toBe("read_only_role");
  }
  const sw = await getJson(page, "/api/kill-switch");
  expect(sw.status).toBe(200);
  await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear");
  expect(seen.external).toEqual([]);
  expect(seen.csp).toEqual([]);
  await seen.save("agent");
  expect(ORIGIN).toContain("127.0.0.1");
});

test("a viewer with no session is refused every write by the server, whatever token the request carries", async ({ page }) => {
  const seen = await watch(page);
  await openAnonymous(page);
  await go(page, "/operations", heading("/operations"));
  await expect(page.locator(".action-panel").first()).toHaveAttribute("data-locked", "true");
  // the browser is nobody's: it has the page's own Origin, and a request body may carry a real actor token (the
  // human's, the agent's). A token in a body is not a session: every write is 401, and the ledger does not move.
  const refused = await page.evaluate(
    async ({ human, agent }) => {
      const call = async (path: string, body: unknown, headers: Record<string, string> = {}) => {
        const r = await fetch(path, {
          method: "POST",
          headers: { "Content-Type": "application/json", ...headers },
          body: JSON.stringify(body),
        });
        return { status: r.status, error: ((await r.json()) as { error: string }).error };
      };
      const stop = { request_id: "e2e-anon-stop-0001", reason: "anonymous tries" };
      return [
        await call("/api/operations/kill-switch/stop", { token: human, ...stop }),
        await call("/api/operations/kill-switch/stop", { token: agent, ...stop }),
        await call("/api/operations/kill-switch/resume", { token: human, request_id: "e2e-anon-resume-0001", reason: "anonymous tries" }),
        await call("/api/operations/kill-switch/stop", { token: human, ...stop }, { Authorization: `Bearer ${human}` }),
        await call("/api/operations/kill-switch/stop", { token: human, ...stop }, { "X-CSRF-Token": "x".repeat(43) }),
      ];
    },
    { human: TOKEN_HUMAN, agent: TOKEN_AGENT },
  );
  for (const r of refused) expect(r).toEqual({ status: 401, error: "not_authenticated" });
  expect((await getJson(page, "/api/kill-switch")).status).toBe(200);
  await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear");
  expect(seen.external).toEqual([]);
  expect(seen.csp).toEqual([]);
  await seen.save("agent-anonymous");
  expect(ORIGIN).toContain("127.0.0.1");
});
