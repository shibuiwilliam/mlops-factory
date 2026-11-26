import { expect, test } from "@playwright/test";
import { expectReadOnly, getJson, go, heading, loaded, openConsole, READ_ONLY_ORIGIN, readOnlyPage, watch } from "./helpers";

const STOP = "/api/operations/kill-switch/stop";
const RESUME = "/api/operations/kill-switch/resume";

/**
 * A console that resolved nobody (no `--as`, and the fixture has several human actors) is read-only. This is also what
 * a process that is not a person sees when it reaches such a console: everything is readable, and the server refuses
 * every write, with the CSRF value and the page's own Origin that a browser holds. (The console cannot tell a person
 * from an agent's request on the one that DID resolve an actor: ADR-0073 names that limit; this spec does not claim
 * otherwise.)
 */
test("a console that resolved nobody reads everything, offers no operation, and the server refuses a write with the CSRF value and the Origin", async ({
  browser,
}) => {
  const { page, context } = await readOnlyPage(browser);
  try {
    const seen = await watch(page, READ_ONLY_ORIGIN);
    await openConsole(page);
    await expectReadOnly(page);
    await expect(page.getByTestId("who")).toHaveText("read-only · no operating actor");

    await go(page, "/models", heading("/models"));
    expect(await page.locator("main tr[data-integrity]").count()).toBeGreaterThanOrEqual(3);

    await go(page, "/operations", heading("/operations"));
    await expect(page.locator("[data-read-only='true']")).toContainText("Operations are disabled");
    await expect(page.locator("[data-read-only='true']")).toContainText("factory console serve --as");
    for (const panel of await page.locator(".action-panel").all()) {
      await expect(panel).toHaveAttribute("data-locked", "true");
    }
    await expect(page.getByRole("button", { name: "Review and confirm" }).first()).toBeDisabled();

    // the browser holds the CSRF value and a same-origin Origin. Only the console's own check stands between it and
    // the ledger: no operating subject, so a coded 403, and nothing is carried out.
    const refused = await page.evaluate(
      async ({ stop, resume }) => {
        const csrf = ((await (await fetch("/api/csrf")).json()) as { csrf: string }).csrf;
        const write = async (path: string, body: unknown) => {
          const r = await fetch(path, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
            body: JSON.stringify(body),
          });
          return { status: r.status, error: ((await r.json()) as { error: string }).error };
        };
        return [
          await write(stop, { request_id: "e2e-readonly-stop-0001", reason: "nobody is resolved" }),
          await write(resume, { request_id: "e2e-readonly-resume-0001", reason: "nobody is resolved" }),
        ];
      },
      { stop: STOP, resume: RESUME },
    );
    for (const r of refused) expect(r).toEqual({ status: 403, error: "no_operating_subject" });
    const sw = await getJson(page, "/api/kill-switch");
    expect(sw.status).toBe(200);
    await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear");
    expect(seen.external).toEqual([]);
    expect(seen.csp).toEqual([]);
    await seen.save("agent-read-only");
    await loaded(page, heading("/operations"));
  } finally {
    await context.close();
  }
});

test("a token is not a credential here: a body field or an Authorization header changes nothing, on either console", async ({
  page,
  browser,
}) => {
  const seen = await watch(page);
  await openConsole(page);
  const fake = "fct_a-token-that-is-nobodys-0123456789abcdef";
  /** POST a stop with the page's own CSRF value; `bearer` adds an Authorization header, `field` a `token` field. */
  const attempt = async (target: typeof page, id: string, shape: { field: boolean; bearer: boolean }) =>
    target.evaluate(
      async ({ stop, id, shape, fake }) => {
        const csrf = ((await (await fetch("/api/csrf")).json()) as { csrf: string }).csrf;
        const r = await fetch(stop, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": csrf,
            ...(shape.bearer ? { Authorization: `Bearer ${fake}` } : {}),
          },
          body: JSON.stringify({ request_id: id, reason: "a token is not a credential", ...(shape.field ? { token: fake } : {}) }),
        });
        return { status: r.status, error: ((await r.json()) as { error: string }).error };
      },
      { stop: STOP, id, shape, fake },
    );
  // the operating console: a token field is outside the closed request model, so it is refused (422) before anything
  // is carried out. (A request WITHOUT the field would be an ordinary operation of the operating actor, so it is not
  // sent here: a bearer header alone cannot be tested on this console without stopping the system.)
  expect(await attempt(page, "e2e-operating-token-0001", { field: true, bearer: false })).toEqual({
    status: 422,
    error: "invalid_request",
  });
  expect(await attempt(page, "e2e-operating-token-0002", { field: true, bearer: true })).toEqual({
    status: 422,
    error: "invalid_request",
  });
  // the console that resolved nobody: refused before the body is read, whatever the request carries
  const { page: readOnly, context } = await readOnlyPage(browser);
  try {
    await openConsole(readOnly);
    for (const shape of [
      { field: true, bearer: false },
      { field: false, bearer: true },
      { field: true, bearer: true },
    ]) {
      expect(await attempt(readOnly, `e2e-readonly-token-${shape.field ? "f" : "n"}${shape.bearer ? "b" : "n"}-01`, shape)).toEqual({
        status: 403,
        error: "no_operating_subject",
      });
    }
    expect((await getJson(readOnly, "/api/kill-switch")).status).toBe(200);
    await expect(readOnly.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear");
  } finally {
    await context.close();
  }
  expect(seen.external).toEqual([]);
  expect(seen.csp).toEqual([]);
  await seen.save("agent-token");
});
