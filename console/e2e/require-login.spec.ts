import { expect, test } from "@playwright/test";
import { BASE_URL_REQUIRE_LOGIN, TOKEN_HUMAN } from "./env";
import { watch } from "./helpers";

/**
 * `factory console serve --require-login` (ADR-0072 decision 6): the console as it was before reading was opened. The
 * Python check starts a second console process over the same project with that option; this spec runs against it.
 * Reading needs a session too: every read answers 401, the page is the full sign-in view and nothing else of the
 * console (no navigation, no notice, no data) is shown until the person signs in.
 */
test.use({ baseURL: BASE_URL_REQUIRE_LOGIN });

const READS = [
  "/api/me",
  "/api/overview",
  "/api/cases",
  "/api/candidates",
  "/api/releases",
  "/api/inference",
  "/api/ledger/jobs",
  "/api/kill-switch",
  "/api/pipelines",
  "/api/tuning",
  "/api/openapi.json",
];

test("with --require-login every read is refused, the page is the sign-in view, and signing in opens the console", async ({
  page,
  context,
}) => {
  expect(BASE_URL_REQUIRE_LOGIN, "the require-login console's address (E2E_BASE_URL_REQUIRE_LOGIN) was not given").not.toBe("");
  const origin = new URL(BASE_URL_REQUIRE_LOGIN).origin;
  const seen = await watch(page, origin);

  await test.step("the page is the whole-page sign-in view and shows nothing of the console", async () => {
    await page.goto("/");
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("MLOps Factory console");
    await expect(page.getByLabel("Actor token")).toHaveAttribute("type", "password");
    await expect(page.locator("main")).toContainText("needs a sign-in to show anything");
    await expect(page.getByTestId("anonymous-notice")).toHaveCount(0);
    await expect(page.getByTestId("who")).toHaveCount(0);
    await expect(page.getByRole("navigation", { name: "Views" })).toHaveCount(0);
    await expect(page.getByRole("dialog")).toHaveCount(0);
    // a deep link is the same wall: no screen, no table of candidates
    await page.goto("/#/models");
    await expect(page.getByLabel("Actor token")).toBeVisible();
    await expect(page.locator("main tr[data-integrity]")).toHaveCount(0);
    await page.goto("/#/operations");
    await expect(page.getByLabel("Actor token")).toBeVisible();
    await expect(page.locator(".action-panel")).toHaveCount(0);
  });

  await test.step("every read answers 401 to this browser, the health check stays open", async () => {
    for (const path of READS) {
      const response = await page.request.get(`${origin}${path}`);
      expect(response.status(), path).toBe(401);
      expect(((await response.json()) as { error: string }).error, path).toBe("not_authenticated");
    }
    expect((await page.request.get(`${origin}/api/health`)).status()).toBe(200);
    expect((await context.cookies()).map((c) => c.name)).toEqual([]); // a refusal sets no cookie
  });

  await test.step("a wrong token: the fixed sentence and the HTTP status, nothing of the server's reasons", async () => {
    await page.goto("/");
    await page.getByLabel("Actor token").fill("fct_this-is-not-a-registered-token-0123456789");
    await page.getByRole("button", { name: "Sign in" }).click();
    const alert = page.getByRole("alert");
    await expect(alert).toContainText("Could not sign in");
    await expect(alert).toContainText("HTTP 401");
    await expect(alert).not.toContainText("invalid_credentials");
    await expect(page.getByLabel("Actor token")).toHaveValue("");
    await expect(page.getByRole("navigation", { name: "Views" })).toHaveCount(0);
    expect((await context.cookies()).map((c) => c.name)).toEqual([]);
  });

  await test.step("the human's token opens the console, and the reads then answer; signing out closes it again", async () => {
    await page.getByLabel("Actor token").fill(TOKEN_HUMAN);
    await page.getByRole("button", { name: "Sign in" }).click();
    await expect(page.getByTestId("who")).toContainText("operator");
    await expect(page.getByTestId("anonymous-notice")).toHaveCount(0); // signed in: no read-only notice
    await expect(page.getByRole("navigation", { name: "Views" })).toBeVisible();
    await page.goto("/#/models");
    await expect(page.locator("main tr[data-integrity]").first()).toBeVisible();
    expect((await page.request.get(`${origin}/api/overview`)).status()).toBe(200);
    const cookies = (await context.cookies()).filter((c) => c.name.startsWith("fct_console_"));
    expect(cookies).toHaveLength(1);
    expect(cookies[0]?.httpOnly).toBe(true);
    expect(cookies[0]?.sameSite).toBe("Strict");
    await page.getByRole("button", { name: "Sign out" }).click();
    await expect(page.getByLabel("Actor token")).toBeVisible(); // back to the wall, not to an anonymous view
    await expect(page.getByTestId("anonymous-notice")).toHaveCount(0);
    expect((await page.request.get(`${origin}/api/overview`)).status()).toBe(401);
    expect((await page.request.get(`${origin}/api/me`)).status()).toBe(401);
  });

  expect(seen.external, "requests to another origin").toEqual([]);
  expect(seen.csp, "CSP violations reported to the console").toEqual([]);
  expect(seen.pageErrors, "uncaught script errors").toEqual([]);
  expect(seen.dialogs, "alert, confirm or prompt dialogs").toEqual([]);
  await seen.save("require-login");
});
