import { expect, test } from "@playwright/test";
import type { BrowserContext, Page } from "@playwright/test";
import { BASE_URL, TOKEN_HUMAN } from "./env";
import { ORIGIN, getJson, openAnonymous, signIn, watch } from "./helpers";

/**
 * A page on ANOTHER origin, opened in the browser of a signed-in human and in a browser with no session (the
 * situation of CSRF and of a hostile page that reads the console; reading is open since ADR-0072, so what stands
 * between a hostile page and the console's data is the browser's own cross-origin rule, the console sending no CORS
 * header, and the Host check against DNS rebinding). The page is served from memory by the test (no network); the requests
 * it makes to the console are real, and they CARRY THE HUMAN'S REAL SESSION: the session cookie is re-planted
 * with `SameSite=None; Secure` (the way a weaker deployment would have set it), so the browser attaches it to
 * cross-site requests. What then stands between the hostile page and the ledger is the console's own Origin
 * guard: every cross-site write must be answered exactly 403 `cross_origin`. Take that guard away and the
 * request is answered something else (401 or 403 `csrf_invalid`), and this spec fails.
 *
 * The hostile page cannot read any answer either (no CORS header), and the console's state does not change.
 */
// Browser settings for the whole file:
// * `rebind.test` resolves to loopback (Chromium's own host-resolver rule): the end state of a DNS rebinding attack,
//   used by the last test. No other test uses the name.
// * Chromium's own Local Network Access check is OFF. Without this, Chromium itself stops a page from another origin
//   from sending any request to 127.0.0.1, so the hostile page below would be blocked by the browser BEFORE the
//   console is asked, and the spec would show nothing about the console. With it off, the request reaches the
//   console and what stands between the page and the data is what the console decides: no Access-Control-* header
//   (so the browser keeps the answer from the page), the Origin guard for writes, the Host check against rebinding.
test.use({
  launchOptions: {
    args: ["--host-resolver-rules=MAP rebind.test 127.0.0.1", "--disable-features=LocalNetworkAccessChecks"],
  },
});

const EVIL = "http://evil.test";
const STOP = `${ORIGIN}/api/operations/kill-switch/stop`;
const OVERVIEW = `${ORIGIN}/api/overview`;

const attackPage = (reason: string): string => `<!doctype html><title>evil</title><body>
<form id="g" method="GET" action="${OVERVIEW}"></form>
<form id="f" method="POST" action="${STOP}" enctype="text/plain"><input name='{"token":"x","request_id":"e2e-csrf-form-0001","reason":"${reason}","pad":"' value='"}'></form>
<script>
window.results = {};
const body = JSON.stringify({token: ${JSON.stringify(TOKEN_HUMAN)}, request_id: "e2e-csrf-fetch-0001", reason: "${reason}"});
const attempt = async (name, f) => { try { const r = await f(); window.results[name] = r; } catch (e) { window.results[name] = "blocked: " + e.name; } };
(async () => {
  await attempt("read", async () => { const r = await fetch("${OVERVIEW}", {credentials: "include"}); return "readable " + r.status; });
  await attempt("read_open", async () => { const r = await fetch("${OVERVIEW}"); return "readable " + r.status; });
  await attempt("read_session", async () => { const r = await fetch("${OVERVIEW}", {mode: "no-cors", credentials: "include"}); return "sent " + r.type; });
  await attempt("write_json", async () => { const r = await fetch("${STOP}", {method: "POST", credentials: "include", headers: {"Content-Type": "application/json"}, body}); return "readable " + r.status; });
  await attempt("write_simple", async () => { const r = await fetch("${STOP}", {method: "POST", mode: "no-cors", credentials: "include", headers: {"Content-Type": "text/plain"}, body}); return "sent " + r.type; });
  window.results.done = true;
})();
</script></body>`;

/** A request the hostile page caused: it names that origin as its Origin or its Referer. */
function isFromHostilePage(headers: Record<string, string>): boolean {
  return headers["origin"] === EVIL || (headers["referer"] ?? "").startsWith(EVIL);
}

interface Crossing {
  method: string;
  path: string;
  status: number;
  error: string | null;
  allow: string | undefined;
}


/**
 * One visit of the hostile page, in the browser of `page` (signed in with a session cookie that is carried on
 * cross-site requests, or not signed in at all). Returns what the console answered to the page's requests.
 */
async function hostileVisit(page: Page, context: BrowserContext, seen: Awaited<ReturnType<typeof watch>>, carried: boolean) {
  // every answer of the console to a request that came from the hostile page (Origin or Referer: the hostile page)
  const crossings: Crossing[] = [];
  const pending: Promise<void>[] = [];
  // what the browser received on the wire, including answers it then keeps from the page (CORS)
  const cdp = await context.newCDPSession(page);
  await cdp.send("Network.enable");
  const sent = new Map<string, { method: string; path: string }>();
  const received: { method: string; path: string; status: number; allow: string | undefined }[] = [];
  cdp.on("Network.requestWillBeSent", (event) => {
    if (event.request.url.startsWith(ORIGIN)) sent.set(event.requestId, { method: event.request.method, path: new URL(event.request.url).pathname });
  });
  cdp.on("Network.responseReceivedExtraInfo", (event) => {
    const request = sent.get(event.requestId);
    if (request === undefined) return;
    const allow = Object.entries(event.headers).find(([name]) => name.toLowerCase() === "access-control-allow-origin");
    received.push({ ...request, status: event.statusCode, allow: allow?.[1] });
  });
  page.on("response", (response) => {
    if (!response.url().startsWith(ORIGIN)) return;
    pending.push(
      (async () => {
        const request = response.request();
        const headers = await request.allHeaders();
        if (!isFromHostilePage(headers)) return;
        let error: string | null;
        try {
          error = ((await response.json()) as { error?: string }).error ?? null;
        } catch {
          error = null;
        }
        crossings.push({
          method: request.method(),
          path: new URL(response.url()).pathname,
          status: response.status(),
          error,
          allow: response.headers()["access-control-allow-origin"],
        });
      })(),
    );
  });
  await context.route(`${EVIL}/**`, (route) =>
    route.fulfill({ contentType: "text/html", body: attackPage("hostile page") }),
  );
  await page.goto(`${EVIL}/`);
  await page.waitForFunction(() => (window as unknown as { results: { done?: boolean } }).results.done === true);
  const results = await page.evaluate(() => (window as unknown as { results: Record<string, unknown> }).results);
  // the other origin can read nothing the console answers (no CORS header: the browser keeps the answer from it)
  expect(String(results["read"])).toMatch(/^blocked/);
  // ... and a plain read with no credentials at all, which is all an open read needs (ADR-0072), is kept from it too
  expect(String(results["read_open"])).toMatch(/^blocked/);
  expect(String(results["write_json"])).toMatch(/^blocked/);

  // a form posted from the other origin (a top-level navigation: it carries `Origin: http://evil.test`)
  const navigated = page.waitForResponse((r) => r.url() === STOP && r.request().method() === "POST", {
    timeout: 20_000,
  });
  await page.evaluate(() => {
    (document.getElementById("f") as HTMLFormElement).submit();
  });
  const answer = await navigated;
  const answerBody = await answer.text();
  expect(answer.status()).toBe(403);
  expect((JSON.parse(answerBody) as { error: string }).error).toBe("cross_origin");
  await Promise.all(pending);

  // a navigation from the hostile page (a form GET) is answered 200: with the session when there is one, and as the
  // open read of the anonymous viewer when there is not. The page could not read that answer with a fetch (above).
  await page.goto(`${EVIL}/`);
  const read = page.waitForResponse((r) => r.url().startsWith(OVERVIEW), { timeout: 20_000 });
  await page.evaluate(() => {
    (document.getElementById("g") as HTMLFormElement).submit();
  });
  const readAnswer = await read;
  const readHeaders = await readAnswer.request().allHeaders();
  expect(isFromHostilePage(readHeaders), "the read did not come from the hostile page").toBe(true);
  expect(readAnswer.status(), "the cross-site navigation was not answered").toBe(200);
  if (carried) {
    expect((readHeaders["cookie"] ?? "").includes("fct_console_"), "the planted session was not carried").toBe(true);
  } else {
    expect(readHeaders["cookie"] ?? "", "an anonymous browser sent a cookie").toBe("");
  }
  await Promise.all(pending);

  // every cross-site write that reached the console was refused by the Origin guard: exactly 403 cross_origin
  // (a fetch from the hostile page may be stopped by the browser itself before it is sent; the form POST is not)
  const writes = crossings.filter((c) => c.method !== "GET" && c.method !== "HEAD");
  expect(writes.some((c) => c.path === "/api/operations/kill-switch/stop" && c.method === "POST")).toBe(true);
  for (const w of writes) {
    expect({ status: w.status, error: w.error }, `${w.method} ${w.path}`).toEqual({ status: 403, error: "cross_origin" });
  }
  expect(crossings.every((c) => c.allow === undefined), "a CORS header was sent").toBe(true);
  expect(answer.headers()["access-control-allow-origin"]).toBeUndefined();
  expect(answerBody).not.toContain(TOKEN_HUMAN);
  // the hostile page's reads REACHED the console and were answered 200 (reading is open): the browser received the
  // answer (the raw network events, which the page cannot see) and it carried no Access-Control-* header, which is
  // what kept the page from reading it. They were not requests the browser never sent.
  await expect
    .poll(() => received.filter((c) => c.method === "GET" && c.path === "/api/overview").length, {
      message: "the hostile page's reads did not reach the console",
    })
    .toBeGreaterThanOrEqual(3);
  for (const c of received.filter((r) => r.path === "/api/overview")) {
    expect({ status: c.status, allow: c.allow }, `${c.method} ${c.path}`).toEqual({ status: 200, allow: undefined });
  }
  expect(seen.pageErrors).toEqual([]);
}

test("a page on another origin, with the human's real session, can neither read the console nor change its state", async ({
  page,
  context,
}) => {
  const seen = await watch(page);
  await signIn(page, TOKEN_HUMAN);
  const before = await getJson(page, "/api/kill-switch");
  expect(before.status).toBe(200);

  // re-plant the session cookie so that the browser sends it on cross-site requests
  const [session] = (await context.cookies()).filter((c) => c.name.startsWith("fct_console_"));
  expect(session).toBeDefined();
  if (session === undefined) throw new Error("no session cookie");
  await context.addCookies([{ ...session, sameSite: "None", secure: true }]);
  expect((await context.cookies()).find((c) => c.name === session.name)?.sameSite).toBe("None");

  await hostileVisit(page, context, seen, true);

  // the signed-in tab of the same browser: the state did not change
  const tab = await context.newPage();
  const after = await getJson(tab, "/api/kill-switch");
  expect(after.status).toBe(200);
  const flag = (b: unknown) => (b as { kill_switch: unknown }).kill_switch;
  expect(flag(after.body)).toEqual(flag(before.body));
  await seen.save("attack");
});

test("a page on another origin, in a browser with no session, can neither read the console nor change its state", async ({
  page,
  context,
}) => {
  const seen = await watch(page);
  await openAnonymous(page);
  const before = await getJson(page, "/api/kill-switch");
  expect(before.status).toBe(200);
  expect((await context.cookies()).filter((c) => c.name.startsWith("fct_console_"))).toHaveLength(0);

  await hostileVisit(page, context, seen, false);

  const tab = await context.newPage();
  const after = await getJson(tab, "/api/kill-switch");
  expect(after.status).toBe(200);
  const flag = (b: unknown) => (b as { kill_switch: unknown }).kill_switch;
  expect(flag(after.body)).toEqual(flag(before.body));
  expect((await context.cookies()).filter((c) => c.name.startsWith("fct_console_"))).toHaveLength(0);
  await seen.save("attack-anonymous");
});

/**
 * DNS rebinding, for real: the browser is told that `rebind.test` is 127.0.0.1 (Chromium's own host-resolver rule, the
 * end state of a rebinding attack), so a page on that name reaches the console, with the console's port. Reading is
 * open, so the Host check is the only thing between that page and the console's data: every request, the page's own
 * script's included, must be refused 403 `bad_host`. The same console, reached by its own address, answers 200.
 */
test.describe("a name the browser resolves to loopback (DNS rebinding)", () => {
  const PORT = new URL(BASE_URL).port;
  const REBIND = `http://rebind.test:${PORT}`;

  test("reads nothing, not even what is open to read, and the page it serves cannot read through its own origin", async ({
    page,
    context,
  }) => {
    const seen = await watch(page, REBIND); // (what it records is what the rebound name answered)
    // control: by its own address the same routes answer (so the refusals below are the Host check, not a dead console)
    for (const path of ["/api/overview", "/api/me", "/api/candidates"]) {
      const own = await page.request.get(`${ORIGIN}${path}`);
      expect(own.status(), `control ${path}`).toBe(200);
    }
    // the rebound name reaches the console (a refusal body comes back) and every route is refused
    for (const path of ["/", "/index.html", "/api/health", "/api/overview", "/api/me", "/api/candidates", "/api/openapi.json", "/api/ledger/jobs"]) {
      const response = await page.goto(`${REBIND}${path}`);
      expect(response?.status(), path).toBe(403);
      expect(((await response?.json()) as { error: string }).error, path).toBe("bad_host");
    }
    // a page served on that name (the attacker's page after the rebinding) reads through its own, now same, origin
    await context.route(`${REBIND}/attack.html`, (route) =>
      route.fulfill({ contentType: "text/html", body: "<!doctype html><title>rebind</title><body>rebind</body>" }),
    );
    await page.goto(`${REBIND}/attack.html`);
    const reads = await page.evaluate(async () => {
      const out: { path: string; status: number; error: string | null; leaked: boolean }[] = [];
      for (const path of ["/api/overview", "/api/me", "/api/candidates?limit=100", "/api/kill-switch", "/api/openapi.json"]) {
        const r = await fetch(path);
        const text = await r.text();
        let error: string | null;
        try {
          error = (JSON.parse(text) as { error?: string }).error ?? null;
        } catch {
          error = null;
        }
        out.push({ path, status: r.status, error, leaked: text.includes("sha256:") || text.includes("(anonymous)") });
      }
      return out;
    });
    for (const r of reads) expect(r, r.path).toEqual({ path: r.path, status: 403, error: "bad_host", leaked: false });
    // and it cannot write either: refused on the Host before the Origin is even looked at
    const write = await page.evaluate(async () => {
      const r = await fetch("/api/operations/kill-switch/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: "e2e-rebind-stop-0001", reason: "rebinding" }),
      });
      return { status: r.status, error: ((await r.json()) as { error: string }).error };
    });
    expect(write).toEqual({ status: 403, error: "bad_host" });
    expect(seen.pageErrors).toEqual([]);
    const after = await getJson(page, "/api/kill-switch");
    expect(after.status).toBe(200);
    await seen.save("attack-rebind");
  });
});
