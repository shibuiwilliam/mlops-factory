import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { matchPath } from "react-router";
import { describe, expect, it } from "vitest";
import { OPERATION_NAMES } from "../api/operations";
import { GLOSSARY } from "../glossary";
import { GLOSSARY_LIMIT, OPERATION_GUIDE, SCREEN_NOTES, WALKTHROUGH } from "../gettingStarted/content";
import { NAV } from "../nav";
import { VIEW_ROUTES } from "../routes";
import { createApiClient, json, renderApp, scriptedFetch, NO_ACTOR } from "../testing";
import { killSwitch, readRoutes } from "../testFixtures";

const PAGE = "/getting-started";

async function open(path = PAGE, over = {}, who?: object, heading = "Getting Started") {
  const { fetch, calls } = scriptedFetch(readRoutes(over, who));
  const rendered = renderApp(createApiClient(fetch), path);
  await screen.findByRole("heading", { name: heading, level: 2 });
  return { calls, ...rendered };
}
const page = () => screen.getByTestId("getting-started");
const text = () => (page().textContent || "").replace(/\s+/g, " ");

const SECTIONS = [
  ["scope", "できること・できないこと"],
  ["walkthrough", "3分の案内"],
  ["project", "ProjectとModelの選び方"],
  ["chips", "説明チップ（ⓘ）の読み方"],
  ["formats", "数値と日時の読み方"],
  ["operating", "操作のしかた"],
  ["glossary", "用語集"],
] as const;

/** Every path the console serves (a detail route has a parameter; a link of this page never needs one). */
const SERVED = VIEW_ROUTES.map((r) => r.path);
const serves = (href: string) => {
  const path = href.split("?")[0] ?? "";
  return SERVED.some((pattern) => !pattern.includes(":") && matchPath(pattern, path) !== null);
};

/** Names of the operations that the Operations screen has a panel for, read from the chips of its panels. */
async function offeredOperations(): Promise<string[]> {
  const found = new Set<string>();
  for (const state of ["clear", "set"] as const) {
    const { unmount } = await open("/operations", { "GET /api/kill-switch": () => json(200, killSwitch(state)) }, undefined, "Operations");
    await waitFor(() => {
      expect(document.querySelectorAll(".action-panel").length).toBeGreaterThan(0);
    });
    for (const chip of document.querySelectorAll(".action-panel .heading-row [data-info-chip]")) {
      found.add((chip.getAttribute("data-info-chip") ?? "").replace(/^operation\./, ""));
    }
    unmount();
  }
  return [...found].sort();
}

describe("Getting Started: reachable and complete (Y19-S1)", () => {
  it("is the first entry of the navigation and opens from it", async () => {
    expect(NAV[0]).toEqual({ path: PAGE, label: "Getting Started", task: null });
    await open("/cases", {}, undefined, "Cases");
    const links = within(screen.getByRole("navigation", { name: "Views" })).getAllByRole("link");
    expect(links[0]?.textContent).toBe("Getting Started");
    fireEvent.click(links[0] as HTMLElement);
    expect(await screen.findByTestId("getting-started")).toBeTruthy();
    expect(screen.getByTestId("location").textContent).toBe(PAGE);
    expect(links[0]?.getAttribute("aria-current")).toBe("page");
  });

  it("is a route of the console, and every entry of the navigation has a route", () => {
    expect(SERVED).toContain(PAGE);
    for (const item of NAV) expect(SERVED, item.path).toContain(item.path);
  });

  it("shows every section, each with a heading and an explanation chip", async () => {
    await open();
    for (const [key, title] of SECTIONS) {
      const section = page().querySelector<HTMLElement>(`[data-section='${key}']`);
      expect(section, key).not.toBeNull();
      const heading = within(section as HTMLElement).getByRole("heading", { name: title, level: 3 });
      expect(heading.parentElement?.querySelector("[data-info-chip]"), title).not.toBeNull();
      expect((section?.textContent ?? "").length, title).toBeGreaterThan(title.length + 40);
    }
    // the map is the chart frame's own figure, with its heading and chip
    const map = page().querySelector("figure[data-chart='screen-map']");
    expect(map).not.toBeNull();
    expect(within(map as HTMLElement).getByRole("heading", { name: "Screen map" })).toBeTruthy();
    expect(map?.querySelector("[data-info-chip='concept.start_screen_map']")).not.toBeNull();
  });

  it("says what the console can and cannot do", async () => {
    await open();
    const cannot = within(screen.getByTestId("cannot-do")).getAllByRole("listitem").map((li) => li.textContent);
    for (const needle of ["生のメッセージ本文・画像・顧客履歴・評価ラベル", "受入評価", "モデルの昇格や配備", "permit", "評価基準・承認policy・予算上限", "ラベルの訂正・付与"]) {
      expect(cannot.some((line) => line.includes(needle)), needle).toBe(true);
    }
    expect(text()).toContain(`${String(OPERATION_NAMES.length)}つの操作`);
  });

  it("draws the map in the chart frame: a box per screen of the navigation, the same screens in its table, and the table toggle works", async () => {
    await open();
    const map = page().querySelector("figure[data-chart='screen-map']") as HTMLElement;
    const svg = map.querySelector("svg[role='img']");
    expect(svg?.querySelector("title")).not.toBeNull();
    expect(svg?.querySelector("desc")?.textContent).toContain(`Map of ${String(NAV.length)} screens`);
    const boxes = [...map.querySelectorAll("[data-screen]")].map((g) => g.getAttribute("data-screen"));
    expect(boxes).toEqual(NAV.map((n) => n.path));
    // a screen with no note would show "?" as its group
    expect(map.querySelectorAll("[data-group='?']")).toHaveLength(0);
    fireEvent.click(within(map).getByRole("button", { name: "Show as table" }));
    const table = within(map).getByRole("table");
    const rows = [...table.querySelectorAll("tbody tr")];
    expect(rows.map((r) => r.querySelector("th")?.textContent)).toEqual(NAV.map((n) => n.label));
    // the table names the same purposes the boxes were drawn with
    for (const item of NAV) expect(table.textContent).toContain(SCREEN_NOTES[item.path]?.purpose);
    fireEvent.click(within(map).getByRole("button", { name: "Show as chart" }));
    expect(map.querySelector("svg[role='img']")).not.toBeNull();
  });

  it("has a note for every screen of the navigation and for no other, short enough for its box", () => {
    expect(Object.keys(SCREEN_NOTES).sort()).toEqual(NAV.map((n) => n.path).sort());
    for (const [path, note] of Object.entries(SCREEN_NOTES)) {
      expect(note.purpose.length, path).toBeGreaterThan(2);
      expect(note.purpose.length, path).toBeLessThanOrEqual(16);
    }
  });

  it("every link of the page leads to a screen the console serves, in the picture's list, the table and the text", async () => {
    await open(`${PAGE}?project=fraud`);
    const check = () => {
      const links = [...page().querySelectorAll("a[href]")];
      expect(links.length).toBeGreaterThan(0);
      for (const a of links) {
        const href = a.getAttribute("href") ?? "";
        expect(href, href).toMatch(/^\/(?:[a-z]|\?|$)/);
        expect(serves(href), `${href} is not a screen the console serves`).toBe(true);
      }
      return links.map((a) => a.getAttribute("href") ?? "");
    };
    const inText = check();
    // the walkthrough's links, the operations link and every screen of the map; each keeps the Project of the address
    // (each in its own place: the map's list holds all of them, so a link that dropped the Project could hide behind it)
    const walk = within(screen.getByTestId("walkthrough")).getAllByRole("link").map((a) => a.getAttribute("href"));
    expect(walk).toEqual(WALKTHROUGH.map((step) => `${step.path}?project=fraud`));
    const operating = within(page().querySelector<HTMLElement>("[data-section='operating']") as HTMLElement).getAllByRole("link");
    expect(operating.map((a) => a.getAttribute("href"))).toEqual(["/operations?project=fraud"]);
    expect(inText).toContain("/operations?project=fraud");
    for (const item of NAV) expect(inText, item.path).toContain(`${item.path}?project=fraud`);
    const map = page().querySelector("figure[data-chart='screen-map']") as HTMLElement;
    fireEvent.click(within(map).getByRole("button", { name: "Show as table" }));
    check();
    expect(within(within(map).getByRole("table")).getAllByRole("link").map((a) => a.getAttribute("href"))).toEqual(NAV.map((n) => `${n.path}?project=fraud`));
  });

  it("every step of the walkthrough names a screen of the navigation, and the first one is the overview", () => {
    const known = new Set(NAV.map((n) => n.path));
    expect(WALKTHROUGH.length).toBeGreaterThanOrEqual(5);
    for (const step of WALKTHROUGH) expect(known.has(step.path), step.path).toBe(true);
    expect(WALKTHROUGH[0]?.path).toBe("/");
  });

  it("every step of the walkthrough begins with the name its link has", async () => {
    await open();
    const items = [...screen.getByTestId("walkthrough").querySelectorAll("li")];
    expect(items).toHaveLength(WALKTHROUGH.length);
    items.forEach((li, index) => {
      const label = li.querySelector("a")?.textContent ?? "\u0000";
      // the sentence after the link begins with the same name (a link to Overview does not introduce another screen's step)
      expect(li.textContent, label).toBe(`${label}：${WALKTHROUGH[index]?.text ?? ""}`);
      expect(WALKTHROUGH[index]?.text.startsWith(label), label).toBe(true);
    });
    // the Project is explained under the screen that shows it, not as a step with another screen's link
    expect(items[1]?.textContent).toContain("Projectで");
    expect(items[1]?.querySelector("a")?.textContent).toBe("Cases");
  });

  it("opens a screen from a link of the walkthrough", async () => {
    await open();
    const first = within(screen.getByTestId("walkthrough")).getAllByRole("link")[1] as HTMLElement;
    expect(first.textContent).toBe("Cases");
    fireEvent.click(first);
    await screen.findByRole("heading", { name: "Cases", level: 2 });
    expect(screen.getByTestId("location").textContent).toBe("/cases");
  });

  it("reads nothing itself, so a layout read that answers 503 (unreadable) leaves every section in place", async () => {
    const down = () => json(503, { error: "registry_unavailable", reasons: [] });
    await open(PAGE, { "GET /api/me": down, "GET /api/kill-switch": down });
    for (const [key] of SECTIONS) expect(page().querySelector(`[data-section='${key}']`), key).not.toBeNull();
    expect(page().querySelector("figure[data-chart='screen-map']")).not.toBeNull();
    expect(page().textContent).not.toMatch(/Unreadable|not measured/);
    expect([...screen.getByTestId("operation-list").querySelectorAll("li[data-operation]")]).toHaveLength(OPERATION_NAMES.length);
  });

  it("does not read the API for itself and sends no write", async () => {
    const { calls } = await open();
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(calls.every((c) => c.method === "GET")).toBe(true);
    // only the layout's reads: who operates, and the kill switch (no list, no detail, no operation)
    for (const c of calls) expect(["/api/me", "/api/kill-switch"], c.url).toContain(c.url.split("?")[0]);
  });
});

describe("Getting Started: the operations (Y19-S2)", () => {
  it("lists exactly the operations of the registry, once each, each with its chip and its sentence", async () => {
    await open();
    const items = [...screen.getByTestId("operation-list").querySelectorAll("li[data-operation]")];
    expect(items.map((li) => li.getAttribute("data-operation"))).toEqual([...OPERATION_NAMES]);
    for (const li of items) {
      const name = li.getAttribute("data-operation") as keyof typeof OPERATION_GUIDE;
      expect(li.querySelector(`[data-info-chip='${OPERATION_GUIDE[name].term}']`), name).not.toBeNull();
      expect(OPERATION_GUIDE[name].term).toBe(`operation.${name}`);
      expect(li.textContent).toContain(OPERATION_GUIDE[name].summary);
      expect(GLOSSARY[OPERATION_GUIDE[name].term], name).toBeDefined();
    }
    expect(Object.keys(OPERATION_GUIDE).sort()).toEqual([...OPERATION_NAMES].sort());
  });

  it("names the operations the Operations screen really offers (its panels), no more and no fewer", async () => {
    const offered = await offeredOperations();
    expect(offered).toEqual([...OPERATION_NAMES].sort());
    await open();
    const listed = [...screen.getByTestId("operation-list").querySelectorAll("li[data-operation]")].map((li) => li.getAttribute("data-operation") ?? "");
    expect([...listed].sort()).toEqual(offered);
  });

  it("says there is no login, who operations run as, and where a permit is issued instead", async () => {
    await open();
    const operating = page().querySelector("[data-section='operating']")?.textContent ?? "";
    expect(operating).toContain("ログインはありません");
    expect(operating).toContain("factory console serve --as <actor-id>");
    expect(operating).toContain("登録済みの人のactorがちょうど1人");
    expect(operating).toContain("閲覧だけで、操作の部品は無効");
    expect(operating).toContain("このMacで動くどのprocessも");
    expect(operating).toContain("閉じられません");
    expect(operating).toContain("tokenの更新");
    const permit = screen.getByTestId("permit-note").textContent;
    expect(permit).toContain("発行も失効もできません");
    // `factory permit` alone only prints its help: the sub-commands that act are named, with the token they need
    for (const command of ["factory permit issue", "factory permit revoke", "factory permit serve"]) expect(permit).toContain(command);
    expect(permit).not.toMatch(/factory permit(?! (?:issue|revoke|serve|actor-add))/);
    expect(permit).toContain("operator token");
    expect(permit).toContain("既定のportは:8200");
    expect(permit).toContain("起動したときだけ");
    expect(operating).toContain("factory permit actor-add --actor-id <id> --role <role>");
    expect(page().querySelector("[data-testid='cannot-do']")?.textContent).not.toMatch(/factory permit(?! (?:issue|revoke|serve|actor-add))/);
    // no operation of the page is a permit operation
    for (const li of screen.getByTestId("operation-list").querySelectorAll("li")) expect(li.textContent).not.toMatch(/permit/i);
  });

  it("names no login, no sign-in and nothing that reads the open operations as safe", async () => {
    await open();
    const all = text();
    expect(all).not.toMatch(/sign[ -]?in|sign[ -]?out|log[ -]?in|log[ -]?out|password|\bsession\b|credential|authenticated|anonymous|actor token/i);
    expect(all).not.toMatch(/\b(safe|safely|secure|secured|protected|trusted|guarded|authori[sz]ed)\b/i);
    for (const sentence of all.split("。")) {
      // a word of safety or protection may stand only in a sentence that denies it
      if (/安全|安心|保護|保証|セキュア/.test(sentence)) expect(sentence, sentence).toMatch(/ありません|できません|ない/);
      // the login is named only to say there is none
      if (/ログイン|サインイン/.test(sentence)) expect(sentence, sentence).toMatch(/ありません|ない/);
      // a permit is never something the console issues or revokes, unless the sentence says it cannot, or says where it is done
      if (/permit|配備許可/.test(sentence) && /発行|失効/.test(sentence)) expect(sentence, sentence).toMatch(/できません|ありません|行えません|CLI|:8200|factory permit|閲覧だけ/);
      // nothing the console cannot do is promised
      expect(sentence, sentence).not.toMatch(/受入評価を(?:実行|行)(?:できます|します)|昇格(?:できます|します)|(?:Blue\/Green|配備)を切り替(?:えられます|えます)/);
    }
  });

  it("says plainly that any process on this Mac can operate as the resolved actor: there is no login, and the role still decides", async () => {
    await open();
    const operating = page().querySelector("[data-section='operating']")?.textContent ?? "";
    expect(operating).toContain("呼び出す側の本人確認（ログイン）はありません");
    expect(operating).toContain("解決した操作主体として操作を依頼でき");
    expect(operating).toContain("人かagentかは区別されません");
    expect(operating).toContain("roleが許さない操作はbackendが403で拒みます");
    expect(operating).toContain("監査に残ります");
    // the old sentence said the permission checks do not protect: the policy does refuse by role, only the caller is not authenticated
    expect(text()).not.toContain("権限の確認による保護はありません");
    expect(text()).not.toMatch(/保護はありません/);
  });

  it("says that the role of the resolved actor decides which operation succeeds, and gives each operation its roles", async () => {
    await open();
    const can = page().querySelector("[data-section='scope']")?.textContent ?? "";
    expect(can).toContain("どの操作が成功するかは、操作主体のroleで決まります");
    expect(can).toContain("roleが許さない操作は、backendが403で拒みます");
    const roles: Record<string, string | null | undefined> = {};
    for (const li of screen.getByTestId("operation-list").querySelectorAll("li[data-operation]")) {
      roles[li.getAttribute("data-operation") ?? ""] = li.querySelector("[data-roles]")?.getAttribute("data-roles");
    }
    // a person with only the reviewer role cannot stop; one with only model_operator cannot record a review decision
    expect(roles).toEqual({
      stop: "model_operator factory_admin",
      resume: "model_operator factory_admin",
      cancel_job: "model_operator factory_admin",
      cancel_workflow: "model_operator factory_admin",
      review_decide: "reviewer",
    });
    expect(screen.getByTestId("operation-list").textContent).toContain("成功するrole：reviewer");
  });

  it("names the refusal when the registration of the operating actor changed after the start", async () => {
    await open();
    expect(page().querySelector("[data-section='operating']")?.textContent).toContain("subject_changed");
  });

  it("reads the same on a console that resolved nobody: the page does not change, the bar says read-only", async () => {
    await open(PAGE, {}, NO_ACTOR);
    await waitFor(() => {
      expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("disabled");
    });
    expect([...screen.getByTestId("operation-list").querySelectorAll("li[data-operation]")]).toHaveLength(OPERATION_NAMES.length);
    expect(page().querySelector("[data-section='operating']")?.textContent).toContain("閲覧だけで、操作の部品は無効");
  });
});

describe("Getting Started: numbers, times and the glossary", () => {
  it("shows the examples through the console's own formatting", async () => {
    await open();
    expect(screen.getByTestId("number-examples").textContent).toContain("0.166、1.001、<0.001");
    expect(screen.getByTestId("time-example").textContent).toBe("2026-11-26 09:30:00 (UTC)");
    const exact = [...screen.getByTestId("number-examples").querySelectorAll("[data-raw]")].map((n) => n.getAttribute("data-raw"));
    expect(exact).toEqual(["0.16569", "1.0005", "0.0004"]);
    // the page's own text holds no raw long decimal and no raw ISO time
    expect(text()).not.toMatch(/\d\.\d{4,}(?![\de])/);
    expect(text()).not.toMatch(/\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/);
  });

  it("explains the Project and Model and the chips with the real words of the controls", async () => {
    await open();
    const project = page().querySelector("[data-section='project']")?.textContent ?? "";
    for (const name of ["anomaly", "fraud", "forecast", "recommendation", "vision", "nlp", "All projects", "?project=", "Projectで絞られません"]) expect(project).toContain(name);
    expect(screen.getByLabelText("Project")).toBeTruthy();
    const chips = page().querySelector("[data-section='chips']")?.textContent ?? "";
    for (const key of ["Enter", "Space", "Esc", "意味・見方・注意・出典"]) expect(chips).toContain(key);
  });

  it("is the entrance to the glossary: it finds an entry by its name, its id or its meaning, and says how many", async () => {
    await open();
    const box = screen.getByTestId("glossary-lookup");
    const count = () => screen.getByTestId("glossary-count").textContent;
    expect(count()).toContain(`${String(Object.keys(GLOSSARY).length)}項目`);
    expect(screen.queryByTestId("glossary-results")?.children).toHaveLength(0);
    const input = within(box).getByLabelText("Search the glossary");
    fireEvent.change(input, { target: { value: "KILL SWITCH" } });
    const ids = () => [...screen.getByTestId("glossary-results").children].map((li) => li.getAttribute("data-glossary-id"));
    expect(ids()).toContain("operation.stop");
    expect(ids()).toContain("concept.kill_switch");
    for (const li of screen.getByTestId("glossary-results").children) {
      const id = li.getAttribute("data-glossary-id") ?? "";
      expect(li.textContent).toContain(GLOSSARY[id]?.meaning);
      expect(li.textContent).toContain(GLOSSARY[id]?.term);
    }
    fireEvent.change(input, { target: { value: "operation.cancel_job" } });
    expect(ids()).toEqual(["operation.cancel_job"]);
    expect(count()).toContain("1件に一致");
    fireEvent.change(input, { target: { value: "台帳のjob 1件を取り消す" } });
    expect(ids()).toContain("operation.cancel_job");
    fireEvent.change(input, { target: { value: "zzzz-no-such-term" } });
    expect(ids()).toEqual([]);
    expect(count()).toContain("一致する項目はありません");
  });

  it("announces the result to a screen reader when asked (Enter, leaving the field), not on every key", async () => {
    await open();
    const input = within(screen.getByTestId("glossary-lookup")).getByLabelText("Search the glossary");
    const announced = () => screen.getByTestId("glossary-announce").textContent;
    // the visible count is not a live region: typing does not make the screen reader speak
    expect(screen.getByTestId("glossary-count").closest("[role='status'], [aria-live]")).toBeNull();
    expect(screen.getByTestId("glossary-count").hasAttribute("role")).toBe(false);
    expect(screen.getByTestId("glossary-announce").getAttribute("role")).toBe("status");
    for (const value of ["s", "st", "sto", "stop"]) {
      fireEvent.change(input, { target: { value } });
      expect(announced()).toBe("");
    }
    fireEvent.keyDown(input, { key: "Enter" });
    expect(announced()).toMatch(/件に一致しました/);
    fireEvent.change(input, { target: { value: "zzzz-no-such-term" } });
    expect(announced()).toMatch(/件に一致しました/); // still the earlier answer: nothing new was announced
    fireEvent.blur(input);
    expect(announced()).toBe("一致する項目はありません。");
  });

  it("lists at most a bounded number of entries and says so", async () => {
    await open();
    fireEvent.change(within(screen.getByTestId("glossary-lookup")).getByLabelText("Search the glossary"), { target: { value: "a" } });
    expect(screen.getByTestId("glossary-results").children).toHaveLength(GLOSSARY_LIMIT);
    expect(screen.getByTestId("glossary-count").textContent).toContain(`先頭の${String(GLOSSARY_LIMIT)}件`);
  });

  it("keeps a hostile search text as text, and sends and stores nothing of it", async () => {
    const { calls, container } = await open();
    const before = calls.length;
    const hostile = '<img src=x onerror=alert(1)><script>alert(2)</script>"';
    fireEvent.change(screen.getByLabelText("Search the glossary"), { target: { value: hostile } });
    expect(screen.getByTestId("glossary-count").textContent).toContain(hostile.trim());
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("script")).toBeNull();
    expect(calls.length).toBe(before);
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
    expect(document.cookie).toBe("");
  });
});

describe("Getting Started: no secret, no raw data, no other control (Y19-S3)", () => {
  it("holds no secret, no token, no digest, no address of another origin and no raw record", async () => {
    await open();
    // (the serializer adds the XHTML namespace address to the root: not a link of the page)
    const all = new XMLSerializer().serializeToString(page()).replace(/ xmlns="[^"]*"/g, "");
    expect(all).not.toMatch(/fct_[A-Za-z0-9_-]{8,}|Bearer\s|sha256:[0-9a-f]{16}|[\w.+-]+@[\w-]+\.[a-z]{2,}/i);
    expect(all).not.toMatch(/https?:\/\/|\/\/[a-z0-9-]+\.[a-z]{2,}/i);
    expect(all).not.toMatch(/\s(?:src|srcset|style|onerror|onclick)=/i);
    expect(page().querySelector("img, iframe, script, form, canvas, [type='password']")).toBeNull();
    // nothing that looks like a message, an image or a history
    expect(all).not.toMatch(/\b(?:subject|body|message_text|image_bytes|customer_id)\b/i);
  });

  it("has no control that operates: the only fields are the search box and the explanation and chart buttons", async () => {
    await open();
    expect(page().querySelectorAll("input")).toHaveLength(1);
    expect(page().querySelector("button.danger, .action-panel, select, textarea")).toBeNull();
    for (const b of page().querySelectorAll("button")) {
      expect(b.classList.contains("info-chip-button") || b.classList.contains("chart-toggle"), b.outerHTML).toBe(true);
    }
  });
});
