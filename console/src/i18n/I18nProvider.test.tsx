import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { Link, MemoryRouter, useLocation } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createApiClient } from "../api/client";
import { NAV } from "../nav";
import { ME, json, renderApp, renderUi, scriptedFetch } from "../testing";
import { readRoutes } from "../testFixtures";
import { I18nProvider, useLocale, useT } from "./I18nProvider";
import { LANGUAGE_LABEL } from "./LanguageSelect";
import { en } from "./messages/en";
import { ja } from "./messages/ja";

afterEach(() => {
  document.documentElement.lang = "en";
  document.title = "";
  vi.restoreAllMocks();
});

function Probe() {
  const t = useT();
  const { locale, setLocale } = useLocale();
  return (
    <div>
      <span data-testid="text">{t("shell.nav.cases")}</span>
      <span data-testid="locale">{locale}</span>
      <button
        onClick={() => {
          setLocale("ja");
        }}
      >
        to-ja
      </button>
      <button
        onClick={() => {
          setLocale("en");
        }}
      >
        to-en
      </button>
    </div>
  );
}

const locationText = () => screen.getByTestId("location").textContent;

describe("I18nProvider: the language is read from the address", () => {
  it("is English with no lang when the browser is English", () => {
    renderUi(<Probe />);
    expect(screen.getByTestId("locale").textContent).toBe("en");
    expect(screen.getByTestId("text").textContent).toBe("Cases");
  });

  it("is the language of the address", () => {
    renderUi(<Probe />, { path: "/x?lang=ja" });
    expect(screen.getByTestId("locale").textContent).toBe("ja");
    expect(screen.getByTestId("text").textContent).toBe("ケース");
  });

  it("is Japanese with no lang for a Japanese browser, and the address wins over the browser", () => {
    renderUi(
      <I18nProvider languages={["ja-JP"]}>
        <Probe />
      </I18nProvider>,
      { path: "/x" },
    );
    // renderUi already has a provider with an English browser: the inner one reads its own list
    expect(screen.getAllByTestId("locale").map((e) => e.textContent)).toEqual(["ja"]);
  });

  it("ignores an unknown, empty or repeated lang and uses the default", () => {
    for (const search of ["?lang=fr", "?lang=", "?lang=ja&lang=en", "?lang=%3Cb%3E"]) {
      const { unmount } = renderUi(<Probe />, { path: `/x${search}` });
      expect(screen.getByTestId("locale").textContent, search).toBe("en");
      unmount();
    }
  });

  it("the locale option of the test helper is the default and the address still wins", () => {
    const first = renderUi(<Probe />, { locale: "ja" });
    expect(screen.getByTestId("locale").textContent).toBe("ja");
    first.unmount();
    renderUi(<Probe />, { locale: "ja", path: "/x?lang=en" });
    expect(screen.getByTestId("locale").textContent).toBe("en");
  });

  it("sets <html lang> and the document title, and follows a change", async () => {
    renderUi(<Probe />, { path: "/x?lang=ja" });
    await waitFor(() => {
      expect(document.documentElement.lang).toBe("ja");
    });
    expect(document.title).toBe(ja["shell.title"]);
    fireEvent.click(screen.getByText("to-en"));
    await waitFor(() => {
      expect(document.documentElement.lang).toBe("en");
    });
    expect(document.title).toBe(en["shell.title"]);
  });

  it("setLocale writes lang to the address, replacing the entry and keeping the other parameters", async () => {
    renderUi(<Probe />, { path: "/models?project=fraud_demo&model=xgboost&limit=25" });
    fireEvent.click(screen.getByText("to-ja"));
    await waitFor(() => {
      expect(screen.getByTestId("locale").textContent).toBe("ja");
    });
    const search = new URLSearchParams(locationText().split("?")[1]);
    expect(Object.fromEntries(search)).toEqual({ project: "fraud_demo", model: "xgboost", limit: "25", lang: "ja" });
    expect(locationText().startsWith("/models?")).toBe(true);
  });

  it("a hook outside the provider is an error, not a silent default", () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => undefined);
    expect(() =>
      render(
        <MemoryRouter>
          <Probe />
        </MemoryRouter>,
      ),
    ).toThrow(/need an I18nProvider/);
    spy.mockRestore();
  });
});

describe("a link built without the language gets it back (a step forward, not a back step)", () => {
  function Where() {
    return <span data-testid="where">{useLocation().search}</span>;
  }

  it("keeps lang when a link to an address with no lang is followed", async () => {
    renderUi(
      <>
        <Link to="/elsewhere">go</Link>
        <Where />
      </>,
      { path: "/start?lang=ja" },
    );
    fireEvent.click(screen.getByText("go"));
    await waitFor(() => {
      expect(screen.getByTestId("where").textContent).toBe("?lang=ja");
    });
    expect(locationText()).toBe("/elsewhere?lang=ja");
  });

  it("does not invent a language when the address never had one", async () => {
    renderUi(<Link to="/elsewhere">go</Link>, { path: "/start" });
    fireEvent.click(screen.getByText("go"));
    await waitFor(() => {
      expect(locationText()).toBe("/elsewhere");
    });
  });
});

describe("the header of the console", () => {
  it("has a labelled language select with the two languages named as constants", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch));
    const header = screen.getByRole("banner");
    const select = within(header).getByLabelText<HTMLSelectElement>(LANGUAGE_LABEL);
    expect(LANGUAGE_LABEL).toBe("Language / 言語");
    expect(select.value).toBe("en");
    expect([...select.options].map((o) => [o.value, o.textContent])).toEqual([
      ["en", "English"],
      ["ja", "日本語"],
    ]);
    await screen.findByRole("heading", { name: "Overview" });
  });

  it("changing the language changes the address, <html lang>, the document title and the navigation text, and nothing else", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/ledger?project=anomaly_demo");
    const nav = () => screen.getByRole("navigation", { name: /Views|画面の一覧/ });
    await screen.findByRole("heading", { name: "Ledger" });
    fireEvent.change(screen.getByLabelText(LANGUAGE_LABEL), { target: { value: "ja" } });
    await waitFor(() => {
      expect(within(nav()).getAllByRole("link").map((a) => a.textContent)).toContain("台帳");
    });
    expect(document.documentElement.lang).toBe("ja");
    expect(document.title).toBe("MLOps Factory コンソール");
    expect(nav().getAttribute("aria-label")).toBe("画面の一覧");
    expect(screen.getByRole("main").getAttribute("aria-label")).toBe("画面");
    expect(locationText()).toBe("/ledger?project=anomaly_demo&lang=ja");
    expect(within(nav()).getAllByRole("link").map((a) => a.textContent)).toEqual(
      NAV.map((n) => ja[`shell.nav.${n.path === "/" ? "overview" : n.path.slice(1).replace("-", "_")}` as keyof typeof ja]),
    );
    // back to English
    fireEvent.change(screen.getByLabelText(LANGUAGE_LABEL), { target: { value: "en" } });
    await waitFor(() => {
      expect(within(nav()).getAllByRole("link").map((a) => a.textContent)).toContain("Ledger");
    });
    expect(locationText()).toBe("/ledger?project=anomaly_demo&lang=en");
    // no request carried the language
    expect(calls.length).toBeGreaterThan(0);
    for (const call of calls) {
      expect(call.url, call.url).not.toMatch(/lang/);
      expect(call.body ?? "").not.toMatch(/"lang"/);
    }
  });

  it("the who line and the not-found view follow the language, values stay as they are", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/nowhere?lang=ja");
    await waitFor(() => {
      expect(screen.getByTestId("who").textContent).toBe(`操作は ${ME.actor_id} · ${ME.role} として実行されます`);
    });
    expect(screen.getByRole("heading", { name: "見つかりません" })).toBeTruthy();
  });

  it("the navigation links carry lang (and the Project and Model) to every view", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/?project=fraud_demo&model=xgboost&lang=ja");
    const links = within(await screen.findByRole("navigation", { name: "画面の一覧" })).getAllByRole("link");
    expect(links).toHaveLength(NAV.length);
    for (const link of links) {
      const search = new URLSearchParams(link.getAttribute("href")?.split("?")[1]);
      expect(Object.fromEntries(search), link.textContent).toEqual({ project: "fraud_demo", model: "xgboost", lang: "ja" });
    }
  });

  it("a navigation link keeps no lang when the address has none or an unusable one", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/?lang=zz&lang=ja");
    const links = within(await screen.findByRole("navigation", { name: "Views" })).getAllByRole("link");
    for (const link of links) expect(link.getAttribute("href") ?? "").not.toContain("lang");
  });

  it("following a navigation link keeps the language", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/?lang=ja");
    fireEvent.click(await screen.findByRole("link", { name: "台帳" }));
    await waitFor(() => {
      expect(locationText()).toBe("/ledger?lang=ja");
    });
    expect(await screen.findByRole("heading", { name: "台帳" })).toBeTruthy();
  });

  it("changing the Project keeps the language", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/ledger?lang=ja");
    await screen.findByRole("heading", { name: "台帳" });
    fireEvent.change(screen.getByLabelText("プロジェクト"), { target: { value: "fraud_demo" } });
    await waitFor(() => {
      expect(locationText()).toContain("project=fraud_demo");
    });
    expect(new URLSearchParams(locationText().split("?")[1]).get("lang")).toBe("ja");
  });

  it("uses no browser storage and no cookie: nothing is written when the language changes", async () => {
    const setItem = vi.spyOn(Storage.prototype, "setItem");
    const removeItem = vi.spyOn(Storage.prototype, "removeItem");
    const cookie = vi.spyOn(document, "cookie", "set");
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/");
    await screen.findByRole("heading", { name: "Overview" });
    fireEvent.change(screen.getByLabelText(LANGUAGE_LABEL), { target: { value: "ja" } });
    await waitFor(() => {
      expect(document.documentElement.lang).toBe("ja");
    });
    expect(setItem).not.toHaveBeenCalled();
    expect(removeItem).not.toHaveBeenCalled();
    expect(cookie).not.toHaveBeenCalled();
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
  });
});

describe("the API client never sends the language", () => {
  it("builds each query from named fields: a lang smuggled into any query object is not sent", async () => {
    const reads = readRoutes();
    const { fetch, calls } = scriptedFetch(
      Object.fromEntries(Object.keys(reads).map((route) => [route, () => json(200, {})])),
    );
    const client = createApiClient(fetch);
    const page = { limit: 10, offset: 0, project: "anomaly_demo", model: "iforest", lang: "ja" } as never;
    const reads_ = [
      client.overview(page),
      client.cases(page),
      client.candidates(page),
      client.releases(page),
      client.operations(page),
      client.permits(page),
      client.experiments(page),
      client.inference(page),
      client.drift(page),
      client.feedback(page),
      client.reviewQueue(page),
      client.ledgerJobs(page),
      client.ledgerBudget(page),
      client.pipelines(page),
      client.tuning(page),
      client.development(page),
      client.asyncJobs(page),
      client.batchJobs(page),
    ];
    await Promise.allSettled(reads_); // the answers do not match the schema here; only what was SENT matters
    expect(calls).toHaveLength(reads_.length);
    for (const call of calls) {
      expect(call.url, call.url).toContain("project=anomaly_demo");
      expect(call.url, call.url).not.toMatch(/lang/);
    }
  });
});
