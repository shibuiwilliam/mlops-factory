import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { useNavigate } from "react-router";
import { describe, expect, it } from "vitest";
import { App } from "../App";
import { NAV } from "../nav";
import { createApiClient, renderUi, scriptedFetch } from "../testing";
import { DIGEST_A, readRoutes } from "../testFixtures";
import { CASE_MODELS } from "./scope";

/** The whole app, with a way to step back and forward through the history like the browser's buttons. */
function History() {
  const navigate = useNavigate();
  return (
    <>
      <button type="button" onClick={() => void navigate(-1)}>
        history back
      </button>
      <button type="button" onClick={() => void navigate(1)}>
        history forward
      </button>
    </>
  );
}

function open(path: string) {
  const { fetch, calls } = scriptedFetch(readRoutes());
  const rendered = renderUi(
    <>
      <App />
      <History />
    </>,
    { api: createApiClient(fetch), path },
  );
  return { calls, ...rendered };
}

const location = () => screen.getByTestId("location").textContent;
const project = () => screen.getByLabelText<HTMLSelectElement>("Project");
const model = () => screen.queryByLabelText<HTMLSelectElement>("Model");
const choose = (select: HTMLSelectElement, value: string) => {
  fireEvent.change(select, { target: { value } });
};
const optionsOf = (select: HTMLSelectElement) => [...select.options].map((o) => o.textContent);
const scopedCalls = (calls: { url: string }[]) => calls.filter((c) => c.url.startsWith("/api/") && !/^\/api\/(me|csrf|health|kill-switch|activity\/now)/.test(c.url));

describe("the Project and Model selector", () => {
  it("is at the top of every page: before the view, with labelled selects, a first option All projects and the six cases", () => {
    for (const item of NAV) {
      const { unmount } = open(item.path);
      const bar = screen.getByTestId("scope-bar");
      const view = screen.getByRole("main", { name: "View" });
      // document order: the selector comes before the view, and the header comes before the selector
      expect(bar.compareDocumentPosition(view) & Node.DOCUMENT_POSITION_FOLLOWING, item.path).toBeTruthy();
      expect(optionsOf(project()), item.path).toEqual(["All projects", ...Object.keys(CASE_MODELS)]);
      expect(project().value).toBe("");
      expect(model(), item.path).toBeNull();
      unmount();
    }
  });

  it("is made of native selects with real labels and a chip beside each label, so it works from the keyboard", () => {
    open("/?project=fraud_demo");
    for (const name of ["Project", "Model"]) {
      const select = screen.getByLabelText(name);
      expect(select.tagName).toBe("SELECT");
      const label = document.querySelector(`label[for='${select.id}']`) as HTMLElement;
      expect(label.textContent).toBe(name);
      const wrapper = label.nextElementSibling as HTMLElement;
      expect(wrapper.classList.contains("info-chip")).toBe(true);
      const chip = wrapper.querySelector("[data-info-chip]") as HTMLElement;
      expect(chip.getAttribute("data-info-chip")).toBe(`control.${name.toLowerCase()}`);
      expect(chip.tagName).toBe("BUTTON");
    }
  });

  it("offers the models of the chosen project only, after All models of <project>", () => {
    open("/?project=fraud_demo");
    expect(optionsOf(model() as HTMLSelectElement)).toEqual(["All models of fraud_demo", ...CASE_MODELS.fraud_demo]);
    expect(CASE_MODELS.fraud_demo).toContain("lightgbm");
    expect(optionsOf(model() as HTMLSelectElement)).not.toContain("iforest");
  });

  it("writes the selection to the address, and All projects removes it (the other parameters stay)", () => {
    open("/models?limit=25");
    choose(project(), "fraud_demo");
    expect(location()).toBe("/models?limit=25&project=fraud_demo");
    choose(model() as HTMLSelectElement, "xgboost");
    expect(location()).toBe("/models?limit=25&project=fraud_demo&model=xgboost");
    choose(project(), "");
    expect(location()).toBe("/models?limit=25");
    expect(model()).toBeNull();
  });

  it("clears a model that the new project does not have, and keeps one that it has too", () => {
    open("/?project=anomaly_demo&model=iforest");
    choose(project(), "fraud_demo");
    expect(location()).toBe("/?project=fraud_demo");
    choose(model() as HTMLSelectElement, "xgboost");
    choose(project(), "forecast_demo");
    expect(location()).toBe("/?project=forecast_demo&model=xgboost");
    choose(project(), "anomaly_demo");
    expect(location()).toBe("/?project=anomaly_demo");
  });

  it("drops the page offset of a list when the selection changes (page 3 of one project is not page 3 of another)", () => {
    open("/models?limit=25&offset=50");
    choose(project(), "vision_demo");
    expect(location()).toBe("/models?limit=25&project=vision_demo");
  });

  it("is restored by the back and forward buttons", () => {
    open("/models");
    choose(project(), "fraud_demo");
    choose(model() as HTMLSelectElement, "lightgbm");
    expect(location()).toBe("/models?project=fraud_demo&model=lightgbm");
    fireEvent.click(screen.getByRole("button", { name: "history back" }));
    expect(location()).toBe("/models?project=fraud_demo");
    expect(project().value).toBe("fraud_demo");
    expect((model() as HTMLSelectElement).value).toBe("");
    fireEvent.click(screen.getByRole("button", { name: "history back" }));
    expect(location()).toBe("/models");
    expect(project().value).toBe("");
    expect(model()).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "history forward" }));
    fireEvent.click(screen.getByRole("button", { name: "history forward" }));
    expect(location()).toBe("/models?project=fraud_demo&model=lightgbm");
    expect(project().value).toBe("fraud_demo");
    expect((model() as HTMLSelectElement).value).toBe("lightgbm");
  });

  it("is the same after a reload or from a shared address: the address alone gives the selection", () => {
    const first = open("/release?project=recommendation_demo&model=item-cosine");
    expect(project().value).toBe("recommendation_demo");
    expect((model() as HTMLSelectElement).value).toBe("item-cosine");
    first.unmount();
    // a new page load with the copied address: nothing else is remembered
    open("/release?project=recommendation_demo&model=item-cosine");
    expect(project().value).toBe("recommendation_demo");
    expect((model() as HTMLSelectElement).value).toBe("item-cosine");
    expect(location()).toBe("/release?project=recommendation_demo&model=item-cosine");
  });

  it("keeps the selection when a navigation link is followed, and drops what belongs to the screen it leaves", () => {
    open("/models?project=fraud_demo&model=xgboost&limit=10");
    const nav = within(screen.getByRole("navigation", { name: "Views" }));
    fireEvent.click(nav.getByRole("link", { name: "Cases" }));
    expect(location()).toBe("/cases?project=fraud_demo&model=xgboost");
    fireEvent.click(nav.getByRole("link", { name: "Overview" }));
    expect(location()).toBe("/?project=fraud_demo&model=xgboost");
    choose(project(), "");
    fireEvent.click(nav.getByRole("link", { name: "Ledger" }));
    expect(location()).toBe("/ledger");
  });

  it("is also on a detail page, which says it is addressed by its id and is not filtered by Project", async () => {
    const { calls } = open(`/models/${DIGEST_A}?project=fraud_demo&model=xgboost`);
    expect(project().value).toBe("fraud_demo");
    const note = await screen.findByText(/not filtered by Project/, { selector: "[data-scope-detail] , [data-scope-detail] *" });
    expect(note.closest("[data-scope-detail]")).not.toBeNull();
    await screen.findByRole("heading", { name: "Candidate" });
    await waitFor(() => {
      expect(calls.some((c) => c.url === `/api/candidates/${DIGEST_A}`)).toBe(true);
    });
    // the page of a candidate has no project in its request, and the way back (the breadcrumb) keeps the selection
    expect(calls.filter((c) => c.url.startsWith("/api/candidates/")).every((c) => !c.url.includes("project"))).toBe(true);
    fireEvent.click(within(screen.getByRole("navigation", { name: "Breadcrumb" })).getByRole("link", { name: "Models" }));
    expect(location()).toBe("/models?project=fraud_demo&model=xgboost");
  });

  it("shows no detail note when nothing is selected", async () => {
    open(`/models/${DIGEST_A}`);
    await screen.findByRole("heading", { name: "Candidate" });
    expect(document.querySelector("[data-scope-detail]")).toBeNull();
  });
});

describe("an address with a value that cannot be used", () => {
  const notice = () => document.querySelector<HTMLElement>("[data-scope-ignored]");

  it("shows no notice for a good address", () => {
    open("/models?project=fraud_demo&model=xgboost");
    expect(notice()).toBeNull();
  });

  it.each([
    ["/models?project=nowhere", /project "nowhere" is not one of anomaly_demo, fraud/, "All projects"],
    ["/models?project=fraud_demo&project=anomaly_demo", /project was given 2 times/, "All projects"],
    ["/models?model=iforest", /model "iforest" needs a valid project/, "All projects"],
    ["/models?project=fraud_demo&model=iforest", /model "iforest" is not a model of fraud/, "fraud_demo"],
    ["/models?project=fraud_demo&model=xgboost&model=lightgbm", /model was given 2 times/, "fraud_demo"],
  ])("%s: falls back, says what was ignored and why, and sends nothing invalid", async (path, reason, shownProject) => {
    const { calls } = open(path);
    const box = notice();
    expect(box, "a visible notice").not.toBeNull();
    expect(box?.textContent).toMatch(reason);
    expect(box?.textContent).toContain("ignored");
    // announced: the notice is inside a status region (a polite live region that is there before the notice is)
    expect(box?.closest("[role='status']")?.getAttribute("data-testid")).toBe("scope-announce");
    // nothing to dismiss: the only button is the explanation chip, and the notice stays while the address is wrong
    expect([...(box?.querySelectorAll("button") ?? [])].every((b) => b.hasAttribute("data-info-chip"))).toBe(true);
    expect(box?.querySelector("[data-info-chip='concept.scope_ignored']")).not.toBeNull();
    // the selection fell back
    expect(project().value).toBe(shownProject === "All projects" ? "" : shownProject);
    expect(model() === null || model()?.value === "").toBe(true);
    // a list is read, and its request holds no unusable value
    await screen.findByRole("table", { name: "Candidates" });
    const reads = scopedCalls(calls);
    expect(reads.length).toBeGreaterThan(0);
    for (const call of reads) {
      const query = new URLSearchParams(call.url.split("?")[1] ?? "");
      expect(query.getAll("project").length, call.url).toBeLessThanOrEqual(1);
      expect(query.getAll("model").length, call.url).toBe(0);
      if (shownProject === "All projects") expect(query.has("project"), call.url).toBe(false);
      else expect(query.get("project"), call.url).toBe(shownProject);
    }
  });

  it("has its status region on every page, empty when the address is fine, so a notice that appears is announced", () => {
    open("/models?project=fraud_demo");
    const region = screen.getByTestId("scope-announce");
    expect(region.getAttribute("role")).toBe("status");
    expect(region.childElementCount).toBe(0);
    fireEvent.click(screen.getByRole("link", { name: "Cases" }));
    expect(region.childElementCount).toBe(0);
  });

  it("stays visible after a navigation link is followed, until the address itself is corrected", () => {
    open("/models?project=nowhere&model=iforest&limit=5");
    expect(notice()?.textContent).toContain('project "nowhere"');
    fireEvent.click(screen.getByRole("link", { name: "Cases" }));
    expect(location()).toBe("/cases?project=nowhere&model=iforest");
    expect(notice()?.textContent).toContain('project "nowhere"');
    expect(notice()?.textContent).toContain('model "iforest" needs a valid project');
    choose(project(), "");
    expect(location()).toBe("/cases");
    expect(notice()).toBeNull();
  });

  it("names a Case filter that the Project overrides, and carries it along so the notice stays", () => {
    open("/models?case=anomaly_demo&project=fraud_demo");
    expect(notice()?.querySelector("[data-problem='case_ignored']")?.textContent).toContain('case "anomaly_demo"');
    fireEvent.click(screen.getByRole("link", { name: "Ledger" }));
    expect(location()).toBe("/ledger?project=fraud_demo&case=anomaly_demo");
    expect(notice()?.querySelector("[data-problem='case_ignored']")).not.toBeNull();
    choose(project(), "fraud_demo");
    expect(notice()).toBeNull(); // a new selection settles it
    expect(location()).toBe("/ledger?project=fraud_demo");
  });

  it("lists at most five values of a repeated parameter and counts the rest, so a long address is not a long notice", () => {
    const many = Array.from({ length: 10_000 }, (_, i) => `project=p${String(i)}`).join("&");
    open(`/models?${many}`);
    const text = notice()?.textContent ?? "";
    expect(text).toContain("project was given 10000 times");
    expect(text).toContain("and 9995 more");
    expect(text).toContain('"p4"');
    expect(text).not.toContain('"p5"');
    expect(text.length).toBeLessThan(700);
  });

  it("shows control and bidirectional characters of a value as escapes, never as themselves", () => {
    const value = `a\u202Eb\u0000c\u200Bd\nz`;
    open(`/models?project=${encodeURIComponent(value)}`);
    const text = notice()?.textContent ?? "";
    expect(text).toContain("a\\u{202E}b\\u{0000}c\\u{200B}d\\u{000A}z");
    expect(["\u202e", "\u0000", "\u200b", "\n"].some((c) => text.includes(c))).toBe(false);
  });

  it("is not silent when the address is left alone, and goes when a selection is made", () => {
    open("/models?project=nowhere");
    expect(notice()).not.toBeNull();
    expect(location()).toBe("/models?project=nowhere"); // the address was not rewritten by itself
    choose(project(), "fraud_demo");
    expect(location()).toBe("/models?project=fraud_demo");
    expect(notice()).toBeNull();
  });

  it("shows a hostile value as text, bounded, and no element is made from it", () => {
    const hostile = encodeURIComponent(`<img src=x onerror=alert(1)>${"y".repeat(300)}`);
    open(`/models?project=${hostile}`);
    const box = notice() as HTMLElement;
    expect(box.querySelector("img")).toBeNull();
    expect(box.textContent).toContain("<img src=x");
    expect(box.textContent.length).toBeLessThan(600);
  });
});

describe("the browser's storage", () => {
  it("is not needed: with localStorage and sessionStorage throwing, the selector still works and nothing is written", () => {
    const blocked = {
      get() {
        throw new DOMException("blocked", "SecurityError");
      },
      configurable: true,
    };
    const originals = ["localStorage", "sessionStorage"].map((name) => [name, Object.getOwnPropertyDescriptor(window, name)] as const);
    for (const [name] of originals) Object.defineProperty(window, name, blocked);
    try {
      open("/models");
      choose(project(), "nlp_demo");
      choose(model() as HTMLSelectElement, "minilm-logreg");
      expect(location()).toBe("/models?project=nlp_demo&model=minilm-logreg");
      fireEvent.click(screen.getByRole("link", { name: "Cases" }));
      expect(location()).toBe("/cases?project=nlp_demo&model=minilm-logreg");
    } finally {
      for (const [name, descriptor] of originals) if (descriptor !== undefined) Object.defineProperty(window, name, descriptor);
    }
  });

  it("is not written to: after a selection both stores are empty", async () => {
    open("/models");
    await act(async () => {
      choose(project(), "fraud_demo");
      await Promise.resolve();
    });
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
  });
});
