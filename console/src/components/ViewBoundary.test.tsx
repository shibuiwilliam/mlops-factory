import { fireEvent, screen } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { en } from "../i18n/messages/en";
import { ja } from "../i18n/messages/ja";
import { renderUi } from "../testing";
import { ViewBoundary } from "./ViewBoundary";

function Thrower(): never {
  throw new Error("SECRET-DETAIL-OF-THE-VIEW");
}

describe("ViewBoundary", () => {
  beforeEach(() => {
    vi.spyOn(console, "error").mockImplementation(() => undefined); // React reports a caught render error there
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("shows a view that renders", () => {
    renderUi(
      <ViewBoundary>
        <p>the view</p>
      </ViewBoundary>,
    );
    expect(screen.getByText("the view")).toBeTruthy();
    expect(document.querySelector("[data-view-failed]")).toBeNull();
  });

  it("says only the view failed, keeps what is around it, and does not show the error's own text", () => {
    renderUi(
      <>
        <p data-testid="bar">Operations are open: they run as alice (reviewer).</p>
        <ViewBoundary>
          <Thrower />
        </ViewBoundary>
      </>,
    );
    expect(screen.getByTestId("bar")).toBeTruthy();
    const failed = screen.getByRole("alert");
    expect(failed.getAttribute("data-view-failed")).toBe("true");
    expect(failed.textContent).toContain("This screen failed to render.");
    expect(document.body.textContent).not.toContain("SECRET-DETAIL-OF-THE-VIEW");
  });

  it("is cleared by moving to another view (a new key), which renders", () => {
    function Host() {
      const [route, setRoute] = useState("bad");
      return (
        <>
          <button
            type="button"
            onClick={() => {
              setRoute("good");
            }}
          >
            go
          </button>
          <ViewBoundary key={route}>{route === "bad" ? <Thrower /> : <p>the other view</p>}</ViewBoundary>
        </>
      );
    }
    renderUi(<Host />);
    expect(screen.getByRole("alert")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "go" }));
    expect(screen.getByText("the other view")).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("says it in the language of the address, from the catalog, and still not the error's own text", () => {
    renderUi(
      <ViewBoundary>
        <Thrower />
      </ViewBoundary>,
      { path: "/x?lang=ja" },
    );
    const failed = screen.getByRole("alert");
    expect(failed.querySelector("strong")?.textContent).toBe(ja["shell.view_failed.title"]);
    expect(failed.querySelector("p")?.textContent).toBe(ja["shell.view_failed.body"]);
    expect(failed.textContent).not.toContain(en["shell.view_failed.title"]);
    expect(document.body.textContent).not.toContain("SECRET-DETAIL-OF-THE-VIEW");
  });
});
