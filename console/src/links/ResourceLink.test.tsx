import { cleanup, fireEvent, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { AutoResourceLink, ResourceLink } from "./ResourceLink";

const DIGEST = `sha256:${"a1".repeat(32)}`;
const REL = `rel-${"b".repeat(64)}`;
const PERMIT = "permit-0123456789abcdef";

function show(ui: ReactNode, path = "/") {
  renderUi(ui, { path });
  return document.body;
}

describe("ResourceLink", () => {
  it("is a link to the detail screen of an id that has the shape, with its kind and id on it", () => {
    show(<ResourceLink kind="release" id={REL} />);
    const a = screen.getByRole("link", { name: REL });
    expect(a.getAttribute("href")).toBe(`/releases/${REL}`);
    expect(a.getAttribute("data-resource-kind")).toBe("release");
    expect(a.getAttribute("data-resource-id")).toBe(REL);
    expect(a.getAttribute("title")).toBe(`Open the release ${REL}`);
  });

  it("keeps the Project and Model of the address on a detail link", () => {
    show(<ResourceLink kind="permit" id={PERMIT} />, "/release?project=fraud_demo&model=xgboost&rel_offset=50");
    expect(screen.getByRole("link").getAttribute("href")).toBe(`/permits/${PERMIT}?project=fraud_demo&model=xgboost`);
  });

  it("a model sets the selection to its case and itself", () => {
    show(<ResourceLink kind="model" id="xgboost" owner="fraud_demo" />, "/cases?project=anomaly_demo");
    expect(screen.getByRole("link").getAttribute("href")).toBe("/models?project=fraud_demo&model=xgboost");
  });

  it("a digest is shown as a digest, linked, with its copy control beside the link and not in it", () => {
    show(<ResourceLink kind="candidate" id={DIGEST} />);
    const a = screen.getByRole("link");
    expect(a.getAttribute("href")).toBe(`/models/${DIGEST}`);
    expect(a.querySelector("code")?.getAttribute("title")).toBe(DIGEST);
    expect(a.querySelector("button")).toBeNull();
    expect(screen.getByRole("button", { name: "Copy the full digest" }).closest("a")).toBeNull();
    // one link, and the only other control is the copy button: one tab stop for the link
    expect(document.querySelectorAll("a")).toHaveLength(1);
  });

  it("has no chip and no control inside the link (one tab stop per link)", () => {
    show(<ResourceLink kind="job" id="job-0123456789abcdef" />);
    const a = screen.getByRole("link");
    expect(a.querySelector("button, [data-info-chip], input, select")).toBeNull();
    expect(document.querySelectorAll("button")).toHaveLength(0);
  });

  it("a value without the shape is text with the reason in words, not a link", () => {
    show(<ResourceLink kind="release" id="rel-1" />);
    expect(screen.queryByRole("link")).toBeNull();
    const plain = document.querySelector("[data-resource-link='no']") as HTMLElement;
    expect(plain.textContent).toContain("rel-1");
    expect(plain.querySelector("[data-resource-reason]")?.textContent).toContain("not shaped like a release id");
  });

  it("a marker is text, and its reason says the console showed only a marker", () => {
    show(<ResourceLink kind="candidate" id="text-sha256:0123456789abcdef" />);
    expect(screen.queryByRole("link")).toBeNull();
    expect(document.querySelector("[data-resource-reason]")?.textContent).toContain("marker");
  });

  it("a target known to be unreadable is text with the caller's reason, whatever its shape", () => {
    show(<ResourceLink kind="job" id="job-0123456789abcdef" unreadable="the job store cannot be read" />);
    expect(screen.queryByRole("link")).toBeNull();
    expect(document.querySelector("[data-resource-reason]")?.textContent).toContain("the job store cannot be read");
  });

  it("a hostile id is text and never an address, a handler or markup", () => {
    for (const id of ["javascript:alert(1)", "<img src=x onerror=alert(1)>", '" onmouseover="alert(1)', "https://evil.example/x"]) {
      cleanup();
      renderUi(<ResourceLink kind="job" id={id} />);
      expect(document.querySelector("a"), id).toBeNull();
      expect(document.querySelector("img"), id).toBeNull();
      expect(document.body.textContent).toContain(id);
    }
  });

  it("shows the words it is given instead of the id, still as a link", () => {
    show(
      <ResourceLink kind="case" id="anomaly_demo">
        the anomaly_demo case
      </ResourceLink>,
    );
    expect(screen.getByRole("link", { name: "the anomaly_demo case" }).getAttribute("href")).toBe("/cases/anomaly_demo");
  });

  it("following the link moves the router to the detail screen", () => {
    show(<ResourceLink kind="case" id="fraud_demo" />, "/cases?project=anomaly_demo");
    fireEvent.click(screen.getByRole("link"));
    expect(screen.getByTestId("location").textContent).toBe("/cases/fraud_demo?project=anomaly_demo");
  });
});

describe("AutoResourceLink", () => {
  it("links a value whose own shape names a kind, and leaves the rest as text", () => {
    show(
      <>
        <AutoResourceLink id={REL} /> | <AutoResourceLink id="kill-switch" />
      </>,
    );
    expect(screen.getAllByRole("link")).toHaveLength(1);
    expect(document.body.textContent).toContain("kill-switch");
  });
});
