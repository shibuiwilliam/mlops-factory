import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { ExternalLink } from "./ExternalLink";

function show(base: string, path: string, routing?: "hash" | "path") {
  return renderUi(
    <ExternalLink base={base} path={path} tool="mlflow" title="opens a tool" routing={routing}>
      open it
    </ExternalLink>,
  );
}

describe("ExternalLink (Y41): the only external anchor", () => {
  it("makes one anchor to a loopback address, in a new tab that is told nothing of this one", () => {
    show("http://127.0.0.1:5001", "/experiments/1");
    const a = screen.getByRole("link", { name: "open it" });
    expect(a.getAttribute("href")).toBe("http://127.0.0.1:5001/#/experiments/1");
    expect(a.getAttribute("rel")).toBe("noopener noreferrer");
    expect(a.getAttribute("target")).toBe("_blank");
    expect(a.getAttribute("data-external-link")).toBe("open");
    expect(document.querySelector("iframe, embed, object, script")).toBeNull();
  });

  it.each([
    ["http://127.0.0.1@evil.example", "/x"],
    ["http://127.0.0.1.evil.example", "/x"],
    ["http://2130706433", "/x"],
    ["http://0x7f000001", "/x"],
    ["http://[::ffff:127.0.0.1]", "/x"],
    ["javascript:alert(1)", "/x"],
    ["data:text/html,x", "/x"],
    ["http://127.0.0.1:5001", "//evil.example"],
    ["http://127.0.0.1:5001", "/a/../b"],
    ["http://127.0.0.1:5001", "javascript:alert(1)"],
  ])("makes no anchor for %s %s: it says so in a sentence", (base, path) => {
    show(base, path);
    expect(document.querySelector("a")).toBeNull();
    expect(document.querySelector("[data-external-link='refused']")?.textContent).toMatch(/not a loopback address/);
  });

  it("a tool that routes on the path (Y42) gets the path itself, with the same rules", () => {
    show("http://127.0.0.1:17234", "/namespaces/default/workflows/w1", "path");
    const a = screen.getByRole("link", { name: "open it" });
    expect(a.getAttribute("href")).toBe("http://127.0.0.1:17234/namespaces/default/workflows/w1");
    expect(a.getAttribute("rel")).toBe("noopener noreferrer");
    expect(a.getAttribute("target")).toBe("_blank");
  });

  it.each([
    ["http://127.0.0.1@evil.example", "/x"],
    ["http://127.0.0.1:17234", "//evil.example"],
    ["http://127.0.0.1:17234", "/a/../b"],
    ["http://127.0.0.1:17234", "/a?b=1"],
    ["http://127.0.0.1:17234", "/a#b"],
    ["http://127.0.0.1:17234", "/"],
    ["http://127.0.0.1:17234", "javascript:alert(1)"],
  ])("makes no anchor for %s %s on a path-routed tool: it says so in a sentence", (base, path) => {
    show(base, path, "path");
    expect(document.querySelector("a")).toBeNull();
    expect(document.querySelector("[data-external-link='refused']")?.textContent).toMatch(/not a loopback address/);
  });
});
