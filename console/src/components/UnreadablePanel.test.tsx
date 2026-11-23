import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { notMeasured, refused } from "../testFixtures";
import { renderUi } from "../testing";
import { UnreadablePanel } from "./UnreadablePanel";

describe("UnreadablePanel", () => {
  it("says the list is unreadable, with the API's reason, and is not a table", () => {
    const { container } = renderUi(<UnreadablePanel what="running processes" reason={notMeasured("running_total", "unavailable")} />);
    const note = screen.getByRole("note");
    expect(note.getAttribute("data-unreadable")).toBe("true");
    expect(note.textContent).toContain("Unreadable: running processes");
    expect(note.textContent).toContain("not an empty list");
    expect(note.textContent).toContain("unavailable");
    expect(container.querySelector("table")).toBeNull();
  });

  it("a refused reason is shown as refused", () => {
    renderUi(<UnreadablePanel what="permits" reason={refused("total", "unreadable")} />);
    expect(screen.getByRole("note").textContent).toContain("refused");
  });
});
