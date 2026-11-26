import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { formatDateTime } from "../format";
import { StateTimeline, type TimelineEvent } from "./index";

const view = (events: TimelineEvent[]) => renderUi(<StateTimeline title="release states" term="concept.release_record" events={events} />);
const num = (el: Element | null, name: string) => Number(el?.getAttribute(name));

const EVENTS: TimelineEvent[] = [
  { id: "e1", status: "Contracted", at: "2026-11-21T07:30:00Z" },
  { id: "e2", status: "Exploring", at: 1_795_000_000 },
  { id: "e3", status: "Evaluating", at: null },
  { id: "e4", status: "Operating", at: "2026-11-22", current: true },
];

describe("StateTimeline", () => {
  it("keeps the recorded order (it is not sorted), top to bottom, with a numbered marker each", () => {
    const { container } = view([...EVENTS].reverse());
    const ids = Array.from(container.querySelectorAll("[data-event]")).map((g) => g.getAttribute("data-event"));
    expect(ids).toEqual(["e4", "e3", "e2", "e1"]);
    const ys = ids.map((id) => num(container.querySelector(`[data-event='${id}'] circle`), "cy"));
    ys.slice(1).forEach((y, i) => {
      expect(y).toBeGreaterThan(ys[i] ?? 0);
    });
    expect(Array.from(container.querySelectorAll(".chart-event-number")).map((n) => n.textContent.trim())).toEqual(["1", "2", "3", "4"]);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(Array.from(container.querySelectorAll("tbody tr")).map((r) => r.querySelectorAll("td")[0]?.textContent)).toEqual(["Operating (current)", "Evaluating", "Exploring", "Contracted"]);
  });

  it("prints every time in the console's format (a date stays a date); no raw ISO text", () => {
    const { container } = view(EVENTS);
    const time = (id: string) => container.querySelector(`[data-chart-time='${id}']`)?.textContent.trim();
    expect(time("e1")).toBe(formatDateTime("2026-11-21T07:30:00Z"));
    expect(time("e1")).toMatch(/^2026-11-21 07:30:00 \(UTC\)$/);
    expect(time("e2")).toBe(formatDateTime(1_795_000_000));
    expect(time("e4")).toBe("2026-11-22");
    expect(container.textContent).not.toMatch(/\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("[data-table-time='e1'] time")?.getAttribute("datetime")).toBe("2026-11-21T07:30:00.000Z");
  });

  it("a transition with no time says 'time not recorded' and has a dashed marker; nothing is made up", () => {
    const { container } = view(EVENTS);
    expect(container.querySelector("[data-chart-time='e3']")?.textContent.trim()).toBe("time not recorded");
    expect(container.querySelector("[data-event='e3'] circle")?.getAttribute("class")).toContain("chart-event-untimed");
    expect(container.querySelector("[data-event='e3']")?.getAttribute("data-timed")).toBe("no");
    expect(container.querySelector("[data-event='e1'] circle")?.getAttribute("class")).not.toContain("untimed");
    expect(container.querySelector("[data-chart-gaps]")?.textContent).toContain("Evaluating: time not recorded");
    for (const bad of ["", " ", null, undefined]) {
      const { container: c } = view([{ id: "x", status: "S", at: bad }]);
      expect(c.querySelector("[data-chart-time='x']")?.textContent.trim()).toBe("time not recorded");
    }
  });

  it("an unreadable time is said to be invalid, with the original, not shown as a date", () => {
    const { container } = view([{ id: "x", status: "S", at: "last tuesday" }]);
    expect(container.querySelector("[data-chart-time='x']")?.textContent.trim()).toBe("invalid date: last tuesday");
  });

  it("the current state has a double ring and the word 'current'", () => {
    const { container } = view(EVENTS);
    expect(container.querySelector("[data-event='e4'] .chart-event-current")).not.toBeNull();
    expect(container.querySelector("[data-event='e4'] [data-label-id]")?.textContent).toContain("(current)");
    expect(container.querySelector("[data-event='e1'] .chart-event-current")).toBeNull();
    expect(container.querySelector("desc")?.textContent).toContain("Operating (2026-11-22), current");
  });

  it("a note is shown cut with the whole in a title; one event has no spine", () => {
    const note = "a note that is much longer than the width of the timeline allows it to be ".repeat(2);
    const { container } = view([{ id: "x", status: "S", at: 1_795_000_000, note }]);
    expect(container.querySelector(".chart-note")?.textContent).toContain("…");
    expect(container.querySelector(".chart-note title")?.textContent).toBe(note);
    expect(container.querySelector(".chart-spine")).toBeNull();
    expect(view(EVENTS).container.querySelector(".chart-spine")).not.toBeNull();
  });
});
