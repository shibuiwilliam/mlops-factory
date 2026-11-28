import { act, fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { GLOSSARY, GLOSSARY_JA } from "../glossary";
import type { Locale } from "../i18n";
import { renderUi } from "../testing";
import { ChipAnnouncer, InfoChip, LegendScope, NameChip } from "./InfoChip";

function mount(locale: Locale = "en") {
  return renderUi(
    <>
      <InfoChip term="metric.average_precision" />
      <InfoChip term="operation.stop" />
      <NameChip kind="metric" name="no_such_metric_name" />
      <NameChip kind="word" name="no_such_word" />
      <ChipAnnouncer />
      <button type="button">outside</button>
    </>,
    { locale },
  );
}
const chip = (name: string) => screen.getByRole("button", { name });
const note = () => document.querySelector("[data-info-popover]");

describe("InfoChip: a button that explains one term", () => {
  it("is a native button named 'Explain: <term>', closed at first, with nothing open", () => {
    mount();
    const button = chip("Explain: Average Precision");
    expect(button.tagName).toBe("BUTTON");
    expect(button.getAttribute("type")).toBe("button");
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(button.hasAttribute("aria-describedby")).toBe(false);
    expect(button.hasAttribute("aria-controls")).toBe(false);
    expect(note()).toBeNull();
  });

  it("opens on a press (Enter and Space press a native button) and the note is read with the button", () => {
    mount();
    const button = chip("Explain: Average Precision");
    // a native button turns Enter and Space into a click in the browser; nothing here may swallow either key
    for (const key of ["Enter", " "]) {
      expect(fireEvent.keyDown(button, { key }), `keydown ${key} was not default-prevented`).toBe(true);
      expect(fireEvent.keyUp(button, { key }), `keyup ${key} was not default-prevented`).toBe(true);
    }
    expect(note()).toBeNull(); // a key alone opens nothing in jsdom: the click (what the browser makes of Enter) does
    fireEvent.click(button);
    expect(button.getAttribute("aria-expanded")).toBe("true");
    const popover = note() as HTMLElement;
    expect(popover.getAttribute("role")).toBe("note");
    expect(button.getAttribute("aria-describedby")).toBe(popover.id);
    expect(button.getAttribute("aria-controls")).toBe(popover.id);
    expect(document.getElementById(popover.id)).toBe(popover);
    // the note follows the button in the reading order
    expect(button.parentElement?.lastElementChild).toBe(popover);
  });

  it("shows exactly what the glossary holds, and where it comes from, as text (no link, no inline style)", () => {
    const { container } = mount("ja");
    fireEvent.click(chip("説明：Average Precision"));
    const entry = GLOSSARY_JA["metric.average_precision"];
    const text = (note() as HTMLElement).textContent;
    expect(entry).toBeDefined();
    for (const part of [entry?.meaning, entry?.reading, entry?.caution, entry?.source.doc, entry?.source.heading]) {
      expect(text).toContain(part);
    }
    for (const label of ["意味", "見方", "注意", "出典"]) expect(text).toContain(label);
    expect(text).toContain("合否・配備可否・原因の根拠にはなりません");
    expect(container.querySelector("a, [href], [style], img")).toBeNull();
  });

  it("closes on Escape and puts the focus back on its button", () => {
    mount();
    const button = chip("Explain: Average Precision");
    fireEvent.click(button);
    expect(document.activeElement).toBe(document.body); // the focus is not on the button: Escape must bring it back
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(note()).toBeNull();
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(button.hasAttribute("aria-describedby")).toBe(false);
    expect(document.activeElement).toBe(button);
  });

  it("other keys do not close it", () => {
    mount();
    fireEvent.click(chip("Explain: Average Precision"));
    for (const key of ["a", "Enter", "Tab", " "]) fireEvent.keyDown(document.body, { key });
    expect(note()).not.toBeNull();
  });

  it("closes when a press lands outside it, and stays open for a press inside its note", () => {
    mount();
    fireEvent.click(chip("Explain: Average Precision"));
    fireEvent.pointerDown(note() as HTMLElement);
    expect(note()).not.toBeNull();
    fireEvent.pointerDown(document.body);
    expect(note()).toBeNull();
  });

  it("closes when the keyboard focus moves away from it", () => {
    mount();
    const button = chip("Explain: Average Precision");
    fireEvent.click(button);
    act(() => {
      button.focus();
    });
    expect(note()).not.toBeNull();
    act(() => {
      chip("outside").focus();
    });
    expect(note()).toBeNull();
  });

  it("is never opened by hover or focus alone, and toggles shut when pressed again", () => {
    mount();
    const button = chip("Explain: Average Precision");
    fireEvent.mouseEnter(button);
    fireEvent.mouseOver(button);
    fireEvent.pointerEnter(button);
    act(() => {
      button.focus();
    });
    expect(note()).toBeNull();
    fireEvent.click(button);
    expect(note()).not.toBeNull();
    fireEvent.click(button);
    expect(note()).toBeNull();
  });

  it("keeps one chip open at a time", () => {
    mount();
    const first = chip("Explain: Average Precision");
    const second = chip("Explain: Stop (kill switch)");
    fireEvent.click(first);
    fireEvent.click(second);
    expect(document.querySelectorAll("[data-info-popover]")).toHaveLength(1);
    expect(first.getAttribute("aria-expanded")).toBe("false");
    expect(second.getAttribute("aria-expanded")).toBe("true");
  });

  it("an operation says what happens, who can run it, whether it can be undone and what is audited", () => {
    mount("ja");
    fireEvent.click(chip("説明：Stop (kill switch)"));
    const popover = note() as HTMLElement;
    const facts = Array.from(popover.querySelectorAll("[data-operation-fact]"), (el) => el.getAttribute("data-operation-fact"));
    expect(facts).toEqual(["happens", "who", "undo", "audit"]);
    for (const label of ["何が起きるか", "誰が実行できるか", "元に戻せるか", "監査に残るもの"]) expect(popover.textContent).toContain(label);
    expect(popover.textContent).toContain("このコンソールのport");
    expect(within(popover).queryByRole("button")).toBeNull();
  });

  it("an id with no entry is a visible chip that says so (a gap is never hidden)", () => {
    mount("ja");
    for (const id of ["metric.no_such_metric_name", "word.no_such_word"]) {
      const gap = screen.getByRole("button", { name: `説明：${id}` });
      expect(gap.getAttribute("data-info-missing")).toBe("true");
      fireEvent.click(gap);
      expect((note() as HTMLElement).textContent).toContain("説明は、用語集にまだありません");
      fireEvent.click(gap);
    }
  });

  it("announces the explanation in a polite status region that exists while closed and is filled on open", () => {
    mount();
    const region = screen.getByRole("status", { name: "Explanation" });
    expect(region.textContent).toBe("");
    expect(region.getAttribute("aria-live")).toBeNull(); // role=status is the polite live region (no aria-live attribute)
    fireEvent.click(chip("Explain: Average Precision"));
    const entry = GLOSSARY["metric.average_precision"];
    expect(region.textContent).toContain(entry?.term);
    expect(region.textContent).toContain(entry?.meaning);
    expect(region.textContent).toContain(entry?.caution);
    // the note stays what the button is described by
    expect(chip("Explain: Average Precision").getAttribute("aria-describedby")).toBe((note() as HTMLElement).id);
    fireEvent.click(chip("Explain: Stop (kill switch)"));
    expect(region.textContent).toContain("Stop (kill switch)");
    expect(region.textContent).not.toContain("Average Precision");
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(region.textContent).toBe("");
  });

  it("leaves nothing open when the open chip goes away", () => {
    const { unmount } = mount();
    fireEvent.click(chip("Explain: Average Precision"));
    unmount();
    mount();
    expect(note()).toBeNull();
    fireEvent.click(chip("Explain: Stop (kill switch)"));
    expect(document.querySelectorAll("[data-info-popover]")).toHaveLength(1);
  });
});

describe("LegendScope: one chip for the terms of a table", () => {
  it("lists what the table's marked cells say, announces it, and closes like any chip", () => {
    renderUi(
      <>
        <ChipAnnouncer />
        <LegendScope>
          <table>
            <tbody>
              <tr>
                <td data-legend="word.running">running</td>
                <td data-legend="word.running">running</td>
                <td data-legend="metric.profile">profile</td>
                <td data-legend="word.no_such_word">x</td>
              </tr>
            </tbody>
          </table>
        </LegendScope>
      </>,
      { locale: "ja" },
    );
    const legend = screen.getByRole("button", { name: "説明：この表の用語" });
    expect(legend.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(legend);
    const list = document.querySelector("[data-info-legend-list]") as HTMLElement;
    expect(list.getAttribute("role")).toBe("note");
    expect(legend.getAttribute("aria-describedby")).toBe(list.id);
    const items = Array.from(list.querySelectorAll("[data-legend-item]"), (e) => e.getAttribute("data-legend-item"));
    expect(items).toEqual(["word.running", "metric.profile", "word.no_such_word"]); // each term once, in table order
    expect(list.textContent).toContain(GLOSSARY_JA["word.running"]?.meaning);
    expect(list.textContent).toContain("説明は、用語集にまだありません");
    expect(screen.getByRole("status", { name: "説明" }).textContent).toContain("3件");
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(document.querySelector("[data-info-legend-list]")).toBeNull();
    expect(document.activeElement).toBe(legend);
  });

  it("makes the words inside it chip-free (the legend is the one tab stop)", () => {
    renderUi(
      <LegendScope>
        <NameChip kind="word" name="running" />
      </LegendScope>,
    );
    expect(document.querySelectorAll("[data-info-chip]")).toHaveLength(1);
  });
});
