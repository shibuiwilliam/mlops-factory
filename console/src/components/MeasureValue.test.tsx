import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { DIGEST_A, measured, notMeasured, refused } from "../testFixtures";
import { renderUi } from "../testing";
import { MeasureList, MeasureValue } from "./MeasureValue";
import { StateBadge } from "./StateBadge";

describe("MeasureValue renders the state of every measure", () => {
  it("measured: shows the state and the value with its unit", () => {
    const { container } = renderUi(<MeasureValue measure={measured("latency_p95", 12.5, "ms")} />);
    const cell = container.querySelector("[data-state]");
    expect(cell?.getAttribute("data-state")).toBe("measured");
    expect(cell?.textContent).toContain("measured");
    expect(cell?.textContent).toContain("12.5 ms");
  });

  it("measured zero is shown as 0 (a real measurement), with the state next to it", () => {
    const { container } = renderUi(<MeasureValue measure={measured("errors", 0)} />);
    const cell = container.querySelector("[data-state]");
    expect(cell?.getAttribute("data-state")).toBe("measured");
    expect(cell?.querySelector(".measure-value")?.textContent).toBe("0");
  });

  it("not measured: says 'not measured' and the reason, and shows no value and no 0", () => {
    const { container } = renderUi(<MeasureValue measure={notMeasured("label_coverage", "not_arrived", "ratio")} />);
    const cell = container.querySelector("[data-state]");
    expect(cell?.getAttribute("data-state")).toBe("not_measured");
    expect(cell?.textContent).toContain("not measured");
    expect(cell?.textContent).toContain("not arrived");
    expect(cell?.querySelector(".measure-value")).toBeNull();
    expect(cell?.textContent).not.toMatch(/\b0\b/);
  });

  it.each(["not_measured", "not_arrived", "immature", "insufficient", "unknown", "unavailable", "not_recorded", "not_applicable"] as const)(
    "not measured (%s): the reason is shown as words",
    (reason) => {
      const { container } = renderUi(<MeasureValue measure={notMeasured("m", reason)} />);
      expect(container.textContent).toContain(reason.replaceAll("_", " "));
      expect(container.textContent).toContain("not measured");
    },
  );

  it.each(["integrity_mismatch", "unreadable"] as const)("refused (%s): says 'refused' and the reason", (reason) => {
    const { container } = renderUi(<MeasureValue measure={refused("contract_digest", reason, "digest")} />);
    const cell = container.querySelector("[data-state]");
    expect(cell?.getAttribute("data-state")).toBe("refused");
    expect(cell?.textContent).toContain("refused");
    expect(cell?.textContent).toContain(reason.replaceAll("_", " "));
    expect(cell?.querySelector(".measure-value")).toBeNull();
  });

  it("no state ever renders an empty cell", () => {
    const all = [measured("a", 0), measured("b", "word"), notMeasured("c"), refused("d")];
    const { container } = renderUi(
      <ul>
        {all.map((m) => (
          <li key={m.metric}>
            <MeasureValue measure={m} />
          </li>
        ))}
      </ul>,
    );
    for (const li of container.querySelectorAll("li")) {
      expect(li.textContent.trim().length).toBeGreaterThanOrEqual("measured".length);
    }
  });

  it("shows the sample size, the simulated and estimated flags and the note", () => {
    const { container } = renderUi(
      <MeasureValue
        measure={measured("claude_cost_usd", 0.4, "usd", { n: 7, simulated: true, estimated: true, note: "includes jobs still waiting" })}
      />,
    );
    expect(container.textContent).toContain("0.4 usd");
    expect(container.textContent).toContain("n=7");
    expect(container.textContent).toContain("simulated");
    expect(container.textContent).toContain("estimated");
    expect(container.textContent).toContain("includes jobs still waiting");
  });

  it("names its sources in the title", () => {
    const { container } = renderUi(<MeasureValue measure={measured("x", 1, "count", { source_ids: ["src-aaaaaaaaaaaa", "src-bbbbbbbbbbbb"] })} />);
    expect(container.querySelector("[data-state]")?.getAttribute("title")).toBe("source: src-aaaaaaaaaaaa, src-bbbbbbbbbbbb");
  });

  it("a digest value is shown as a digest: shortened, the full value in the title", () => {
    const { container } = renderUi(<MeasureValue measure={measured("current_candidate", DIGEST_A, "digest")} />);
    const code = container.querySelector("code");
    expect(code?.getAttribute("title")).toBe(DIGEST_A);
    expect(code?.textContent).toBe(`sha256:${DIGEST_A.slice(7, 19)}…`);
    expect(container.textContent).not.toContain(DIGEST_A);
  });

  it("showMetric names the metric in words", () => {
    renderUi(<MeasureValue measure={notMeasured("label_coverage")} showMetric />);
    expect(screen.getByText(/label coverage/)).toBeTruthy();
  });

  it("a string value is text: markup and javascript: stay inert", () => {
    const hostile = "<img src=x onerror=alert(1)>";
    const { container } = renderUi(
      <MeasureValue measure={measured("note_word", hostile, "status", { note: "javascript:alert(1)" })} />,
    );
    expect(container.textContent).toContain(hostile);
    expect(container.textContent).toContain("javascript:alert(1)");
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("a")).toBeNull();
    expect(container.querySelector("[href]")).toBeNull();
  });
});

describe("MeasureList", () => {
  it("lists every measure with its state", () => {
    renderUi(<MeasureList measures={[measured("comparison_model", "linear", "model_name"), notMeasured("comparison_model")]} empty="none listed" />);
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
    expect(screen.getByText("linear")).toBeTruthy();
    expect(screen.getAllByText("not measured").length).toBeGreaterThan(0);
  });
  it("an empty list says so in words", () => {
    renderUi(<MeasureList measures={[]} empty="The API listed no comparison model." />);
    expect(screen.getByText("The API listed no comparison model.")).toBeTruthy();
  });
});

describe("StateBadge", () => {
  it("spells the three states in words", () => {
    renderUi(
      <>
        <StateBadge state="measured" />
        <StateBadge state="not_measured" />
        <StateBadge state="refused" />
      </>,
    );
    expect(screen.getByText("measured")).toBeTruthy();
    expect(screen.getByText("not measured")).toBeTruthy();
    expect(screen.getByText("refused")).toBeTruthy();
  });
});

describe("digest copy control", () => {
  it("copies the full digest with navigator.clipboard", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    renderUi(<MeasureValue measure={measured("current_candidate", DIGEST_A, "digest")} />);
    fireEvent.click(screen.getByRole("button", { name: "Copy the full digest" }));
    expect(writeText).toHaveBeenCalledWith(DIGEST_A);
    expect(await screen.findByText("copied")).toBeTruthy();
  });

  it("says so when the clipboard is not available", async () => {
    Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true });
    renderUi(<MeasureValue measure={measured("current_candidate", DIGEST_A, "digest")} />);
    fireEvent.click(screen.getByRole("button", { name: "Copy the full digest" }));
    expect(await screen.findByText(/copy is not available/)).toBeTruthy();
  });
});
