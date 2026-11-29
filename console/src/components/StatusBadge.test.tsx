import { cleanup } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { StatusBadge } from "./StatusBadge";

describe("StatusBadge", () => {
  it("marks a status word of the API as an identifier (not console text), even when it is several words", () => {
    renderUi(<StatusBadge status="no_detectable_difference" />);
    const badge = document.querySelector(".badge") as HTMLElement;
    expect(badge.getAttribute("data-status")).toBe("no_detectable_difference");
    expect(badge.getAttribute("data-i18n-skip")).toBe("true");
    expect(badge.textContent).toBe("no detectable difference");
  });

  it("does not mark the translated 'not recorded' fallback as an identifier: it is console text", () => {
    for (const missing of [null, undefined, ""]) {
      cleanup();
      renderUi(<StatusBadge status={missing} />);
      const badge = document.querySelector(".badge") as HTMLElement;
      expect(badge.getAttribute("data-status"), String(missing)).toBe(missing === "" ? "" : "none");
      expect(badge.hasAttribute("data-i18n-skip"), String(missing)).toBe(false);
      expect(badge.textContent).toBe("not recorded");
    }
  });

  it("the fallback is Japanese in ja and the check for Japanese in en sees it (it is not skipped)", () => {
    renderUi(<StatusBadge status={null} />, { locale: "ja" });
    const badge = document.querySelector(".badge") as HTMLElement;
    expect(badge.textContent).toMatch(/[぀-ヿ一-鿿]/);
    expect(badge.hasAttribute("data-i18n-skip")).toBe(false);
  });
});
