import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { DIGEST_A } from "../testFixtures";
import { renderUi } from "../testing";
import { DigestText, isDigestLike } from "./DigestText";

describe("DigestText", () => {
  it("shows a sha256 digest shortened, with the full value in the title and no link", () => {
    const { container } = renderUi(<DigestText digest={DIGEST_A} />);
    const code = container.querySelector("code");
    expect(code?.textContent).toBe(`sha256:${DIGEST_A.slice(7, 19)}…`);
    expect(code?.getAttribute("title")).toBe(DIGEST_A);
    expect(container.querySelector("a, [href]")).toBeNull();
  });

  it("shows a text-digest marker as a digest too", () => {
    const marker = "text-sha256:0123456789abcdef";
    const { container } = renderUi(<DigestText digest={marker} />);
    expect(container.querySelector("code")?.getAttribute("title")).toBe(marker);
  });

  it.each(["javascript:alert(1)", "<img src=x onerror=alert(1)>", "sha256:short", `${DIGEST_A}x`, "sha256:" + "A".repeat(64)])(
    "%s is not a digest: it is plain text, with no copy control and no link",
    (text) => {
      expect(isDigestLike(text)).toBe(false);
      const { container } = renderUi(<DigestText digest={text} />);
      expect(container.firstElementChild?.textContent).toBe(text);
      expect(container.querySelector("button, a, [href], img, code")).toBeNull();
    },
  );

  it("says so when the clipboard refuses", async () => {
    const writeText = vi.fn().mockRejectedValue(new Error("denied"));
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    renderUi(<DigestText digest={DIGEST_A} />);
    fireEvent.click(screen.getByRole("button", { name: "Copy the full digest" }));
    expect(await screen.findByText(/copy is not available/)).toBeTruthy();
  });
});
