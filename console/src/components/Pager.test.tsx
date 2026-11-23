import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Measure } from "../api/client";
import { measured, notMeasured } from "../testFixtures";
import { renderUi } from "../testing";
import { Pager } from "./Pager";
import { usePageState } from "./usePage";

function Harness({ total, count, maxLimit = 100 }: { total: Measure; count: number | null; maxLimit?: number }) {
  const page = usePageState();
  return (
    <>
      <Pager title="Things" total={total} page={page} maxLimit={maxLimit} count={count} />
      {page.invalid === null ? null : <p data-testid="invalid">{page.invalid}</p>}
      <span data-testid="page">{`${String(page.limit)}/${String(page.offset)}`}</span>
    </>
  );
}

const button = (name: string) => screen.getByRole("button", { name });

describe("Pager", () => {
  it("never offers a page size above 100", () => {
    renderUi(<Harness total={measured("total", 500)} count={50} />);
    const sizes = [...screen.getByLabelText<HTMLSelectElement>(/Rows per page/).options].map((o) => Number(o.value));
    expect(Math.max(...sizes)).toBe(100);
    expect(sizes).toEqual([10, 25, 50, 100]);
  });

  it("offers no size above the max the API names", () => {
    renderUi(<Harness total={measured("total", 500)} count={10} maxLimit={25} />);
    const sizes = [...screen.getByLabelText<HTMLSelectElement>(/Rows per page/).options].map((o) => Number(o.value));
    expect(sizes).toEqual([10, 25, 50]); // 50 stays because it is the current page size
  });

  it("walks forward and back, and changes the address", () => {
    renderUi(<Harness total={measured("total", 120)} count={50} />, { path: "/x" });
    expect((button("Previous") as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(button("Next"));
    expect(screen.getByTestId("page").textContent).toBe("50/50");
    expect(screen.getByTestId("location").textContent).toBe("/x?limit=50&offset=50");
    fireEvent.click(button("Previous"));
    expect(screen.getByTestId("page").textContent).toBe("50/0");
  });

  it("disables Next on the last page (measured total) and says which rows are shown", () => {
    renderUi(<Harness total={measured("total", 50)} count={50} />);
    expect((button("Next") as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(/Rows 1-50\./)).toBeTruthy();
  });

  it("changing the page size returns to the first page", () => {
    renderUi(<Harness total={measured("total", 500)} count={50} />, { path: "/x?limit=50&offset=100" });
    fireEvent.change(screen.getByLabelText(/Rows per page/), { target: { value: "25" } });
    expect(screen.getByTestId("page").textContent).toBe("25/0");
  });

  it("an unknown total is shown as not measured; Next stays possible only while pages are full", () => {
    const { unmount } = renderUi(<Harness total={notMeasured("total", "unavailable")} count={50} />);
    expect(screen.getByText(/Total:/).textContent).toContain("not measured");
    expect((button("Next") as HTMLButtonElement).disabled).toBe(false);
    unmount();
    renderUi(<Harness total={notMeasured("total", "unavailable")} count={7} />);
    expect((button("Next") as HTMLButtonElement).disabled).toBe(true);
  });

  it("an unreadable list says so and has no Next", () => {
    renderUi(<Harness total={notMeasured("total", "unavailable")} count={null} />);
    expect(screen.getByText(/The list could not be read\./)).toBeTruthy();
    expect((button("Next") as HTMLButtonElement).disabled).toBe(true);
  });

  it("an empty page says so (never a blank range)", () => {
    renderUi(<Harness total={measured("total", 3)} count={0} />, { path: "/x?offset=50" });
    expect(screen.getByText(/No rows on this page\./)).toBeTruthy();
    expect((button("Previous") as HTMLButtonElement).disabled).toBe(false);
  });

  it.each(["limit=500", "limit=0", "limit=-5", "limit=abc", "limit=1e3", "offset=-1", "offset=abc", "offset=9999999"])(
    "an address with %s is not sent: the first page is used and the problem is said",
    (query) => {
      renderUi(<Harness total={measured("total", 500)} count={50} />, { path: `/x?${query}` });
      expect(screen.getByTestId("invalid").textContent).toMatch(/whole number/);
      const [limit, offset] = screen.getByTestId("page").textContent.split("/").map(Number);
      expect(limit).toBeGreaterThanOrEqual(1);
      expect(limit).toBeLessThanOrEqual(100);
      expect(offset).toBeLessThanOrEqual(1_000_000);
    },
  );

  it("limit=100 is the largest accepted page size", () => {
    renderUi(<Harness total={measured("total", 500)} count={50} />, { path: "/x?limit=100" });
    expect(screen.queryByTestId("invalid")).toBeNull();
    expect(screen.getByTestId("page").textContent).toBe("100/0");
  });
});
