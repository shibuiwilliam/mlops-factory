import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/errors";
import { NOW } from "../testFixtures";
import { renderUi } from "../testing";
import { FreshnessBar } from "./FreshnessBar";

const ok = { dataUpdatedAt: Date.UTC(2026, 10, 21, 7, 31, 0), isError: false, error: null, isFetching: false, refetch: vi.fn() };

describe("FreshnessBar", () => {
  it("says when the answer is from and when it was fetched", () => {
    const { container } = renderUi(<FreshnessBar query={ok} data={{ generated_at: NOW, as_of: "2026-11-21T07:29:00Z" }} />);
    expect(container.textContent).toContain("as of 2026-11-21 07:29:00 (UTC)");
    expect(container.textContent).toContain("generated 2026-11-21 07:30:00 (UTC)");
    expect(container.textContent).toContain("fetched 2026-11-21 07:31:00 (UTC)");
    expect(container.querySelector("[data-stale='false']")).not.toBeNull();
  });

  it("uses generated_at as the 'as of' when the read model has no time of its own", () => {
    const { container } = renderUi(<FreshnessBar query={ok} data={{ generated_at: NOW }} />);
    expect(container.textContent).toContain("as of 2026-11-21 07:30:00 (UTC)");
  });

  it("marks the answer STALE, with the failure named, when the last refresh failed", () => {
    const refetch = vi.fn();
    const failed = { ...ok, isError: true, error: new ApiError("unavailable", 503, "ledger_down", ["x"]), refetch };
    const { container } = renderUi(<FreshnessBar query={failed} data={{ generated_at: NOW }} />);
    expect(container.querySelector("[data-stale='true']")).not.toBeNull();
    expect(container.textContent).toContain("STALE");
    expect(container.textContent).toContain("2026-11-21 07:31:00 (UTC)");
    expect(container.textContent).toContain("ledger_down");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(refetch).toHaveBeenCalledOnce();
  });

  it("says what the read model could not read, a missing ledger and a replay project", () => {
    const { container } = renderUi(
      <FreshnessBar
        query={ok}
        data={{ generated_at: NOW, problems: ["ledger_unreadable", "section_failed"], ledger: { present: false }, replay_project: true }}
      />,
    );
    expect(container.textContent).toContain("ledger unreadable, section failed");
    expect(container.textContent).toContain("ledger: not present");
    expect(container.textContent).toContain("replay project (simulated data)");
  });

  it("shows that a refresh is in progress", () => {
    const { container } = renderUi(<FreshnessBar query={{ ...ok, isFetching: true }} data={{ generated_at: NOW }} />);
    expect(container.textContent).toContain("refreshing");
  });
});
