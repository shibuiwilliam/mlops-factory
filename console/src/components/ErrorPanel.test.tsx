import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ApiError, kindOfStatus } from "../api/errors";
import { json, renderUi, scriptedFetch, createApiClient } from "../testing";
import { ErrorPanel } from "./ErrorPanel";

const CASES: [number, string, RegExp][] = [
  [401, "unauthenticated", /Sign in again/],
  [403, "forbidden", /refused this request/],
  [408, "timeout", /HTTP 408/],
  [422, "invalid", /page size above 100/],
  [503, "unavailable", /Nothing here is a measurement/],
  [500, "server", /failed while answering/],
];

describe("ErrorPanel says what failed", () => {
  it.each(CASES)("HTTP %i is shown as %s with its status and code", (status, kind, hint) => {
    const error = new ApiError(kindOfStatus(status), status, "some_code", ["a reason"]);
    renderUi(<ErrorPanel error={error} />);
    const alert = screen.getByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe(kind);
    expect(alert.textContent).toContain(`HTTP ${String(status)}`);
    expect(alert.textContent).toContain("some_code");
    expect(alert.textContent).toContain("a reason");
    expect(alert.textContent).toMatch(hint);
  });

  it("no answer at all is shown as unreachable, not as an empty view", () => {
    renderUi(<ErrorPanel error={new ApiError("network", null, "network_error", ["the connection to the console failed"])} />);
    const alert = screen.getByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("network");
    expect(alert.textContent).toContain("no answer");
  });

  it("a failure it does not know is still shown as a failure", () => {
    renderUi(<ErrorPanel error={new TypeError("boom")} />);
    expect(screen.getByRole("alert").textContent).toContain("Unexpected failure");
  });

  it("offers a retry only when it is given one", () => {
    const retry = vi.fn();
    const error = new ApiError("unavailable", 503, "x", []);
    const { unmount } = renderUi(<ErrorPanel error={error} />);
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
    unmount();
    renderUi(<ErrorPanel error={error} onRetry={retry} />);
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(retry).toHaveBeenCalledOnce();
  });

  it("a 401 offers to sign in again, which asks the session check again", async () => {
    const { fetch } = scriptedFetch({ "GET /api/me": () => json(401, { error: "not_authenticated", reasons: [] }) });
    const { queryClient } = renderUi(<ErrorPanel error={new ApiError("unauthenticated", 401, "not_authenticated", [])} />, {
      api: createApiClient(fetch),
    });
    queryClient.setQueryData(["me"], { actor_id: "a", role: "reviewer", read_only: false, expires_in_s: 1, authenticated: true });
    fireEvent.click(screen.getByRole("button", { name: "Sign in again" }));
    await vi.waitFor(() => {
      expect(queryClient.getQueryState(["me"])?.isInvalidated).toBe(true);
    });
  });

  it("reasons are text: markup in a reason does not become an element", () => {
    const error = new ApiError("unavailable", 503, "x_y", ["<img src=x onerror=alert(1)>", "javascript:alert(1)"]);
    const { container } = renderUi(<ErrorPanel error={error} />);
    expect(container.textContent).toContain("<img src=x onerror=alert(1)>");
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("a, [href]")).toBeNull();
  });
});
