import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/errors";
import type { ActionResult } from "../api/operations";
import { renderUi, settle } from "../testing";
import { ActionPanel, CONFIRM_DELAY_MS, type FieldSpec } from "./ActionPanel";

const RESULT: ActionResult = {
  operation: "stop",
  outcome: "done",
  at: "2026-11-21T09:00:00Z",
  target: "kill-switch",
  result: "set",
  jobs_handled: 2,
};
const FIELDS: readonly FieldSpec[] = [
  { name: "item", label: "Item id", term: "field.job_id", kind: "text", pattern: /^job-[0-9a-f]{16}$/ },
  { name: "why", label: "Why", term: "field.reason_text", kind: "text", optional: true },
];
const GOOD = "job-0123456789abcdef";

type Execute = (values: Readonly<Record<string, string>>, requestId: string) => Promise<ActionResult>;

function mount(execute: Execute, runsAs: string | null = "alice (reviewer)") {
  return renderUi(
    <ActionPanel
      id="p"
      title="Cancel it"
      term="operation.cancel_job"
      tag="job"
      intro="intro text"
      fields={FIELDS}
      impact={(v) => <p>Will cancel {v.item}</p>}
      actionLabel="Cancel now"
      execute={execute}
      runsAs={runsAs ?? undefined}
    />,
  );
}
const type = (label: string, value: string) => {
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
};
const toConfirm = () => {
  type("Item id", GOOD);
  fireEvent.click(screen.getByRole("button", { name: "Review and confirm" }));
};
const go = async () => {
  fireEvent.click(await screen.findByRole("button", { name: "Cancel now" })); // armed a moment after the step opens
};

describe("ActionPanel: confirm, then act", () => {
  it("sends nothing before the confirmation, and an invalid field cannot be confirmed", async () => {
    const execute = vi.fn<Execute>();
    mount(execute);
    const next = screen.getByRole<HTMLButtonElement>("button", { name: "Review and confirm" });
    expect(next.disabled).toBe(true);
    type("Item id", "job-not-an-id");
    expect(next.disabled).toBe(true);
    expect(screen.getByText(/Item id: not in the expected form/)).toBeTruthy();
    type("Item id", GOOD);
    expect(next.disabled).toBe(false);
    fireEvent.click(next); // opens the confirmation step: nothing is sent
    await settle();
    expect(execute).not.toHaveBeenCalled();
  });

  it("has no way to act before the confirmation step: the action button does not exist yet", () => {
    mount(vi.fn<Execute>());
    type("Item id", GOOD);
    expect(screen.queryByRole("button", { name: "Cancel now" })).toBeNull();
  });

  it("shows the impact, who it runs as and the audit note; there is no token field", async () => {
    mount(vi.fn<Execute>());
    toConfirm();
    expect(screen.getByText(`Will cancel ${GOOD}`)).toBeTruthy();
    const note = document.querySelector("[data-runs-as]") as HTMLElement;
    expect(note.textContent).toContain("It runs as alice (reviewer).");
    expect(note.textContent).toContain("recorded in the audit log");
    expect(note.textContent).toContain("Nothing is sent until you press");
    expect(screen.queryByLabelText(/token/i)).toBeNull();
    expect(document.querySelector("input[type='password']")).toBeNull();
    // the confirm button is armed a moment after the step opens
    expect((await screen.findByRole<HTMLButtonElement>("button", { name: "Cancel now" })).disabled).toBe(false);
  });

  it("without a name for the actor it still says it runs as the console's operating actor", () => {
    mount(vi.fn<Execute>(), null);
    toConfirm();
    expect((document.querySelector("[data-runs-as]") as HTMLElement).textContent).toContain("operating actor");
  });

  it("Back returns to the details without sending", async () => {
    const execute = vi.fn<Execute>();
    mount(execute);
    toConfirm();
    await settle();
    expect(execute).not.toHaveBeenCalled(); // the confirmation step itself sent nothing
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    expect(screen.getByLabelText<HTMLInputElement>("Item id").value).toBe(GOOD);
    await settle();
    expect(execute).not.toHaveBeenCalled();
  });

  it("sends once with a request id after the press of the confirm button, and says what happened", async () => {
    const execute = vi.fn<Execute>(() => Promise.resolve(RESULT));
    mount(execute);
    toConfirm();
    await settle();
    expect(execute).not.toHaveBeenCalled();
    await go();
    await screen.findByText("Done.");
    expect(execute).toHaveBeenCalledTimes(1);
    const [values, requestId] = execute.mock.calls[0] ?? [];
    expect(values).toMatchObject({ item: GOOD });
    expect(requestId).toMatch(/^job-[0-9a-f-]+$/);
    const summary = screen.getByRole("status");
    expect(summary.textContent).toContain("kill-switch");
    expect(summary.textContent).toContain("set");
    expect(summary.textContent).toContain("Active jobs handled");
    expect(summary.getAttribute("data-outcome")).toBe("done");
    expect(window.localStorage.length + window.sessionStorage.length).toBe(0);
  });

  it("shows the time of the answer as a formatted time, not the raw text", async () => {
    mount(vi.fn<Execute>(() => Promise.resolve(RESULT)));
    toConfirm();
    await go();
    await screen.findByText("Done.");
    const summary = screen.getByRole("status");
    expect(summary.textContent).toContain("2026-11-21 09:00:00");
    expect(summary.textContent).not.toContain("2026-11-21T09:00:00Z");
  });

  it("a double press sends one call while it is in flight", async () => {
    let release: (r: ActionResult) => void = () => undefined;
    const execute = vi.fn<Execute>(() => new Promise<ActionResult>((resolve) => { release = resolve; }));
    mount(execute);
    toConfirm();
    const button = await screen.findByRole<HTMLButtonElement>("button", { name: "Cancel now" });
    fireEvent.click(button);
    fireEvent.click(button);
    fireEvent.click(button);
    await waitFor(() => {
      expect(execute).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Working…" }).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Working…" }));
    expect(execute).toHaveBeenCalledTimes(1);
    release(RESULT);
    await screen.findByText("Done.");
    expect(execute).toHaveBeenCalledTimes(1);
  });

  it("says 'already' and 'replayed' in words, not as a plain success", async () => {
    for (const [outcome, text] of [
      ["already_done", "Already in that state: nothing was changed."],
      ["replayed", "This request was already carried out: nothing was done again."],
    ] as const) {
      const { unmount } = mount(() => Promise.resolve({ ...RESULT, outcome }));
      toConfirm();
      await go();
      await screen.findByText(text);
      unmount();
    }
  });

  it("a failure is named with the console's reasons; nothing is retried; the retry keeps the request id", async () => {
    const execute = vi.fn<Execute>();
    execute.mockRejectedValueOnce(new ApiError("forbidden", 403, "policy_denied", ["role business_owner may not stop"]));
    execute.mockResolvedValueOnce({ ...RESULT, outcome: "replayed" });
    mount(execute);
    toConfirm();
    await go();
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("HTTP 403");
    expect(alert.textContent).toContain("policy_denied");
    expect(alert.textContent).toContain("role business_owner may not stop");
    expect(screen.getByText(/Nothing is retried for you/)).toBeTruthy();
    expect(execute).toHaveBeenCalledTimes(1);
    expect(screen.queryByText("Done.")).toBeNull();
    // the person presses again: the SAME request id, so it cannot act twice
    await go();
    await screen.findByText(/already carried out/);
    expect(execute.mock.calls[0]?.[1]).toBe(execute.mock.calls[1]?.[1]);
  });

  it("changing a detail after a failure makes a different request (a new id)", async () => {
    const execute = vi.fn<Execute>();
    execute.mockRejectedValueOnce(new ApiError("unavailable", 503, "ledger_unavailable", []));
    execute.mockResolvedValueOnce(RESULT);
    mount(execute);
    toConfirm();
    await go();
    await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    type("Item id", "job-fedcba9876543210");
    fireEvent.click(screen.getByRole("button", { name: "Review and confirm" }));
    await go();
    await screen.findByText("Done.");
    expect(execute.mock.calls[0]?.[1]).not.toBe(execute.mock.calls[1]?.[1]);
  });

  it("each failure kind of the console is shown as that kind (403, 408, 409, 422, 503, no answer)", async () => {
    const failures: [ApiError, string][] = [
      [new ApiError("forbidden", 403, "no_operating_subject", ["the console resolved no operating actor"]), "Refused"],
      [new ApiError("forbidden", 403, "csrf_invalid", ["a missing or wrong CSRF value"]), "Refused"],
      [new ApiError("timeout", 408, "request_timeout", []), "The request timed out"],
      [new ApiError("conflict", 409, "idempotency_conflict", ["this request id was used for a different request"]), "Refused: the state is not what the request assumed"],
      [new ApiError("invalid", 422, "invalid_request", ["reason: string_too_short"]), "The request was not valid"],
      [new ApiError("unavailable", 503, "audit_failed", ["the operation was carried out, but the console's audit row could not be written"]), "The console is not ready"],
      [new ApiError("network", null, "network_error", ["the connection to the console failed"]), "The console cannot be reached"],
    ];
    for (const [error, title] of failures) {
      const { unmount } = mount(() => Promise.reject(error));
      toConfirm();
      await go();
      const alert = await screen.findByRole("alert");
      expect(alert.textContent).toContain(title);
      expect(alert.textContent).toContain(error.code);
      unmount();
    }
  });

  it("an error that is not the console's is shown as unexpected, never as success", async () => {
    mount(() => Promise.reject(new Error("boom")));
    toConfirm();
    await go();
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("unexpected");
    expect(screen.queryByText("Done.")).toBeNull();
  });

  it("hostile text in the console's reasons stays text", async () => {
    const hostile = `<img src=x onerror=alert(1)><script>alert(2)</script>`;
    mount(() => Promise.reject(new ApiError("forbidden", 403, "policy_denied", [hostile])));
    toConfirm();
    await go();
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain(hostile);
    expect(alert.querySelector("img, script")).toBeNull();
    expect(document.querySelector("img, script")).toBeNull();
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Cancel now" })).toBeTruthy();
    });
  });

  it("after a result, 'Start another' goes back to empty details with a new request", async () => {
    const execute = vi.fn<Execute>(() => Promise.resolve(RESULT));
    mount(execute);
    toConfirm();
    await go();
    await screen.findByText("Done.");
    fireEvent.click(screen.getByRole("button", { name: "Start another" }));
    expect(screen.getByLabelText<HTMLInputElement>("Item id").value).toBe("");
    toConfirm();
    await go();
    await screen.findByText("Done.");
    expect(execute.mock.calls[0]?.[1]).not.toBe(execute.mock.calls[1]?.[1]);
  });
});

describe("ActionPanel: the confirm button is not armed the moment the step opens", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("a click right after the step opens does not send, with the words saying so; after the delay it can", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const execute = vi.fn<Execute>(() => Promise.resolve(RESULT));
    mount(execute);
    toConfirm();
    // the danger button is where the double-click's second press lands: it is disabled, and says it is not ready
    const early = screen.getByRole<HTMLButtonElement>("button", { name: "Confirm (ready in a moment)" });
    expect(early.disabled).toBe(true);
    expect(screen.queryByRole("button", { name: "Cancel now" })).toBeNull();
    fireEvent.click(early);
    fireEvent.click(early);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(CONFIRM_DELAY_MS - 1);
    });
    fireEvent.click(screen.getByRole("button", { name: "Confirm (ready in a moment)" }));
    expect(execute).not.toHaveBeenCalled();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    const armed = screen.getByRole<HTMLButtonElement>("button", { name: "Cancel now" });
    expect(armed.disabled).toBe(false);
    expect(screen.queryByRole("button", { name: "Confirm (ready in a moment)" })).toBeNull();
    fireEvent.click(armed);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10);
    });
    expect(screen.getByText("Done.")).toBeTruthy();
    expect(execute).toHaveBeenCalledTimes(1);
  });

  it("going Back and opening the step again disarms it again", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    mount(vi.fn<Execute>());
    toConfirm();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(CONFIRM_DELAY_MS);
    });
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Cancel now" }).disabled).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    fireEvent.click(screen.getByRole("button", { name: "Review and confirm" }));
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Confirm (ready in a moment)" }).disabled).toBe(true);
  });

  it("keyboard focus moves into the confirmation when it opens and back to 'Review and confirm' after Back", () => {
    mount(vi.fn<Execute>());
    toConfirm();
    const step = screen.getByRole("group", { name: "Cancel it: confirm" });
    expect(document.activeElement).toBe(step);
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Review and confirm" }));
  });
});

describe("ActionPanel: locked (the console resolved no operating actor, ADR-0073)", () => {
  const REASON = "Operations are disabled: no actor is registered.";
  function mountLocked(execute: Execute, lockedReason: string | null = REASON) {
    return renderUi(
      <ActionPanel
        id="p"
        title="Cancel it"
        term="operation.cancel_job"
        tag="job"
        intro="intro text"
        fields={FIELDS}
        impact={(v) => <p>Will cancel {v.item}</p>}
        actionLabel="Cancel now"
        execute={execute}
        lockedReason={lockedReason ?? undefined}
      />,
    );
  }

  it("shows the reason and disables every control; nothing can be confirmed or sent", () => {
    const execute = vi.fn<Execute>();
    mountLocked(execute);
    expect(screen.getByText(REASON)).toBeTruthy();
    expect(screen.getByLabelText<HTMLInputElement>("Item id").disabled).toBe(true);
    expect(screen.getByLabelText<HTMLInputElement>("Why").disabled).toBe(true);
    const next = screen.getByRole<HTMLButtonElement>("button", { name: "Review and confirm" });
    expect(next.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("Item id"), { target: { value: GOOD } });
    fireEvent.click(next);
    expect(screen.queryByRole("button", { name: "Cancel now" })).toBeNull();
    expect(execute).not.toHaveBeenCalled();
  });

  it("ties every disabled control to the reason (aria-describedby)", () => {
    mountLocked(vi.fn<Execute>());
    const reasonId = document.querySelector("[data-locked-reason]")?.id ?? "none";
    expect(reasonId).toBe("p-locked");
    expect(screen.getByRole("button", { name: "Review and confirm" }).getAttribute("aria-describedby")).toBe(reasonId);
    expect(screen.getByLabelText("Item id").getAttribute("aria-describedby")).toContain(reasonId);
  });

  it("without a reason the panel is not locked", () => {
    mountLocked(vi.fn<Execute>(), null);
    expect(screen.queryByText(REASON)).toBeNull();
    expect(screen.getByLabelText<HTMLInputElement>("Item id").disabled).toBe(false);
  });
});
