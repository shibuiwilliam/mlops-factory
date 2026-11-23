import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/errors";
import type { ActionResult } from "../api/operations";
import { renderUi } from "../testing";
import { ActionPanel, type FieldSpec } from "./ActionPanel";

const TOKEN = "fct_typed-again-0123456789abcdef";
const RESULT: ActionResult = {
  operation: "stop",
  outcome: "done",
  at: "2026-11-21T09:00:00Z",
  target: "kill-switch",
  result: "set",
  permit_id: null,
  permit_digest: null,
  expires_at: null,
  candidate: null,
  evaluation_report: null,
  jobs_handled: 2,
};
const FIELDS: readonly FieldSpec[] = [
  { name: "item", label: "Item id", kind: "text", pattern: /^job-[0-9a-f]{16}$/ },
  { name: "why", label: "Why", kind: "text", optional: true },
];
const GOOD = "job-0123456789abcdef";

type Execute = (values: Readonly<Record<string, string>>, prepared: null, token: string, requestId: string) => Promise<ActionResult>;

function mount(execute: Execute) {
  return renderUi(
    <ActionPanel
      id="p"
      title="Cancel it"
      tag="job"
      intro="intro text"
      fields={FIELDS}
      impact={(v) => <p>Will cancel {v.item}</p>}
      actionLabel="Cancel now"
      execute={execute}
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
const typeToken = (value = TOKEN) => {
  fireEvent.change(screen.getByLabelText(/Your actor token/), { target: { value } });
};

describe("ActionPanel: confirm, then act", () => {
  it("sends nothing before the confirmation, and an invalid field cannot be confirmed", () => {
    const execute = vi.fn<Execute>();
    mount(execute);
    const next = screen.getByRole<HTMLButtonElement>("button", { name: "Review and confirm" });
    expect(next.disabled).toBe(true);
    type("Item id", "job-not-an-id");
    expect(next.disabled).toBe(true);
    expect(screen.getByText(/Item id: not in the expected form/)).toBeTruthy();
    type("Item id", GOOD);
    expect(next.disabled).toBe(false);
    fireEvent.click(next);
    expect(execute).not.toHaveBeenCalled();
  });

  it("shows the impact and asks for the token again; the action needs it", () => {
    mount(vi.fn<Execute>());
    toConfirm();
    expect(screen.getByText(`Will cancel ${GOOD}`)).toBeTruthy();
    expect(screen.getByText(/recorded in the audit log/)).toBeTruthy();
    const field = screen.getByLabelText<HTMLInputElement>(/Your actor token/);
    expect(field.type).toBe("password");
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Cancel now" }).disabled).toBe(true);
    typeToken();
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Cancel now" }).disabled).toBe(false);
  });

  it("Back returns to the details without sending, and clears the token", () => {
    const execute = vi.fn<Execute>();
    mount(execute);
    toConfirm();
    typeToken();
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    expect(screen.getByLabelText<HTMLInputElement>("Item id").value).toBe(GOOD);
    fireEvent.click(screen.getByRole("button", { name: "Review and confirm" }));
    expect(screen.getByLabelText<HTMLInputElement>(/Your actor token/).value).toBe("");
    expect(execute).not.toHaveBeenCalled();
  });

  it("sends once with the token and a request id, clears the token field at once, and says what happened", async () => {
    const execute = vi.fn<Execute>(() => Promise.resolve(RESULT));
    mount(execute);
    toConfirm();
    typeToken();
    fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
    expect(screen.getByLabelText<HTMLInputElement>(/Your actor token/).value).toBe("");
    await screen.findByText("Done.");
    expect(execute).toHaveBeenCalledTimes(1);
    const [values, prepared, token, requestId] = execute.mock.calls[0] ?? [];
    expect(values).toMatchObject({ item: GOOD });
    expect(prepared).toBeNull();
    expect(token).toBe(TOKEN);
    expect(requestId).toMatch(/^job-[0-9a-f-]+$/);
    const summary = screen.getByRole("status");
    expect(summary.textContent).toContain("kill-switch");
    expect(summary.textContent).toContain("set");
    expect(summary.textContent).toContain("Active jobs handled");
    expect(summary.getAttribute("data-outcome")).toBe("done");
    // the token is nowhere on the page, and nothing was stored
    expect(document.body.textContent).not.toContain(TOKEN);
    expect(Array.from(document.querySelectorAll("input")).every((i) => !i.value.includes(TOKEN))).toBe(true);
    expect(window.localStorage.length + window.sessionStorage.length).toBe(0);
  });

  it("a double press sends one call while it is in flight", async () => {
    let release: (r: ActionResult) => void = () => undefined;
    const execute = vi.fn<Execute>(() => new Promise<ActionResult>((resolve) => { release = resolve; }));
    mount(execute);
    toConfirm();
    typeToken();
    const button = screen.getByRole<HTMLButtonElement>("button", { name: "Cancel now" });
    fireEvent.click(button);
    fireEvent.click(button);
    fireEvent.click(button);
    await waitFor(() => {
      expect(execute).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Working…" }).disabled).toBe(true);
    // even with the token typed again while the first call is in flight, the button stays disabled
    typeToken();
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
      typeToken();
      fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
      await screen.findByText(text);
      unmount();
    }
  });

  it("a failure is named with the console's reasons; nothing is retried; the retry keeps the request id", async () => {
    const execute = vi.fn<Execute>();
    execute.mockRejectedValueOnce(new ApiError("forbidden", 403, "reauthentication_failed", ["the token is not the signed-in actor's registered token"]));
    execute.mockResolvedValueOnce({ ...RESULT, outcome: "replayed" });
    mount(execute);
    toConfirm();
    typeToken("fct_a-wrong-token-0123456789abcdef");
    fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("HTTP 403");
    expect(alert.textContent).toContain("reauthentication_failed");
    expect(alert.textContent).toContain("not the signed-in actor's registered token");
    expect(screen.getByText(/Nothing is retried for you/)).toBeTruthy();
    expect(execute).toHaveBeenCalledTimes(1);
    expect(screen.queryByText("Done.")).toBeNull();
    // the person types the right token and presses again: the SAME request id, so it cannot act twice
    typeToken();
    fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
    await screen.findByText(/already carried out/);
    expect(execute.mock.calls[0]?.[3]).toBe(execute.mock.calls[1]?.[3]);
    expect(execute.mock.calls[1]?.[2]).toBe(TOKEN);
  });

  it("changing a detail after a failure makes a different request (a new id)", async () => {
    const execute = vi.fn<Execute>();
    execute.mockRejectedValueOnce(new ApiError("unavailable", 503, "ledger_unavailable", []));
    execute.mockResolvedValueOnce(RESULT);
    mount(execute);
    toConfirm();
    typeToken();
    fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
    await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    type("Item id", "job-fedcba9876543210");
    fireEvent.click(screen.getByRole("button", { name: "Review and confirm" }));
    typeToken();
    fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
    await screen.findByText("Done.");
    expect(execute.mock.calls[0]?.[3]).not.toBe(execute.mock.calls[1]?.[3]);
  });

  it("each failure kind of the console is shown as that kind (401, 403, 408, 409, 422, 503, no answer)", async () => {
    const failures: [ApiError, string][] = [
      [new ApiError("unauthenticated", 401, "not_authenticated", []), "Not signed in"],
      [new ApiError("forbidden", 403, "csrf_invalid", ["a missing or wrong CSRF token"]), "Refused"],
      [new ApiError("timeout", 408, "request_timeout", []), "The request timed out"],
      [new ApiError("conflict", 409, "idempotency_conflict", ["this request id was used for a different request"]), "Refused: the state is not what the request assumed"],
      [new ApiError("invalid", 422, "invalid_request", ["reason: string_too_short"]), "The request was not valid"],
      [new ApiError("unavailable", 503, "audit_failed", ["the operation was carried out, but the console's audit row could not be written"]), "The console is not ready"],
      [new ApiError("network", null, "network_error", ["the connection to the console failed"]), "The console cannot be reached"],
    ];
    for (const [error, title] of failures) {
      const { unmount } = mount(() => Promise.reject(error));
      toConfirm();
      typeToken();
      fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
      const alert = await screen.findByRole("alert");
      expect(alert.textContent).toContain(title);
      expect(alert.textContent).toContain(error.code);
      unmount();
    }
  });

  it("an error that is not the console's is shown as unexpected, never as success", async () => {
    mount(() => Promise.reject(new Error("boom")));
    toConfirm();
    typeToken();
    fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("unexpected");
    expect(screen.queryByText("Done.")).toBeNull();
  });

  it("hostile text in the typed value and in the console's reasons stays text", async () => {
    const hostile = `<img src=x onerror=alert(1)><script>alert(2)</script>`;
    mount(() => Promise.reject(new ApiError("forbidden", 403, "policy_denied", [hostile])));
    toConfirm();
    typeToken();
    fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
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
    typeToken();
    fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
    await screen.findByText("Done.");
    fireEvent.click(screen.getByRole("button", { name: "Start another" }));
    expect(screen.getByLabelText<HTMLInputElement>("Item id").value).toBe("");
    toConfirm();
    typeToken();
    fireEvent.click(screen.getByRole("button", { name: "Cancel now" }));
    await screen.findByText("Done.");
    expect(execute.mock.calls[0]?.[3]).not.toBe(execute.mock.calls[1]?.[3]);
  });
});

describe("ActionPanel: a preparing step", () => {
  const PACKET = { issuable: true, text: "packet text" };
  function mountPrepared(run: () => Promise<typeof PACKET>, ready = (p: typeof PACKET) => p.issuable) {
    return renderUi(
      <ActionPanel<typeof PACKET>
        id="q"
        title="Issue it"
        tag="permit"
        intro="intro"
        fields={FIELDS.slice(0, 1)}
        prepare={{ label: "Read first", run, show: (p) => <p>{p.text}</p>, ready }}
        impact={(v, p) => <p>Will issue {v.item} with {p?.text}</p>}
        actionLabel="Issue now"
        execute={() => Promise.resolve(RESULT)}
      />,
    );
  }

  it("cannot be confirmed before the packet was read, nor when the packet says it cannot be done", async () => {
    mountPrepared(() => Promise.resolve({ issuable: false, text: "blocked packet" }));
    type("Item id", GOOD);
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Read first" }));
    await screen.findByText("blocked packet");
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
  });

  it("offers the confirmation once the packet is ready, and shows it in the impact", async () => {
    mountPrepared(() => Promise.resolve(PACKET));
    type("Item id", GOOD);
    fireEvent.click(screen.getByRole("button", { name: "Read first" }));
    await screen.findByText("packet text");
    fireEvent.click(screen.getByRole("button", { name: "Review and confirm" }));
    expect(screen.getByText(`Will issue ${GOOD} with packet text`)).toBeTruthy();
  });

  it("a changed detail drops the packet (it described another request)", async () => {
    mountPrepared(() => Promise.resolve(PACKET));
    type("Item id", GOOD);
    fireEvent.click(screen.getByRole("button", { name: "Read first" }));
    await screen.findByText("packet text");
    type("Item id", "job-fedcba9876543210");
    expect(screen.queryByText("packet text")).toBeNull();
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
  });

  it("a failed read is named and does not enable the confirmation", async () => {
    mountPrepared(() => Promise.reject(new ApiError("unavailable", 503, "permits_unavailable", ["the permit desk cannot be opened"])));
    type("Item id", GOOD);
    fireEvent.click(screen.getByRole("button", { name: "Read first" }));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("permits_unavailable");
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
  });
});

describe("ActionPanel: locked (no session, ADR-0072)", () => {
  const REASON = "Operations need you to sign in.";
  function mountLocked(execute: Execute, lockedReason: string | null = REASON) {
    return renderUi(
      <ActionPanel
        id="p"
        title="Cancel it"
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
    expect(screen.queryByLabelText(/Your actor token/)).toBeNull();
    expect(execute).not.toHaveBeenCalled();
  });

  it("without a reason the panel is not locked (the signed-in behaviour is unchanged)", () => {
    mountLocked(vi.fn<Execute>(), null);
    expect(screen.queryByText(REASON)).toBeNull();
    expect(screen.getByLabelText<HTMLInputElement>("Item id").disabled).toBe(false);
  });
});
