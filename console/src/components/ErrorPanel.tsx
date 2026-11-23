import { useQueryClient } from "@tanstack/react-query";
import { conflictHint, errorTitle, isApiError, type ErrorKind } from "../api/errors";
import { ME_KEY } from "../queryClient";

const HINT: Readonly<Record<ErrorKind, string>> = {
  unauthenticated: "Your session has ended or is not valid. Sign in again; nothing below is current.",
  forbidden: "The console refused this request (origin, CSRF or the role). Nothing was changed.",
  timeout: "The console did not answer in time (HTTP 408). What is shown, if anything, is not current.",
  invalid: "The request was not valid for the console (HTTP 422); for example a page size above 100.",
  unavailable: "The console cannot read what it needs right now (HTTP 503). Nothing here is a measurement.",
  network: "No answer from the console: it may be stopped or the connection failed. Nothing here is current.",
  not_found: "The console has no such resource.",
  conflict: "The request conflicts with the current state (HTTP 409). Nothing was changed.",
  rate_limited: "Too many requests; try again later.",
  too_large: "The request was too large.",
  server: "The console failed while answering. Nothing here is a measurement.",
  unexpected: "The console answered with something this screen does not understand. It is not shown.",
};

/**
 * An explicit failure of a read: the kind (401, 403, 408, 422, 503, network ...), the status, the machine
 * code and the console's reasons as text. A 401 offers to sign in again. It is never replaced by an
 * empty view or by the last success without a stale marker (see `FreshnessBar`).
 */
export function ErrorPanel({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const queryClient = useQueryClient();
  if (!isApiError(error)) {
    return (
      <div role="alert" className="notice notice-error" data-kind="unexpected">
        <strong>Unexpected failure</strong>
        <p>The screen could not interpret the failure. Nothing is shown as a result.</p>
        {onRetry ? (
          <button type="button" onClick={onRetry}>
            Try again
          </button>
        ) : null}
      </div>
    );
  }
  return (
    <div role="alert" className="notice notice-error" data-kind={error.kind}>
      <strong>{errorTitle(error.kind)}</strong>
      <p className="notice-code">
        {error.status === null ? "no answer" : `HTTP ${String(error.status)}`} · {error.code}
      </p>
      <p>{HINT[error.kind]}</p>
      {error.kind === "conflict" && conflictHint(error.code) !== null ? <p>{conflictHint(error.code)}</p> : null}
      {error.reasons.length > 0 ? (
        <ul>
          {error.reasons.map((reason, index) => (
            <li key={index}>{reason}</li>
          ))}
        </ul>
      ) : null}
      {error.kind === "unauthenticated" ? (
        <button
          type="button"
          onClick={() => {
            void queryClient.invalidateQueries({ queryKey: ME_KEY });
          }}
        >
          Sign in again
        </button>
      ) : null}
      {onRetry ? (
        <button type="button" onClick={onRetry}>
          Try again
        </button>
      ) : null}
    </div>
  );
}
