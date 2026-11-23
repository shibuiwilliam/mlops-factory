import { conflictHint, errorTitle, isApiError } from "../api/errors";

/** An explicit failure: what happened, the machine code and the console's reasons, as plain text. */
export function ErrorNotice({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  if (!isApiError(error)) {
    return (
      <div role="alert" className="notice notice-error" data-kind="unexpected">
        <strong>Unexpected failure</strong>
        <p>The screen could not interpret the failure.</p>
        {onRetry ? <button onClick={onRetry}>Try again</button> : null}
      </div>
    );
  }
  return (
    <div role="alert" className="notice notice-error" data-kind={error.kind}>
      <strong>{errorTitle(error.kind)}</strong>
      <p className="notice-code">
        {error.status === null ? "no answer" : `HTTP ${String(error.status)}`} · {error.code}
      </p>
      {error.kind === "conflict" && conflictHint(error.code) !== null ? <p>{conflictHint(error.code)}</p> : null}
      {error.reasons.length > 0 ? (
        <ul>
          {error.reasons.map((reason, index) => (
            <li key={index}>{reason}</li>
          ))}
        </ul>
      ) : null}
      {onRetry ? <button onClick={onRetry}>Try again</button> : null}
    </div>
  );
}
