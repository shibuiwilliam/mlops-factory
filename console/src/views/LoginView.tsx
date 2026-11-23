import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useRef, useState, type SyntheticEvent } from "react";
import { useApi } from "../api/context";
import { isApiError, type ErrorKind } from "../api/errors";
import { ME_KEY, dropReadQueries } from "../queryClient";

const FAILURE_HINT: Readonly<Partial<Record<ErrorKind, string>>> = {
  unauthenticated: "Check the token and try again.",
  forbidden: "The sign-in was refused. Open the console at its own address and try again.",
  rate_limited: "Too many attempts. Wait a while before trying again.",
  timeout: "The console did not answer in time. Try again.",
  network: "The console did not answer. Try again later.",
  unavailable: "The console did not answer: it is not ready. Try again later.",
  server: "The console did not answer: it failed. Try again later.",
};

/**
 * A failed sign-in is a fixed sentence and a fixed hint for the kind of failure, with the HTTP status. The
 * console's own reasons and code are not shown here (defence in depth: nothing a server sends is echoed next to a
 * token field).
 */
function LoginFailure({ error }: { error: unknown }) {
  const kind = isApiError(error) ? error.kind : "unexpected";
  const status = isApiError(error) && error.status !== null ? `HTTP ${String(error.status)}` : "no answer";
  return (
    <div role="alert" className="notice notice-error" data-kind={kind}>
      <strong>Could not sign in</strong>
      <p>{FAILURE_HINT[kind] ?? "Try again."}</p>
      <p className="notice-code">{status}</p>
    </div>
  );
}

/**
 * The actor token is typed into a password field, sent once to `POST /api/session` and cleared from
 * the field at once. It is not kept in state after the call, in storage, in the URL or in a cookie the
 * script can read: the server answers with an HttpOnly session cookie.
 *
 * It is the sign-in form of both places that ask: the panel the person opens with "Sign in" (the console is
 * read-only until then, ADR-0072) and the full-page view of a console that refuses reads without a session
 * (`--require-login`).
 */
export function LoginForm({ onSignedIn, onCancel }: { onSignedIn?: () => void; onCancel?: () => void }) {
  const api = useApi();
  const queryClient = useQueryClient();
  const [token, setToken] = useState("");
  // The token goes to the call through this ref and not as a mutation variable: TanStack Query keeps the variables
  // of a mutation (`mutation.variables`, the mutation cache) until it is collected. A JavaScript string cannot be
  // wiped, so the value stays in memory until collected, and in the request body while the call is in flight.
  const tokenRef = useRef("");
  const login = useMutation({
    mutationFn: () => {
      const value = tokenRef.current;
      tokenRef.current = ""; // taken once; nothing in the mutation's variables or state holds it
      return api.login(value);
    },
    onSuccess: (me) => {
      // nothing read for an earlier session may be rendered for this one
      dropReadQueries(queryClient);
      queryClient.setQueryData(ME_KEY, me);
      onSignedIn?.();
    },
  });

  function submit(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    const value = token;
    setToken("");
    if (value === "") return;
    tokenRef.current = value;
    login.mutate();
  }

  return (
    <>
      <form onSubmit={submit}>
        <label htmlFor="actor-token">Actor token</label>
        <input
          id="actor-token"
          name="actor-token"
          type="password"
          autoComplete="off"
          spellCheck={false}
          value={token}
          onChange={(event) => {
            setToken(event.target.value);
          }}
        />
        <button type="submit" disabled={login.isPending || token === ""}>
          {login.isPending ? "Signing in…" : "Sign in"}
        </button>
        {onCancel === undefined ? null : (
          <button type="button" onClick={onCancel} disabled={login.isPending}>
            Cancel
          </button>
        )}
      </form>
      {login.isError ? <LoginFailure error={login.error} /> : null}
    </>
  );
}

/** The full-page sign-in: shown only when the console answers a read with 401 (it was started with `--require-login`). */
export function LoginView({ notice }: { notice?: string }) {
  return (
    <main className="login">
      <h1>MLOps Factory console</h1>
      <p>This console needs a sign-in to show anything. Sign in with an actor token. It is sent once and is not stored in this browser.</p>
      {notice ? <p className="notice notice-info">{notice}</p> : null}
      <LoginForm />
    </main>
  );
}
