import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState, type RefObject } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router";
import type { Me } from "./api/client";
import { isApiError } from "./api/errors";
import { useApi } from "./api/context";
import { ErrorNotice } from "./components/ErrorNotice";
import { KillSwitchBanner } from "./components/KillSwitchBanner";
import { NAV } from "./nav";
import { ME_KEY } from "./queryClient";
import { VIEW_ROUTES } from "./routes";
import { LoginForm, LoginView } from "./views/LoginView";
import { Placeholder } from "./views/Placeholder";

/**
 * The console without a session (ADR-0072): everything can be read, nothing can be changed. The notice says so and
 * "Sign in" opens the form as a panel over the view; the view behind it stays where it is.
 */
const SIGN_IN_PANEL_ID = "sign-in-panel";

function AnonymousNotice({
  open,
  onToggle,
  opener,
}: {
  open: boolean;
  onToggle: () => void;
  opener: RefObject<HTMLButtonElement | null>;
}) {
  return (
    <p className="notice notice-info" role="note" data-testid="anonymous-notice">
      Read-only: you are viewing without signing in. Signing in is needed only to operate (stop, cancel, permit, review).{" "}
      <button type="button" ref={opener} onClick={onToggle} aria-expanded={open} aria-controls={SIGN_IN_PANEL_ID}>
        Sign in
      </button>
    </p>
  );
}

function Layout({ me, refreshError }: { me: Me; refreshError?: unknown }) {
  const api = useApi();
  const anonymous = !me.authenticated;
  const [signingIn, setSigningIn] = useState(false);
  const opener = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLElement>(null);
  // opening the panel moves the focus to the token field (the panel is outside the view, so the page would otherwise
  // leave the keyboard where it was)
  useEffect(() => {
    if (signingIn) panel.current?.querySelector<HTMLInputElement>("#actor-token")?.focus();
  }, [signingIn]);
  const closePanel = () => {
    setSigningIn(false);
    opener.current?.focus(); // back to the control that opened it
  };
  const queryClient = useQueryClient();
  const location = useLocation();
  const main = useRef<HTMLElement>(null);
  // after a navigation the keyboard focus moves to the new view (a hash route does not reload the page)
  useEffect(() => {
    main.current?.focus();
  }, [location.pathname]);
  const logout = useMutation({
    mutationFn: () => api.logout(),
    // reset (not clear): every cached answer of the ended session is dropped, and the session check
    // asks again, so the login view appears without a "session ended" notice
    onSuccess: () => queryClient.resetQueries(),
  });
  return (
    <div className="shell">
      <header className="topbar">
        <span className="brand">MLOps Factory console</span>
        <span className="who" data-testid="who">
          {anonymous ? `${me.actor_id} · read-only` : `${me.actor_id} · ${me.role ?? "no role"}${me.read_only ? " · read-only" : ""}`}
        </span>
        {anonymous ? null : (
          <button
            type="button"
            onClick={() => {
              logout.mutate();
            }}
            disabled={logout.isPending}
          >
            Sign out
          </button>
        )}
      </header>
      {anonymous ? (
        <AnonymousNotice
          open={signingIn}
          opener={opener}
          onToggle={() => {
            if (signingIn) closePanel();
            else setSigningIn(true);
          }}
        />
      ) : null}
      {anonymous && signingIn ? (
        <section
          ref={panel}
          id={SIGN_IN_PANEL_ID}
          role="dialog"
          aria-label="Sign in"
          className="panel sign-in-panel"
          onKeyDown={(event) => {
            if (event.key === "Escape") closePanel();
          }}
        >
          <h2>Sign in to operate</h2>
          <p className="hint">Sign in with an actor token. It is sent once and is not stored in this browser.</p>
          <LoginForm
            onSignedIn={() => {
              setSigningIn(false);
            }}
            onCancel={closePanel}
          />
        </section>
      ) : null}
      {refreshError === undefined ? null : (
        <p className="notice notice-warn" role="note" data-testid="me-refresh-warning">
          Could not refresh the session state ({isApiError(refreshError) && refreshError.status !== null ? `HTTP ${String(refreshError.status)}` : "no answer"}).
          What is shown may be out of date, and who is signed in may have changed.{" "}
          <button
            type="button"
            onClick={() => {
              void queryClient.invalidateQueries({ queryKey: ME_KEY });
            }}
          >
            Try again
          </button>
        </p>
      )}
      {logout.isError ? <ErrorNotice error={logout.error} /> : null}
      <KillSwitchBanner />
      <div className="body">
        <nav aria-label="Views">
          <ul>
            {NAV.map((item) => (
              <li key={item.path}>
                <NavLink to={item.path} end={item.path === "/"}>
                  {item.label}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
        <main ref={main} tabIndex={-1} aria-label="View">
          <Routes>
            {VIEW_ROUTES.map(({ path, View }) => (
              <Route key={path} path={path} element={<View />} />
            ))}
            {NAV.filter((item) => item.task !== null).map((item) => (
              <Route
                key={item.path}
                path={item.path}
                element={<Placeholder title={item.label} task={item.task ?? ""} />}
              />
            ))}
            <Route path="*" element={<Placeholder title="Not found" task="(none)" />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}

/**
 * The session check: ask `GET /api/me`. An answer, signed in or anonymous (ADR-0072), shows the layout: the
 * console opens without a login. A 401 means the console was started with `--require-login`: only then the login
 * view is shown. Any other failure (503, 408, 5xx, no answer) is shown as that failure, never as "signed out".
 */
export function App() {
  const api = useApi();
  const me = useQuery({ queryKey: ME_KEY, queryFn: () => api.me() });

  if (me.isPending) return <p role="status">Checking the session…</p>;
  if (me.isError) {
    if (isApiError(me.error) && me.error.kind === "unauthenticated") {
      // the query keeps its last data on a failed refetch: data + 401 means a session that ended
      return <LoginView {...(me.data ? { notice: "The session ended. Sign in again." } : {})} />;
    }
    // a refresh that fails after a success keeps the layout (and a half-typed panel) with a small warning
    if (me.data !== undefined) return <Layout me={me.data} refreshError={me.error} />;
    // nothing is known yet: the layout is gone, the kill switch is not: it is read on its own
    return (
      <>
        <KillSwitchBanner />
        <main className="login">
          <h1>MLOps Factory console</h1>
          <ErrorNotice error={me.error} onRetry={() => void me.refetch()} />
        </main>
      </>
    );
  }
  return <Layout me={me.data} />;
}
