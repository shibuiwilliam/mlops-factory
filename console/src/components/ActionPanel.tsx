import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useRef, useState, type ReactNode } from "react";
import { isApiError } from "../api/errors";
import { OUTCOME_TEXT, newRequestId, type ActionResult } from "../api/operations";
import { ME_KEY, READ_KEY } from "../queryClient";
import { ErrorNotice } from "./ErrorNotice";

/** One input of an operation: what the person types or picks. Every value is a short plain string. */
export interface FieldSpec {
  readonly name: string;
  readonly label: string;
  readonly kind: "text" | "number" | "select";
  /** The options of a `select` (their text is the value). */
  readonly options?: readonly string[];
  /** The whole value must match (an id, a digest); skipped when the field is optional and empty. */
  readonly pattern?: RegExp;
  /** A check beyond the pattern (it may look at the other fields): the problem in words, or null. */
  readonly check?: (value: string, values: Values) => string | null;
  readonly optional?: boolean;
  readonly hint?: string;
  readonly maxLength?: number;
}

export type Values = Readonly<Record<string, string>>;

/** A step that reads, and changes nothing, before the confirmation (the review packet of a permit). */
export interface Prepare<P> {
  readonly label: string;
  readonly run: (values: Values, requestId: string) => Promise<P>;
  readonly show: (prepared: P) => ReactNode;
  /** false: the prepared answer says the operation cannot be done; the confirmation is not offered. */
  readonly ready: (prepared: P) => boolean;
}

export interface ActionPanelProps<P> {
  readonly id: string;
  readonly title: string;
  readonly intro: ReactNode;
  readonly fields: readonly FieldSpec[];
  readonly prepare?: Prepare<P>;
  /** What will happen, in facts, shown on the confirmation (the impact). */
  readonly impact: (values: Values, prepared: P | null) => ReactNode;
  readonly actionLabel: string;
  /** `tag` of the request id (`stop`, `permit`, ...). */
  readonly tag: string;
  readonly execute: (values: Values, prepared: P | null, token: string, requestId: string) => Promise<ActionResult>;
  /**
   * Why the operation cannot be done now (the viewer is not signed in, ADR-0072). When set, the panel is shown with
   * the reason and everything in it disabled: nothing can be typed, no packet read, no confirmation reached and no
   * request sent. It is not an authorization (the console's policy decides every operation again on the server).
   */
  readonly lockedReason?: string | undefined;
}

function fieldProblem(spec: FieldSpec, value: string, values: Values): string | null {
  const trimmed = value.trim();
  if (trimmed === "") return spec.optional === true ? null : "required";
  if (spec.pattern !== undefined && !spec.pattern.test(trimmed)) return "not in the expected form";
  if (spec.options !== undefined && !spec.options.includes(trimmed)) return "not one of the choices";
  return spec.check === undefined ? null : spec.check(trimmed, values);
}

function emptyValues(fields: readonly FieldSpec[]): Values {
  return Object.fromEntries(fields.map((f) => [f.name, f.kind === "select" ? (f.options?.[0] ?? "") : ""]));
}

function ResultSummary({ result }: { result: ActionResult }) {
  return (
    <div role="status" className="notice notice-info" data-outcome={result.outcome}>
      <strong>{OUTCOME_TEXT[result.outcome]}.</strong>
      <dl className="facts">
        {result.target === null ? null : (
          <>
            <dt>Target</dt>
            <dd>{result.target}</dd>
          </>
        )}
        {result.result === null ? null : (
          <>
            <dt>Result</dt>
            <dd>{result.result.replaceAll("_", " ")}</dd>
          </>
        )}
        {result.permit_id === null ? null : (
          <>
            <dt>Permit</dt>
            <dd>{result.permit_id}</dd>
          </>
        )}
        {result.permit_digest === null ? null : (
          <>
            <dt>Permit digest</dt>
            <dd>{result.permit_digest}</dd>
          </>
        )}
        {result.candidate === null ? null : (
          <>
            <dt>Candidate</dt>
            <dd>{result.candidate}</dd>
          </>
        )}
        {result.evaluation_report === null ? null : (
          <>
            <dt>Evaluation report</dt>
            <dd>{result.evaluation_report}</dd>
          </>
        )}
        {result.expires_at === null ? null : (
          <>
            <dt>Expires</dt>
            <dd>{result.expires_at}</dd>
          </>
        )}
        {result.jobs_handled === null ? null : (
          <>
            <dt>Active jobs handled</dt>
            <dd>{result.jobs_handled}</dd>
          </>
        )}
      </dl>
      <p className="hint">Recorded in the audit log with your actor id and role, the time, the target and the reason.</p>
    </div>
  );
}

/**
 * Confirm-then-act. Nothing is sent until the person has seen what will happen and typed their actor token
 * again (the policy re-authenticates every operation):
 *
 * 1. edit: the fields (each checked in the browser before anything is sent; the console checks again);
 * 2. optionally `prepare`: a read of what the operation would be bound to (never a change);
 * 3. confirm: the impact in facts, the token field (a password field; cleared the moment it is submitted and
 *    kept nowhere), and one button. It is disabled while the call is in flight, and a failed call is retried
 *    with the SAME request id, so a double press or a retry can never act twice;
 * 4. the answer: done / already done / replayed, or the failure named with the console's reasons as text.
 *
 * The panel has no `<form>` (the login is the only form of the console) and never shows a message, an image or a label.
 */
export function ActionPanel<P>(props: ActionPanelProps<P>) {
  // keyed by the operation: when `id` changes (the screen offers Resume where it offered Stop) the whole panel
  // is a new one, so a confirmation, a typed token or a request id can never carry over to another operation
  return <ActionPanelInner<P> key={props.id} {...props} />;
}

function ActionPanelInner<P>(props: ActionPanelProps<P>) {
  const { id, title, intro, fields, prepare, impact, actionLabel, tag, execute, lockedReason } = props;
  const locked = lockedReason !== undefined;
  const queryClient = useQueryClient();
  const [values, setValues] = useState<Values>(() => emptyValues(fields));
  const [phase, setPhase] = useState<"edit" | "confirm">("edit");
  const [prepared, setPrepared] = useState<P | null>(null);
  const [requestId, setRequestId] = useState<string | null>(null);
  const [token, setToken] = useState("");
  // The token is handed to the call through this ref and not as a mutation variable: TanStack Query keeps the
  // variables of a mutation (`mutation.variables`, the mutation cache) until it is reset. What this does NOT
  // guarantee: a JavaScript string cannot be wiped, so the value stays in memory until it is collected, and
  // while the request is in flight it is in the request body (visible to the browser's developer tools).
  const tokenRef = useRef("");
  const [stale, setStale] = useState<string | null>(null);

  const problems = Object.fromEntries(fields.map((f) => [f.name, fieldProblem(f, values[f.name] ?? "", values)]));
  const valid = fields.every((f) => problems[f.name] === null);

  const afterFailure = (error: unknown) => {
    // a 401 means the session ended: ask the session check again so the sign-in view appears
    if (isApiError(error) && error.kind === "unauthenticated") void queryClient.invalidateQueries({ queryKey: ME_KEY });
  };
  const preparing = useMutation({
    mutationFn: ({ v, rid }: { v: Values; rid: string }) => (prepare === undefined ? Promise.reject(new Error("no prepare step")) : prepare.run(v, rid)),
    onSuccess: (answer) => {
      setPrepared(answer);
    },
    onError: afterFailure,
  });
  const acting = useMutation({
    mutationFn: ({ v, p, rid }: { v: Values; p: P | null; rid: string }) => {
      const t = tokenRef.current;
      tokenRef.current = ""; // taken once; nothing in the mutation's variables or state holds it
      return execute(v, p, t, rid);
    },
    onSuccess: () => {
      // what the person changed is read again at once
      void queryClient.invalidateQueries({ queryKey: READ_KEY });
    },
    onError: (error) => {
      afterFailure(error);
      // The console refused because what was read is no longer what the operation would act on (409 or 422:
      // "the evidence changed since it was reviewed", a stale revision ...). The packet and the request id
      // of that attempt are dropped, so the person reads the packet again and confirms a new request; a
      // transient failure (503, no answer) keeps both and the retry stays the same request.
      if (prepare !== undefined && isApiError(error) && (error.status === 409 || error.status === 422)) {
        setPrepared(null);
        setRequestId(null);
        setPhase("edit");
        setStale("The console refused this request. What you read is out of date: read it again before confirming.");
      }
    },
  });

  function edit(name: string, value: string) {
    if (locked) return;
    setValues((previous) => ({ ...previous, [name]: value }));
    // a changed input is a different request: its answers and its id are dropped
    setPrepared(null);
    setRequestId(null);
    setStale(null);
    preparing.reset();
    acting.reset();
  }

  function reset() {
    setValues(emptyValues(fields));
    setPhase("edit");
    setPrepared(null);
    setRequestId(null);
    setToken("");
    tokenRef.current = "";
    setStale(null);
    preparing.reset();
    acting.reset();
  }

  function goConfirm() {
    if (locked) return;
    setStale(null);
    acting.reset();
    setRequestId((current) => current ?? newRequestId(tag));
    setPhase("confirm");
  }

  function preview() {
    if (locked) return;
    // a read of its own: it has its own id and does not fix the id of the operation
    preparing.mutate({ v: values, rid: newRequestId(`${tag}-preview`) });
  }

  function submit() {
    if (locked || requestId === null || token === "" || acting.isPending) return;
    tokenRef.current = token;
    setToken(""); // not kept in the field after the call
    acting.mutate({ v: values, p: prepared, rid: requestId });
  }

  // a session that ends while a confirmation is open locks the panel: back to the edit view, the typed token dropped
  // (state adjusted while rendering, the pattern React documents for "a prop changed")
  const [wasLocked, setWasLocked] = useState(locked);
  if (locked !== wasLocked) {
    setWasLocked(locked);
    if (locked) {
      setPhase("edit");
      setToken("");
    }
  }
  const shownPhase = locked ? "edit" : phase;
  const result = locked ? undefined : acting.data;
  const canConfirm = !locked && valid && (prepare === undefined || (prepared !== null && prepare.ready(prepared)));

  return (
    <section aria-labelledby={`${id}-title`} className="panel action-panel" data-panel={id} data-phase={shownPhase} {...(locked ? { "data-locked": "true" } : {})}>
      <h3 id={`${id}-title`}>{title}</h3>
      <div className="hint">{intro}</div>
      {locked ? (
        <p id={`${id}-locked`} className="notice notice-info" role="note" data-locked-reason="true">
          {lockedReason}
        </p>
      ) : null}
      {result !== undefined ? (
        <>
          <ResultSummary result={result} />
          <button type="button" onClick={reset}>
            Start another
          </button>
        </>
      ) : shownPhase === "edit" ? (
        <div role="group" aria-label={`${title}: details`}>
          {stale === null ? null : (
            <p className="notice notice-warn" role="note" data-stale-packet="true">
              {stale}
            </p>
          )}
          {acting.isError && stale !== null ? <ErrorNotice error={acting.error} /> : null}
          {fields.map((f) => {
            const fieldId = `${id}-${f.name}`;
            const value = values[f.name] ?? "";
            const problem = problems[f.name] ?? null;
            const showProblem = problem !== null && value !== "";
            return (
              <div key={f.name} className="field">
                <label htmlFor={fieldId}>{f.label}</label>
                {f.kind === "select" ? (
                  <select
                    id={fieldId}
                    value={value}
                    disabled={locked}
                    {...(locked ? { "aria-describedby": `${id}-locked` } : {})}
                    onChange={(event) => {
                      edit(f.name, event.target.value);
                    }}
                  >
                    {(f.options ?? []).map((option) => (
                      <option key={option} value={option}>
                        {option.replaceAll("_", " ")}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    id={fieldId}
                    type="text"
                    inputMode={f.kind === "number" ? "decimal" : "text"}
                    autoComplete="off"
                    spellCheck={false}
                    maxLength={f.maxLength ?? 200}
                    disabled={locked}
                    value={value}
                    aria-invalid={showProblem}
                    aria-describedby={locked ? `${fieldId}-note ${id}-locked` : `${fieldId}-note`}
                    onChange={(event) => {
                      edit(f.name, event.target.value);
                    }}
                  />
                )}
                <span id={`${fieldId}-note`} className={showProblem ? "field-problem" : "hint"}>
                  {showProblem ? `${f.label}: ${problem}` : (f.hint ?? (f.optional === true ? "optional" : ""))}
                </span>
              </div>
            );
          })}
          {prepare === undefined ? null : (
            <>
              <button
                type="button"
                onClick={preview}
                disabled={locked || !valid || preparing.isPending}
                {...(locked ? { "aria-describedby": `${id}-locked` } : {})}
              >
                {preparing.isPending ? "Reading…" : prepare.label}
              </button>
              {preparing.isError ? <ErrorNotice error={preparing.error} /> : null}
              {prepared === null ? null : <div className="prepared">{prepare.show(prepared)}</div>}
            </>
          )}
          <button
            type="button"
            onClick={goConfirm}
            disabled={!canConfirm}
            {...(locked ? { "aria-describedby": `${id}-locked` } : {})}
          >
            Review and confirm
          </button>
        </div>
      ) : (
        <div role="group" aria-label={`${title}: confirm`} className="confirm">
          <div className="impact" data-impact="true">
            {impact(values, prepared)}
          </div>
          <p className="hint">
            This is recorded in the audit log: your actor id and role, the time, the target and your reason. Do not paste
            message text, labels or tokens into a reason.
          </p>
          <label htmlFor={`${id}-token`}>Your actor token (asked again for every operation)</label>
          <input
            id={`${id}-token`}
            type="password"
            autoComplete="off"
            spellCheck={false}
            value={token}
            onChange={(event) => {
              setToken(event.target.value);
            }}
          />
          <div className="buttons">
            <button
              type="button"
              onClick={() => {
                setPhase("edit");
                setToken("");
                tokenRef.current = "";
                acting.reset();
              }}
              disabled={acting.isPending}
            >
              Back
            </button>
            <button type="button" className="danger" onClick={submit} disabled={token === "" || acting.isPending}>
              {acting.isPending ? "Working…" : actionLabel}
            </button>
          </div>
          {acting.isError ? (
            <ErrorNotice error={acting.error} />
          ) : null}
          {acting.isError ? (
            <p className="hint" data-retry-note="true">
              Nothing is retried for you. Type the token again to try again: the same request id is used, so it cannot
              act twice.
            </p>
          ) : null}
        </div>
      )}
    </section>
  );
}
