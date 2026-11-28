import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { newRequestId, type ActionResult } from "../api/operations";
import { isApiError, sayMsg, type Msg } from "../api/errors";
import { READ_KEY } from "../queryClient";
import { Time } from "../format";
import { useT } from "../i18n/I18nProvider";
import type { MessageKey, Translate } from "../i18n/translate";
import type { TermId } from "../glossary";
import { ErrorNotice } from "./ErrorNotice";
import { Fact } from "./Fact";
import { AutoResourceLink } from "../links/ResourceLink";
import { Heading } from "./Heading";
import { InfoChip } from "./InfoChip";

/** One input of an operation: what the person types or picks. Every value is a short plain string. */
export interface FieldSpec {
  readonly name: string;
  readonly label: string;
  /** The glossary entry of what the field is (shown as a chip next to its label). */
  readonly term: TermId;
  readonly kind: "text" | "number" | "select";
  /** The options of a `select` (their text is the value). */
  readonly options?: readonly string[];
  /** The whole value must match (an id, a digest); skipped when the field is optional and empty. */
  readonly pattern?: RegExp;
  /**
   * A check beyond the pattern (it may look at the other fields): the problem as a catalog message (said in the
   * language of the screen) or as words already said, or null.
   */
  readonly check?: (value: string, values: Values) => string | Msg | null;
  readonly optional?: boolean;
  readonly hint?: string;
  readonly maxLength?: number;
}

export type Values = Readonly<Record<string, string>>;

/**
 * How long the confirm button of the confirmation step stays disabled after the step opens. The step mounts a danger
 * button where "Review and confirm" was, so a fast second click of a double-click would land on it; for this long it
 * is disabled, with the words saying so (not only a click that is swallowed).
 */
export const CONFIRM_DELAY_MS = 600;

/** What an operation ended as, handed to the screen so it can keep it when the panel itself is replaced. */
export type OperationOutcome =
  | { readonly title: string; readonly result: ActionResult }
  | { readonly title: string; readonly error: unknown };

export interface ActionPanelProps {
  readonly id: string;
  readonly title: string;
  /** The glossary entry of the operation: what happens, who can run it, whether it can be undone, what is audited. */
  readonly term: TermId;
  readonly intro: ReactNode;
  readonly fields: readonly FieldSpec[];
  /** What will happen, in facts, shown on the confirmation (the impact). */
  readonly impact: (values: Values) => ReactNode;
  readonly actionLabel: string;
  /** `tag` of the request id (`stop`, `job`, ...). */
  readonly tag: string;
  /** Sends the operation. The panel calls it only after the confirmation, once per press of the confirm button. */
  readonly execute: (values: Values, requestId: string) => Promise<ActionResult>;
  /**
   * Who the operation will run as (`GET /api/me`: "alice (reviewer)"), stated on the confirmation. There is no
   * login, so this is the one place the person is told whose name the audit row will carry.
   */
  readonly runsAs?: string | undefined;
  /**
   * Why the operation cannot be done now (the console resolved no operating actor, ADR-0073, or it could not be
   * asked). When set, the panel is shown with the reason and everything in it disabled: nothing can be typed, no
   * confirmation reached and no request sent. It is not an authorization (the console's policy decides every
   * operation again on the server).
   */
  readonly lockedReason?: ReactNode | undefined;
  /**
   * Called when a sent operation ends, with its answer or its failure. The panel can be replaced while it runs (the
   * screen offers Resume where it offered Stop when the switch changes), taking its own summary with it: the screen
   * keeps the outcome through this (see `LastOperation`).
   */
  readonly onOutcome?: ((outcome: OperationOutcome) => void) | undefined;
}

/** A failure after which the operation may nevertheless have been carried out (no answer, a timeout, a server error). */
export function maybeApplied(error: unknown): boolean {
  if (!isApiError(error)) return true;
  return ["network", "timeout", "server", "unavailable"].includes(error.kind);
}

function fieldProblem(spec: FieldSpec, value: string, values: Values, t: Translate): string | null {
  const trimmed = value.trim();
  if (trimmed === "") return spec.optional === true ? null : t("components.action.problem_required");
  if (spec.pattern !== undefined && !spec.pattern.test(trimmed)) return t("components.action.problem_pattern");
  if (spec.options !== undefined && !spec.options.includes(trimmed)) return t("components.action.problem_choice");
  const problem = spec.check === undefined ? null : spec.check(trimmed, values);
  return problem === null || typeof problem === "string" ? problem : sayMsg(problem, t);
}

function emptyValues(fields: readonly FieldSpec[]): Values {
  return Object.fromEntries(fields.map((f) => [f.name, f.kind === "select" ? (f.options?.[0] ?? "") : ""]));
}

/** What each outcome of an operation says (the same words everywhere). */
const OUTCOME_KEYS: Readonly<Record<ActionResult["outcome"], MessageKey>> = {
  done: "components.action.outcome.done",
  already_done: "components.action.outcome.already_done",
  replayed: "components.action.outcome.replayed",
};

export function ResultSummary({ result }: { result: ActionResult }) {
  const t = useT();
  return (
    <div role="status" className="notice notice-info" data-outcome={result.outcome}>
      <strong>{t(OUTCOME_KEYS[result.outcome])}</strong>
      <dl className="facts">
        <Fact label={t("components.action.field_at")} term="field.at">
          <Time value={result.at} />
        </Fact>
        {result.target === null ? null : (
          <Fact label={t("components.action.field_target")} term="field.target">
            <AutoResourceLink id={result.target} />
          </Fact>
        )}
        {result.result === null ? null : (
          <Fact label={t("components.action.field_result")} term="field.result">
            {result.result.replaceAll("_", " ")}
          </Fact>
        )}
        {result.jobs_handled === null ? null : (
          <Fact label={t("components.action.field_jobs_handled")} term="field.jobs_handled">
            {result.jobs_handled}
          </Fact>
        )}
      </dl>
      <p className="hint">{t("components.action.audit_note")}</p>
    </div>
  );
}

/**
 * Confirm-then-act. Nothing is sent until the person has seen what will happen and pressed the confirm button:
 *
 * 1. edit: the fields (each checked in the browser before anything is sent; the console checks again);
 * 2. confirm: the impact in facts, who it runs as, and one button. The button is disabled while the call is in
 *    flight, and a failed call is retried with the SAME request id, so a double press or a retry can never act
 *    twice. "Review and confirm" opens this step and sends nothing;
 * 3. the answer: done / already done / replayed, or the failure named with the console's reasons as text.
 *
 * There is no credential to type (ADR-0073 decision 9: the console runs the operation as the actor it resolved at
 * its start), so the confirmation is the only step between a click and the effect. The panel has no `<form>` and
 * never shows a message, an image or a label.
 */
export function ActionPanel(props: ActionPanelProps) {
  // keyed by the operation: when `id` changes (the screen offers Resume where it offered Stop) the whole panel
  // is a new one, so a confirmation or a request id can never carry over to another operation
  return <ActionPanelInner key={props.id} {...props} />;
}

function ActionPanelInner(props: ActionPanelProps) {
  const { id, title, term, intro, fields, impact, actionLabel, tag, execute, runsAs, lockedReason, onOutcome } = props;
  const t = useT();
  const locked = lockedReason !== undefined;
  const queryClient = useQueryClient();
  const [values, setValues] = useState<Values>(() => emptyValues(fields));
  const [phase, setPhase] = useState<"edit" | "confirm">("edit");
  const [requestId, setRequestId] = useState<string | null>(null);
  // the confirm button is disabled until this is true (CONFIRM_DELAY_MS after the step opened)
  const [ready, setReady] = useState(false);
  const confirmStep = useRef<HTMLDivElement>(null);
  const reviewButton = useRef<HTMLButtonElement>(null);
  const focusReview = useRef(false);

  const problems = Object.fromEntries(fields.map((f) => [f.name, fieldProblem(f, values[f.name] ?? "", values, t)]));
  const valid = fields.every((f) => problems[f.name] === null);

  // set at once by the press (the mutation's own `isPending` lags a render behind), cleared when the call ends: two
  // presses in the same instant are one call
  const inFlight = useRef(false);
  const acting = useMutation({
    mutationFn: ({ v, rid }: { v: Values; rid: string }) => execute(v, rid),
    onSuccess: (result) => {
      // told first: the read below can replace this panel (the screen then offers the opposite operation)
      onOutcome?.({ title, result });
      // what the person changed is read again at once
      void queryClient.invalidateQueries({ queryKey: READ_KEY });
    },
    onError: (error) => {
      onOutcome?.({ title, error });
      // a call with no answer may have been applied: what the screen shows is read again
      if (maybeApplied(error)) void queryClient.invalidateQueries({ queryKey: READ_KEY });
    },
    onSettled: () => {
      inFlight.current = false;
    },
  });

  function edit(name: string, value: string) {
    if (locked) return;
    setValues((previous) => ({ ...previous, [name]: value }));
    // a changed input is a different request: its answer and its id are dropped
    setRequestId(null);
    acting.reset();
  }

  function reset() {
    setValues(emptyValues(fields));
    setPhase("edit");
    setRequestId(null);
    acting.reset();
  }

  function goConfirm() {
    if (locked) return;
    acting.reset();
    setRequestId((current) => current ?? newRequestId(tag));
    setReady(false);
    setPhase("confirm");
  }

  function submit() {
    if (locked || !ready || requestId === null || acting.isPending || inFlight.current) return;
    inFlight.current = true;
    acting.mutate({ v: values, rid: requestId });
  }

  // an operating actor that goes away while a confirmation is open locks the panel: back to the edit view
  // (state adjusted while rendering, the pattern React documents for "a prop changed")
  const [wasLocked, setWasLocked] = useState(locked);
  if (locked !== wasLocked) {
    setWasLocked(locked);
    if (locked) setPhase("edit");
  }
  const shownPhase = locked ? "edit" : phase;
  // arm the confirm button a moment after the step opens (a double-click must not pass through it)
  useEffect(() => {
    if (shownPhase !== "confirm" || ready) return;
    const timer = setTimeout(() => {
      setReady(true);
    }, CONFIRM_DELAY_MS);
    return () => {
      clearTimeout(timer);
    };
  }, [shownPhase, ready]);
  // keyboard focus follows the step: into the confirmation when it opens, back to "Review and confirm" after Back
  useEffect(() => {
    if (shownPhase === "confirm") confirmStep.current?.focus();
    else if (focusReview.current) {
      focusReview.current = false;
      reviewButton.current?.focus();
    }
  }, [shownPhase]);
  const result = locked ? undefined : acting.data;
  const canConfirm = !locked && valid;

  return (
    <section aria-labelledby={`${id}-title`} className="panel action-panel" data-panel={id} data-phase={shownPhase} {...(locked ? { "data-locked": "true" } : {})}>
      <Heading level={3} id={`${id}-title`} term={term}>
        {title}
      </Heading>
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
            {t("components.action.start_another")}
          </button>
        </>
      ) : shownPhase === "edit" ? (
        <div role="group" aria-label={t("components.action.details_aria", { title })}>
          {fields.map((f) => {
            const fieldId = `${id}-${f.name}`;
            const value = values[f.name] ?? "";
            const problem = problems[f.name] ?? null;
            const showProblem = problem !== null && value !== "";
            return (
              <div key={f.name} className="field">
                <span className="label-row">
                  <label htmlFor={fieldId}>{f.label}</label>
                  <InfoChip term={f.term} />
                </span>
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
                      <option key={option} value={option} data-i18n-skip="true">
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
                  {showProblem
                    ? t("components.action.field_problem", { label: f.label, problem })
                    : (f.hint ?? (f.optional === true ? t("components.action.optional") : ""))}
                </span>
              </div>
            );
          })}
          <button
            type="button"
            ref={reviewButton}
            onClick={goConfirm}
            disabled={!canConfirm}
            {...(locked ? { "aria-describedby": `${id}-locked` } : {})}
          >
            {t("components.action.review")}
          </button>
        </div>
      ) : (
        <div role="group" aria-label={t("components.action.confirm_aria", { title })} className="confirm" ref={confirmStep} tabIndex={-1}>
          <div className="impact" data-impact="true">
            {impact(values)}
          </div>
          <p className="hint" data-operation-chip="true">
            {t("components.action.chip_lead")}
            <InfoChip term={term} />
          </p>
          <p className="hint" data-runs-as="true">
            {t("components.action.confirm_note", {
              runs: runsAs === undefined ? t("components.action.runs_as_console") : t("components.action.runs_as", { actor: runsAs }),
              action: actionLabel,
            })}
          </p>
          <div className="buttons">
            <button
              type="button"
              onClick={() => {
                focusReview.current = true;
                setPhase("edit");
                acting.reset();
              }}
              disabled={acting.isPending}
            >
              {t("components.action.back")}
            </button>
            <button type="button" className="danger" onClick={submit} disabled={acting.isPending || !ready}>
              {acting.isPending ? t("components.action.working") : ready ? actionLabel : t("components.action.confirm_wait")}
            </button>
          </div>
          {acting.isError ? <ErrorNotice error={acting.error} /> : null}
          {acting.isError ? (
            <p className="hint" data-retry-note="true">
              {t("components.action.retry_note", { action: actionLabel })}
            </p>
          ) : null}
        </div>
      )}
    </section>
  );
}
