import type { UseQueryResult } from "@tanstack/react-query";
import type { ReactNode } from "react";
import type { Me } from "../api/client";
import { isApiError } from "../api/errors";
import { InfoChip } from "./InfoChip";

type Reason = NonNullable<Me["reason"]>;

const TONE_CLASS = {
  warn: "notice notice-warn operations-bar",
  info: "notice notice-info operations-bar operations-bar-readonly",
} as const;

/** What each reason code of `GET /api/me` means for the person (the console sends a code, never a sentence). */
const REASON_TEXT: Readonly<Record<Reason, string>> = {
  no_actor_registered: "no actor is registered, so the console has nobody to run operations as",
  no_human_actor: "only agent or service actors are registered, and operations need an actor with a human role",
  several_human_actors: "several human actors are registered and the console was not told which one to use",
  subject_changed: "the actor the console started with is no longer registered as it was",
  registry_unavailable: "the actor registry could not be read",
};

export function reasonText(reason: Reason | null): string {
  return reason === null ? "no operating actor was resolved" : REASON_TEXT[reason];
}

/** The commands that fix a read-only start, as the console lists them (text only, never run from here). */
export function Remedies({ remedies }: { remedies: Me["remedies"] }) {
  if (remedies.length === 0) return null;
  return (
    <>
      {" "}
      To fix it:{" "}
      {remedies.map((remedy, index) => (
        <span key={remedy}>
          {index === 0 ? "" : ", or "}
          <code>{remedy}</code>
        </span>
      ))}
      .
    </>
  );
}

/** Why the operations are disabled, in words, with the commands that fix it. */
export function DisabledReason({ me }: { me: Me }) {
  return (
    <>
      Operations are disabled: {reasonText(me.reason)}.
      <Remedies remedies={me.remedies} />
    </>
  );
}

/**
 * The bar that is on every page (it has no close button and no way to hide it): it says, in the console's own words,
 * that the operations are OPEN. There is no login: whoever can reach this port can stop the system, resume it,
 * cancel a job or a workflow and record a review decision, as the actor the console resolved when it started. The
 * bar says that actor's name and role, and when the console chose it by itself (the one registered human actor)
 * says so and how to pin it. Nothing here calls the operations safe or secured: they are not, they are open.
 *
 * When no actor was resolved the bar says the console is read-only and why. While the answer is unknown (not read
 * yet, or the read failed) the bar says that too, and the controls stay disabled.
 */
export function OperationsBar({ me }: { me: UseQueryResult<Me> }) {
  const data = me.data;
  const status = (state: "open" | "disabled" | "unknown", tone: "warn" | "info", children: ReactNode) => (
    <section
      aria-label="Operations status"
      className={TONE_CLASS[tone]}
      data-testid="operations-bar"
      data-operations={state}
    >
      {children} <InfoChip term="concept.operations_bar" />
    </section>
  );
  if (data === undefined) {
    return status(
      "unknown",
      "warn",
      me.isError
        ? `Who operations run as could not be read (${failureText(me.error)}): operations are disabled until it can.`
        : "Checking who operations run as…",
    );
  }
  const refresh = me.isError ? (
    <span data-testid="me-refresh-warning">
      {" "}
      The last refresh failed ({failureText(me.error)}): this may be out of date.{" "}
      <button
        type="button"
        onClick={() => {
          void me.refetch();
        }}
      >
        Try again
      </button>
    </span>
  ) : null;
  if (data.can_operate) {
    return status(
      "open",
      "warn",
      <>
        <strong>
          Operations are open: they run as {data.actor_id} ({data.role}). Anyone who can reach this port can operate.
        </strong>
        {data.auto_selected ? (
          <>
            {" "}
            The console chose this actor itself, because it is the only registered human actor. <code>--as</code> pins it:{" "}
            <code>factory console serve --as {data.actor_id}</code>.
          </>
        ) : null}
        {refresh}
      </>,
    );
  }
  return status(
    "disabled",
    "info",
    <>
      <strong>Read-only.</strong> <DisabledReason me={data} />
      {refresh}
    </>,
  );
}

function failureText(error: unknown): string {
  return isApiError(error) && error.status !== null ? `HTTP ${String(error.status)}` : "no answer";
}
