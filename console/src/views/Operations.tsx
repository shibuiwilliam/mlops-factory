import { NotProjectScoped } from "../scope/NotProjectScoped";
import { useState, type ReactNode } from "react";
import { useMe } from "../api/me";
import { useApi } from "../api/context";
import { HOLD_REASONS, PATTERNS, REJECT_REASONS, reasonProblem } from "../api/operations";
import { useKillSwitch, usePermits } from "../api/queries";
import { ActionPanel, type FieldSpec, type OperationOutcome, type Values } from "../components/ActionPanel";
import { LastOperation } from "../components/LastOperation";
import { ErrorPanel } from "../components/ErrorPanel";
import { Heading } from "../components/Heading";
import { NotChartedNote } from "../charts/placed/common";
import { DisabledReason } from "../components/OperationsBar";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { measuredWord } from "../components/measure";
import { usePageState } from "../components/usePage";

const REASON: FieldSpec = {
  name: "reason",
  label: "Reason",
  term: "field.reason_text",
  kind: "text",
  maxLength: 200,
  check: (value) => reasonProblem(value),
  hint: "One plain line (3 to 200 characters). It is written to the audit log.",
};

function reasonCodeProblem(value: string, values: Values): string | null {
  const allowed: readonly string[] = values.action === "hold" ? HOLD_REASONS : REJECT_REASONS;
  return allowed.includes(value) ? null : `a ${values.action ?? "hold"} takes one of: ${allowed.join(", ").replaceAll("_", " ")}`;
}

function Quote({ children }: { children: ReactNode }) {
  return <q className="quoted">{children}</q>;
}

/**
 * Operations (Y06; open since Y20/Y22, ADR-0073): stop and resume the kill switch, cancel a job or a workflow, hold
 * or reject a review item. There is no login: when the console resolved an operating actor (`GET /api/me`,
 * `can_operate`) every control is enabled and runs as that actor, and the bar on every page says so. Every operation
 * is confirm-then-act (see `ActionPanel`): the impact is shown and nothing is sent before the confirm button. The
 * console decides nothing here: its policy check and audit row follow, and a refusal is shown as what it is. When it
 * resolved nobody, every control is shown disabled with the reason and the commands that fix it. Release permits are
 * shown (read-only); issuing and revoking one is done with `factory permit` or on the :8200 review screen.
 */
export function Operations() {
  const api = useApi();
  const me = useMe();
  // the outcome of the last operation: kept here, because the panel that sent it can be replaced (Stop <-> Resume)
  const [last, setLast] = useState<OperationOutcome | null>(null);
  const kill = useKillSwitch();
  const pmPage = usePageState("pm_");
  const permits = usePermits({ limit: pmPage.limit, offset: pmPage.offset });
  const switchWord = kill.data === undefined ? null : measuredWord(kill.data.kill_switch);
  const profile = me.data;
  const runsAs = profile?.can_operate === true ? `${profile.actor_id ?? ""} (${profile.role ?? ""})` : undefined;
  // controls are enabled only when the console says it can operate; until it says so (not read yet, or the read
  // failed) and when it says it cannot, they are shown disabled with the reason. It is not an authorization.
  const lockedReason: ReactNode | undefined =
    profile === undefined
      ? me.isError
        ? "Operations are disabled: who they would run as could not be read."
        : "Operations are disabled until the console says who they run as."
      : profile.can_operate
        ? undefined
        : <DisabledReason me={profile} />;
  return (
    <section aria-labelledby="operations-title">
      <Heading level={2} id="operations-title" term="screen.operations">
        Operations
      </Heading>
      <p className="hint">
        {runsAs !== undefined
          ? "Operations are open: anyone who can reach this port can run them."
          : "Operations are not available on this console: it has no operating actor, so every control is disabled."}{" "}
        Each one shows what it will do, asks you to confirm, runs as the console&apos;s operating actor, is decided by
        the operation policy and is written to the audit log. Contracts, evaluation criteria, approval policy and
        budget caps cannot be changed here.
      </p>
      <NotChartedNote of="Operations" />
      {me.isPending ? <p role="status">Checking who operations run as…</p> : null}
      {me.isError && profile === undefined ? (
        <ErrorPanel
          error={me.error}
          onRetry={() => {
            void me.refetch();
          }}
        />
      ) : null}
      {profile?.can_operate === false ? (
        <p className="notice notice-info" role="note" data-read-only="true">
          <DisabledReason me={profile} />
        </p>
      ) : null}
      {last === null ? null : (
        <LastOperation
          outcome={last}
          onDismiss={() => {
            setLast(null);
          }}
        />
      )}
      <section aria-labelledby="ops-kill-title" className="panel" data-group="kill-switch">
        <Heading level={3} id="ops-kill-title" term="concept.kill_switch">
          Kill switch
        </Heading>
        <NotProjectScoped
          what={(p) => `The kill switch is one flag for the whole factory, not limited to ${p}: Stop and Resume apply to every project.`}
        />
        <p data-kill-state={switchWord ?? "unknown"}>
          {switchWord === "set"
            ? "The kill switch is set."
            : switchWord === "clear"
              ? "The kill switch is clear."
              : "The kill switch state is unknown (it could not be read or is not measured)."}
        </p>
        {switchWord === "set" ? (
          <ActionPanel
            key="ops-resume"
            id="ops-resume"
            lockedReason={lockedReason}
            runsAs={runsAs}
            onOutcome={setLast}
            title="Resume"
            term="operation.resume"
            tag="resume"
            intro="Clears the kill switch. Work that the stop cancelled is not restarted."
            fields={[REASON]}
            impact={(v) => (
              <>
                <NotProjectScoped what={(p) => `Resume is factory-wide, not limited to ${p}: new work is accepted again for every project.`} />
                <p>
                  Clears the kill switch: new work is accepted again. Reason: <Quote>{v.reason}</Quote>
                </p>
              </>
            )}
            actionLabel="Resume"
            execute={(v, requestId) => api.resumeKillSwitch({ request_id: requestId, reason: (v.reason ?? "").trim() })}
          />
        ) : (
          <ActionPanel
            key="ops-stop"
            id="ops-stop"
            lockedReason={lockedReason}
            runsAs={runsAs}
            onOutcome={setLast}
            title="Stop"
            term="operation.stop"
            tag="stop"
            intro="Sets the kill switch and stops the active jobs. Resuming is a separate operation."
            fields={[REASON]}
            impact={(v) => (
              <>
                <NotProjectScoped
                  what={(p) => `Stop is factory-wide, not limited to ${p}: the active jobs of every project are stopped and new work is refused for every project.`}
                />
                <p>
                  Sets the kill switch now. Every active job is stopped (only processes the ledger proves to be ours;
                  anything else is marked lost and left running) and new work is refused until someone resumes.
                </p>
                <p>
                  Reason: <Quote>{v.reason}</Quote>
                </p>
              </>
            )}
            actionLabel="Stop everything"
            execute={(v, requestId) => api.stopKillSwitch({ request_id: requestId, reason: (v.reason ?? "").trim() })}
          />
        )}
      </section>

      <section aria-labelledby="ops-cancel-title" className="panel" data-group="cancel">
        <Heading level={3} id="ops-cancel-title" term="concept.cancel">
          Cancel
        </Heading>
        <NotProjectScoped
          what={(p) => `A job id or a workflow id names one job or workflow of any project; it is not limited to ${p}.`}
        />
        <ActionPanel
          id="ops-cancel-job"
          lockedReason={lockedReason}
          runsAs={runsAs}
            onOutcome={setLast}
          title="Cancel a job"
          term="operation.cancel_job"
          tag="job"
          intro="Cancels one ledger job. A running job is stopped only when the ledger proves the process is ours."
          fields={[
            { name: "job_id", label: "Job id", term: "field.job_id", kind: "text", pattern: PATTERNS.jobId, hint: "job- and 16 hex characters", maxLength: 40 },
            REASON,
          ]}
          impact={(v) => (
            <>
              <NotProjectScoped what={(p) => `This job is named by its id; it is not limited to ${p}.`} />
              <p>
                Cancels job <code>{v.job_id}</code>. A job that has already ended is left as it is.
              </p>
              <p>
                Reason: <Quote>{v.reason}</Quote>
              </p>
            </>
          )}
          actionLabel="Cancel the job"
          execute={(v, requestId) =>
            api.cancelJob({ request_id: requestId, reason: (v.reason ?? "").trim(), job_id: (v.job_id ?? "").trim() })
          }
        />
        <ActionPanel
          id="ops-cancel-workflow"
          lockedReason={lockedReason}
          runsAs={runsAs}
            onOutcome={setLast}
          title="Cancel a workflow"
          term="operation.cancel_workflow"
          tag="workflow"
          intro="Asks Temporal to cancel one pipeline workflow: its running stage gets SIGTERM, a grace period, then SIGKILL, and the outputs are quarantined."
          fields={[
            {
              name: "workflow_id",
              label: "Workflow id",
              term: "field.workflow_id",
              kind: "text",
              pattern: PATTERNS.workflowId,
              hint: "pipeline-<case>-<digits>",
              maxLength: 80,
            },
            REASON,
          ]}
          impact={(v) => (
            <>
              <NotProjectScoped what={(p) => `This workflow is named by its id; it is not limited to ${p}.`} />
              <p>
                Requests cancellation of workflow <code>{v.workflow_id}</code>. A workflow that is not running is left as it is.
              </p>
              <p>
                Reason: <Quote>{v.reason}</Quote>
              </p>
            </>
          )}
          actionLabel="Cancel the workflow"
          execute={(v, requestId) =>
            api.cancelWorkflow({
              request_id: requestId,
              reason: (v.reason ?? "").trim(),
              workflow_id: (v.workflow_id ?? "").trim(),
            })
          }
        />
      </section>

      <section aria-labelledby="ops-permit-title" className="panel" data-group="permits">
        <Heading level={3} id="ops-permit-title" term="concept.permit">
          Release permits
        </Heading>
        <p className="notice notice-info" role="note" data-permit-note="true">
          Release permits are view-only here. A permit is issued and revoked with the CLI (<code>factory permit ...</code>)
          or on the review screen (:8200), each with its own authentication; the console has no control for either.
        </p>
        <PagedRowsPanel
          id="ops-permit-list"
          term="concept.permit"
          title="Permits"
          query={permits}
          page={pmPage}
          note="Permit ids and their status are read from the same source as the Release view."
        />
      </section>

      <section aria-labelledby="ops-review-title" className="panel" data-group="review">
        <Heading level={3} id="ops-review-title" term="concept.review_queue">
          Review queue
        </Heading>
        <NotProjectScoped what={(p) => `An item id names one review item of any project; it is not limited to ${p}.`} />
        <ActionPanel
          id="ops-review-decide"
          lockedReason={lockedReason}
          runsAs={runsAs}
            onOutcome={setLast}
          title="Hold or reject an item"
          term="operation.review_decide"
          tag="review"
          intro="Open the item on the review screen (:8200) first: the console shows no input and takes no label, so labelling, correcting and second reviews stay there. The review role is checked for the operating actor."
          fields={[
            { name: "item_id", label: "Item id", term: "field.item_id", kind: "text", pattern: PATTERNS.itemId, hint: "ri- and 24 hex characters", maxLength: 40 },
            {
              name: "expected_revision",
              label: "Revision you saw",
              term: "field.expected_revision",
              kind: "number",
              pattern: /^\d{1,5}$/,
              hint: "the item's revision on the review screen (0 for a new item)",
              maxLength: 5,
            },
            { name: "action", label: "Decision", term: "field.review_decision", kind: "select", options: ["hold", "reject"] },
            {
              name: "reason",
              label: "Reason code",
              term: "field.review_reason_code",
              kind: "select",
              options: [...HOLD_REASONS, ...REJECT_REASONS],
              check: reasonCodeProblem,
            },
          ]}
          impact={(v) => (
            <>
              <NotProjectScoped what={(p) => `This item is named by its id; it is not limited to ${p}.`} />
              <p>
                Records the decision <strong>{v.action}</strong> for item <code>{v.item_id}</code> (revision {v.expected_revision}) with the
                reason code <strong>{(v.reason ?? "").replaceAll("_", " ")}</strong>.{" "}
                {v.action === "hold" ? "The item stays in the queue." : "The item leaves the labelling queue."}
              </p>
            </>
          )}
          actionLabel="Record the decision"
          execute={(v, requestId) => {
            const action = v.action === "reject" ? "reject" : "hold";
            const reason = [...HOLD_REASONS, ...REJECT_REASONS].find((r) => r === v.reason);
            if (reason === undefined) return Promise.reject(new Error("the reason code is not one of the choices"));
            return api.decideReview({
              request_id: requestId,
              item_id: (v.item_id ?? "").trim(),
              expected_revision: Number(v.expected_revision),
              action,
              reason,
            });
          }}
        />
      </section>
    </section>
  );
}
