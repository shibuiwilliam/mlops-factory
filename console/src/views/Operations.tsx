import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { useApi } from "../api/context";
import { HOLD_REASONS, PATTERNS, REJECT_REASONS, reasonProblem, type PermitPreview } from "../api/operations";
import { useKillSwitch, usePermits } from "../api/queries";
import { ActionPanel, type FieldSpec, type Values } from "../components/ActionPanel";
import { ErrorPanel } from "../components/ErrorPanel";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { measuredWord } from "../components/measure";
import { usePageState } from "../components/usePage";
import { ME_KEY } from "../queryClient";

const REASON: FieldSpec = {
  name: "reason",
  label: "Reason",
  kind: "text",
  maxLength: 200,
  check: (value) => reasonProblem(value),
  hint: "One plain line (3 to 200 characters). It is written to the audit log.",
};

const MAX_EXPIRY_HOURS = 168;

function expiryProblem(value: string): string | null {
  const hours = Number(value);
  if (!Number.isFinite(hours) || hours <= 0) return "a number of hours above 0";
  if (hours > MAX_EXPIRY_HOURS) return `at most ${String(MAX_EXPIRY_HOURS)} hours`;
  return null;
}

function reasonCodeProblem(value: string, values: Values): string | null {
  const allowed: readonly string[] = values.action === "hold" ? HOLD_REASONS : REJECT_REASONS;
  return allowed.includes(value) ? null : `a ${values.action ?? "hold"} takes one of: ${allowed.join(", ").replaceAll("_", " ")}`;
}

function Quote({ children }: { children: ReactNode }) {
  return <q className="quoted">{children}</q>;
}

function PermitPacket({ packet }: { packet: PermitPreview }) {
  return (
    <div data-packet="true">
      <dl className="facts">
        <dt>Case</dt>
        <dd>{packet.case}</dd>
        <dt>Evaluation verdict</dt>
        <dd>{packet.verdict === null ? "none (the report could not be read)" : packet.verdict}</dd>
        <dt>Current release</dt>
        <dd>{packet.current_release ?? "none: this would be the first release"}</dd>
        <dt>Review digest</dt>
        <dd>{packet.review}</dd>
        <dt>Problems</dt>
        <dd>{packet.problem_count}</dd>
        <dt>Standing release settings</dt>
        <dd>
          {packet.settings_set
            ? `set (default ${String(packet.default_expiry_hours)} h, at most ${String(packet.max_expiry_hours)} h)`
            : "not set yet"}
        </dd>
      </dl>
      {packet.problems === null ? null : (
        <ul data-problems="true">
          {packet.problems.reasons.map((reason, index) => (
            <li key={index}>{reason}</li>
          ))}
        </ul>
      )}
      {packet.issuable && packet.settings_set ? (
        <p>This packet can be approved.</p>
      ) : (
        <p className="notice notice-warn" role="note">
          A permit cannot be issued for this packet
          {!packet.settings_set ? ": the standing release settings are not set (set them once on the review screen)" : ""}.
          An inconclusive or failed evaluation, a blocking unknown contract value or stale evidence is refused, as on the review
          screen.
        </p>
      )}
    </div>
  );
}

/**
 * Operations (Y06): stop and resume the kill switch, cancel a job or a workflow, issue and revoke a release permit,
 * hold or reject a review item. Every operation is confirm-then-act (see `ActionPanel`): the impact is shown, the actor
 * token is asked again, and the console's own policy check and audit row follow. The console decides nothing: a refusal
 * is shown as what it is. A read-only role (the agent, the service) is shown no operation. Without a session (ADR-0072) every operation is shown locked, with the reason.
 */
export function Operations() {
  const api = useApi();
  const me = useQuery({ queryKey: ME_KEY, queryFn: () => api.me() });
  const kill = useKillSwitch();
  const pmPage = usePageState("pm_");
  const permits = usePermits({ limit: pmPage.limit, offset: pmPage.offset });
  const switchWord = kill.data === undefined ? null : measuredWord(kill.data.kill_switch);
  const profile = me.data;
  // nobody is signed in (ADR-0072): every operation is shown, locked, with the reason; it is not an authorization
  const anonymous = profile?.authenticated === false;
  const lockedReason = anonymous ? "Operations need you to sign in. Use \"Sign in\" at the top of the page." : undefined;
  return (
    <section aria-labelledby="operations-title">
      <h2 id="operations-title">Operations</h2>
      <p className="hint">
        Each operation shows what it will do, asks for your actor token again, is decided by the operation policy and is
        written to the audit log. Contracts, evaluation criteria, approval policy and budget caps cannot be changed here.
      </p>
      {me.isPending ? <p role="status">Checking who you are…</p> : null}
      {me.isError && profile === undefined ? (
        <ErrorPanel
          error={me.error}
          onRetry={() => {
            void me.refetch();
          }}
        />
      ) : null}
      {profile?.read_only === true && !anonymous ? (
        <p className="notice notice-info" role="note" data-read-only="true">
          The {profile.role} role is read-only in the console: no operation is offered. Operations need a human actor.
        </p>
      ) : null}
      {profile !== undefined && (anonymous || !profile.read_only) ? (
        <>
          <section aria-labelledby="ops-kill-title" className="panel" data-group="kill-switch">
            <h3 id="ops-kill-title">Kill switch</h3>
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
                title="Resume"
                tag="resume"
                intro="Clears the kill switch. Work that the stop cancelled is not restarted."
                fields={[REASON]}
                impact={(v) => (
                  <p>
                    Clears the kill switch: new work is accepted again. Reason: <Quote>{v.reason}</Quote>
                  </p>
                )}
                actionLabel="Resume"
                execute={(v, _p, token, requestId) =>
                  api.resumeKillSwitch({ token, request_id: requestId, reason: (v.reason ?? "").trim() })
                }
              />
            ) : (
              <ActionPanel
                key="ops-stop"
                id="ops-stop"
                lockedReason={lockedReason}
                title="Stop"
                tag="stop"
                intro="Sets the kill switch and stops the active jobs. Anything is allowed to stop; resuming is a human operation."
                fields={[REASON]}
                impact={(v) => (
                  <>
                    <p>
                      Sets the kill switch now. Every active job is stopped (only processes the ledger proves to be ours;
                      anything else is marked lost and left running) and new work is refused until a human resumes.
                    </p>
                    <p>
                      Reason: <Quote>{v.reason}</Quote>
                    </p>
                  </>
                )}
                actionLabel="Stop everything"
                execute={(v, _p, token, requestId) =>
                  api.stopKillSwitch({ token, request_id: requestId, reason: (v.reason ?? "").trim() })
                }
              />
            )}
          </section>

          <section aria-labelledby="ops-cancel-title" className="panel" data-group="cancel">
            <h3 id="ops-cancel-title">Cancel</h3>
            <ActionPanel
              id="ops-cancel-job"
              lockedReason={lockedReason}
              title="Cancel a job"
              tag="job"
              intro="Cancels one ledger job. A running job is stopped only when the ledger proves the process is ours."
              fields={[
                { name: "job_id", label: "Job id", kind: "text", pattern: PATTERNS.jobId, hint: "job- and 16 hex characters", maxLength: 40 },
                REASON,
              ]}
              impact={(v) => (
                <>
                  <p>
                    Cancels job <code>{v.job_id}</code>. A job that has already ended is left as it is.
                  </p>
                  <p>
                    Reason: <Quote>{v.reason}</Quote>
                  </p>
                </>
              )}
              actionLabel="Cancel the job"
              execute={(v, _p, token, requestId) =>
                api.cancelJob({ token, request_id: requestId, reason: (v.reason ?? "").trim(), job_id: (v.job_id ?? "").trim() })
              }
            />
            <ActionPanel
              id="ops-cancel-workflow"
              lockedReason={lockedReason}
              title="Cancel a workflow"
              tag="workflow"
              intro="Asks Temporal to cancel one pipeline workflow: its running stage gets SIGTERM, a grace period, then SIGKILL, and the outputs are quarantined."
              fields={[
                {
                  name: "workflow_id",
                  label: "Workflow id",
                  kind: "text",
                  pattern: PATTERNS.workflowId,
                  hint: "pipeline-<case>-<digits>",
                  maxLength: 80,
                },
                REASON,
              ]}
              impact={(v) => (
                <>
                  <p>
                    Requests cancellation of workflow <code>{v.workflow_id}</code>. A workflow that is not running is left as it is.
                  </p>
                  <p>
                    Reason: <Quote>{v.reason}</Quote>
                  </p>
                </>
              )}
              actionLabel="Cancel the workflow"
              execute={(v, _p, token, requestId) =>
                api.cancelWorkflow({
                  token,
                  request_id: requestId,
                  reason: (v.reason ?? "").trim(),
                  workflow_id: (v.workflow_id ?? "").trim(),
                })
              }
            />
          </section>

          <section aria-labelledby="ops-permit-title" className="panel" data-group="permits">
            <h3 id="ops-permit-title">Release permits</h3>
            <ActionPanel<PermitPreview>
              id="ops-permit-issue"
              lockedReason={lockedReason}
              title="Issue a permit"
              tag="permit"
              intro="The same path as the review screen (:8200): a permit is bound to the candidate AND the evaluation report. Read the review packet first."
              fields={[
                { name: "candidate", label: "Candidate digest", kind: "text", pattern: PATTERNS.digest, hint: "sha256:…", maxLength: 80 },
                {
                  name: "evaluation_report",
                  label: "Evaluation report digest",
                  kind: "text",
                  pattern: PATTERNS.digest,
                  hint: "sha256:…",
                  maxLength: 80,
                },
                {
                  name: "expiry_hours",
                  label: "Expiry (hours)",
                  kind: "number",
                  optional: true,
                  check: expiryProblem,
                  hint: "optional: the standing default is used when empty",
                  maxLength: 8,
                },
              ]}
              prepare={{
                label: "Read the review packet",
                run: (v, requestId) =>
                  api.previewPermit({
                    request_id: requestId,
                    candidate: (v.candidate ?? "").trim(),
                    evaluation_report: (v.evaluation_report ?? "").trim(),
                  }),
                show: (packet) => <PermitPacket packet={packet} />,
                ready: (packet) => packet.issuable && packet.settings_set,
              }}
              impact={(v, packet) => (
                <>
                  <p>
                    Issues a release permit for candidate <code>{v.candidate}</code>, bound to evaluation report{" "}
                    <code>{v.evaluation_report}</code> (verdict {packet?.verdict ?? "unknown"}), target {packet?.case ?? "?"}/local.
                  </p>
                  <p>
                    It expects {packet?.current_release ?? "no release (the first release)"} to be current, and expires in{" "}
                    {(v.expiry_hours ?? "").trim() === ""
                      ? `${String(packet?.default_expiry_hours ?? "the standing default number of")} hours`
                      : `${(v.expiry_hours ?? "").trim()} hours`}
                    . A permit is a human approval bound to these digests; it does not deploy anything by itself.
                  </p>
                </>
              )}
              actionLabel="Issue the permit"
              execute={(v, packet, token, requestId) => {
                if (packet === null) return Promise.reject(new Error("the review packet was not read"));
                const hours = (v.expiry_hours ?? "").trim();
                return api.issuePermit({
                  token,
                  request_id: requestId,
                  candidate: (v.candidate ?? "").trim(),
                  evaluation_report: (v.evaluation_report ?? "").trim(),
                  case: packet.case,
                  review: packet.review,
                  expected_current_release: packet.current_release,
                  expiry_hours: hours === "" ? null : Number(hours),
                });
              }}
            />
            <ActionPanel
              id="ops-permit-revoke"
              lockedReason={lockedReason}
              title="Revoke a permit"
              tag="revoke"
              intro="A revocation is final. Deploy checks refuse a revoked permit."
              fields={[
                { name: "permit_id", label: "Permit id", kind: "text", pattern: PATTERNS.permitId, hint: "permit- and 16 hex characters", maxLength: 40 },
                REASON,
              ]}
              impact={(v) => (
                <>
                  <p>
                    Revokes permit <code>{v.permit_id}</code>. This cannot be undone; a new permit needs a new review.
                  </p>
                  <p>
                    Reason: <Quote>{v.reason}</Quote>
                  </p>
                </>
              )}
              actionLabel="Revoke the permit"
              execute={(v, _p, token, requestId) =>
                api.revokePermit({
                  token,
                  request_id: requestId,
                  reason: (v.reason ?? "").trim(),
                  permit_id: (v.permit_id ?? "").trim(),
                })
              }
            />
            <PagedRowsPanel
              id="ops-permit-list"
              title="Permits"
              query={permits}
              page={pmPage}
              note="Permit ids and their status are read from the same source as the Release view."
            />
          </section>

          <section aria-labelledby="ops-review-title" className="panel" data-group="review">
            <h3 id="ops-review-title">Review queue</h3>
            <ActionPanel
              id="ops-review-decide"
              lockedReason={lockedReason}
              title="Hold or reject an item"
              tag="review"
              intro="Only the reviewer role may decide. Open the item on the review screen (:8200) first: the console shows no input and takes no label, so labelling, correcting and second reviews stay there."
              fields={[
                { name: "item_id", label: "Item id", kind: "text", pattern: PATTERNS.itemId, hint: "ri- and 24 hex characters", maxLength: 40 },
                {
                  name: "expected_revision",
                  label: "Revision you saw",
                  kind: "number",
                  pattern: /^\d{1,5}$/,
                  hint: "the item's revision on the review screen (0 for a new item)",
                  maxLength: 5,
                },
                { name: "action", label: "Decision", kind: "select", options: ["hold", "reject"] },
                {
                  name: "reason",
                  label: "Reason code",
                  kind: "select",
                  options: [...HOLD_REASONS, ...REJECT_REASONS],
                  check: reasonCodeProblem,
                },
              ]}
              impact={(v) => (
                <p>
                  Records the decision <strong>{v.action}</strong> for item <code>{v.item_id}</code> (revision {v.expected_revision}) with the
                  reason code <strong>{(v.reason ?? "").replaceAll("_", " ")}</strong>.{" "}
                  {v.action === "hold" ? "The item stays in the queue." : "The item leaves the labelling queue."}
                </p>
              )}
              actionLabel="Record the decision"
              execute={(v, _p, token, requestId) => {
                const action = v.action === "reject" ? "reject" : "hold";
                const reason = [...HOLD_REASONS, ...REJECT_REASONS].find((r) => r === v.reason);
                if (reason === undefined) return Promise.reject(new Error("the reason code is not one of the choices"));
                return api.decideReview({
                  token,
                  request_id: requestId,
                  item_id: (v.item_id ?? "").trim(),
                  expected_revision: Number(v.expected_revision),
                  action,
                  reason,
                });
              }}
            />
          </section>
        </>
      ) : null}
    </section>
  );
}
