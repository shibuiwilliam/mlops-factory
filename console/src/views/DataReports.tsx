import type { ReactNode } from "react";
import type { CaseRunItem, CaseRuns, CaseStepItem, DataCardItem, DataCards, DataManifestItem, DataManifests, LocalCardStore } from "../api/client";
import { useCaseRuns, useDataCards, useDataManifests } from "../api/queries";
import { NotChartedNote } from "../charts/placed/common";
import { Col } from "../components/Col";
import { DigestText, isDigestLike } from "../components/DigestText";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { Heading } from "../components/Heading";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { measuredNumber } from "../components/measure";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";
import { Num, Time } from "../format";
import { useT, type MessageKey } from "../i18n";
import { ResourceLink } from "../links/ResourceLink";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "DataReports";

/** The commands that make what this screen lists: shown as text, never run by the console (ADR-0077 decision 1). */
export const COMMANDS: readonly string[] = [
  "uv run factory fetch --case <case>",
  "uv run factory data split --case <case>",
  "uv run factory report cards --case <case> --candidate <digest>",
  "uv run factory report case --case <case> --profile lite",
  "uv run factory report replay --case <case> --demo",
];

type Store = DataManifests["store"];
type StoreProblem = NonNullable<DataManifests["problem"]>;
type FileProblem = NonNullable<DataManifestItem["problem"]>;
type CardProblem = NonNullable<DataCardItem["problem"]>;
type ManifestField = DataManifestItem["invalid_fields"][number];

const PROBLEMS: Readonly<Record<StoreProblem | FileProblem | CardProblem, MessageKey>> = {
  symlink_in_path: "views.dataReports.problem.symlink_in_path",
  not_a_directory: "views.dataReports.problem.not_a_directory",
  not_a_file: "views.dataReports.problem.not_a_file",
  linked_file: "views.dataReports.problem.linked_file",
  too_large: "views.dataReports.problem.too_large",
  unreadable: "views.dataReports.problem.unreadable",
  invalid_json: "views.dataReports.problem.invalid_json",
  not_a_manifest: "views.dataReports.problem.not_a_manifest",
};

const CARD_KINDS: Readonly<Record<DataCardItem["card_kind"], MessageKey>> = {
  data_card: "views.dataReports.card_kind.data_card",
  model_card: "views.dataReports.card_kind.model_card",
};
const PLACES: Readonly<Record<DataCardItem["place"], MessageKey>> = {
  split_card: "views.dataReports.place.split_card",
  report_card: "views.dataReports.place.report_card",
  local_card: "views.dataReports.place.local_card",
};
const TITLES: Readonly<Record<NonNullable<DataCardItem["title_state"]>, MessageKey>> = {
  as_generated: "views.dataReports.card.title_as_generated",
  other: "views.dataReports.card.title_other",
  not_utf8: "views.dataReports.card.title_not_utf8",
};
const CANDIDATES: Readonly<Record<NonNullable<DataCardItem["candidate_state"]>, MessageKey>> = {
  verified: "views.dataReports.candidate.verified",
  digest_mismatch: "views.dataReports.candidate.digest_mismatch",
  unreadable: "views.dataReports.candidate.unreadable",
  not_found: "views.dataReports.candidate.not_found",
  not_read: "views.dataReports.candidate.not_read",
};
const SECTIONS: Readonly<Record<NonNullable<DataCardItem["section_ids"]>[number], MessageKey>> = {
  identity: "views.dataReports.section.identity",
  intended_use: "views.dataReports.section.intended_use",
  outside_scope: "views.dataReports.section.outside_scope",
  data: "views.dataReports.section.data",
  data_limits: "views.dataReports.section.data_limits",
  development_metrics: "views.dataReports.section.development_metrics",
  search_not_tied: "views.dataReports.section.search_not_tied",
  search_optimistic: "views.dataReports.section.search_optimistic",
  acceptance_evaluation: "views.dataReports.section.acceptance_evaluation",
  explanations: "views.dataReports.section.explanations",
  explanation_report: "views.dataReports.section.explanation_report",
  thresholds: "views.dataReports.section.thresholds",
  monitoring: "views.dataReports.section.monitoring",
  recovery: "views.dataReports.section.recovery",
  owners: "views.dataReports.section.owners",
  evidence: "views.dataReports.section.evidence",
  decision: "views.dataReports.section.decision",
  report_limits: "views.dataReports.section.report_limits",
  sources_rights: "views.dataReports.section.sources_rights",
  split: "views.dataReports.section.split",
  forbidden_columns: "views.dataReports.section.forbidden_columns",
  time_labels: "views.dataReports.section.time_labels",
  eda_report: "views.dataReports.section.eda_report",
  data_known_limits: "views.dataReports.section.data_known_limits",
  facts: "views.dataReports.section.facts",
  known_limits: "views.dataReports.section.known_limits",
  eda_split: "views.dataReports.section.eda_split",
};
const RUN_SUMMARIES: Readonly<Record<CaseRunItem["run_state"], MessageKey>> = {
  all_done: "views.dataReports.run.all_done",
  not_run: "views.dataReports.run.not_run",
  partial: "views.dataReports.run.partial",
  unknown: "views.dataReports.run.unknown",
};
/** What a profile cell says when the row does not stand on a read record of that profile. */
const PROFILE_BASES: Readonly<Record<Exclude<CaseRunItem["profile_basis"], "recorded">, MessageKey>> = {
  none: "views.dataReports.run.profile_none",
  only_unlisted: "views.dataReports.run.profile_only_unlisted",
  not_established: "views.dataReports.run.profile_not_established",
};
const STEP_STATES: Readonly<Record<CaseStepItem["step_state"], MessageKey>> = {
  done: "views.dataReports.step.done",
  not_run: "views.dataReports.step.not_run",
  failed: "views.dataReports.step.failed",
  interrupted: "views.dataReports.step.interrupted",
  unfinished: "views.dataReports.step.unfinished",
  waiting_human: "views.dataReports.step.waiting_human",
  approved_not_rerun: "views.dataReports.step.approved_not_rerun",
  unknown: "views.dataReports.step.unknown",
};

type RunKind = CaseRunItem["run_kind"];
const RUN_KINDS: readonly { kind: RunKind; title: MessageKey; caption: MessageKey; command: string; steps: readonly CaseStepItem["step"][] }[] = [
  {
    kind: "case_run",
    title: "views.dataReports.runs.case_run_title",
    caption: "views.dataReports.runs.case_run_caption",
    command: "uv run factory report case",
    steps: ["setup", "doctor", "fetch", "check", "demo", "acceptance"],
  },
  {
    kind: "offline_replay",
    title: "views.dataReports.runs.offline_replay_title",
    caption: "views.dataReports.runs.offline_replay_caption",
    command: "uv run factory report replay",
    steps: ["smoke", "demo"],
  },
];

function NotRecorded() {
  const t = useT();
  return <span className="none">{t("views.dataReports.not_recorded")}</span>;
}

function NotShown() {
  const t = useT();
  return <span className="none">{t("views.dataReports.not_shown")}</span>;
}

/** What the read of a directory or the ledger found, when it is not `present`. A missing one is not an unreadable one. */
export function StoreNotice({ kind, store, problem }: { kind: "manifests" | "ledger"; store: Store; problem: StoreProblem | null | undefined }) {
  const t = useT();
  if (store === "present") return null;
  const why = t(problem === null || problem === undefined ? "views.dataReports.problem.unreadable" : PROBLEMS[problem]);
  const what = t(kind === "manifests" ? "views.dataReports.store.what_manifests" : "views.dataReports.store.what_ledger");
  return (
    <p className={store === "missing" ? "notice notice-info" : "notice notice-unreadable"} role="note" data-store={store} data-store-of={kind} data-problem={problem ?? "none"}>
      {store === "missing"
        ? t(kind === "manifests" ? "views.dataReports.store.missing_manifests" : "views.dataReports.store.missing_ledger")
        : t(store === "refused" ? "views.dataReports.store.refused" : "views.dataReports.store.unreadable", { what, why })}
    </p>
  );
}

/** A recorded word: itself when the console knows it, else the marker of its text with its length. */
function Word({ shown, length }: { shown: string; length: number | null | undefined }) {
  const t = useT();
  return (
    <>
      <code data-i18n-skip="true">{shown}</code>
      {length === null || length === undefined ? null : <span className="hint" data-marker-length={length}> {t("views.dataReports.marker_length", { n: String(length) })}</span>}
    </>
  );
}

/** One value of a read manifest: what `children` draws of it when there is one; else why there is none: stored but
 * not valid (the backend names the field) or not recorded. A value that is there stays shown when only another part of
 * its field is invalid (the number of files next to a file entry that is not valid). */
function Held({ item, field, missing, children }: { item: DataManifestItem; field: ManifestField; missing: boolean; children: ReactNode }) {
  if (!missing) return <>{children}</>;
  return item.invalid_fields.includes(field) ? <Invalid field={field} /> : <NotRecorded />;
}

function Invalid({ field }: { field: ManifestField }) {
  const t = useT();
  return (
    <span className="hint" data-invalid-field={field}>
      {t("views.dataReports.invalid")}
    </span>
  );
}

const absent = (v: unknown): boolean => v === null || v === undefined;

/** A labelled line inside a cell. */
function Line({ label, which, children }: { label: MessageKey; which: string; children: ReactNode }) {
  const t = useT();
  return (
    <div data-line={which}>
      <span className="hint">{t(label)}</span> {children}
    </div>
  );
}

function Count({ item, field, of, label, which }: { item: DataManifestItem; field: ManifestField; of: number | null | undefined; label: MessageKey; which: string }) {
  return (
    <Line label={label} which={which}>
      <Held item={item} field={field} missing={absent(of)}>
        {typeof of === "number" ? <Num value={of} /> : null}
      </Held>
    </Line>
  );
}

function Digest({ text }: { text: string }) {
  return isDigestLike(text) ? <DigestText digest={text} /> : <code data-i18n-skip="true">{text}</code>;
}

function Splits({ item }: { item: DataManifestItem }) {
  const t = useT();
  const splits = item.split_counts;
  return (
    <Line label="views.dataReports.counts.splits" which="splits">
      <Held item={item} field="split_counts" missing={absent(splits)}>
        {null}
      </Held>
      {splits === null || splits === undefined || splits.length > 0 ? null : <span data-no-splits="true">{t("views.dataReports.counts.no_splits")}</span>}
      {splits === null || splits === undefined || splits.length === 0 ? null : (
        <ul className="plain">
          {splits.map((split) => (
            <li key={split.split_name} data-split={split.split_name}>
              {split.split_name === "<NA>" ? <span>{t("views.dataReports.counts.unassigned")}</span> : <Word shown={split.split_name} length={split.split_name_length} />}
              {": "}
              {split.row_count === null || split.row_count === undefined ? <span className="hint">{t("views.dataReports.invalid")}</span> : <Num value={split.row_count} />}
            </li>
          ))}
        </ul>
      )}
      {item.split_counts_not_listed > 0 ? (
        <p className="hint" data-splits-more="true">
          {t("views.dataReports.counts.splits_more")}<Num value={item.split_counts_not_listed} />
        </p>
      ) : null}
    </Line>
  );
}

function Files({ item }: { item: DataManifestItem }) {
  const t = useT();
  const files = item.files;
  return (
    <>
      <Count item={item} field="files" of={item.file_count} label="views.dataReports.files.total" which="file-count" />
      {files === null || files === undefined ? null : (
        <Line label="views.dataReports.files.operator" which="operator-files">
          {typeof item.operator_file_count === "number" ? <Num value={item.operator_file_count} /> : <span className="none">{t("views.dataReports.run.done_unknown")}</span>}
        </Line>
      )}
      {files === null || files === undefined ? null : (
        <ul className="plain" data-files="true">
          {files.map((file, index) => (
            <li key={`${file.file_digest ?? "none"}-${String(index)}`} data-file-state={file.file_state}>
              {file.file_state === "operator_area" ? (
                <span className="hint">{t("views.dataReports.files.operator_item")}</span>
              ) : (
                <>
                  {file.file_state === "invalid" ? <span className="hint">{t("views.dataReports.files.invalid_item")} </span> : null}
                  {file.file_digest === null || file.file_digest === undefined ? <NotShown /> : <Digest text={file.file_digest} />}
                  {file.size_bytes === null || file.size_bytes === undefined ? null : (
                    <span>
                      {" "}
                      <Num value={file.size_bytes} /> <span className="hint">{t("views.dataReports.files.size")}</span>
                    </span>
                  )}
                </>
              )}
            </li>
          ))}
        </ul>
      )}
      {item.files_not_listed > 0 ? (
        <p className="hint" data-files-not-listed="true">
          {t("views.dataReports.files.not_listed")}<Num value={item.files_not_listed} />
        </p>
      ) : null}
    </>
  );
}

function ManifestState({ item }: { item: DataManifestItem }) {
  const t = useT();
  if (item.manifest_state === "refused") {
    return <span>{t("views.dataReports.state.refused", { why: t(PROBLEMS[item.problem ?? "unreadable"]) })}</span>;
  }
  return (
    <>
      <span>{t("views.dataReports.state.read")}</span>
      {item.contract_check === "invalid" ? (
        <p className="notice notice-warn" role="note" data-contract-invalid="true">
          {t("views.dataReports.state.contract_invalid")}
        </p>
      ) : null}
      {item.name_matches === false ? (
        <p className="notice notice-warn" role="note" data-name-differs="true">
          {t("views.dataReports.state.name_differs")}
        </p>
      ) : null}
      {item.invalid_fields.length === 0 ? null : (
        <p className="hint" data-invalid-fields="true">
          {t("views.dataReports.state.invalid_fields")}{" "}
          <code data-i18n-skip="true">{item.invalid_fields.join(", ")}</code>
        </p>
      )}
    </>
  );
}

function ManifestRow({ item }: { item: DataManifestItem }) {
  const head = (
    <th scope="row">
      <Word shown={item.file_asset_id} length={item.file_asset_id_length} />
      {item.asset_id === null || item.asset_id === undefined || item.asset_id === item.file_asset_id ? null : (
        <div data-recorded-id="true">
          <Word shown={item.asset_id} length={item.asset_id_length} />
        </div>
      )}
    </th>
  );
  const refused = item.manifest_state === "refused";
  return (
    <tr data-manifest={item.file_asset_id} data-manifest-state={item.manifest_state} data-problem={item.problem ?? "none"}>
      {head}
      <td>
        <ManifestState item={item} />
      </td>
      {refused ? (
        <>
          {["origin", "source", "license", "counts", "files", "digests", "times"].map((cell) => (
            <td key={cell}>
              <NotShown />
            </td>
          ))}
        </>
      ) : (
        <>
          <td>
            <Line label="views.dataReports.origin.kind" which="kind">
              <Held item={item} field="kind" missing={absent(item.kind)}>
                <code data-i18n-skip="true">{item.kind}</code>
              </Held>
            </Line>
            <Line label="views.dataReports.origin.case" which="case">
              <Held item={item} field="case" missing={absent(item.case)}>
                {typeof item.case === "string" ? <ResourceLink kind="case" id={item.case} /> : null}
              </Held>
            </Line>
          </td>
          <td>
            {item.invalid_fields.includes("source") ? (
              <Invalid field="source" />
            ) : (
              <>
                <Line label="views.dataReports.source.publisher" which="publisher">
                  <Held item={item} field="publisher" missing={absent(item.publisher)}>
                    {typeof item.publisher === "string" ? <Word shown={item.publisher} length={item.publisher_length} /> : null}
                  </Held>
                </Line>
                <Line label="views.dataReports.source.address" which="address">
                  <Held item={item} field="source_url" missing={absent(item.source_url)}>
                    {typeof item.source_url === "string" ? <Word shown={item.source_url} length={item.source_url_length} /> : null}
                  </Held>
                </Line>
                {item.source_kind === null || item.source_kind === undefined ? null : (
                  <Line label="views.dataReports.source.scheme" which="scheme">
                    <code data-i18n-skip="true">{item.source_kind}</code>
                  </Line>
                )}
              </>
            )}
          </td>
          <td>
            <Held item={item} field={item.invalid_fields.includes("source") ? "source" : "license_name"} missing={absent(item.license_name)}>
              {typeof item.license_name === "string" ? <Word shown={item.license_name} length={item.license_length} /> : null}
            </Held>
          </td>
          <td>
            <Count item={item} field="row_count" of={item.row_count} label="views.dataReports.counts.rows" which="rows" />
            <Splits item={item} />
            <Count item={item} field="exclusions" of={item.exclusion_count} label="views.dataReports.counts.exclusions" which="exclusions" />
            <Count item={item} field="exclusions" of={item.excluded_row_count} label="views.dataReports.counts.excluded_rows" which="excluded-rows" />
            <Count item={item} field="parents" of={item.parent_count} label="views.dataReports.counts.parents" which="parents" />
            <Count item={item} field="notes" of={item.note_count} label="views.dataReports.counts.notes" which="notes" />
          </td>
          <td>
            <Files item={item} />
          </td>
          <td>
            <Line label="views.dataReports.digests.manifest" which="manifest-digest">
              {item.manifest_digest === null || item.manifest_digest === undefined ? <DigestMissing /> : <Digest text={item.manifest_digest} />}
            </Line>
            <Line label="views.dataReports.digests.file" which="file-digest">
              {item.file_digest === null || item.file_digest === undefined ? <NotShown /> : <Digest text={item.file_digest} />}
            </Line>
          </td>
          <td>
            <Line label="views.dataReports.times.created" which="created">
              <Held item={item} field="created_at" missing={absent(item.created_at)}>
                <Time value={item.created_at} />
              </Held>
            </Line>
            <Line label="views.dataReports.times.retrieved" which="retrieved">
              <Held item={item} field={item.invalid_fields.includes("source") ? "source" : "retrieved_at"} missing={absent(item.retrieved_at)}>
                <Time value={item.retrieved_at} />
              </Held>
            </Line>
          </td>
        </>
      )}
    </tr>
  );
}

function DigestMissing() {
  const t = useT();
  return <span className="none">{t("views.dataReports.digests.none")}</span>;
}

function ManifestTable({ items }: { items: readonly DataManifestItem[] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-manifests="true">
        <caption>{t("views.dataReports.manifests.caption")}</caption>
        <thead>
          <tr>
            <Col term="field.manifest_asset">{t("views.dataReports.col.asset")}</Col>
            <Col term="field.manifest_state">{t("views.dataReports.col.state")}</Col>
            <Col term="field.manifest_origin">{t("views.dataReports.col.origin")}</Col>
            <Col term="field.manifest_source">{t("views.dataReports.col.source")}</Col>
            <Col term="field.manifest_license">{t("views.dataReports.col.license")}</Col>
            <Col term="field.manifest_counts">{t("views.dataReports.col.counts")}</Col>
            <Col term="field.manifest_files">{t("views.dataReports.col.files")}</Col>
            <Col term="field.manifest_digests">{t("views.dataReports.col.digests")}</Col>
            <Col term="field.manifest_times">{t("views.dataReports.col.times")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item, index) => (
            <ManifestRow key={`${item.file_asset_id}-${String(index)}`} item={item} />
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function Manifests() {
  const t = useT();
  const page = usePageState();
  const query = useDataManifests({ limit: page.limit, offset: page.offset });
  const data = query.data;
  return (
    <section aria-labelledby="data-manifests-title" data-panel="data-manifests">
      <Heading level={3} id="data-manifests-title" term="concept.data_manifests">
        {t("views.dataReports.manifests.title")}
      </Heading>
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      {query.isPending ? <p role="status">{t("views.dataReports.manifests.loading")}</p> : null}
      {query.isError && data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <StoreNotice kind="manifests" store={data.store} problem={data.problem} />
          <p data-refused-count="true">
            {t("views.dataReports.manifests.refused")}
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          {data.not_listed === null || data.not_listed === undefined || data.not_listed === 0 ? null : (
            <p className="notice notice-warn" role="note" data-truncated="true">
              {t("views.dataReports.manifests.not_listed")}<Num value={data.not_listed} />
            </p>
          )}
          {data.items === null ? (
            data.store === "missing" ? null : <UnreadablePanel what={t("views.dataReports.manifests.unreadable_what")} reason={data.total} />
          ) : data.items.length > 0 ? (
            <ManifestTable items={data.items} />
          ) : data.beyond_window ? (
            <p className="notice notice-warn" role="note" data-beyond-window="true">
              {t("views.dataReports.manifests.beyond_window")}
            </p>
          ) : measuredNumber(data.total) === 0 ? (
            <p className="none" data-empty="true">
              {t("views.dataReports.manifests.empty")}
            </p>
          ) : (
            <p className="none" data-past-end="true">
              {t("views.dataReports.manifests.past_end")}
            </p>
          )}
          <Pager title={t("views.dataReports.manifests.pager_title")} total={data.total} page={page} maxLimit={data.max_limit} count={data.items === null ? null : data.items.length} />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}

function CardSections({ card }: { card: DataCardItem }) {
  const t = useT();
  const ids = card.section_ids;
  if (ids === null || ids === undefined) return <NotShown />;
  return (
    <>
      {ids.length === 0 ? (
        <span className="none">{t("views.dataReports.card.no_sections")}</span>
      ) : (
        <ul className="plain" data-sections="true">
          {ids.map((id) => (
            <li key={id} data-section={id}>
              {t(SECTIONS[id])}
            </li>
          ))}
        </ul>
      )}
      {typeof card.other_heading_count === "number" && card.other_heading_count > 0 ? (
        <p className="hint" data-other-headings="true">
          {t("views.dataReports.card.other_headings")}
          <Num value={card.other_heading_count} />
        </p>
      ) : null}
    </>
  );
}

function CardCandidate({ card }: { card: DataCardItem }) {
  const t = useT();
  if (card.candidate_line === null || card.candidate_line === undefined) return <NotShown />;
  if (card.candidate_line !== "one" || card.candidate === null || card.candidate === undefined) {
    return (
      <span className="none" data-candidate-line={card.candidate_line}>
        {t(card.candidate_line === "several" ? "views.dataReports.candidate.several" : "views.dataReports.candidate.none")}
      </span>
    );
  }
  const state = card.candidate_state ?? "not_read";
  return (
    <div data-candidate-state={state}>
      {state === "verified" ? <ResourceLink kind="candidate" id={card.candidate} /> : <DigestText digest={card.candidate} />}
      <p className="hint">{t(CANDIDATES[state])}</p>
      {card.name_matches_candidate === false ? (
        <p className="notice notice-warn" role="note" data-name-differs="true">
          {t("views.dataReports.candidate.name_differs")}
        </p>
      ) : null}
    </div>
  );
}

function CardStateText({ card }: { card: DataCardItem }) {
  const t = useT();
  if (card.card_state === "refused") return <span>{t("views.dataReports.card_state.refused", { why: t(PROBLEMS[card.problem ?? "unreadable"]) })}</span>;
  return (
    <span>
      {t(
        card.card_state === "present"
          ? "views.dataReports.card_state.present"
          : card.card_state === "not_generated"
            ? "views.dataReports.card_state.not_generated"
            : "views.dataReports.card_state.unreadable",
      )}
    </span>
  );
}

function CardRow({ card }: { card: DataCardItem }) {
  const t = useT();
  const present = card.card_state === "present";
  // a card with no file says "no file"; one that is not read says "not shown": neither is an empty cell
  const instead = card.card_state === "not_generated" ? <span className="none">{t("views.dataReports.card.none")}</span> : <NotShown />;
  return (
    <tr data-card={card.card_kind} data-place={card.place} data-card-case={card.case} data-card-state={card.card_state} data-problem={card.problem ?? "none"}>
      <th scope="row">
        <div>{t(CARD_KINDS[card.card_kind])}</div>
        <div className="hint">{t(PLACES[card.place])}</div>
        {card.card_path === null || card.card_path === undefined ? null : <code data-i18n-skip="true">{card.card_path}</code>}
        {card.name_digest_prefix === null || card.name_digest_prefix === undefined ? null : (
          <div data-name-prefix="true">
            <span className="hint">{t("views.dataReports.card.name_prefix")}</span> <code data-i18n-skip="true">{card.name_digest_prefix}</code>
          </div>
        )}
      </th>
      <td>
        <ResourceLink kind="case" id={card.case} />
      </td>
      <td>
        <CardStateText card={card} />
      </td>
      <td>{present && card.title_state !== null && card.title_state !== undefined ? <span data-title-state={card.title_state}>{t(TITLES[card.title_state])}</span> : instead}</td>
      <td>
        {card.model_id !== null && card.model_id !== undefined ? (
          <Word shown={card.model_id} length={card.model_id_length} />
        ) : present && card.card_kind === "model_card" ? (
          <span className="none">{t("views.dataReports.card.no_model")}</span>
        ) : present ? (
          <span className="none">{t("views.dataReports.card.model_not_applicable")}</span>
        ) : (
          instead
        )}
      </td>
      <td>{present ? <CardSections card={card} /> : instead}</td>
      <td>{present ? <CardCandidate card={card} /> : instead}</td>
      <td>
        {present ? (
          <>
            {card.file_digest === null || card.file_digest === undefined ? <NotShown /> : <Digest text={card.file_digest} />}
            <Line label="views.dataReports.card.size" which="size">
              {typeof card.size_bytes === "number" ? <Num value={card.size_bytes} /> : <NotRecorded />}
            </Line>
            <Line label="views.dataReports.card.modified" which="modified">
              {/* a file has a change time: one that is absent here was read and is outside what the console shows */}
              <Time value={card.modified_at} missing={t("views.dataReports.not_shown")} />
            </Line>
          </>
        ) : (
          instead
        )}
      </td>
    </tr>
  );
}

function CardTable({ cards, caption }: { cards: readonly DataCardItem[]; caption: string }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-cards="true">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <Col term="field.card_file_place">{t("views.dataReports.card_col.card")}</Col>
            <Col term="dimension.case">{t("views.dataReports.card_col.case")}</Col>
            <Col term="field.card_state">{t("views.dataReports.card_col.state")}</Col>
            <Col term="field.card_title">{t("views.dataReports.card_col.title")}</Col>
            <Col term="field.card_model">{t("views.dataReports.card_col.model")}</Col>
            <Col term="field.card_sections">{t("views.dataReports.card_col.sections")}</Col>
            <Col term="field.card_candidate">{t("views.dataReports.card_col.candidate")}</Col>
            <Col term="field.card_file_facts">{t("views.dataReports.card_col.file")}</Col>
          </tr>
        </thead>
        <tbody>
          {cards.map((card, index) => (
            <CardRow key={`${card.place}-${card.case}-${card.card_kind}-${card.file_digest ?? "none"}-${String(index)}`} card={card} />
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function DirectoryState({ store }: { store: LocalCardStore }) {
  const t = useT();
  const why = t(store.problem === null || store.problem === undefined ? "views.dataReports.problem.unreadable" : PROBLEMS[store.problem]);
  if (store.store === "present") return <span>{t("views.dataReports.dir.present")}</span>;
  if (store.store === "missing") return <span>{t("views.dataReports.dir.missing")}</span>;
  return <span>{t(store.store === "refused" ? "views.dataReports.dir.refused" : "views.dataReports.dir.unreadable", { why })}</span>;
}

/** A count of a directory: a number only when the directory was listed. A directory that does not exist is said to be
 * none; one that is refused or cannot be read shows nothing (never 0). */
function DirectoryCount({ store, count }: { store: LocalCardStore["store"]; count: number | null | undefined }) {
  const t = useT();
  if (typeof count === "number") return <Num value={count} />;
  return store === "missing" ? <span className="none">{t("views.dataReports.dir.no_count")}</span> : <NotShown />;
}

function StoreTable({ stores }: { stores: readonly LocalCardStore[] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-card-stores="true">
        <caption>{t("views.dataReports.cards.stores_caption")}</caption>
        <thead>
          <tr>
            <Col term="dimension.case">{t("views.dataReports.store_col.case")}</Col>
            <Col term="field.local_card_directory">{t("views.dataReports.store_col.state")}</Col>
            <Col term="field.local_card_files">{t("views.dataReports.store_col.count")}</Col>
            <Col term="field.local_card_not_listed">{t("views.dataReports.store_col.not_listed")}</Col>
            <Col term="field.local_card_other_files">{t("views.dataReports.store_col.unrecognised")}</Col>
          </tr>
        </thead>
        <tbody>
          {stores.map((store) => (
            <tr key={store.case} data-card-store={store.case} data-store={store.store}>
              <th scope="row">
                <ResourceLink kind="case" id={store.case} />
              </th>
              <td>
                <DirectoryState store={store} />
              </td>
              <td>
                <DirectoryCount store={store.store} count={store.card_count} />
              </td>
              <td>
                <DirectoryCount store={store.store} count={store.not_listed} />
              </td>
              <td>
                <DirectoryCount store={store.store} count={store.unrecognised_count} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function CardsBody({ data }: { data: DataCards }) {
  const t = useT();
  const complete = data.local_stores.every((s) => s.store === "present" || s.store === "missing");
  return (
    <>
      <CardTable cards={data.slots} caption={t("views.dataReports.cards.caption")} />
      <Heading level={4} id="data-local-cards-title" term="concept.local_model_cards">
        {t("views.dataReports.cards.local_title")}
      </Heading>
      <StoreTable stores={data.local_stores} />
      {data.local_cards.length > 0 ? (
        <CardTable cards={data.local_cards} caption={t("views.dataReports.cards.local_caption")} />
      ) : complete ? (
        <p className="none" data-empty="true">
          {t("views.dataReports.cards.local_empty")}
        </p>
      ) : (
        <p className="notice notice-warn" role="note" data-empty-unknown="true">
          {t("views.dataReports.cards.local_unknown")}
        </p>
      )}
    </>
  );
}

function Cards() {
  const t = useT();
  const query = useDataCards();
  const data = query.data;
  return (
    <section aria-labelledby="data-cards-title" data-panel="data-cards">
      <Heading level={3} id="data-cards-title" term="concept.report_cards">
        {t("views.dataReports.cards.title")}
      </Heading>
      {query.isPending ? <p role="status">{t("views.dataReports.cards.loading")}</p> : null}
      {query.isError && data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <CardsBody data={data} />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}

function StepCell({ step }: { step: CaseStepItem }) {
  const t = useT();
  const recorded = step.step_state !== "not_run" && step.step_state !== "unknown";
  const value = (field: CaseStepItem["invalid_fields"][number], held: number | string | null | undefined, draw: ReactNode) =>
    step.invalid_fields.includes(field) ? <span className="hint">{t("views.dataReports.invalid")}</span> : held === null || held === undefined ? <NotRecorded /> : draw;
  return (
    <td data-step={step.step} data-step-state={step.step_state}>
      <div>{t(STEP_STATES[step.step_state])}</div>
      {recorded ? (
        <>
          <Line label="views.dataReports.step.attempts" which="attempts">
            {typeof step.attempt_count === "number" ? <Num value={step.attempt_count} /> : <span className="none">{t("views.dataReports.run.done_unknown")}</span>}
          </Line>
          <Line label="views.dataReports.step.exit_code" which="exit-code">
            {value("exit_code", step.exit_code, typeof step.exit_code === "number" ? <Num value={step.exit_code} /> : null)}
          </Line>
          <Line label="views.dataReports.step.duration" which="duration">
            {value("duration_seconds", step.duration_seconds, typeof step.duration_seconds === "number" ? <Num value={step.duration_seconds} /> : null)}
          </Line>
          <Line label="views.dataReports.step.rss" which="rss">
            {value("peak_rss_mib", step.peak_rss_mib, typeof step.peak_rss_mib === "number" ? <Num value={step.peak_rss_mib} /> : null)}
          </Line>
          <Line label="views.dataReports.step.output" which="output">
            {value("output_digest", step.output_digest, typeof step.output_digest === "string" ? <DigestText digest={step.output_digest} /> : null)}
          </Line>
          <Line label="views.dataReports.step.updated" which="updated">
            {value("updated_at", step.updated_at, <Time value={step.updated_at} />)}
          </Line>
        </>
      ) : null}
    </td>
  );
}

/** The profile of a row, and what is known of its records: an absence is said only when the backend established it. */
function ProfileCell({ run }: { run: CaseRunItem }) {
  const t = useT();
  const name = run.profile === null || run.profile === undefined ? null : <code data-i18n-skip="true">{run.profile}</code>;
  if (run.profile_basis === "recorded") return <>{name ?? <NotShown />}</>;
  return (
    <span className="none" data-profile-basis={run.profile_basis}>
      {name}
      {name === null ? null : ": "}
      {t(PROFILE_BASES[run.profile_basis])}
    </span>
  );
}

function RunTable({ items, kind, caption, steps }: { items: readonly CaseRunItem[]; kind: RunKind; caption: string; steps: readonly CaseStepItem["step"][] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-case-runs={kind}>
        <caption>{caption}</caption>
        <thead>
          <tr>
            <Col term="dimension.case">{t("views.dataReports.run_col.case")}</Col>
            <Col term="field.run_profile">{t("views.dataReports.run_col.profile")}</Col>
            <Col term="field.run_summary">{t("views.dataReports.run_col.summary")}</Col>
            {steps.map((step) => (
              <Col key={step} term="field.run_step">
                <code data-i18n-skip="true">{step}</code>
              </Col>
            ))}
          </tr>
        </thead>
        <tbody>
          {items.map((run) => (
            <tr key={`${run.case}-${run.profile ?? "none"}`} data-run-case={run.case} data-run-profile={run.profile ?? "none"} data-run-summary={run.run_state}>
              <th scope="row">
                <ResourceLink kind="case" id={run.case} />
              </th>
              <td>
                <ProfileCell run={run} />
              </td>
              <td>
                <div>{t(RUN_SUMMARIES[run.run_state])}</div>
                <div data-done="true">
                  {run.done_count === null || run.done_count === undefined ? (
                    <span className="none">{t("views.dataReports.run.done_unknown")}</span>
                  ) : (
                    t("views.dataReports.run.of", { done: String(run.done_count), total: String(run.step_total) })
                  )}
                </div>
              </td>
              {run.steps.map((step) => (
                <StepCell key={step.step} step={step} />
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function RunsBody({ data }: { data: CaseRuns }) {
  const t = useT();
  return (
    <>
      <StoreNotice kind="ledger" store={data.store} problem={data.problem} />
      <p className="hint" data-done-meaning="true">
        {t("views.dataReports.runs.done_meaning")}
      </p>
      <p data-record-count="true">
        {t("views.dataReports.runs.records")}
        <InfoChip term="metric.case_record_count" /> <MeasureValue measure={data.record_count} />
      </p>
      <p data-unattributed="true">
        {t("views.dataReports.runs.unattributed")}
        <InfoChip term="metric.unattributed_records" /> <MeasureValue measure={data.unattributed} />
      </p>
      <p data-unlisted="true">
        {t("views.dataReports.runs.unlisted")}
        <InfoChip term="metric.unlisted_records" /> <MeasureValue measure={data.unlisted} />
      </p>
      {data.truncated ? (
        <p className="notice notice-warn" role="note" data-truncated="true">
          {t("views.dataReports.runs.truncated")}
        </p>
      ) : null}
      {data.items !== null && !data.truncated && !data.complete ? (
        <p className="notice notice-warn" role="note" data-unassigned="true">
          {t("views.dataReports.runs.unassigned")}
        </p>
      ) : null}
      {data.items === null ? (
        data.store === "missing" ? null : <UnreadablePanel what={t("views.dataReports.runs.unreadable_what")} reason={data.record_count} />
      ) : (
        RUN_KINDS.map(({ kind, title, caption, command, steps }) => (
          <div key={kind}>
            <Heading level={4} id={`data-runs-${kind}`} term="concept.case_run_records">
              {t(title)}
            </Heading>
            <p className="hint">
              {t("views.dataReports.runs.recorded_by")} <code data-i18n-skip="true">{command}</code>
            </p>
            <RunTable items={(data.items ?? []).filter((run) => run.run_kind === kind)} kind={kind} caption={t(caption)} steps={steps} />
          </div>
        ))
      )}
    </>
  );
}

function Runs() {
  const t = useT();
  const query = useCaseRuns();
  const data = query.data;
  return (
    <section aria-labelledby="data-runs-title" data-panel="data-runs">
      <Heading level={3} id="data-runs-title" term="concept.case_run_records">
        {t("views.dataReports.runs.title")}
      </Heading>
      {query.isPending ? <p role="status">{t("views.dataReports.runs.loading")}</p> : null}
      {query.isError && data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <RunsBody data={data} />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}

/** What the screen says before any list: read-only, what each part shows and what it does not, and the commands. */
function Notices() {
  const t = useT();
  return (
    <div className="notice notice-info" role="note" data-data-notices="true">
      <p data-view-only="true">{t("views.dataReports.notice.view_only")}</p>
      <p data-manifest-note="true">{t("views.dataReports.notice.manifests")}</p>
      <p data-card-note="true">{t("views.dataReports.notice.cards")}</p>
      <p data-run-note="true">{t("views.dataReports.notice.runs")}</p>
    </div>
  );
}

/** Data & Reports: the data manifests, the Data Cards and Model Cards and the recorded case runs. View only. */
export function DataReports() {
  const t = useT();
  return (
    <section aria-labelledby="data-reports-title">
      <Heading level={2} id="data-reports-title" term="screen.data_reports">
        {t("views.dataReports.title")}
      </Heading>
      <p className="hint">{t("views.dataReports.hint")}</p>
      <Notices />
      <NotChartedNote of={SCREEN} />
      <div data-commands="true">
        <p className="hint">{t("views.dataReports.commands")}</p>
        <ul className="plain">
          {COMMANDS.map((command) => (
            <li key={command}>
              <code data-i18n-skip="true">{command}</code>
            </li>
          ))}
        </ul>
      </div>
      <Manifests />
      <Cards />
      <Runs />
    </section>
  );
}
