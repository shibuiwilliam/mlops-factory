import type { CandidateItem } from "../api/client";
import { DigestText } from "./DigestText";
import { Fact } from "./Fact";
import { termId } from "../glossary";
import { NameChip, legendMark, useInLegend } from "./InfoChip";
import { MeasureValue } from "./MeasureValue";
import { Time } from "../format";
import { useT } from "../i18n/I18nProvider";
import { isBlank } from "../api/validate";
import { measuredWord, providedText } from "./measure";
import { ResourceLink } from "../links/ResourceLink";

/** `legacy` is what the API reports for candidates frozen before inference backends were recorded. */
export function BackendValue({ item }: { item: CandidateItem }) {
  const t = useT();
  const legacy = measuredWord(item.inference_backend) === "legacy";
  return (
    <>
      <MeasureValue measure={item.inference_backend} />
      {legacy ? <span className="hint"> {t("components.candidate.legacy")}</span> : null}
    </>
  );
}

export function IntegrityText({ item }: { item: CandidateItem }) {
  const t = useT();
  const inLegend = useInLegend();
  const mark = legendMark(inLegend, termId("word", item.integrity));
  return item.integrity === "verified" ? (
    <>
      <span data-integrity="verified" {...mark}>{t("components.candidate.verified")}</span>
      <NameChip kind="word" name={item.integrity} />
    </>
  ) : (
    <>
      <strong data-integrity={item.integrity} className="flag-refused" {...mark}>
        {item.integrity === "digest_mismatch"
          ? t("components.candidate.refused_mismatch")
          : t("components.candidate.refused_unreadable")}
      </strong>
      <NameChip kind="word" name={item.integrity} />
    </>
  );
}

/** The case or the model of a candidate: a link to it when the candidate names it, else "not provided". */
export function CaseAndModel({ item, part }: { item: CandidateItem; part: "case" | "model" }) {
  const t = useT();
  const name = part === "case" ? item.case : item.model_id;
  if (name === null || name === undefined || isBlank(name)) return <>{providedText(name, t)}</>;
  return part === "case" ? <ResourceLink kind="case" id={name} /> : <ResourceLink kind="model" id={name} owner={item.case} />;
}

/** Every field of a candidate with its state: digest, case, registry version, Model Card, explanation, backend. */
export function CandidateFacts({ item }: { item: CandidateItem }) {
  const t = useT();
  return (
    <dl className="facts">
      <Fact label={t("components.candidate.field_digest")} term="field.digest">
        <DigestText digest={item.candidate} />
      </Fact>
      <Fact label={t("components.candidate.field_integrity")} term="field.integrity">
        <IntegrityText item={item} />
      </Fact>
      <Fact label={t("components.candidate.field_case")} term="field.case">
        <CaseAndModel item={item} part="case" />
      </Fact>
      <Fact label={t("components.candidate.field_model_id")} term="field.model_id">
        <CaseAndModel item={item} part="model" />
      </Fact>
      <Fact label={t("components.candidate.field_schema_version")} term="field.schema_version">{providedText(item.schema_version, t)}</Fact>
      <Fact label={t("components.candidate.field_created_at")} term="dimension.created_at">
        <Time value={item.created_at} missing={t("components.status.not_recorded")} />
      </Fact>
      <Fact label={t("components.candidate.field_registry_model")} term="metric.registry_model">
        <MeasureValue measure={item.registry_model} />
      </Fact>
      <Fact label={t("components.candidate.field_registry_version")} term="metric.registry_version">
        <MeasureValue measure={item.registry_version} />
      </Fact>
      <Fact label={t("components.candidate.field_backend")} term="metric.inference_backend">
        <BackendValue item={item} />
      </Fact>
      <Fact label={t("components.candidate.field_backend_format")} term="metric.backend_format">
        <MeasureValue measure={item.backend_format} />
      </Fact>
      <Fact label={t("components.candidate.field_model_card")} term="metric.model_card">
        <MeasureValue measure={item.model_card} />
      </Fact>
      <Fact label={t("components.candidate.field_explanation_status")} term="metric.explanation_status">
        <MeasureValue measure={item.explanation} />
      </Fact>
      <Fact label={t("components.candidate.field_explanation_reports")} term="metric.explanation_reports">
        <MeasureValue measure={item.explanation_reports} />
      </Fact>
    </dl>
  );
}
