import type { SourceItem } from "../api/client";
import { Col } from "./Col";
import { DigestText } from "./DigestText";
import { InfoChip } from "./InfoChip";
import { formatNumber } from "../format";
import type { MessageKey } from "../i18n";
import { useT } from "../i18n/I18nProvider";
import { providedText } from "./measure";

/**
 * The backend's notes of a source that is there or may be there and gives no value: "not present" must not read as
 * "not found". A source with another note, or none, was looked for and not found.
 */
const NOT_FOUND_IS_WRONG: ReadonlyMap<string, MessageKey> = new Map<string, MessageKey>([
  ["refused or unreadable: not read", "components.sources.present_not_read"],
  // a candidate document that is not present is one that cannot be read (it is then listed by its digest only)
  ["the document is listed by its digest only: no field of it is shown", "components.sources.present_not_read"],
  ["more records than the console aggregates: not computed", "components.sources.present_not_computed"],
]);

/** What the "present" cell of one source says. */
function presence(source: SourceItem): MessageKey {
  if (source.present) return "components.sources.present_yes";
  return NOT_FOUND_IS_WRONG.get(source.note ?? "") ?? "components.sources.present_no";
}

/** Where the values come from: the ledger tables, files and documents the API names (collapsed). */
export function SourcesPanel({ sources }: { sources: readonly SourceItem[] }) {
  const t = useT();
  return (
    <details className="sources">
      <summary>{t("components.sources.summary", { count: String(sources.length) })}</summary>
      <p className="hint">
        {t("components.sources.hint")}
        <InfoChip term="concept.sources" />
      </p>
      {sources.length === 0 ? (
        <p>{t("components.sources.none")}</p>
      ) : (
        <table>
          <caption className="sr-only">{t("components.sources.caption")}</caption>
          <thead>
            <tr>
              <Col term="field.source">{t("components.sources.col_source")}</Col>
              <Col term="field.source_kind">{t("components.sources.col_kind")}</Col>
              <Col term="field.table_or_path">{t("components.sources.col_table")}</Col>
              <Col term="field.digest">{t("components.sources.col_digest")}</Col>
              <Col term="field.rows">{t("components.sources.col_rows")}</Col>
              <Col term="field.present">{t("components.sources.col_present")}</Col>
            </tr>
          </thead>
          <tbody>
            {sources.map((source) => (
              <tr key={source.id}>
                <th scope="row">{providedText(source.id, t)}</th>
                <td>{source.kind.replaceAll("_", " ")}</td>
                <td>{providedText(source.table ?? source.path, t)}</td>
                <td>{source.digest ? <DigestText digest={source.digest} /> : t("components.sources.no_digest")}</td>
                <td>{source.row_count === null || source.row_count === undefined ? t("components.sources.unknown_rows") : formatNumber(source.row_count)}</td>
                <td>{t(presence(source))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </details>
  );
}
