import type { SourceItem } from "../api/client";
import { Col } from "./Col";
import { DigestText } from "./DigestText";
import { InfoChip } from "./InfoChip";
import { formatNumber } from "../format";
import { providedText } from "./measure";

/** Where the values come from: the ledger tables, files and documents the API names (collapsed). */
export function SourcesPanel({ sources }: { sources: readonly SourceItem[] }) {
  return (
    <details className="sources">
      <summary>Sources ({String(sources.length)})</summary>
      <p className="hint">
        Where the values on this screen come from
        <InfoChip term="concept.sources" />
      </p>
      {sources.length === 0 ? (
        <p>The API named no source.</p>
      ) : (
        <table>
          <caption className="sr-only">Sources of the values on this screen</caption>
          <thead>
            <tr>
              <Col term="field.source">Source</Col>
              <Col term="field.source_kind">Kind</Col>
              <Col term="field.table_or_path">Table or path</Col>
              <Col term="field.digest">Digest</Col>
              <Col term="field.rows">Rows</Col>
              <Col term="field.present">Present</Col>
            </tr>
          </thead>
          <tbody>
            {sources.map((source) => (
              <tr key={source.id}>
                <th scope="row">{providedText(source.id)}</th>
                <td>{source.kind.replaceAll("_", " ")}</td>
                <td>{providedText(source.table ?? source.path)}</td>
                <td>{source.digest ? <DigestText digest={source.digest} /> : "none"}</td>
                <td>{source.row_count === null || source.row_count === undefined ? "unknown" : formatNumber(source.row_count)}</td>
                <td>{source.present ? "yes" : "no: looked for and not found"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </details>
  );
}
