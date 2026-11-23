import type { SourceItem } from "../api/client";
import { DigestText } from "./DigestText";
import { providedText } from "./measure";

/** Where the values come from: the ledger tables, files and documents the API names (collapsed). */
export function SourcesPanel({ sources }: { sources: readonly SourceItem[] }) {
  return (
    <details className="sources">
      <summary>Sources ({String(sources.length)})</summary>
      {sources.length === 0 ? (
        <p>The API named no source.</p>
      ) : (
        <table>
          <caption className="sr-only">Sources of the values on this screen</caption>
          <thead>
            <tr>
              <th scope="col">Source</th>
              <th scope="col">Kind</th>
              <th scope="col">Table or path</th>
              <th scope="col">Digest</th>
              <th scope="col">Rows</th>
              <th scope="col">Present</th>
            </tr>
          </thead>
          <tbody>
            {sources.map((source) => (
              <tr key={source.id}>
                <th scope="row">{providedText(source.id)}</th>
                <td>{source.kind.replaceAll("_", " ")}</td>
                <td>{providedText(source.table ?? source.path)}</td>
                <td>{source.digest ? <DigestText digest={source.digest} /> : "none"}</td>
                <td>{source.row_count === null || source.row_count === undefined ? "unknown" : String(source.row_count)}</td>
                <td>{source.present ? "yes" : "no: looked for and not found"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </details>
  );
}
