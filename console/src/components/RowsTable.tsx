import type { Row } from "../api/client";
import { DigestText, isDigestLike } from "./DigestText";
import { MeasureValue } from "./MeasureValue";
import { providedText } from "./measure";
import { isBlank } from "../api/validate";

function Dimensions({ dimensions }: { dimensions: Row["dimensions"] }) {
  const entries = Object.entries(dimensions);
  if (entries.length === 0) return <span className="none">no dimensions</span>;
  return (
    <dl className="dims">
      {entries.map(([name, value]) => (
        <div key={name}>
          <dt>{isBlank(name) ? "unnamed" : name.replaceAll("_", " ")}</dt>
          <dd>
            {value === null || isBlank(value) ? (
              <span className="none">{providedText(value)}</span>
            ) : isDigestLike(value) ? (
              <DigestText digest={value} />
            ) : (
              value
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/**
 * Rows of the read API as a table: what the row is (section, provenance), its dimensions, and every one
 * of its values through `MeasureValue`. A row that holds a refused value is marked as such. A row with no
 * value says so, and a list with no row is the caller's "no rows" text, never an empty table.
 */
export function RowsTable({ caption, rows }: { caption: string; rows: readonly Row[] }) {
  return (
    <table className="rows">
      <caption>{caption}</caption>
      <thead>
        <tr>
          <th scope="col">Row</th>
          <th scope="col">Dimensions</th>
          <th scope="col">Values</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => {
          const refused = row.values.some((v) => v.state === "refused");
          return (
            <tr key={row.id} data-refused={refused ? "true" : "false"}>
              <th scope="row">
                {row.section} · {row.family}
                {row.provenance === "live" ? null : <span className="flag"> {row.provenance}</span>}
                {refused ? <span className="flag flag-refused"> refused row</span> : null}
              </th>
              <td>
                <Dimensions dimensions={row.dimensions} />
              </td>
              <td>
                {row.values.length === 0 ? (
                  <span className="none">no values</span>
                ) : (
                  <ul className="plain">
                    {row.values.map((measure, index) => (
                      <li key={`${measure.metric}-${String(index)}`}>
                        <MeasureValue measure={measure} showMetric />
                      </li>
                    ))}
                  </ul>
                )}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
