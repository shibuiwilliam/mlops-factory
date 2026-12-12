import type { ReactNode } from "react";
import { useT } from "../i18n/I18nProvider";
import { hashAddress, pathAddress } from "../links/external";

/**
 * The ONE place that makes an anchor to an address outside the console (Y41, ADR-0085 decision 3; a test lists the
 * files that may write an `<a>`, and this is the only external one). It accepts only a loopback base (`loopbackOrigin`
 * in `links/external.ts`: this machine's `127.0.0.1`, `localhost` or `[::1]`, exactly) and a path of plain segments;
 * anything else is not a link but a sentence saying so. It opens a new tab with `rel="noopener noreferrer"` (the page
 * opened cannot reach this one and is told nothing of where it came from), never in a frame, and never from text a
 * record held: the base is what the backend read from the tool's own server record and the path is built from checked ids.
 * A tool that keeps its place after `#` (MLflow) is the default; one that routes on the path itself (the Temporal UI, Y42) says
 * `routing="path"`: the same rules apply to its path (plain segments only).
 */
export function ExternalLink({
  base,
  path,
  tool,
  title,
  routing = "hash",
  children,
}: {
  /** The tool's base address, as the backend returned it. */
  base: string;
  /** The path of the tool's screen (after the `#` of a hash router, or the whole path of a path router), made by a builder of `links/external.ts`. */
  path: string;
  /** Which tool this is (a name for tests and the stylesheet, not shown). */
  tool: string;
  title?: string | undefined;
  /** Where the tool keeps its place: after the `#` (the default) or in the path itself. */
  routing?: "hash" | "path" | undefined;
  children: ReactNode;
}) {
  const t = useT();
  const href = routing === "path" ? pathAddress(base, path) : hashAddress(base, path);
  if (href === null) {
    return (
      <span className="hint" role="note" data-external-link="refused" data-external-tool={tool}>
        {t("components.external.refused")}
      </span>
    );
  }
  return (
    <a href={href} target="_blank" rel="noopener noreferrer" className="external-link" title={title} data-external-link="open" data-external-tool={tool}>
      {children}
    </a>
  );
}
