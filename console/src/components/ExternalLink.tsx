import type { ReactNode } from "react";
import { useT } from "../i18n/I18nProvider";
import { hashAddress } from "../links/external";

/**
 * The ONE place that makes an anchor to an address outside the console (Y41, ADR-0085 decision 3; a test lists the
 * files that may write an `<a>`, and this is the only external one). It accepts only a loopback base (`loopbackOrigin`
 * in `links/external.ts`: this machine's `127.0.0.1`, `localhost` or `[::1]`, exactly) and a path of plain segments;
 * anything else is not a link but a sentence saying so. It opens a new tab with `rel="noopener noreferrer"` (the page
 * opened cannot reach this one and is told nothing of where it came from), never in a frame, and never from text a
 * record held: the base is what the backend read from the tool's own server record and the path is built from checked ids.
 */
export function ExternalLink({
  base,
  path,
  tool,
  title,
  children,
}: {
  /** The tool's base address, as the backend returned it. */
  base: string;
  /** The path of the tool's screen (after the `#` of a hash router), made by a builder of `links/external.ts`. */
  path: string;
  /** Which tool this is (a name for tests and the stylesheet, not shown). */
  tool: string;
  title?: string | undefined;
  children: ReactNode;
}) {
  const t = useT();
  const href = hashAddress(base, path);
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
