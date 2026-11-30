import type { Measure, Scope } from "../api/client";
import { useT } from "../i18n/I18nProvider";
import { MeasureValue } from "./MeasureValue";

/** Whether the answer says the candidates of its selection may be incomplete (a cut scan, or a candidate document that is not read). */
export function selectionCut(scope: Scope | undefined): boolean {
  return scope?.unfiltered_sections.includes("candidate_scan") ?? false;
}

/**
 * An empty list of which it is not known that there is none: it says so, with the measure that gives the reason when the
 * answer has one. Never the words of an empty list.
 */
export function EmptyUnknown({ total }: { total?: Measure | undefined }) {
  const t = useT();
  return (
    <p className="notice notice-warn" role="note" data-empty-unknown="true">
      {total === undefined ? (
        t("components.empty_unknown_selection")
      ) : (
        <>
          {t("components.empty_unknown")} <MeasureValue measure={total} />
        </>
      )}
    </p>
  );
}
