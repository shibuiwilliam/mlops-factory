import { useId } from "react";
import type { Measure } from "../api/client";
import { useT } from "../i18n/I18nProvider";
import { InfoChip } from "./InfoChip";
import { MeasureValue } from "./MeasureValue";
import { measuredNumber } from "./measure";
import { MAX_OFFSET, PAGE_SIZES, type PageState } from "./usePage";

/**
 * Page controls of a list. `total` is the API's `Measure` (an unreadable list has no total, not a total
 * of 0). The sizes offered never exceed `maxLimit` (100): the console refuses more with a 422.
 * `count` is the number of rows on this page, or null when the list could not be read.
 */
export function Pager({
  title,
  total,
  page,
  maxLimit,
  count,
}: {
  title: string;
  total: Measure;
  page: PageState;
  maxLimit: number;
  count: number | null;
}) {
  const t = useT();
  const selectId = useId();
  const known = measuredNumber(total);
  const sizes = PAGE_SIZES.filter((s) => s <= Math.min(maxLimit, 100));
  const hasPrevious = page.offset > 0;
  const hasNext =
    count !== null &&
    page.offset + page.limit <= MAX_OFFSET &&
    (known !== null ? page.offset + page.limit < known : count >= page.limit);
  const range =
    count === null
      ? t("components.pager.unreadable")
      : count === 0
        ? t("components.paged.no_rows")
        : t("components.pager.range", { from: String(page.offset + 1), to: String(page.offset + count) });
  return (
    <nav className="pager" aria-label={t("components.pager.aria", { title })}>
      <button
        type="button"
        disabled={!hasPrevious}
        onClick={() => {
          page.set({ limit: page.limit, offset: Math.max(0, page.offset - page.limit) });
        }}
      >
        {t("components.pager.previous")}
      </button>
      <button
        type="button"
        disabled={!hasNext}
        onClick={() => {
          page.set({ limit: page.limit, offset: page.offset + page.limit });
        }}
      >
        {t("components.pager.next")}
      </button>
      <span className="pager-range">
        {range} {t("components.pager.total")} <MeasureValue measure={total} />
      </span>
      <label htmlFor={selectId}>
        {t("components.pager.per_page")}{" "}
        <select
          id={selectId}
          value={String(page.limit)}
          onChange={(event) => {
            page.set({ limit: Number(event.target.value), offset: 0 });
          }}
        >
          {(sizes.includes(page.limit) ? sizes : [...sizes, page.limit].sort((a, b) => a - b)).map((s) => (
            <option key={s} value={String(s)}>
              {String(s)}
            </option>
          ))}
        </select>
      </label>
      <InfoChip term="control.paging" />
    </nav>
  );
}
