import type { format as english } from "../en/format";

/** The Japanese words of the number and time display (Y25). The exact digits (`data-raw`) are never translated. */
export const format: Record<keyof typeof english, string> = {
  "format.time.not_recorded": "未記録",
  "format.time.original": "元の値: {raw}",
  "format.time.invalid": "不正な日時: {raw}",
  "format.time.empty": "（空）",
  "format.num.exact": "正確な値: {raw}",
};
