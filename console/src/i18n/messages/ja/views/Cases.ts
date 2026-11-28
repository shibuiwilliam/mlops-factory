import type { cases as english } from "../../en/views/Cases";

export const cases: Record<keyof typeof english, string> = {
  "views.cases.title": "ケース",
  "views.cases.loading": "ケースを読み込み中…",
  "views.cases.scanned": "走査した候補ファイル:",
  "views.cases.truncated":
    "打ち切り: すべての候補ファイルを読んだわけではないため、件数と最新の候補が不完全な可能性があります。",
  "views.cases.none": "API はケースを一覧にしませんでした。",
};
