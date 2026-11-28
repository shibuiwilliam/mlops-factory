import type { candidates as english } from "../../en/views/Candidates";

export const candidates: Record<keyof typeof english, string> = {
  "views.candidates.title": "モデルと候補",
  "views.candidates.case": "ケース",
  "views.candidates.all_cases": "すべてのケース",
  "views.candidates.loading": "候補を読み込み中…",
  "views.candidates.scanned": "走査した候補ファイル:",
  "views.candidates.truncated":
    "打ち切り: すべての候補ファイルを読んだわけではないため、この一覧は不完全な可能性があります。",
  "views.candidates.none": "このページに候補はありません。",
  "views.candidates.caption": "候補",
  "views.candidates.col_candidate": "候補",
  "views.candidates.col_case_and_model": "ケースとモデル",
  "views.candidates.col_registry": "レジストリ",
  "views.candidates.col_backend": "推論バックエンド",
  "views.candidates.col_model_card": "Model Card",
  "views.candidates.col_explanation": "説明",
  "views.candidates.col_integrity": "整合性",
  "views.candidates.cell_case": "ケース:",
  "views.candidates.cell_model": "· モデル:",
  "views.candidates.cell_schema": "· スキーマ:",
  "views.candidates.pager": "候補",
};
