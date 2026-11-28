import type { inference as english } from "../../en/views/Inference";

export const inference: Record<keyof typeof english, string> = {
  "views.inference.title": "推論",
  "views.inference.rows_title": "件数・レイテンシ・エラー",
  "views.inference.note": "集計のみ: リクエストの入力と予測値は表示しません。",
};
