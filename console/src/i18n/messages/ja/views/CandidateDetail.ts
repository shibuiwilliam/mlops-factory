import type { candidateDetail as english } from "../../en/views/CandidateDetail";

export const candidateDetail: Record<keyof typeof english, string> = {
  "views.candidate_detail.title": "候補",
  "views.candidate_detail.trail_models": "モデル",
  "views.candidate_detail.not_a_digest": "（digest ではありません）",
  "views.candidate_detail.invalid": "アドレスの識別子が sha256 の digest ではないため、何も要求しませんでした。",
  "views.candidate_detail.trials_link": "試行とその dev 値: 検索画面",
  "views.candidate_detail.releases_title": "この候補を使う release の記録",
  "views.candidate_detail.releases_unreadable":
    "読み取れません: release の記録を読み取れなかったため、それらについては何も述べません（「なし」という意味ではありません）。",
  "views.candidate_detail.releases_none": "この候補を名指しする release の記録はありません。",
  "views.candidate_detail.releases_caption": "この候補を使う release の記録（新しい順）",
  "views.candidate_detail.releases_more": "最新の20件の release の記録だけを新しい順に一覧にしています。",
  "views.candidate_detail.permits_title": "この候補に対して発行された permit",
  "views.candidate_detail.permits_unreadable":
    "読み取れません: permit を読み取れなかったため、それらについては何も述べません（「なし」という意味ではありません）。",
  "views.candidate_detail.permits_none": "この候補に対して発行された permit はありません。",
  "views.candidate_detail.permits_caption": "この候補に対して発行された permit（新しい順）",
  "views.candidate_detail.permits_more": "最新の20件の permit だけを新しい順に一覧にしています。",
};
