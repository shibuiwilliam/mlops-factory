import type { scope as english } from "../en/scope";

/** The Japanese words of the Project and Model of the console (Y25). A Project is a case, written as the katakana loanword. The keys are exactly those of English. */
export const scope: Record<keyof typeof english, string> = {
  "scope.bar.aria": "プロジェクトとモデル",
  "scope.bar.project": "プロジェクト",
  "scope.bar.model": "モデル",
  "scope.bar.all_projects": "すべてのプロジェクト",
  "scope.bar.all_models": "{project} のすべてのモデル",
  "scope.bar.ignored": "アドレスの一部を無視しました。代わりに {shown} を表示しています。",
  "scope.bar.detail": "この詳細はidで指定されており、プロジェクトでは絞られません。",

  "scope.words.all_projects": "すべてのプロジェクト",
  "scope.words.all_projects_model": "すべてのプロジェクト / {model}",
  "scope.words.project_all_models": "{project}（すべてのモデル）",
  "scope.note.none": "絞り込みなし: {selected} が選ばれていますが、この応答はプロジェクトが適用されていないと述べています。",
  "scope.note.mismatch": "応答が選択と一致しません（要求: {asked}、応答: {answered} [{applied}]）。信用しないでください。",
  "scope.note.filtered": "{named} に絞り込み",
  "scope.note.partial": "{named} に絞り込み。ただし次を除く:",

  "scope.global": "全体の情報（プロジェクトで絞られません）",
  "scope.global_period": "全体の情報（プロジェクトで絞られません）。",
  "scope.kill_switch": "全体の情報: kill switchはプロジェクトで絞られません（{project} を選択中ですが、すべてのプロジェクトに適用されます）。",

  "scope.problem.more": "{head} ほか {count} 件",
  "scope.problem.project_repeated": "project が {count} 回指定されたため（{values}）、どれも使いませんでした。",
  "scope.problem.project_unknown": "project {value} は {choices} のいずれでもないため、無視しました。",
  "scope.problem.model_repeated": "model が {count} 回指定されたため（{values}）、どれも使いませんでした。",
  "scope.problem.model_needs_project": "model {value} には有効な project が必要ですが、選択されていないため、無視しました。",
  "scope.problem.model_not_of_project": "model {value} は {project} のモデル（{choices}）ではないため、無視しました。",
  "scope.problem.case_ignored": "プロジェクト {project} の選択中は case {values} を無視します（ケースの絞り込みはプロジェクトに従います）。",
};
