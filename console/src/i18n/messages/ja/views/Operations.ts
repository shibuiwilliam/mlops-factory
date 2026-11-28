import type { operations as english } from "../../en/views/Operations";

export const operations: Record<keyof typeof english, string> = {
  "views.operations.title": "操作",
  "views.operations.open": "操作は開放されています: このポートに到達できる人は誰でも実行できます。",
  "views.operations.not_available":
    "このコンソールでは操作を利用できません: 操作の主体がないため、すべての操作部品が無効です。",
  "views.operations.each_one":
    "各操作は、実行する内容を表示し、確認を求め、コンソールの操作の主体として実行され、操作policyで判定され、" +
    "監査ログに書き込まれます。契約、評価基準、承認policy、予算の上限はここでは変更できません。",
  "views.operations.checking": "操作の主体を確認中…",
  "views.operations.locked.read_failed": "操作は無効です: 操作の主体を読み取れませんでした。",
  "views.operations.locked.pending": "コンソールが操作の主体を示すまで、操作は無効です。",
  "views.operations.reason.label": "理由",
  "views.operations.reason.hint": "平易な1行（3〜200文字）。監査ログに書き込まれます。",
  "views.operations.reason.is": "理由:",
  "views.operations.reason_code.problem": "{action} に指定できるのは次のいずれかです: {allowed}",
  "views.operations.kill.heading": "Kill switch",
  "views.operations.kill.scope":
    "kill switch は工場全体で1つのフラグであり、{project} に限られません。停止と再開はすべてのプロジェクトに及びます。",
  "views.operations.kill.set": "kill switch は設定されています。",
  "views.operations.kill.clear": "kill switch は解除されています。",
  "views.operations.kill.unknown": "kill switch の状態は不明です（読み取れなかったか、測定されていません）。",
  "views.operations.resume.title": "再開",
  "views.operations.resume.intro": "kill switch を解除します。停止で取り消された作業は再開されません。",
  "views.operations.resume.scope":
    "再開は工場全体に及び、{project} に限られません。すべてのプロジェクトで新しい作業が再び受け付けられます。",
  "views.operations.resume.impact": "kill switch を解除します。新しい作業が再び受け付けられます。",
  "views.operations.resume.action": "再開する",
  "views.operations.stop.title": "停止",
  "views.operations.stop.intro": "kill switch を設定し、実行中のジョブを停止します。再開は別の操作です。",
  "views.operations.stop.scope":
    "停止は工場全体に及び、{project} に限られません。すべてのプロジェクトの実行中のジョブが停止し、新しい作業が拒否されます。",
  "views.operations.stop.impact":
    "kill switch をただちに設定します。実行中のすべてのジョブを停止し（台帳が自分たちのものと証明したprocessだけが対象で、" +
    "それ以外は lost と記録して実行したままにします）、誰かが再開するまで新しい作業を拒否します。",
  "views.operations.stop.action": "すべてを停止する",
  "views.operations.cancel.heading": "取消",
  "views.operations.cancel.scope":
    "ジョブ ID または workflow ID は、任意のプロジェクトの1つのジョブまたは workflow を指します。{project} に限られません。",
  "views.operations.cancel_job.title": "ジョブの取消",
  "views.operations.cancel_job.intro":
    "台帳のジョブを1つ取り消します。実行中のジョブは、台帳がそのprocessを自分たちのものと証明した場合だけ停止します。",
  "views.operations.cancel_job.id_label": "ジョブ ID",
  "views.operations.cancel_job.id_hint": "job- と16桁の16進数",
  "views.operations.cancel_job.scope": "このジョブは ID で指定されます。{project} に限られません。",
  "views.operations.cancel_job.impact": "ジョブ {job} を取り消します。すでに終了したジョブはそのままです。",
  "views.operations.cancel_job.action": "ジョブを取り消す",
  "views.operations.cancel_workflow.title": "workflow の取消",
  "views.operations.cancel_workflow.intro":
    "Temporal にパイプラインの workflow を1つ取り消すよう依頼します。実行中の stage には SIGTERM を送り、猶予期間の後に SIGKILL を送り、出力は隔離されます。",
  "views.operations.cancel_workflow.id_label": "workflow の ID",
  "views.operations.cancel_workflow.id_hint": "pipeline-<case>-<digits>",
  "views.operations.cancel_workflow.scope": "この workflow は ID で指定されます。{project} に限られません。",
  "views.operations.cancel_workflow.impact":
    "workflow {workflow} の取消を要求します。実行中でない workflow はそのままです。",
  "views.operations.cancel_workflow.action": "workflow を取り消す",
  "views.operations.permits.heading": "Release permit",
  "views.operations.permits.note":
    "Release permit はここでは閲覧のみです。permit の発行と失効は CLI（{command}）または review 画面（:8200）で、それぞれ独自の認証のもとで行います。コンソールにはどちらの操作部品もありません。",
  "views.operations.permits.title": "Permit",
  "views.operations.permits.list_note": "Permit の ID と状態は、release 画面と同じ出典から読み取っています。",
  "views.operations.review.heading": "Review キュー",
  "views.operations.review.scope":
    "項目 ID は、任意のプロジェクトの review 項目を1つ指します。{project} に限られません。",
  "views.operations.review.title": "項目の保留または却下",
  "views.operations.review.intro":
    "先に review 画面（:8200）で項目を開いてください。コンソールは入力を表示せず、ラベルも受け付けないので、ラベル付け、訂正、2人目の review はそちらで行います。操作の主体について review の役割が確認されます。",
  "views.operations.review.item_label": "項目 ID",
  "views.operations.review.item_hint": "ri- と24桁の16進数",
  "views.operations.review.revision_label": "確認した版",
  "views.operations.review.revision_hint": "review 画面で見た項目の版（新しい項目は0）",
  "views.operations.review.decision_label": "判断",
  "views.operations.review.code_label": "理由コード",
  "views.operations.review.item_scope": "この項目は ID で指定されます。{project} に限られません。",
  "views.operations.review.impact":
    "項目 {item}（版 {revision}）に判断 {action} を、理由コード {reason} で記録します。",
  "views.operations.review.hold_effect": "項目はキューに残ります。",
  "views.operations.review.reject_effect": "項目はラベル付けのキューから外れます。",
  "views.operations.review.action": "判断を記録する",
  "views.operations.review.bad_code": "理由コードが選択肢にありません",
};
