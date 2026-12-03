import type { gettingStarted as english } from "../en/gettingStarted";

export const gettingStarted: Record<keyof typeof english, string> = {
  "gettingStarted.intro":
    "このコンソールで、MLOps Factoryの状態を見て、いくつかの操作を行えます。このページは静的な案内で、台帳の値は読みません。プロジェクトを選んでも、このページは変わりません。",
  "gettingStarted.list_sep": "、",
  "gettingStarted.roles_sep": "・",

  "gettingStarted.scope.title": "できること・できないこと",
  "gettingStarted.scope.can": "できること",
  "gettingStarted.scope.can_view":
    "状態を見る：{screens}の各画面は、台帳とdashboardの読取りの写しを示します。値には、状態（測定済み・未測定・拒否）と出所が付き、測っていない値は0ではなく理由で示されます。",
  "gettingStarted.scope.can_operate":
    "操作する：「{operations}」画面で、{count}つの操作を行えます（下の「操作のしかた」に一覧があります）。どの操作が成功するかは、操作主体のroleで決まります。roleが許さない操作は、backendが403で拒みます。",
  "gettingStarted.scope.cannot": "できないこと",
  "gettingStarted.scope.cannot_raw":
    "生のメッセージ本文・画像・顧客履歴・評価ラベルは表示されません。このコンソールは、それらを持ちません。",
  "gettingStarted.scope.cannot_acceptance": "受入評価は実行できません。このコンソールに、その操作はありません。",
  "gettingStarted.scope.cannot_promote":
    "モデルの昇格や配備（Blue/Greenの切替）は行えません。「{release}」画面は閲覧だけです。",
  "gettingStarted.scope.cannot_permit":
    "配備許可（permit）の発行・失効は、このコンソールでは行えません。{issue}と{revoke}（どちらもoperator tokenが要ります）か、{port}の審査画面で行います。このコンソールのpermitの表示は閲覧だけです。",
  "gettingStarted.scope.cannot_criteria": "評価基準・承認policy・予算上限は、このコンソールから変えられません。",
  "gettingStarted.scope.cannot_labels":
    "ラベルの訂正・付与は、このコンソールでは行えません。{port}の審査画面で行います。",

  "gettingStarted.walk.title": "3分の案内",
  "gettingStarted.walk.item": "{screen}：{text}",
  "gettingStarted.walk.overview": "概要で、今の状態（予算の使用、kill switch、動いているprocess）を見る。",
  "gettingStarted.walk.cases":
    "ケースで、ケースの契約と基準モデル、現在の候補を見る。画面の上のプロジェクトで、見るケースを選べる（すべてのプロジェクトなら全体）。",
  "gettingStarted.walk.models": "モデルで、固定した候補のdigestと状態を見る。digestから候補の詳細へ移れる。",
  "gettingStarted.walk.pipelines":
    "パイプラインで、実行の進み方（stage）を見る。検索と開発では、探索とloopを見る。",
  "gettingStarted.walk.operations": "操作は、止める必要があるときだけ開く。実行の前に確認の段がある。",

  "gettingStarted.project.title": "プロジェクトとモデルの選び方",
  "gettingStarted.project.cases":
    "画面の上のプロジェクトは、ケース（anomaly・fraud・forecast・recommendation・vision・nlp）です。すべてのプロジェクトなら絞りません。",
  "gettingStarted.project.model":
    "プロジェクトを選ぶと、モデルの選択が現れます。モデルは、そのケースのモデルです{chip}",
  "gettingStarted.project.address":
    "選んだ内容はアドレスの{query}に入ります。再読込・戻る・アドレスの共有で、同じ選択になります。",
  "gettingStarted.project.global":
    "ケースに属さない情報（kill switch、全体の予算など）は絞られません。そのとき画面は「プロジェクトで絞られません」と示します。",

  "gettingStarted.chips.title": "説明チップ（ⓘ）の読み方",
  "gettingStarted.chips.open":
    "見出し・項目名・状態・指標・操作の横のⓘを押すと、意味・見方・注意・出典が開きます。EnterかSpaceで開き、Escで閉じます。",
  "gettingStarted.chips.operation":
    "操作のチップには、何が起きるか・誰が実行できるか・元に戻せるか・監査に残るものも書かれています。",
  "gettingStarted.chips.description":
    "説明は画面の読み方の記述です。評価の合否、配備の可否、原因を示すものではありません。",

  "gettingStarted.formats.title": "数値と日時の読み方",
  "gettingStarted.formats.rounding":
    "小数部が4桁以上の数は、小数第3位で丸めて示します（末尾の0は削ります）。0でない極小の値は{small}と示します。丸めた数値にポインタを載せると、元の値が出ます。",
  "gettingStarted.formats.examples":
    "例：小数部が4桁以上の値は、{numbers}のように示されます。ポインタを載せると、それぞれの元の値が出ます。",
  "gettingStarted.formats.time":
    "日時は{format}で、このブラウザのタイムゾーンで示します。例：{example}。ポインタを載せると、元の時刻の表記が出ます。",
  "gettingStarted.formats.optimistic":
    "探索（{screen}画面）が選んだdevの値は、多数のtrialから選んだ楽観的な値です。受入の結果として読まないでください。",

  "gettingStarted.operating.title": "操作のしかた",
  "gettingStarted.operating.entry": "ログインはありません。サインインの画面も、tokenの入力欄もありません。",
  "gettingStarted.operating.subject":
    "操作は、コンソールが起動時に決めた人の操作主体として実行されます。{serveAs}で指定したactor、または登録済みの人のactorがちょうど1人ならそのactorです（人のactorは{actorAdd}で登録します）{chip}。決まらなかったときは閲覧だけで、操作の部品は無効になり、理由が出ます。",
  "gettingStarted.operating.bar":
    "画面の上の帯が、操作が開いているか、誰として実行されるか、実行できないなら理由を、全ページで示します。この帯は閉じられません{chip}。",
  "gettingStarted.operating.no_caller_check":
    "呼び出す側の本人確認（ログイン）はありません。このMacで動くどのprocessも、このコンソールのportに届けば、解決した操作主体として操作を依頼でき、人かagentかは区別されません。ただし、操作はその主体のroleで承認policyにかけられ、roleが許さない操作はbackendが403で拒みます。操作は監査に残ります。",
  "gettingStarted.operating.subject_changed":
    "起動後に、その主体の登録が変わると（tokenの更新など）、書込みは{code}で拒まれます。コンソールを再起動してください。",
  "gettingStarted.operating.where":
    "操作は{screen}画面にあり、実行の前に確認の段（影響・実行する主体・理由）があります。結果は直前の操作に残ります{chip}。",
  "gettingStarted.operating.list": "操作",
  "gettingStarted.operating.roles": "（成功するrole：{roles}）",
  "gettingStarted.operating.permit":
    "配備許可（permit）は、このコンソールで発行も失効もできません。{issue}と{revoke}（operator tokenが要ります）か、審査画面（{port}）で行います。審査画面は{serve}で開きます（既定のportは{port}で、起動したときだけ開いています）。コンソールのpermitの表示は閲覧だけです{chip}。",

  "gettingStarted.op.stop": "kill switchを立て、台帳が自分のものと示す実行中のjobを止める。factory全体に効く。",
  "gettingStarted.op.resume": "kill switchを解除する。止めたjobは、解除しても再開されない。",
  "gettingStarted.op.cancel_job": "台帳のjobを、idを指定して1件取り消す。",
  "gettingStarted.op.cancel_workflow": "pipelineのworkflowの取消を、idを指定して1件、Temporalへ依頼する。",
  "gettingStarted.op.review_decide":
    "人手レビューのitemに、保留（hold）か却下（reject）を、理由コードつきで記録する。ラベルの訂正・付与は、ここでは行えない。",

  // @generated screens:purposes begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  "gettingStarted.screen.guide": "使い方の案内",
  "gettingStarted.screen.overview": "全体の状態と予算",
  "gettingStarted.screen.cases": "6ケースと現在の候補",
  "gettingStarted.screen.models": "固定した候補の一覧",
  "gettingStarted.screen.release": "配備・permitの閲覧",
  "gettingStarted.screen.inference": "推論の件数と遅延",
  "gettingStarted.screen.monitoring": "driftとreviewの状態",
  "gettingStarted.screen.ledger": "jobと予算予約の記録",
  "gettingStarted.screen.operations": "停止・取消・review",
  "gettingStarted.screen.pipelines": "workflowのstage",
  "gettingStarted.screen.search": "Optunaの探索",
  "gettingStarted.screen.development": "実験・開発のloop",
  "gettingStarted.screen.async_jobs": "非同期・batch推論job",
  "gettingStarted.screen.quick": "quick の実行の一覧",
  "gettingStarted.screen.tracking": "MLflow の記録",
  "gettingStarted.screen.evaluations": "評価報告と受付",
  "gettingStarted.screen.data": "データ・カード・実行",
  "gettingStarted.screen.activity": "全実行の時系列",
  // @generated screens:purposes end

  "gettingStarted.map.title": "画面の地図",
  "gettingStarted.map.caption": "画面の地図：画面の一覧",
  "gettingStarted.map.col_screen": "画面",
  "gettingStarted.map.col_group": "分類",
  "gettingStarted.map.col_shows": "示すもの",
  "gettingStarted.map.desc": "{count}画面の地図。1行に2画面、ナビと同じ順：{screens}。",
  "gettingStarted.map.desc_item": "{label}（{group}：{purpose}）",
  "gettingStarted.map.desc_sep": "、",
  "gettingStarted.map.tip": "{label}（{group}）：{purpose}",
  "gettingStarted.map.link_label": "{label}（{group}）",
  "gettingStarted.map.key":
    "箱は画面です。矢印は無く、並びはナビと同じです。分類の語：guide（案内）、status（全体の状態）、read（閲覧）、operate（操作）、develop（実行の進み方）。",
  "gettingStarted.map.links": "画面を開く",

  "gettingStarted.glossary.title": "用語集",
  "gettingStarted.glossary.gap": "",
  "gettingStarted.glossary.hint": "チップの説明は、すべて用語集にあります。ここから探せます。",
  "gettingStarted.glossary.region": "用語集",
  "gettingStarted.glossary.label": "用語集を検索",
  "gettingStarted.glossary.count_empty": "用語集には{total}項目あります。名前・id・意味の一部を入れてください。",
  "gettingStarted.glossary.count_none": "「{query}」に一致する項目はありません。",
  "gettingStarted.glossary.matched_one": "{count}件に一致しました。",
  "gettingStarted.glossary.matched_other": "{count}件に一致しました。",
  "gettingStarted.glossary.limited": "先頭の{count}件を出しています。言葉を足して絞ってください。",
  "gettingStarted.glossary.said_total": "用語集は{total}項目です。",
  "gettingStarted.glossary.said_none": "一致する項目はありません。",
  "gettingStarted.glossary.said_matched_one": "{count}件に一致しました。",
  "gettingStarted.glossary.said_matched_other": "{count}件に一致しました。",
  "gettingStarted.glossary.said_limited": "先頭の{count}件を出しています。",
  "gettingStarted.glossary.more": "見方と注意",
  "gettingStarted.glossary.reading": "見方：{text}",
  "gettingStarted.glossary.caution": "注意：{text}",

  "gettingStarted.banner.aria": "初回の案内",
  "gettingStarted.banner.text":
    "初めて使うときは、{link}（できること・できないこと、3分の案内、操作のしかた）を読んでください。",
  "gettingStarted.banner.close": "閉じる",
};
