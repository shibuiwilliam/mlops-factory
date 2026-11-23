# 管理コンソール（TypeScriptのfrontendとFastAPIのbackend）

> 2026-11-20に追加（M7、[ADR-0071](../dev/adr/0071-management-console.md)）。**2026-11-22時点で実装済み**（H09・Y01–Y07）。既存のブラウザの入口（静的dashboard（O01）・review画面（:8200）・MLflow UI（:5001））は残している。実装していない範囲は末尾の「7 実装状況」に書く。
>
> **2026-11-23（M8、[ADR-0072](../dev/adr/0072-console-open-read.md)）：閲覧は認証なしにした。** `factory console serve`を起動してブラウザで開けば、トークンなしで全画面を読取り専用で見られる。書込み（停止・解除・取消・permit・review）は従来どおり、actor tokenでのログイン・CSRF・Origin・人の役割を要する。`--require-login`で閲覧にもログインを要する従来の動きに戻せる。M8の状態は§7。

## 1. 目的

開発したモデル・実行中の開発・配備された推論モデルなどを、ブラウザで見て、既存のpolicyの下で操作する。**状態の正本は台帳・証拠であり、コンソールは表示と操作の入口にすぎない。** 既存のdashboard・review画面・CLIは残す。

## 2. 構成

| 要素 | 内容 |
|---|---|
| backend | `src/mlops_factory/console/`（FastAPI）。`127.0.0.1:8300`。推論APIとは別のprocess・port。portが使用中なら他のprocessに触れず失敗 |
| frontend | `console/`（TypeScript strict・React・Vite・TanStack Query・React Router）。Vitest・ESLint・`tsc`。実ブラウザ検査はPlaywright。lockfileと版を固定 |
| API | OpenAPI文書から型付きclientを生成し、drift検査を持つ。応答はPydanticのresponse model（未知の項目を拒否） |
| 配信 | buildした静的ファイルをFastAPIが配信。外部CDN・外部font・解析なし。CSPは`default-src 'self'` |
| 更新 | 一定間隔のpolling（ETag）。WebSocketは使わない |

## 3. 画面

| 画面 | 内容 |
|---|---|
| 概要 | 状態、予算、kill switch、起動中のprocess |
| ケース | 6ケースの契約・基準・現在の候補 |
| モデル／候補 | digest・registry version・Model Card・説明の要約・推論backend |
| release／配備 | Blue/Green・A/B・permit・route世代 |
| 推論 | 件数・遅延・エラーの集計。非同期job・バッチjob |
| pipeline | workflowのstageの状態・cache hit・所要時間・RSS |
| 探索 | Optunaのstudy（trial表・目的値の推移・範囲）。「探索で選んだ値は楽観的」を常に表示 |
| 開発 | 実験loop・開発loopの進行（仮説・trial・予算・停止理由） |
| 監視・人 | drift・feedback・review queue |
| 台帳 | job・予算予約・イベント |

値には状態（測定済み／未測定とその理由／拒否）と出所を付ける。未測定を0や空で表示しない。

## 4. 認証・権限・操作

- **閲覧は認証なし（ADR-0072、M8）。** `GET`・`HEAD`の`/api/*`とUIは、セッションなしで応答する。匿名の閲覧者は読取り専用で、台帳・監査のactorとして記録されない。見える内容はログイン後と同じで、増えない。`factory console serve --require-login`で、閲覧にもセッションを要する従来のdefault denyに戻る。
- **書込みはログインを要する（ADR-0071の決定3のまま）。** 既存のactor tokenでログインし、HttpOnly・SameSite=Strictの短命なsession cookieに替える。tokenはブラウザへ保存しない（ログインのPOSTの1回だけ送る）。書込みはOrigin検査・CSRF token・人の役割を要する。CORSは許可しない。
- **actor未登録の閲覧（Y11）。** 登録ファイル（`.factory/operator/tokens/actors.json`）が無い・空でも、既定の閲覧モードで起動し、全画面を読取り専用で見せる。ログインは401 `invalid_credentials`（actorがいないので通らない）、書込みは401（匿名）。起動時に「no actor is registered: viewing only; register one with `factory permit actor-add` to sign in and operate」を出す。後から`factory permit actor-add`で登録すると、再起動なしでそのtokenのログインが通る。`--require-login`では`no_actors`（終了4）。登録ファイルが**あるのに**壊れている・権限が0600でない場合は起動を拒否する。運用中は、登録ファイルをログイン・書込みのたびに検査し、壊れた・緩くなった場合はログインと書込みを503 `registry_unavailable`で閉じる（読取りは匿名として200）。
- agentのtokenは読取り専用。自己承認は拒否される。判定は`policy.decide`が再認証する。
- 操作：kill switchの停止・解除（reason必須）、workflowの取消、permitの発行・失効、review queueの訂正・保留・承認（**実装は保留と却下だけ。ラベルの訂正・付与は従来のreview画面（:8200）**）。未ログインでは操作の部品は無効で、理由を示す。ログイン後は操作のたびにactor tokenを再入力する。既存のmoduleを呼び、判定を再実装しない。permit発行は評価報告と候補の両方のdigestを参照し、`inconclusive`では発行できない（既存のreview画面と同じ規則）。
- 全操作を、主体・役割・時刻・理由・対象のdigestとともに監査logへ残す。
- 契約・評価基準・承認policy・予算上限は、コンソールから編集できない。

## 5. 表示しないもの

生のSMS・画像・顧客履歴・評価ラベル・秘密・tokenを、API・画面・ログ・エラーのどこにも出さない。そのような項目を応答の型として持てない。画面の文字列は常にエスケープし、本文・画像を表示する部品を作らない。全エンドポイント・全画面を走査して検査する。Temporal UIは埋め込まず、loopbackのリンクだけにする。

## 6. 限界

`native`では同一OSユーザーのagentがsession・tokenのファイルを読める可能性があり、論理分離に留まる（[10-security](10-security.md)）。監査logはapplication上のappend-onlyで、外部のWORMではない。単一利用者・loopbackのみ。リモート接続・複数利用者は範囲外。Node・npm・browserは人が導入する。

登録ファイルの検査（Y11）の限界：検査は`stat`の後に別に読む作りで、検査したファイルと読むファイルが同一とは限らない。所有者（uid）と親ディレクトリの権限は見ない（`.factory/operator/tokens/`が0777なら、別のユーザーがrenameで差し込める窓がマイクロ秒の間だけある。親の緩い権限は`register_actor`が0700に直す）。正しい0600の実体へのsymlinkは通る（danglingは拒否）。いずれも変更前から同じ。画面は「actor未登録」を示さない。

閲覧を認証なしにした（M8）ことで、次が増える（ADR-0072の限界）。`127.0.0.1:8300`に接続できるlocalのどのprocess・どのユーザーも、コンソールが出す内容（集計・状態・digest。生データは含まない）を読める。別のOSユーザーがいるMacや、portをloopbackの外へ転送する構成では`--require-login`を使う。閲覧は監査に記録しない。匿名の読取りに速度制限はない。Hostの検査（DNS rebinding）とCORSなしは残るので、別のサイトのページは読めない。

## 7 実装状況（2026-11-22。M8で閲覧の認証を改めた。2026-11-23）

- M8（2026-11-23）：閲覧の認証なし（Y08・Y09・Y10）。actor未登録でも既定の閲覧で起動する（Y11。`make verify`の終了0、S1 12/12、S2 62/62）。`make verify`の結果と確認の範囲はADR-0072の「結果」節。実ブラウザ検査はheadless chromium r1254だけ。K06・T08（M8の全件回帰）の状態の正本は`tasks/K06.yaml`・`tasks/T08.yaml`（この文書は断定しない）。

- 実装済み：FastAPI backend（`factory console serve`、既定`127.0.0.1:8300`、推論APIとは別のprocess）、TypeScript frontend（`console/`、React・Vite・TanStack Query）、既存のactor tokenによるsession（HttpOnly・SameSite=Strict）、Origin検査・`X-CSRF-Token`・CORSの不許可・CSP、読取りの画面と操作（kill switchの停止・解除、jobとworkflowの取消、permitの発行・失効、review判定）、操作の監査、`factory console-check`（exit 0）、`factory console-e2e`（chromium r1254でPASS）。
- 未実装・限界：Firefox・WebKit・x86_64での確認は無い。Temporal UIは埋め込まない（設計どおり）。リモート接続・複数利用者は範囲外。npm auditの記録（`console/AUDIT.md`）は2026-11-20のもの（再作成は人が`make console-audit`で行う）。Y05の実行中の表示は台帳の記録に基づき、TemporalへgRPCで問い合わせていない。
