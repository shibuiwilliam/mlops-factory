# ADR-0071: 管理コンソール（TypeScript）とそのbackend（FastAPI）

- 状態：実装済み（一部）（2026-11-22）。H09・Y01–Y07はdone。**T07（全件回帰）は2026-11-23に通過した（終了コード0、1036秒）。状態の正本は`tasks/T07.yaml`、結果は`tasks/evidence/T07.json`**。実ブラウザ検査は、人が取得したchromiumで実行した（headless）。**閲覧の認証は2026-11-23に[ADR-0072](0072-console-open-read.md)で改めた**（決定3の注記）。**書込みのログインは2026-11-23に[ADR-0073](0073-console-usability.md)で廃止した**（決定1・2。実装は2026-11-24）
- 関連：[ADR-0067](0067-m7-plan.md)、ADR-0005（操作policy）、ADR-0054（人手レビュー）、ADR-0057（dashboard）、[10-security](../../design/10-security.md)、[14-threat-model](../../design/14-threat-model.md)
- 仕様：[17-management-console](../../design/17-management-console.md)

> **注記（2026-11-23、[ADR-0073](0073-console-usability.md)で改めた）：** この文書の決定3（書込みはactor tokenでのログイン、session cookie）は、ADR-0073 決定1・2で**廃止された**。結果節の「操作のたびにactor tokenを確認画面で再入力する」も同じく廃止された。ログインは無く、書込みは認証なしで、起動時に解決した主体の役割で行う（実装は2026-11-24、Y20・Y22）。決定5の「permit発行」の操作は、コンソールから外した（ADR-0073 決定4。発行はCLIと:8200で行う）。本文は2026-11-22時点の決定の記録として残す。

## 背景

現在、ブラウザで見られるものは、(1)読取り専用の静的dashboard（O01、`factory dashboard build`）、(2)ローカルのreview画面（:8200。ラベル訂正・保留・permit発行）、(3)MLflowのUI（:5001）、の3つに分かれている。開発したモデル・実行中の開発・配備されたモデル・推論・監視・台帳を、1か所で見て操作する入口が無い。依頼は、これをWebブラウザのコンソールとして、TypeScriptで実装し、backendをFastAPIで実装すること。

## 決定

1. **構成。** backendは`src/mlops_factory/console/`（FastAPI、既定`127.0.0.1:8300`）、frontendは`console/`（TypeScript）。推論API（:8000・:8101・:8102）とは**別のprocess・port**（07-serving「運用APIは推論APIから分離」）。portが使用中なら他のprocessに触れず失敗する。
2. **frontendの技術。** TypeScript（strict）・React・Vite・TanStack Query・React Router。検査はVitest・ESLint・`tsc`、実ブラウザ検査はPlaywright。版はZ01で確認してから、`package-lock.json`で固定する。OpenAPIから**型付きclientを生成**し（`openapi-typescript`等）、生成物のdrift検査を持つ。buildした静的ファイルはFastAPIが配信する（外部CDN・外部font・解析なし）。
3. **認証と権限。** 書込みは、既存のactor token（`approval/tokens.py`、役割つき）でログインして行う（閲覧の扱いは下の注記）。tokenはブラウザへ保存せず、ログインの時に一度だけ送り、HttpOnly・SameSite=Strictの短命なsession cookieに替える。書込みはOrigin検査とCSRF tokenを要し、CORSは許可しない。CSPは`default-src 'self'`。agentのtokenは**読取り専用**で、自己承認できない。loopbackは認証の代替ではない。
   - **注記（2026-11-23）：閲覧の認証は[ADR-0072](0072-console-open-read.md)で改めた。** 閲覧（`GET`・`HEAD`の`/api/*`とUI）は認証なしが既定で、`--require-login`で従来のdefault denyに戻せる。書込みは、この決定3の規則のまま（actor tokenでのログイン、CSRF、Origin、人の役割）。上の本文は2026-11-22時点の決定の記録として残す。
   - **注記（2026-11-23、[ADR-0073](0073-console-usability.md) 決定1・2）：書込みのログインは廃止された。** `--require-login`も廃止された。上の「actor tokenでのログイン」「session cookie」は現在は使われない。CSRF・Origin・Host・人の役割の検査は残る。
4. **読取りが中心。** 表示するもの：モデル・候補・registry version・Model Card・説明の要約、release（Blue/Green・A/B・permit）、推論の集計（件数・遅延・エラー）、drift・feedback・review queue、台帳のjob・予算・kill switch、pipelineのworkflow（stageの状態・cache hit・所要時間・RSS）、Optunaのstudy、実験loop・開発loopの進行、非同期job・バッチjob。dashboard（O01）のread modelを**再利用**し、集計の実装を二重にしない。値には状態（測定済み／未測定とその理由／拒否）と出所を付ける。
5. **操作は既存のmoduleを呼ぶ。** kill switchの停止・解除（reason必須）、workflowの取消、permitの発行・失効、review queueの訂正・保留・承認（**2026-11-22時点の実装は、reviewの保留と却下だけ。ラベルの訂正・付与は従来のreview画面（:8200）**）。判定は`policy.decide`が再認証し、コンソールは判定を再実装しない。全操作を、主体・役割・時刻・理由・対象のdigestとともに監査logへ残す。permit発行は既存のreview画面（:8200）と同じ規則（評価報告と候補の両方のdigestを参照、`inconclusive`では発行できない）で、**新しい承認経路ではなく、同じ経路の別の入口**である。
6. **生データを表示しない。** 生のSMS・画像・顧客履歴・評価ラベル・秘密・tokenを、API・画面・ログ・エラーのどこにも出さない。応答はPydanticのresponse model（未知の項目を拒否）だけで、そのような項目を**型として持てない**。画面の文字列は常にエスケープし、本文・画像を表示する部品を作らない。全エンドポイント・全画面を走査する検査を持つ（Y02-S2・Y07-S2）。
7. **更新はpolling。** 一定間隔（ETag付き）。WebSocketは使わない。実行の詳細な履歴はTemporal UI（loopback）へのリンクで見せ、埋込みはしない。
8. **既存の入口は残す。** dashboard・review画面・`factory`のCLIは残し、M5の証拠・手順書を壊さない。コンソールは同じ元データと同じmoduleを使う別の入口である。
9. **道具の導入。** Node・npmは人が導入する。取得は`setup`に限り、`npm ci --ignore-scripts`、lockfile、版固定、`npm audit`の記録で供給網の危険を抑える。`make check`はNodeを要求せず、`factory console-check`（tsc・eslint・vitest・build）と`factory console-e2e`を別に持つ。Nodeが無い環境で`console-check`を実行したら、理由つきのnonzeroで失敗する（スキップを成功にしない）。

## 却下した案

| 案 | 却下の理由 |
|---|---|
| 既存の静的dashboardを拡張 | 読取り専用の静的HTMLで、操作・認証・状態の更新・型付きclientを持てない |
| Pythonだけで画面を作る（テンプレート・HTMX） | 依頼がTypeScriptの実装 |
| tokenをlocalStorageへ保存 | XSS時に盗まれる。HttpOnlyのsessionを使う |
| 推論APIと同じprocessに載せる | 推論の遅延・可用性と管理操作が干渉する。07-servingで分離済み |
| Temporal UIを埋め込む | 認証・CSP・生のpayload表示の制御が及ばない。リンクだけにする |
| WebSocket | polling（ETag）で足りる。接続の管理と認証の複雑さを増やさない |
| コンソールから契約・評価基準を編集 | 評価基準・承認policy・予算上限は、候補の合格のために変えない（CLAUDE.md §2）。新しい版と独立した受入検査の作業 |

## 影響

- **分類**：`console/**`は共有（製品）。H09で`materials.yaml`と境界検査に規則を足す。snapshotは`node_modules`・`dist`を理由つきで除外する。
- **道具**：Node・npm・browserが加わる。実ブラウザ検査が重すぎる場合は、代替（jsdom）にして限界を明記する。実ブラウザで確認したと書かない。
- **資源**：consoleのRSSを実測する（Q05）。
- **文書**：利用者向けの手順書（`docs/user/guides/console.md`）とrunbook。確認状況（◎○△）は、実際に実行した範囲だけ書く。

## 限界

`native`では同一OSユーザーのagentがsession・tokenのファイルを読める可能性があり、論理分離に留まる（10-security）。監査logはapplication上のappend-onlyで、外部のWORMではない。単一利用者・loopbackのみで、リモート接続・複数利用者は範囲外。

## 結果（2026-11-22）

> **注記（ADR-0073、2026-11-24）：** この節の「認証」「操作のたびのtoken再入力」「`--require-login`」に関する記述は、ADR-0073で廃止された。記録としてそのまま残す。現在の状態は[ADR-0073の結果](0073-console-usability.md)にある。

### task の状態

| task | 状態 | 主な出所 |
|---|---|---|
| H09（M7の土台） | done | `tasks/evidence/H09.json` |
| Y01（backendの基盤・認証・Origin/CSRF） | done | `tasks/evidence/Y01.json` |
| Y02（読取りAPI） | done | `tasks/evidence/Y02.json` |
| Y03（frontendの基盤・型付きclient・配信） | done | `tasks/evidence/Y03.json`（`factory console-check` exit 0） |
| Y04（画面：モデル・release・推論・監視・台帳） | done | `tasks/evidence/Y04.json`（`console-check` exit 0） |
| Y05（画面：pipeline・探索・非同期job） | done | `tasks/evidence/Y05.json`（`console-check` exit 0） |
| Y06（操作と監査） | done | `tasks/evidence/Y06.json`（`console-check` exit 0） |
| Y07（実ブラウザ検査・security検査・手順書） | done | `tasks/evidence/Y07.json`（`console-check` exit 0、`console-e2e` exit 0） |

### 実装した範囲

- `factory console serve`（既定`127.0.0.1:8300`。loopbackの値だけを受ける）。推論APIとは別のprocess・port。
- 認証：既存のactor token（`approval/tokens.py`）でログインし、HttpOnly・SameSite=Strictのsession cookieに替える。tokenはブラウザに保存しない。役割はregistryから読み、クライアントは主張できない。
- 書込みは、Origin検査とCSRF token（`X-CSRF-Token`）を要する。CORSは許可しない。CSP（`default-src 'self'`）。
- 操作のたびに、actor tokenを確認画面で再入力する（ログインした本人のtokenだけが通る）。
- agentとserviceの役割は読取り専用（`read_only_role`で403）。
- 操作（`/api/operations/...`）：kill switchの停止・解除、jobの取消、workflowの取消、permitのpreview・発行・失効、review queueの保留・却下。いずれも既存のmoduleを呼ぶ。
- 画面：概要、ケース、モデル／候補、release／配備、推論、pipeline、探索、開発（実験・開発loop）、監視・人、台帳。
- 監査：操作はactor・役割・時刻・理由・対象のdigestとともにhash連鎖の監査logへ残す（Y06の検査）。
- Temporal UIへは埋め込まずリンクだけ（設計どおり）。

### 測定した値

| 項目 | 値 | 出所 |
|---|---|---|
| console-check | exit 0（tsc・eslint・vitest・build・API drift・static検査。networkを使わない） | `tasks/evidence/Y03〜Y07.json`の記録 |
| console-e2e | PASS。chromium r1254（Playwright 1.65.0、Node 22.14.0）で、flow・agent・attack・scanの各specが通った | Y07の`console-e2e`のlog |
| security検査 | Y07 S1 21/21、S2 25/25。X30（不正token・CSRF・Origin・script）も拒否・エスケープを確認 | `tasks/evidence/Y07.json`、[m7-measurements](../report/m7-measurements.md) X30 |
| consoleのRSS（Q05） | idle 111.7 MiB、peak 236.1 MiB（120回の読取り） | [m7-measurements](../report/m7-measurements.md) 2 |
| npm audit（2026-11-20） | 0件（286 packages、AUDIT.md） | `console/AUDIT.md` |

### 計画との違い・限界

- 実ブラウザ検査は、headlessのchromium（r1254）だけ。Firefox・WebKitでは確認していない。x86_64のMacでは未確認。
- browserは人が`npx playwright install chromium`で取得した（ネットワーク使用）。`console-e2e`は取得しない。取得していない場合は理由つきで終了17（`browser_missing`）。スキップしない。
- `console/AUDIT.md`は2026-11-20の記録（286 packages）。現在の`package-lock.json`の`packages`欄は290件（ルートを含む）。記録の再作成（`make console-audit`）はネットワークを使う人の作業で、M7では行っていない。
- 単一利用者・loopbackのみ。リモート接続・複数利用者は範囲外。
- `native`の同一UIDでは、session・tokenのファイルを同じユーザーのagentが読める可能性があり、論理分離にとどまる（10-security）。監査logは外部のWORMではない。
- Y05の「実行中」は台帳の記録に基づく（liveness未確認）。TemporalはgRPCで読んでいない。

## 履歴

- 2026-11-20：提案。
- 2026-11-22：結果を記録（K05）。H09・Y01–Y07はdone、当時T07は未実施（2026-11-23に通過）。
- 2026-11-23：決定3の閲覧の認証を[ADR-0072](0072-console-open-read.md)で改めた（書込みは従来どおり）。
- 2026-11-23：決定3の書込みのログインを[ADR-0073](0073-console-usability.md)で廃止した（決定1・2）。実装は2026-11-24（Y20・Y22）。
