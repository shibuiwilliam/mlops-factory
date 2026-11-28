# 管理コンソール（TypeScriptのfrontendとFastAPIのbackend）

> 2026-11-20に追加（M7、[ADR-0071](../dev/adr/0071-management-console.md)）。**2026-11-22時点で実装済み**（H09・Y01–Y07）。既存のブラウザの入口（静的dashboard（O01）・review画面（:8200）・MLflow UI（:5001））は残している。
>
> **2026-11-23（M8、[ADR-0072](../dev/adr/0072-console-open-read.md)）：閲覧は認証なしにした。**
>
> **2026-11-23（M9、[ADR-0073](../dev/adr/0073-console-usability.md)）：ログインを廃止した。** コンソールはtokenを受け取らない。閲覧も操作も認証なしで、操作は起動時に解決した**操作の主体**（人の役割を持つactor）の役割で行う。permitの発行・失効はコンソールから外し、閲覧だけにした。M9では、Getting Started・Project／Modelの選択・説明チップ・図・詳細画面と相互リンク・明るい配色・日時と数値の表示を加えた。M9の状態は§7。
>
> **この文書は、ログインの無い形を正とする。** 認証を前提とする以前の記述は、ADR-0071・ADR-0072の注記で改められている。

## 1. 目的

開発したモデル・実行中の開発・配備された推論モデルなどを、ブラウザで見て、既存のpolicyの下で操作する。**状態の正本は台帳・証拠であり、コンソールは表示と操作の入口にすぎない。** 既存のdashboard・review画面・CLIは残す。

## 2. 構成

| 要素 | 内容 |
|---|---|
| backend | `src/mlops_factory/console/`（FastAPI）。`127.0.0.1:8300`。推論APIとは別のprocess・port。portが使用中なら他のprocessに触れず失敗。起動は`factory console serve [--host] [--port] [--as <actor-id>]` |
| frontend | `console/`（TypeScript strict・React・Vite・TanStack Query・React Router）。Vitest・ESLint・`tsc`。実ブラウザ検査はPlaywright。lockfileと版を固定。**実行時の依存を足さない**（図は手書きのSVG、`console/src/charts/`） |
| API | OpenAPI文書から型付きclientを生成し、drift検査を持つ。応答はPydanticのresponse model（未知の項目を拒否）。読取りのAPIは`project`・`model`の問い合わせを受けられる（§3） |
| 配信 | buildした静的ファイルをFastAPIが配信。外部CDN・外部font・解析なし。CSPは`default-src 'self'` |
| 更新 | 一定間隔のpolling（ETag）。WebSocketは使わない |

## 3. 画面

| 画面（ナビの順） | 内容 |
|---|---|
| Getting Started（`/getting-started`） | 使い方の案内。できること・できないこと、3分の案内、画面の地図、Project・説明チップ・数値と日時の読み方、操作のしかた（役割と、permitの扱い）、用語集への入口。初回だけ案内の帯を出す |
| 概要（`/`） | 状態、予算、kill switch、起動中のprocess。kill switchは工場全体の1つの印であり、Projectでは絞らない |
| ケース（`/cases`、`/cases/:case`） | 6ケースの契約・基準・現在の候補。ケースの詳細は、pipelineの段階と候補への移動 |
| モデル／候補（`/models`、`/models/:digest`） | 固定した候補の一覧と詳細。digest・registry version・Model Card・説明の要約・推論backend。詳細は系統図（候補・permit・release。data・split・評価は読取りモデルに無いので描かない）と、dev指標を描かないことの明示 |
| release／配備（`/release`、`/releases/:release`） | Blue/Green・A/B・permit・route世代。Blue/Greenの図。A/Bの割合は記録に無いので描かず、「記録なし」と示す |
| 推論（`/inference`） | 件数・遅延・エラーの集計（遅延の棒。正常応答の件数を併記） |
| 監視・人（`/monitoring`） | drift・feedback・review queue（件数と状態だけ。入力・ラベルは出ない）。drift信号の棒は件数を示す |
| 台帳（`/ledger`） | job・予算予約・イベント。予算のメーター |
| 操作（`/operations`） | kill switchの停止・解除、jobの取消、workflowの取消、review判定。permitの一覧は閲覧のみ（§4） |
| pipeline（`/pipelines`、`/pipelines/:workflow`） | workflowのstageの状態・cache hit・所要時間・RSS。段階の流れの図 |
| 探索（`/search`、`/experiments/:request`） | Optunaのstudy（trial表・目的値の推移・範囲）、実験loopの状態。「探索で選んだ値は楽観的」を常に表示。試行の推移の図（2点未満なら推移と言わない） |
| 開発（`/development`） | 実験loop・開発loopの進行（仮説・trial・予算・停止理由）。試行数と修正数の棒 |
| 非同期job（`/async-jobs`、`/jobs/:job`） | 非同期・バッチ推論のjob。状態の棒 |
| permit（`/permits/:permit`） | 閲覧だけ。発行と失効はCLI（`factory permit issue`・`revoke`）と:8200の審査画面で行う |

**共通の約束（M9）：**

- **値の状態**：値には状態（測定済み／未測定とその理由／拒否）と出所を付ける。未測定を0や空で表示しない。
- **Project（ケース）とModel**：画面の上部で、Projectを6ケースから（先頭は「All projects」）、Modelをそのケースの比較モデルから選ぶ。選択は**URLの問い合わせ**（`?project=anomaly&model=iforest`）だけに持ち、サーバーにもブラウザにも保存しない（ブラウザへの保存は、初回の案内の帯の既読だけ）。backendは、閉じた語彙（ケース名と、そのケースのモデル名）以外を422で拒否する。応答の`scope`が、絞れた範囲（`project`・`model`）か、全体（`global`）かを示す。**絞れないもの（kill switch、全体の予算など）は絞らず、「全体の情報（Projectで絞られません）」と画面に示す。** Projectは台帳の新しい実体ではなく、ケースの絞り込みである（ADR-0073 決定2）。
- **説明チップ（ⓘ）**：見出し・列・項目名・状態・指標・操作に、説明を開くボタンを付ける。説明は用語集（`console/src/glossary/entries/*.json`）に1か所で持ち、意味・見方・注意と設計文書の節を書く。説明は記述であり、判断（因果・合否・配備可否）の根拠にしない。操作のチップは、何が起きるか・誰が実行できるか・元に戻せるか・何が監査に残るかを書く。キーボードで開閉でき、hoverだけに依存しない。
- **図**：手書きのインラインSVG（`console/src/charts/`）。棒の比較（信頼区間のひげつき）、試行の推移、メーター、段階の流れ、系統図、Blue/Greenの図、状態の時系列。色だけに頼らず、`<title>`・`<desc>`を持ち、同じ値の表へ切り替えられる。**測っていない値を0として描かない。** APIが持つ値だけを使い、系列の無い画面は「描かない」と示す（推移を作らない）。
- **数値**：小数部が4桁以上の数は、小数第3位で四捨五入する（10進の文字列で丸める。末尾の0は削る）。丸めると0になる0でない値は`<0.001`と示す。整数・ID・digest・版・件数は変えない。正確な値はtitleとdata属性に残す。表示だけを変え、保存・比較・閾値の判定は元の値のまま。
- **日時**：`yyyy-mm-dd hh:mm:ss (timezone)`（例：`2026-11-23 16:02:04 (JST)`）。timezoneはブラウザの時間帯で、略称が得られなければ`UTC+09:00`、UTCは`UTC`。日付だけの値は時刻を作らない。解釈できない値は「invalid date」と元の文字列を示す。経過時間・期間（秒）は日時として扱わない。
- **明るい配色**：ライトのみ（`color-scheme: light`）。OSのダーク設定でも黒背景にしない。色は`:root`のtokenに集める。
- **リンク**：ID・digest・ケース名・モデル名・request・workflow・permit・jobは、対応する詳細画面への型つきのリンク（`ResourceLink`）にする。詳細画面はパンくずで上位へ戻れる。移動先が無い・読めないものは、リンクにせず理由を示す。リンクは`?project=`を保つ。

## 4. 認証・権限・操作

- **ログインは無い（ADR-0073 決定1）。** actor tokenのログイン画面、`POST`・`DELETE /api/session`、session cookie、`--require-login`、`/api/me`の認証の項目は無い。コンソールはtokenを受け取らず、ブラウザに保存しない。
- **閲覧は認証なし（ADR-0072、M8）。** `GET`・`HEAD`の`/api/*`とUIは、応答する。匿名の閲覧者は読取り専用で、台帳・監査のactorとして記録されない。閲覧は監査に残さない。
- **操作の主体は起動時に1つ解決する（ADR-0073 決定3）。** `factory console serve --as <actor-id>`で、登録済みの**人の役割**のactor（agent・serviceは拒否して起動しない）を指定できる。省略時は、登録済みの人のactorがちょうど1人ならそれを使う（`auto_selected`。起動時に表示する）。解決できない場合（0人・複数・agent／serviceだけ）は**閲覧のみで起動し**、操作は403 `no_operating_subject`で理由と対処（`factory permit actor-add`、`--as`）を返す。
- **操作**（決定5。すべて認証なし、主体の役割で判定）：
  - `stop`（kill switchの停止）・`resume`（解除）：reasonが必須。役割は`model_operator`・`factory_admin`（policyの`stop`）。
  - `cancel_job`（jobの取消）・`cancel_workflow`（workflowの取消）：役割は`model_operator`・`factory_admin`（policyの`cancel_job`の人の役割）。
  - `review_decide`（review項目の保留・却下）：役割は`reviewer`。ラベルの訂正・付与は、従来のreview画面（:8200）で行う。
  - 判定は`policy.decide`が行う（役割の表`contracts/policy/operations.yaml`は変えない）。コンソールは判定を再実装しない。一人のactorは1つの役割しか持たないので、同じ主体で全部の操作はできない。
- **書込みの防御（残すもの）**：Host検査（DNS rebinding。loopbackの名前と束縛したportだけ）、Originの検査（書込みは同じOriginだけ）、`Sec-Fetch-Site`の検査、CSRF（起動ごとに乱数を作り、cookieとヘッダの二重送信で確かめる）、CORSの不許可、CSP、loopbackだけへのbind、本体16 KiBの上限、閉じた要求モデル、request idによる冪等性、対象ごとのlock、拒否された書込みの監査行の上限（一定時間あたり。超えた分は数だけを記録する）、監査の意図行（**書けなければ実行しない。ただし`stop`は監査が書けなくても実行する（fail-open））**、毎回の書込みで主体を登録から読み直して、起動時の値（登録の表のhash・role）と比べる。違えば`subject_changed`で拒否する。登録が起動時の状態に戻れば、書込みは再び通る（`ConsoleRuntime.operating()`）。CSRFの値は認証ではない（§6）。
- **監査**：操作は、`actor=<id>`・役割・時刻・理由・対象のdigestとともに、承認の監査の連鎖に1行ずつ残す（`via=console_open`）。意図の行と結果の行の両方を残す。検査は`factory permit verify`。
- **permitはコンソールに置かない（ADR-0073 決定4）。** 配備許可の発行・失効は、`factory permit issue`・`factory permit revoke`（CLI）と、`factory permit serve`の審査画面（`127.0.0.1:8200`）だけが行い、それぞれの認証を保つ。コンソールのpermitの画面は閲覧だけである（permitの`preview`・`issue`・`revoke`のAPIは無い）。
- **agentとserviceの役割は、主体になれない。** 起動の`--as`で指定すると起動を拒否し、登録の解決でも選ばれない。ただし、agentの`curl`を含む任意のローカルプロセスは、解決済みの主体として操作できる（§6）。主体を直接渡した場合の`read_only_role`の403は防御の検査で、起動時の解決では起きない。Claude Codeのhook（`harness/hooks.py`の`console_write_attempt`）は、agentによるコンソールの書込みAPIへの直接のPOSTを補助的に拒む。**補助であり、保証ではない**（§6）。
- 契約・評価基準・承認policy・予算上限は、コンソールから編集できない。評価の実行（acceptance）と配備も、コンソールは行わない。

## 5. 表示しないもの

生のSMS・画像・顧客履歴・評価ラベル・秘密・tokenを、API・画面・ログ・エラーのどこにも出さない。そのような項目を応答の型として持てない。画面の文字列は常にエスケープし、本文・画像を表示する部品を作らない。全エンドポイント・全画面を走査して検査する。Temporal UIは埋め込まず、loopbackのリンクだけにする。

## 6. 限界

**認証なしの操作が、この文書の最大の限界である（ADR-0073 決定の記録 D-3）。** `127.0.0.1:8300`に届くどのプロセスも、解決された主体として、kill switchの停止・解除、jobとworkflowの取消、reviewの保留・却下を実行できる。同じMac上のプロセスは、人かagentかをHTTPだけでは区別できない。**agentが`curl`で自己承認することを、技術的には防げない。**ここでいう自己承認は、コンソールが受け付ける操作（停止・解除・取消・reviewの保留・却下）を、agentが人の名前で実行することである。policyは人の役割を要求するが、コンソールは呼び出し元を認証しない。コンソールには、承認にあたる操作（permitの承認、評価の実行、昇格）は無い。 防御は、hookと、監査の事後の検知に限られる。hookは`bash -c`などで迂回でき、誤検知もある。CSRFの値は、同じMacのどのプロセスも`GET /api/csrf`で取得できるので、ブラウザを使わせる攻撃（CSRF）には効くが、同じMacのプロセスには効かない。permitの発行・失効はこの範囲に含めず、コンソールから外した。

- 解決される主体は、登録ファイル（`.factory/operator/tokens/actors.json`、0600）から決まる。同じユーザーのプロセスは、このファイルを編集できる。自動で選ばれた主体は、起動時に表示し（`auto_selected`）、`--as`で固定できる。
- 共有のMacや、portをloopbackの外へ転送する構成は、認証の無い操作を外へ開くことになる。ログインへ戻す手段（`--require-login`）は廃止した。コンソールはloopbackだけに束縛し、転送は禁止する。起動時に検査できるのは束縛だけで、転送するかどうかは利用者の責任である。
- `native`では同一OSユーザーのagentが、登録ファイルや監査の記録を読める（[10-security](10-security.md)）。監査logはapplication上のappend-onlyで、外部のWORMではない。
- 単一利用者・loopbackのみ。リモート接続・複数利用者は範囲外（ADR-0001）。Node・npm・browserは人が導入する。
- 閲覧は監査に記録しない。匿名の読取りに速度制限はない。HostとCORSの検査は残るので、別のサイトのページは読めない。
- 説明（用語集）の日本語は、設計文書との照合を行ったが、人の確認が要る。画面の言語切替はM10（[ADR-0074](../dev/adr/0074-claude-code-first-and-console-i18n.md)）で足した（実装の状況はtasks/Y24〜Y30が正本）。切替の後も、台帳・APIの値と識別子、backendのエラーの`message`は訳さない。
- 登録ファイルの検査（Y11）の限界：検査は`stat`の後に別に読む作りで、検査したファイルと読むファイルが同一とは限らない。所有者（uid）と親ディレクトリの権限は見ない（`.factory/operator/tokens/`が0777なら、別のユーザーがrenameで差し込める窓がマイクロ秒の間だけある。親の緩い権限は`register_actor`が0700に直す）。正しい0600の実体へのsymlinkは通る（danglingは拒否）。

## 7 実装状況（2026-11-26）

実装の状況の正本は`tasks/<ID>.yaml`（status）と`tasks/evidence/<ID>.json`である。この節は、その範囲だけを述べる。

- **M7・M8（前提）**：H09・Y01–Y11がdone。M8の閲覧の認証なし（ADR-0072）。M7の全件回帰（T07）は2026-11-23に通過（`tasks/T07.yaml`）。
- **M9（ADR-0073）**：H11・Y12〜Y20・Y22・Y23がdone（Y17・Y18・Y19を含む。Y21は取り下げ）。
  - Y12：数値と日時の表示、ライトのテーマ。Y13：用語集と説明チップ。Y14・Y15：Project／Modelの絞り込み（backendとfrontend）。Y16：図の部品（手書きSVG）。Y17：図を画面へ適用（Candidate詳細のdev指標の棒は描いていない。「描いていない」と示し、探索へ案内する）。Y18：詳細画面と相互リンク。Y19：Getting Started。Y20・Y22：ログインの廃止と認証なしの操作（backendとfrontend）。
  - Y23（実ブラウザ検査・security検査）はdone（上の実ブラウザの項）。T09（M9の全件回帰）とK07（この文書と利用者の文書）の状態の正本は`tasks/T09.yaml`・`tasks/K07.yaml`で、この節は2つの状態を断定しない。
  - **Y22の再検証**：Y22は`factory task sweep`で再検証された（2026-11-26T15:07〜15:11Z）。Y23の審査で`console/src/views/Operations.tsx`の読取り専用時の文言を直した後にY22を再検証したことは、証拠（Y22とY23のcode digestが異なる）からは確認できない（ADR-0064）。
  - **実装しなかったもの**：permitの発行・失効（コンソールには置かない。CLIと:8200）、評価の実行（acceptance）と配備、ラベルの訂正・付与（:8200）、画面の言語切替（M9時点。M10で足した）、ログインへ戻す手段（`--require-login`は廃止）、候補のdev指標の図（記録に値が無い）、A/Bの割合の図（記録に無い）、Temporal UIの埋め込み。
- **未確認・限界**：Firefox・WebKit、x86_64、Intel Mac、loopback以外からの接続は確認していない。実ブラウザでの検査はY23で行い、通った（chromium r1254、`console-e2e`の26検査。Project選択の操作、リンク遷移、Getting Started、認証なしの操作を含む）。fixtureに系列が無い図（Release、監視・人、非同期job、releaseの詳細）は「データが無い」の表示だけを確かめ、描画は確かめていない。Temporal UIは埋め込まない（設計どおり）。リモート接続・複数利用者は範囲外。npm auditの記録（`console/AUDIT.md`）は2026-11-20のもの（再作成は人が`make console-audit`で行う）。Y05の実行中の表示は台帳の記録に基づき、TemporalへgRPCで問い合わせていない。
