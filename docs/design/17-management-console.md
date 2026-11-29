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
| モデル／候補（`/models`、`/models/:digest`） | 固定した候補の一覧と詳細。digest・registry version・Model Card・説明の要約・推論backend。詳細は系統図（候補・permit・release。data・split・評価は読取りモデルに無いので描かない）、候補が名指しする追跡のrunに記録されたdev指標の表（§8.3。楽観的。図は描かないことを明示） |
| release／配備（`/release`、`/releases/:release`） | Blue/Green・A/B・permit・route世代。Blue/Greenの図。A/Bの割合は記録に無いので描かず、「記録なし」と示す |
| 推論（`/inference`） | 件数・遅延・エラーの集計（遅延の棒。正常応答の件数を併記） |
| 監視・人（`/monitoring`） | drift・feedback・review queue（件数と状態だけ。入力・ラベルは出ない）。drift信号の棒は件数を示す |
| 台帳（`/ledger`） | job・予算予約・イベント。予算のメーター |
| 操作（`/operations`） | kill switchの停止・解除、jobの取消、workflowの取消、review判定。permitの一覧は閲覧のみ（§4） |
| pipeline（`/pipelines`、`/pipelines/:workflow`） | workflowのstageの状態・cache hit・所要時間・RSS。段階の流れの図 |
| 探索（`/search`、`/experiments/:request`） | Optunaのstudy（trial表・目的値の推移・範囲）、実験loopの状態。「探索で選んだ値は楽観的」を常に表示。試行の推移の図（2点未満なら推移と言わない） |
| 開発（`/development`、`/development/:loop`） | 実験loop・開発loopの進行（仮説・trial・予算・停止理由）。試行数と修正数の棒。実験loopの詳細は、提案ごとの結果と停止理由・探索の試行（§8.4。仮説の文は表示せず marker と長さだけ） |
| 非同期job（`/async-jobs`、`/jobs/:job`） | 非同期・バッチ推論のjob。状態の棒 |
| Quick（`/quick`、`/quick/:run`） | quick modeling（`factory quick run`）の実行の一覧と詳細（§8.1）。読み取りだけで、実行は始めない。dev onlyの注記、判定は4語、実行のコマンドは文字列で示すだけ。図は描かない（理由を画面に示す） |
| Tracking（`/tracking`、`/tracking/:experiment`、`/tracking/runs/:run`） | MLflowの実験・run・Model Registryの読み取り（§8.2）。専用のSQLiteを読み取り専用で開き、知っている名前と値だけを出す。登録・昇格・削除の操作は無い。図は描かない（理由を画面に示し、指標の記録点は表にする） |
| Evaluations（`/evaluations`、`/evaluations/:report`） | 評価器の報告の保管場所にある評価報告と、受入評価の受付の行の閲覧（§8.3）。台帳が裏づけない報告には警告を出す。受入の実行もpermitの操作も無い。図は描かない（理由を画面に示す） |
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

## 8 M12：追加する画面（仕様。2026-11-29）

> **この節は仕様であり、実装済みの状態を主張しない。** 2026-11-29に、[ADR-0077](../dev/adr/0077-console-visibility.md)（提案・実装前）と[m12.md](../dev/plan/m12.md)に基づいて書いた。実装の状況の正本は`tasks/<ID>.yaml`（Y31〜Y38、H15、K14、T12）と`tasks/evidence/<ID>.json`であり、この節は状態を断定しない。§3の表への追加は、K14で行う。

### 8.0 共通の約束

- **読み取りだけ。** 画面は、開始・停止・取消・発行・失効・受入の実行の操作を持たない。操作は既存の画面（§4）に限る。学習・探索・quick・batch の開始は、コンソールに置かない（ADR-0077 決定1）。画面には、CLI で実行するためのコマンドの文字列を表示できるが、実行はしない。
- **認証とログイン。** ログインは無い。閲覧は認証なしで、§4 の限界（ADR-0073 D-3）は変わらない。
- **Project。** quick の run と MLflow の experiment は、6ケースに属さない。一覧は `scope` が global、詳細は by_id とする。Project の絞り込みは、6ケースの候補・モデル（§3）に対してだけ行う。
- **表示の規則。** 数値は小数第3位に丸める（`<0.001`。正確な値は title・data-raw）。日時は `yyyy-mm-dd hh:mm:ss (tz)`。dev の値と探索の値は「楽観的」と表示する。測っていない値を 0・空で描かない（「未測定」と理由を示す）。
- **言葉の制限。** 「合格」「不合格」「配備可」「因果」の語を、quick・評価の画面で使わない。quick の判定は次の4語とする：`better`・`worse`・`no_detectable_difference`・`inconclusive`（ADR-0076 決定5）。評価報告の判定は、報告に記録された評価器の語彙の語（§8.3）をそのまま示す。
- **安全。** 生のデータ（SMS・画像・顧客履歴・評価ラベル・特徴量の値・カテゴリ名・ID の値・行）を、API・画面・process の出力のどこにも出さない（§5）。列名・クラス名は、vocabulary の形に合うものだけを出し、合わないものは `text-sha256` の marker にする。

### 8.1 Quick（`/quick`、`/quick/:run`）

**目的**：quick modeling（ADR-0076。`factory quick run`）で行った実行を、一覧と詳細で確認する。

**経路**：
- `/quick`：run の一覧。
- `/quick/:run`：run の詳細（run id は `{YYYYMMDD}-{UUID}` の形だけを受ける）。

**表示する（一覧）**：run id・state（`running`・`succeeded`・`failed`・`stopped`）・課題（task）・主指標・test の値・dummy と linear への判定（4語のどれか）・作成時刻。

**表示する（詳細）**：
- 10手順の状態（`intake`・`profile`・`split`・`screen`・`features`・`baseline`・`tune`・`final`・`record`・`report`）。
- 分割と探索の件数（train・valid・test の行数は件数だけ。探索の trial 数）。
- ベースラインとの比較（調整済みの最良の設定と、調整しない `linear` の差）。比較の差は調整の差を含むことを併記する。
- 判定（4語）と区間（方法の名前：paired・cluster・block。分割に対応する）。
- 警告（例：`family_skipped_budget`・`booster_unavailable`。理由コードだけ）。
- 特徴量の重要度（元の列ごと。「探索の段階のモデル（train だけ）の重要度」と明記する）。
- モデルの族と digest。
- レポートの場所（path）。
- MLflow の実験名（`quick/<run id>`）と、その実験の画面（`/tracking/:experiment`。§8.2）へのリンク。experiment id は Tracking の reader が MLflow の store から名前で引く。引けないときはリンクを作らず、状態（その名前の実験が無い・store が無い・拒否した・読めない）を示す。
- 台帳の監査イベント（`quick_run`。`started`・`step_done`・`finished`・`failed`・`stopped`。detail は digest・件数・指標・理由コードだけ）。
- 実行のコマンド（`factory quick run`・`--resume`・`factory quick report`）の文字列。実行はしない。
- 注記：「dev only。受入・permit・配備・Registry に接続しない」「test は1回だけ使う」「探索の値は楽観的」。

**表示しない**：
- データの値・行・列の値・カテゴリ名・ID の値（summary に来ても、検査で落とす）。
- `request.json`（データのパスを含む）・`steps/*.json`・取り込んだ後のコピー（frame）・保存したモデルの中身。
- 目的変数のクラスのラベルは、[設計18](18-quick-modeling.md) の §5.4.2 の条件（クラスが20以下、各ラベルが40文字以下、`^[A-Za-z0-9_.\- ]+$` に一致）を満たすときだけ件数つきで出す。満たさないときは marker。

**データの出所**：`.factory/quick/<id>/manifest.json`（digest つきの包みとして検査する）、`.factory/reports/quick/<id>/summary.json`（列名・クラス名は vocabulary で検査する）、台帳の `quick_run` の監査イベント、MLflow の実験 `quick/<id>`（Tracking の reader を通す）。

**表示の規則**：目的変数の判定は区間だけで決まる（ADR-0076 の決定どおり）。小標本では `better` が偽りに出うることを、画面の注記に短く書く（設計18 §6.4 を参照）。

**名前の形の限界**：列名とクラス名は「形」だけで検査し、意味は検査しない。列名は、レポートの安全な名前の形（`^[A-Za-z0-9_.\- ]{1,80}$`）に加えて、先頭が英字か `_` で、「数字の多い名前」でなく、秘密の形でないときだけ出す。クラス名は先頭が数字でもよい（二値の `0`・`1` のため）が、「数字の多い名前」でないことを要る。「数字の多い名前」は、6桁以上の数字の連続（空白・`.`・`-` で区切られた連続を含む）を持つ名前と、`_` の区切りもつないで数えると9桁以上の数字の連続を持つ名前である（`090_1234_5678`・`c4111_1111_1111_1111` は marker。日付を持つ `sales_2023_12_31` は8桁なので出る）。合わない名前は `text-sha256` の marker にする。同じ「数字の多い名前」の規則を、Tracking の接頭辞の族の接尾辞（§8.2）にも使う。限界：`_` で区切った8桁以下の数字は出る。`john smith` のような普通の語の並びは形が合うので出る（quick のレポート自身も出す）。データの値と同じ語を列名にしたデータは、形が普通の語なら出てしまう。これは既知の限界であり、列名・クラス名にデータの値を使わないことは利用者の責任とする。

### 8.2 Tracking（`/tracking`、`/tracking/:experiment`、`/tracking/runs/:run`）

**目的**：MLflow に記録された実験・run・Model Registry を、読むだけで確認する。quick・パイプライン・探索・実験loop の run を、同じ画面で見る。

**経路**：
- `/tracking`：実験の一覧と、Model Registry の節（モデル・版・stage／alias・版のタグ・版を作った run へのリンク）。Registry の詳細の経路は作らず、版は一覧の中に出す（1つのモデルにつき新しい順に最大20版）。
- `/tracking/:experiment`：1つの実験（数値の experiment id）と、その run の一覧（開始の新しい順、ページ分け）。
- `/tracking/runs/:run`：run の詳細（32桁の16進の run id。指標・指標の記録点・パラメータ・タグ・run から作った版）。
- API：`GET /api/tracking`・`/api/tracking/runs`（`experiment`で絞る）・`/api/tracking/models`（3つとも scope は global）と、`/api/tracking/experiments/{experiment}`・`/api/tracking/runs/{mlrun}`（by_id。問い合わせは受けない）。`GET` だけ。

**表示する**：
- 実験の名前・種類（case・quick・default・other）・有効な run と削除した run の数・作成と更新の時刻。
- run の名前・状態・ライフサイクル（active・deleted）・開始と終了の時刻。
- 指標の最新の値と記録点の数。記録点が2つ以上あるときだけ step の順の表を出す（1点は「推移」と言わない）。2つ以上あるのに表を出せない指標は、名前と理由（1応答の記録点の上限に達したので「一覧にしていない」、または「読めない」）を示し、黙って消さない。数でない値（NaN）と無限大は「未測定」と記録のされ方を示し、0 にしない。dev と valid の値（`dev.`・`valid_` で始まる指標のすべて。率・閾値・件数も含む）は「楽観的」と示し、単位は変えない。
- パラメータとタグ（許可リストの名前だけ）。
- Registry のモデル・版・stage・登録の状態・alias・版のタグ。版のタグは許可する名前を指定して読むので、他のタグが多くても消えない（他は件数だけ）。alias は1つの版で最大20（factory の alias を先に出す）で、残りがあればそのことを示す。
- quick の実験（`quick/<run id>`）は、Quick の詳細（§8.1）へのリンクにする。Quick の詳細からは、その実験の画面（`/tracking/:experiment`）へのリンクを置く（§8.1）。

**名前と値の扱い**（すべて信頼しない文字列。閉じた語彙か、factory が書く形のものだけを出す）：
- 実験の名前：`Default`・6ケース名・`quick/<run id>`。run の名前：factory の試行キーの形。登録モデルの名前：`<case>-<そのケースのモデル>`。alias：`live`・`champion`・`challenger`。それ以外は `text-sha256` の marker。
- パラメータ・タグ・指標の**名前**：factory が書く名前と、いくつかの接頭辞の族（`hp.`・`best_param.`・`cleaning.<段>.`。接尾辞は英字か `_` で始まり、§8.1 の「数字の多い名前」でなく、秘密の形でないもの）。許可リストに無い名前は**一覧に出さず、件数だけ**を示す（MLflow が自動で付ける `mlflow.` のタグもここに数える）。読み取りを上限で切ったときの件数は「未測定」。
- パラメータとタグの**値**：数（整数部は最大12桁で先頭に 0 を付けない有限の数）・真偽・digest・factory の語彙の語・名前が期待する形の識別子だけを出し、それ以外（path・URL・日時・人が書いた承認の状態・自由な文など）は marker。指標の値は数だけ。
- タグ `factory.request_id`（改善要求の id）は人が付ける名前なので、常に marker にする。
- 整数の並び（`hp.channels`・`required_lags_hours`）は80文字以下のときだけ出し、長いものは marker。
- 限界：接頭辞の族の接尾辞は**形**だけを検査し、意味は検査しない。普通の語の並びの形をした名前は出る。marker は秘匿の手段ではなく、短い値は推測で照合できうる。
- 限界：パラメータの**数の値**は意味を検査しない。整数部が12桁以下の数は、識別子であっても数として出る（利用者の値をパラメータに記録する書き手がいれば出る）。

**表示しない**：
- artifact の名前・URI・file の path、run の実行元・利用者、説明文と状態の文（これらの列は読まない）。
- 許可リストに無いタグ・パラメータ・指標の名前と値。
- 生のデータ・モデルの中身。
- MLflow の画面（`:5001`）の代わりの、書込みの操作（登録・昇格・削除）。

**データの出所と読み方**：`.factory/mlflow/mlflow.db`。`mlflow` は import しない（ADR-0077 決定2）。Optuna の study DB と同じ前例（`readmodels/search.py`）に従う。
- 接続は `mode=ro`（URI）と `query_only`。さらに SQLite の authorizer で、**許可した表と列の `SELECT` だけ**を通す（`experiments`・`runs`・`params`・`tags`・`metrics`・`latest_metrics`・`registered_models`・`model_versions`・`model_version_tags`・`registered_model_aliases` の、画面に要る列）。他の列（`artifact_uri`・`artifact_location`・`source`・`source_name`・`user_id`・`description` など）は読めない。
- `.factory`・`.factory/mlflow`・DB・`-journal`・`-wal`・`-shm` のどれかがシンボリックリンクなら読まない。DB と、存在する `-journal`・`-wal`・`-shm` は通常のファイルでなければ読まない（FIFO は SQLite が開くと止まる）。SQLite でない、表や列が足りないものも読まない（`refused`）。検査と open の間の差し替えは防げない（限界）。
- 状態は `present`・`missing`（まだ何も記録していない）・`refused`・`unreadable` の4つで、理由の code を付ける。`present` でないとき、一覧は null で件数は「未測定」（0 や空の一覧にしない）。詳細は、`missing` なら 404、`refused`・`unreadable` なら 503。
- **WAL とジャーナル**：MLflow の store は rollback journal（`delete`）である。書き手がロックしている間は `locked`。書き手が落ちて hot journal が残ると、読み取り専用の接続は復旧せず `needs_recovery`。`immutable` は使わない（WAL の中身を無視するため）。WAL の DB では、committed の内容を読み、主ファイルは変えないが、**SQLite 自身が読み手のために `-wal`・`-shm` の副ファイルを作ることがある**。書けないディレクトリで副ファイルが無い WAL の DB は読めない。
- 読み取りは上限つき：一覧は1ページ最大100件、1つの run のパラメータ・タグは最大200（読むのは1000行まで）、指標は最大100、記録点は指標ごとに新しい200点（1応答で合計2000点まで。点の数を数えるのは一覧にする指標だけ）、16 KiB（バイト数。NUL の後ろも数える）を超える値は読まず、その項目を拒否。
- 1つの壊れた行や値は、その項目（パラメータ・タグ・指標・記録点・版）だけを拒否し（`unreadable`）、他を隠さない。ライフサイクルが読めない run がある実験は、有効な run と削除した run の数を両方とも「拒否」にする（0 にしない）。不自然な時刻（0 以下、2100年以降、整数でない）は「記録なし」。

**表示の規則**：指標の値は丸める。保存と比較は元の値のまま。日時は既定の形。

### 8.3 Evaluations（`/evaluations`、`/evaluations/:report`）

**目的**：評価報告と受入評価の結果を、読むだけで確認する。受入の実行は人が行い、コンソールは閲覧だけである。

**経路**：
- `/evaluations`：評価報告の一覧と、受入評価の受付の行の一覧。
- `/evaluations/:report`：報告の詳細（`:report`は報告のdigest `sha256:<64桁>`だけを受ける）。
- API：`GET /api/evaluations`・`/api/evaluations/intakes`（scopeは scoped。`project`・`model`で絞る）、`/api/evaluations/{report}`と`/api/devmetrics/{digest}`（by_id。問い合わせは受けない）。`GET`だけ。

**データの出所と読み方**：
- 評価報告：評価器が公開する保管場所 `.factory/reports/evaluation/reports/<digestの16進>.json`（`interfaces.evaluation`）。持ち主の`load_report`と同じ検査をする：厳密なJSON、`EvaluationReport`の形、**読んだ内容のcontent digestがファイルの名前に一致する**こと。シンボリックリンク・通常のファイルでないもの（FIFOは開く前に拒否）・1 MiBを超えるもの・読めないもの・形の違うもの・digestの違うものは、その報告だけを理由つきで拒否する。保管場所までのディレクトリがシンボリックリンクやディレクトリでないときは、一覧を`refused`（理由つき。503にしない）にする。ディレクトリが無いときは`missing`で、一覧はnull・件数は未測定。一覧はファイルの新しい順に最大500件を読み、超えたら「一部だけ」と、読んでいないファイルの件数を示す（`not_listed`）。読んだ範囲の先のページは「一覧にできる範囲の先」と示し（`beyond_window`）、「報告が無い」とは示さない。
- 受付の行：制御台帳の`evaluation_intake`を読み取り専用で読む。台帳・journalのファイルがシンボリックリンクや通常のファイルでないときは読まない。読む列は、受付・候補・ケース・状態・判定・拒否コード・報告・比較元・評価器・契約・holdoutと改善要求内の順・試みの回数・日時だけ。**改善要求のid（人が付ける名前）・入力・結果の詳細の列は読まない。**200バイトを超える値や形の違う値は、その項目だけを拒否し（`refused_fields`）、「記録なし」と区別する。
- permit：`release_permits`の、報告を名指しする行の、permit id・ケース・候補・発行日時だけ（承認者・要求は読まない）。形の違う値はその項目だけを拒否する。permitの一覧の`evaluation_report`は、報告の詳細へのリンクにする。
- 評価の契約：報告が名指しするdigestの契約を、`contracts/cases/<case>/`の現行と`history/`のファイルから探し、版・区間の方法・主指標だけを示す（しきい値は出さない）。見つからなければ、主指標は不明とし、推測しない。
- 候補：lineageの候補の文書（digestで検証済みのもの）から、ケースとモデル。**読めない文書を「無い」とは示さない。**文書までのディレクトリがシンボリックリンクやディレクトリでないとき、文書がシンボリックリンクや通常のファイルでないときは読まず（`not_read`）、文書やディレクトリが権限などで読めないときは`unreadable`とする。このとき候補のdev指標は503にする。受付の行の一覧をモデルで絞るときは、読めない候補の文書があれば件数を未測定にする（リンクの先の文書は読まない）。
- 報告の不自然な時刻（1970年より前・2100年より後）と、範囲外の標本の数は「記録なし」と示す。
- **読まないもの：操作者の領域（`.factory/operator/`。受入の行・評価ラベル・保存した予測・公開前の報告）、予測、ラベル。**

**表示する**：
- 報告のdigest、内容のdigestの確認（確認済み・拒否と理由）、候補（digest・ケース・モデル・文書の状態）、比較元の候補、分離の方式、作成日時。**digestの確認は内容だけの確認であり、誰がファイルを作ったかは示さない。**
- 判定は**報告に記録された語**（評価器の語彙`pass`・`fail`・`inconclusive`。言い換えも計算もしない）。
- **台帳との照合**（記録どうしの比較。一致・不一致・行なし・読めない）：報告を名指しする受付の行が1行以上あり、**そのすべて**が完了していて、候補・判定・評価の契約・評価器・比較元と、ケース（候補の文書や契約から分かる場合はそれと同じ）が報告と一致するときだけ「一致」。
- **裏づけ**（`provenance`）：台帳との照合が一致し、test hookの理由コードが無い報告だけを、評価器が受入の分割で計算した値と示す（`ledger_backed`）。それ以外は一覧と詳細に警告を出す：台帳の裏づけが無い（`not_backed`。判定と値を誰が計算したかは分からない）、test hookを記録している（値は「test_hook」。現在の受入の証拠に数えない）。値の注記も同じ区別にする。
- 理由は**理由コードの名前**だけ（同じコードは1回、最初に現れる順。回数は出さない。持ち主の開発者向けの見え方と同じ。コードの一覧にないものは`other`）。`inconclusive`は`inconclusive`のまま、記録されたコードを示す。
- 指標と区間（候補・比較元・差。差は正の値が良い方向）、標本の数。値や区間の端が無いものは未測定で、0にしない。受入の分割の値は、devの値と区別する（誰が計算したと言えるかは、上の裏づけで示す）。
- slice は名前と**記録された判定だけ**。
- 受付の行（拒否した受付も含む。状態・判定・拒否コード・順・日時）、報告を名指しするpermit（表示だけ）。
- 報告の内容として出すのは、持ち主の開発者向けの見え方（`evaluation.report.development_view`）の範囲と、報告の作成日時と、証拠のdigest（契約・評価器・分割manifest）である。受付の行とpermitは、台帳の上の事実を別に示す。
- M5の候補の結果（[ADR-0065](../dev/adr/0065-m5-results.md)：6ケースの候補は`inconclusive`で、anomalyの基準のfloor判定は`pass`）を、記録の語のまま読める。

**表示しない**：
- 評価ラベル・評価の入力・予測の中身、保存された予測のdigest。
- 理由の文章（理由の文章には件数やdigest・パスが入る）、sliceの値、拒否の詳細、改善要求のid、承認者。
- 受入の実行・受付・permitの発行・失効のボタン（閲覧のみ）。
- 「合格」「不合格」「配備可」「因果」の語（コンソール自身の言葉として）。

**候補のdev指標（`/models/:digest`、`GET /api/devmetrics/{digest}`）**：
- 出所は、**digestで検証した候補の文書が名指しするMLflowのrun**の最新の指標（§8.2のreader）。名前が`dev.`または`valid_`で始まり、許可リストにあるものだけ。他のdev指標は件数だけを示す。
- 記録があるときだけ表にし、すべて「楽観的」と示す。NaNと無限大は未測定。記録が無い・run が無い・store が無い・拒否した・読めない・候補の文書が検証できないときは、その状態の言葉で示し、0で描かない。runの画面へのリンクは、runを読めたとき（指標あり・なし）だけにし、それ以外はrunの識別子を文字で示す。
- **限界**：追跡の保管場所は、候補のdigestの対象ではない（後から変えられる）。受入評価の値ではない。図は描かない（単位が異なり、系列が無い）。

**表示の規則**：指標の値は丸める（正確な値はtitle・data-raw）。日時は既定の形。判定は評価器の語（`pass`・`fail`・`inconclusive`）で、quickの4語（§8.1）とは別の語彙である。

**限界**：
- 報告が現在も有効な証拠かどうか（`evidence_problems`：評価器・契約・holdout・候補のcodeの変化）は確かめない。操作者の領域を読まないためである。
- 台帳との照合は記録どうしの比較であり、真正性の証明ではない。同じOSユーザーの書き手は台帳も書ける（`native`。[10-security](10-security.md)）。test hookは報告の理由コードだけで見分ける（受付の行の入力と結果の列は読まない）。
- 読めない候補の文書の区別は、この画面と候補のdev指標だけが行う。候補・ケースなど他の画面の読み取りは従来どおりである。
- 受付の前に拒否された受入（台帳の監査イベント`admission_refused`）は、受付の行が無いので一覧に出ない。
- 一覧の検査はファイルの検査とopenの間の差し替えを防げない（開くときにリンクは追わず、通常のファイルでないものは読まない）。
- 理由コード・拒否コード・指標とsliceの名前の語彙は、持ち主から写したもので、増えた語は`other`やmarkerになる（試験が持ち主と比べる）。

### 8.4 Development の深さ（`/development/:loop`）

**目的**：実験loop の提案（反復）ごとの仮説・結果・停止理由と、探索（Optuna）の試行の値と推移を、loop ごとに読むだけで確認する。

**経路**：
- `/development/:loop`：実験loop の詳細（`exploop-<改善要求>-<世代>`、96文字まで）。開発loop（`devloop-…`）に詳細の画面は無い。API は `GET /api/development/{loop}`（by_id。問い合わせは受けない）。
- `/development` の一覧は、実験loop の id をこの画面へのリンクにし、改善要求の画面（`/experiments/:request`）へのリンクを併記する。改善要求の画面の loop の表も、この画面へ移れる。

**表示する**：
- loop の事実：ケース・モデル・提案者・dev の主指標と向き・最後に記録された状態・停止理由（理由コードの名前）・結果の種類・最良の trial・日時。停止していない・理由の記録が無い・理由を読めない、を区別する。
- 件数（提案・trial・試行・停滞・再開。修正は実験loop に当てはまらない）と、trial の数の棒。開始時の測定（trial 0 の dev の値と区間・行数）。
- 提案ごと（保存した順）：提案者、その後（採用・維持・失敗・拒否・範囲の受付・停止の申し出・結果の記録なし・確認前・不明）、拒否の理由コード、提案者の読みが保存した判定と違ったこと（有無だけ）、trial と試行回数、仮説の判定（`supported`・`refuted`・`inconclusive`）、失敗の分類、dev の値と区間・現行の値・差と区間・採用の閾値（すべて楽観的と表示する。trial の無い提案は値を描かない）、探索の点の範囲・study の trial と状態・workflow（台帳にあるものだけリンク）。
- 仮説の機械で読める部分：モデル、期待する指標と向き、予測した最小の効果、固定値と探索の範囲、変更を提案したファイルの数。
- 探索の loop では、Search（§3）と同じカード（範囲・trial・推移の図・最良の値。楽観的。値のある trial が2つ未満なら線で結ばない）。

**仮説の文と値の扱い（決定）**：仮説は agent または人が書く自由記述で、データの値を含みうるので信頼しない。
- **文は表示しない。** 観察・変更・仕組み・反証の条件・提案者の注記は、内容の marker（`text-sha256:<16桁>`）と文字数だけを返す。API の応答にも、画面にも、ログにも、エラーにも文を出さない。拒否の詳細の文、提案者の読み（claim）の語、actor、process の id、ログと成果物の path、提案したファイルの path は、応答に持たない。
- **値は持ち主の範囲の内側だけ。** parameter の名前は、ケースの `TUNABLES`（`loops.experiment.scope`）にあるものと `train.seed` だけを出し、他は marker。値は `Tunable.problem` が問題を返さない数と選択肢だけを出し、外れた値は理由つきで伏せる（調整できない・範囲外・型違い・読めない・ケースを読めない）。範囲は、一部でも外れれば全体を伏せる。seed は、loop が受け付けた変更で、0〜99999の整数のときだけ出す。予測した最小の効果は、0より大きく1,000,000以下の有限の数だけを出す。モデル名・指標名は閉じた一覧だけで、他は marker。探索のカードの値と範囲にも同じ規則をかけ、省いた数を示す。探索のカードの seed も、0〜99999 でなければ省いて数える。

**データの出所と読み方**：
- 制御台帳の、その loop のイベント（entity `experiment_loop`）。持ち主の `store.fold` と同じ規則で、イベントを1つずつ畳み込む（試験が、実際の controller が走った loop で2つを比べる）。
- 台帳は `mode=ro` と `query_only` で開き、authorizer で `events` の7列（`seq`・`ts`・`entity`・`entity_id`・`kind`・`to_state`・`detail_json`）の `SELECT` だけを通す。`.factory`、台帳、`-journal`・`-wal`・`-shm` が、シンボリックリンク・通常のファイルでないもの（FIFO）・ディレクトリでない親のときは開かない。開けない・読めないときは503（`loop_unavailable`）で、「無い」（404）とは言わない。404 は、台帳を読めて、その id の loop が無いときだけ。
- 読めないイベント（長すぎる・UTF-8でない・JSONでない・型が違う）は数え、それに依る事実だけを拒否する。件数は拒否し、結果の無い提案は「不明」にし（「実行中」とは言わない）、探索はまとめない。提案者の読みの相違・範囲の点の数と開閉も、読めないイベントに依るときは「不明」で、「違わない」・0・「開いている」とはしない。種類を読めないイベントより後の提案は、番号を信頼できないので拒否する。
- 上限：イベントは1 loop で4,000件・内容の合計16 MiB まで（超えれば「切れた」と示し、件数は未測定で、読んだ範囲より後の提案は一覧に出ない。最新の状態は別に読む）。1件の内容は256 KiB まで。提案は新しい100件まで（省いた件数を示す）。1つの仮説の parameter と範囲は16件まで（残りの数を示す）。
- 日時は、1970年より前・2100年より後・読めない値のとき「読めない」と示す。timezone の無い値は UTC とする。
- study の DB は、Search の読み取りと同じ検査（シンボリックリンクと、通常のファイルでない副ファイル・親ディレクトリでないものを開かない）で調べる。

**表示の規則**：dev の値は楽観的と表示し、この画面のどの状態（読み込み中・失敗）でもその注記を出す。推移は値のある点が2つ以上のときだけ結ぶ。図は trial の数の棒と探索の推移だけで、提案ごとの dev の値は表にする（提案ごとに変える parameter が違い、1つの系列ではない）。

**限界**：
- 指標の値・判定の語・停止理由は loop の記録をそのまま示す。コンソールは予測を再計算せず、判定を確かめ直さない。
- 持ち主の範囲の内側の数は、意味を検査せずに出す（範囲の内側に値を埋め込めば表示される）。dev の指標の値も、記録の数をそのまま出す。
- marker と文字数は秘匿の手段ではない。短い文は推測で照合できうる。
- 台帳の hash の連鎖は確かめない。同じ OS ユーザーの書き手は台帳を書ける（`native`。[10-security](10-security.md)）。
- 既存の Search（`/search`）と改善要求の画面（`/experiments/:request`）の trial の値は、この範囲の検査をかけていない（従来どおり、数は記録のまま出る）。
- 検査と open の間のファイルの差し替えは防げない。
- ファイルの種類を調べてから台帳を開くのは、この詳細の読み取りだけである。一覧（`/development`）など、台帳を読む既存の画面の開き方は変えていない。

### 8.5 Data & Reports（`/data`）

**目的**：取得したデータの出典・license・SHA-256・件数と、Data Card・Model Card、case run・smoke・demo の報告の状態を、読むだけで確認する。

**経路**：`/data`（一覧）。詳細の経路は未確認（Y35 で決める）。

**表示する**：
- データの manifest：出典・license・SHA-256・件数。
- Data Card と Model Card の一覧（名前・版・作成時刻。内容は見出しと要約だけ）。
- case run・smoke・demo の報告の状態：実施の有無、結果の要約（件数・状態）。

**表示しない**：
- 行・値・サンプル。
- 取得の元の path と、操作者の領域（`.factory/operator/`）。
- 未実施の項目を 0 や空で描くこと（「未実施」と示す）。

**データの出所**：データの manifest、Data Card・Model Card、case run・smoke・demo の報告。保存の path は未確認（Y35 で確かめる）。

**表示の規則**：SHA-256 と digest は、そのまま出す（識別子は丸めない）。件数は整数で出す。

### 8.6 Inference の補完（`/inference`）

**目的**：既存の推論の集計（件数・遅延・エラー）を、候補・release・backend 別の内訳と、job の結果の要約で補う。

**経路**：既存の `/inference`。内訳の詳細の経路は未確認（Y36 で決める）。

**表示する**：
- 候補・release・backend 別の内訳（件数・遅延・エラー。遅延の棒は正常応答の件数を併記する）。
- batch・async job の結果の要約（件数と状態）。
- 説明の状態（説明の有無と要約の状態）。

**表示しない**：
- 要求ごとの記録（入力・出力・時刻の列）。設計上、応答の型に持たない。
- 入力の値・予測の値。

**データの出所**：既存の推論の集計、batch・async job の状態（既存の `/async-jobs`）、説明の状態。保存の場所は未確認（Y36 で確かめる）。

**表示の規則**：遅延の系列が無いときは描かず、「データが無い」と示す。推移を作らない。

### 8.7 Activity（`/activity`）＋ Overview の追加

**目的**：工場で行った全ての実行を、1つの時系列の一覧で確認し、種類ごとの詳細へ移る。

**経路**：
- `/activity`：全実行の時系列の一覧。
- 種類ごとの詳細は、既存または新しい経路へのリンクにする（§8.1〜§8.6 の画面）。

**表示する**：
- 実行の種類：quick・pipeline（workflow）・tuning（Optuna）・実験loop・batch・async job・case run・acceptance。
- 各行：時刻（降順。同時刻は安定した順）・種類・状態・対象（ID・digest の型つきリンク）。
- Overview に、最近の quick run の数と、MLflow の実験の数を足す。値が測れないときは「未測定」と理由を示す。

**表示しない**：
- 実行の引数の中身（データのパス・値）。
- 監査の detail の全体（理由コード・件数・digest だけを出す）。

**データの出所**：既存の台帳（job・イベント）、quick の manifest（§8.1）、MLflow の実験（§8.2）、workflow・探索・実験loop・batch・async job の既存の読取り。case run・acceptance の出所は未確認（Y37 で確かめる）。

**表示の規則**：時刻は `yyyy-mm-dd hh:mm:ss (tz)`。種類と状態は閉じた語彙。値が無い行は、「未測定」と示す。

### 8.8 M12 で変えないもの

- 評価基準・承認 policy・予算上限・契約v1・M5 の証拠。
- CLI の契約（コマンド名・終了コード）。
- 保護 path（`evaluation`・`policy`・`harness`・`control`・`tasks`・`contracts`・`.claude`・`assets/audit-exceptions.yaml`）。
- コンソールの操作（§4）の範囲。M12 は操作を増やさない。
- 受入評価の実行と配備。M12 でも実行しない。

### 8.9 未確認・限界

- 各画面の経路の名前と、保存の path（推論記録・Data Card・case run の記録）は未確認である。各 task で確かめて、この節を更新する。
- MLflow のパラメータの値の扱いと Model Registry の経路は §8.2 で、評価報告・受付の行の保存の場所と候補の dev 指標の出所は §8.3 で決めた。
- 仕様であり、実装の状況の主張は、§8 の末尾（K14 で書く）の節で行う。
