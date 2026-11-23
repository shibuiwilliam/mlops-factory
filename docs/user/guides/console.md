# 管理コンソールの手順書（起動・閲覧・ログイン・操作・検査）

ブラウザで、モデル・候補・配備（release と permit）・推論・監視・台帳・pipeline・探索・開発の進行を見ます。**閲覧はログイン不要です。** 既存の policy の下で停止・解除・取消・permit・review を操作するときだけ、actor の token でログインします。**状態の正本は台帳と証拠であり、コンソールは表示と操作の入口にすぎません。** 既存のダッシュボード（`factory dashboard build`）・review 画面（`factory permit serve`、:8200）・CLI は残っていて、どれも同じ元データを使います。

> [!IMPORTANT]
> 単一の利用者が、loopback（このMac）だけで使う検証用です。リモートからの接続、複数の利用者、外部からの公開には使いません。
>
> **閲覧は認証なしです。** `127.0.0.1:8300` に接続できる同じ Mac のどのプロセス・どのユーザーも、コンソールが出す内容（集計・状態・digest。生データは含まない）を読めます。別の OS ユーザーがいる Mac や、port を外へ転送する構成では `--require-login` を使います（[3.1](#31---require-login閲覧にもログインを要する)）。
>
> **Claude Code（agent）は閲覧だけでき、操作できません。** 人が承認・操作する判断は人が行います。

確認状況は[末尾](#9-確認状況)にあります（◎ テストまたは記録が実行、○ 手作業の記録で確認、△ 記述のみ）。

## 1. 準備

| 項目 | 内容 | 確認 |
|---|---|---|
| Node | 22.13 以上・25 未満（`package.json` の `engines`。`node -v` で確認）。**人が導入する**（`setup` は導入しない） | ◎（この環境は Node 22.14.0） |
| npm | 10 以上（Node に付属） | ◎（11.4.2） |
| 依存の取得 | `make console-setup`（ネットワーク使用。`npm ci --ignore-scripts`、lockfile どおり） | △（人が実行する手順。記録は下の表） |
| 画面の本体（`console/dist`） | `make console-build`（`npm run build`）で作る。`console/dist` は gitignore 対象で、repo に入らない。依存の取得の後に人が行う。無いと画面（HTML）は出ない（2 章） | △（`make console-build` 自体は M7 の記録に無い） |
| Chromium | 実ブラウザ検査にだけ要る。`npx playwright install chromium`（ネットワーク使用・一度だけ）。キャッシュの場所は `PLAYWRIGHT_BROWSERS_PATH`、無ければ Playwright の既定の場所 | ◎（r1254 を `~/Library/Caches/ms-playwright` から使用） |
| 台帳と初期設定 | `make setup PROFILE=lite` が済んでいること（制御台帳 `.factory/control.sqlite` がある） | △（コードの記述：台帳が無いと `console serve` は終了 4 で止まる） |
| actor の登録 | **閲覧だけなら登録は要りません。** 既定の起動は、actor の登録ファイルが無い・空でも起動し、全画面を読取り専用で見せます（2 章）。操作（停止・解除・取消・permit・review）をするには、`uv run factory permit actor-add --actor-id <id> --role <role>` で actor を登録し、その token でログインします（対話端末でだけ動く）。登録は再起動なしで反映されます | ○ 実サーバで、起動後の登録からのログインが再起動なしで通ることを確認（Y11 の `make verify` は終了 0、S1 12/12、S2 62/62。検査の内容は 2.2） |
| 利用者の token | 操作（停止・解除・取消・permit・review）をする人の role を持つ actor の token。**閲覧には要りません。** token は `permit actor-add` で一度だけ表示される。同じ actor に既存の token があると、`create a new token for <id> (<role>)? an existing one stops working [y/N]` と確認され、yes にすると既存の token は使えなくなる。agent の token はコンソールでは読取り専用 | △ 記述（非対話の実行は終了 64 で拒否された：○） |

依存が無いときは、コンソールの検査が理由つきで止まります（成功を装いません）。例：`console_deps_missing`（`make console-setup` を実行）、`node_missing`（人が Node を導入する）。

## 2. 起動

```bash
uv run factory console serve                      # 既定：127.0.0.1:8300。閲覧は認証なし、書込みはログイン
uv run factory console serve --port 8310         # 別の port（使用中なら他のプロセスには触れず失敗する）
uv run factory console serve --require-login     # 閲覧にもログインを要する（3.1）
```

- ブラウザで `http://127.0.0.1:8300/` を開きます。**ログインせずに全画面が見えます**（2.1）。止めるときは Ctrl-C。
- `--host` に指定できるのは loopback の値だけ（`127.0.0.1`、`localhost`、`::1`）。それ以外は拒否されます。
- 推論の API（`:8000` の router、`:8101`・`:8102` の worker）とは別のプロセス・別の port で動きます。
- 同じ port が使用中なら、何も変えずに終了コード 5（`reason=port_busy`）で拒否します（記録 ○）。
- 起動時に、今の動きを 1 行で表示します（コードの記述による△）：`reading is open without a login; writes need the actor-token login`（既定）、または `login required for reading too`（`--require-login`）。

**起動の前提**：`make setup` が済んでいて（台帳がある）、登録ファイルがあるなら壊れていないこと。**actor が 1 件も無くても、既定の閲覧モードでは起動します**（Y11。◎ `make verify` の終了 0、○ 実サーバで確認）。起動時に次の案内が出ます：`no actor is registered: viewing only; register one with `factory permit actor-add` to sign in and operate`。操作するには、actor を登録して、その token でログインします（再起動は要りません）。`--require-login` で起動する場合は、actor が 1 件以上必要です（無いと終了 4 の `no_actors`）。足りない場合の終了は次のとおりです（コードの記述による。△）。

| 終了 | reason | 意味 | 対処 |
|---|---|---|---|
| 64 | `host_not_loopback`・`bad_port` | `--host` が loopback ではない、または port が範囲外 | loopback の値、1〜65535 の port を指定する |
| 3 | `no_project_root` | このディレクトリがプロジェクトのルートではない | プロジェクトのディレクトリで実行する |
| 4 | `no_actors` | `--require-login` で起動し、actor が 1 つも登録されていない（既定の閲覧では起動する） | `--require-login` を外す、または `uv run factory permit actor-add --actor-id <id> --role <role>` で登録する |
| 4 | `actor_registry_permissions` | actor の登録ファイルの権限が 0600 ではない | ファイルの権限を 0600 に直す（場所は `.factory/operator/tokens/actors.json`） |
| 4 | `actor_registry_invalid` | actor の登録ファイルがあるのに壊れている（JSONでない・形が違う・role が不正・0 byte・`{}`・`[]`・`null`・壊れた symlink・ディレクトリ・FIFO） | 登録ファイルを確かめる。無ければ作り直す（`permit actor-add`） |
| 4 | `ledger_missing` | 制御台帳が無い | `make setup PROFILE=lite` を実行する |
| 4 | `ledger_unavailable` | 制御台帳を開けない | 台帳のファイルを確かめる |
| 5 | `port_busy` | port が使用中 | `--port` で別の port を指定する（記録 ○） |
| 6 | `bind_failed` | port を開けない（使用中以外の理由） | 別の port を指定する |

### 2.2 actor の登録と運用中の検査（Y11）

- 登録は `uv run factory permit actor-add --actor-id <id> --role <role>` で行います。登録ファイルは 0600 で作られます（一時ファイルを作って rename）。
- **無い・空（`{"actors": {}}`）は起動を妨げません。** 登録ファイルが**あるのに**壊れている・権限が 0600 でない・読めない場合は、理由コードで起動を拒否します（改ざんや誤設定の兆候を黙って通さないため）。
- **登録ファイルは、ログインと書込みのたびに読まれ、検査されます。** 運用中に壊れた・権限が緩くなった場合、ログインと書込みは 503 `registry_unavailable` になります（閉じる）。**読取りは匿名として 200 のまま**です。登録ファイルを 0600 の通常ファイルに戻してから、ログインし直して確かめます。
- `actors.json` を 0600 以外で作る外部のツールがあると、ログインが 503 になります。`permit actor-add` を使えば通常は影響しません。
- 登録が無いときのログインは、`invalid_credentials`（401）です。actor がいないので、どの token も通りません。画面には「Could not sign in」と出ます（未登録の旨は出しません）。

確認：◎ Y11 の `make verify`（終了 0、S1 12/12、S2 62/62）。運用中の 503 は `tests/integration/test_y11_open_start.py::test_a_registry_that_goes_bad_while_the_console_runs_fails_closed_and_reads_stay_open`。独立レビュー（Sonnet・敵対的）で重大・中の指摘なし。○ 実サーバで、起動後の登録からのログインが再起動なしで通ることを確認。

> [!IMPORTANT]
> `console/dist`（ビルド済みの画面）が無いと、`http://127.0.0.1:8300/` は画面（HTML）ではなく `{"error":"not_found"}` の 404（JSON）を返します。`/api/*` の閲覧は動きます。先に `make console-build` で画面を作ります（△：M7 の記録では未実行）。`--require-login` で起動しているときは、`/` は 401（`not_authenticated`）を返します。
>
> 以前の記録（M7 の C16：`not_authenticated` の 401）は、閲覧にログインが要った時点のものです。M8 で、閲覧は認証なしになりました。

確認：◎ `factory console serve` は、コンソールの統合検査（`tests/integration/test_y01_console_app.py`、`tests/integration/test_y08_console_open_read.py`）と、実ブラウザ検査が子プロセスとして起動する（Y10）。

### 2.1 閲覧（ログイン不要）

起動したら、ログインせずに次の画面がすべて見えます。

- 概要、ケース、モデル／候補、release／配備、推論、非同期 job、pipeline、探索、開発、監視・人、台帳。
- 画面の上に「Read-only: you are viewing without signing in. Signing in is needed only to operate (stop, cancel, permit, review).」と出て、**Sign in** ボタンがあります。
- **操作の画面（Operations）は見えますが、操作の部品は無効です。** 理由として「Operations need you to sign in. Use "Sign in" at the top of the page.」と出ます。

見える内容は、ログインした後と同じです（増えません）。生のSMS・画像・顧客履歴・評価ラベル・秘密・token は、匿名でも画面にも応答にも出ません。閲覧は台帳にも監査にも記録されません。匿名の閲覧者は actor ではありません。

API では、ログインなしの `GET /api/me` が `authenticated: false`・`read_only: true`・`actor_id: "(anonymous)"` を返します。

確認：◎ Y08 の `make verify`（終了コード 0。ログインなしで読取りの全 route が 200、ログイン後と同じ内容）。◎ Y10 の `factory console-e2e`（`open.spec.ts`：ログインなしで全画面が読取り専用で表示され、操作は無効で理由が出る。`scan.spec.ts`：匿名の画面に生データが無い）。chromium r1254 で 14 spec が PASS（Y10 の記録）。

## 3. ログイン（操作するときだけ）

閲覧にはログインが要りません。**停止・解除・取消・permit・review の操作をするときだけ**、次の手順でログインします。

1. 画面の上の **Sign in** を押します。入力欄（token）のパネルが開き、token の欄にフォーカスが当たります。閲覧の画面はそのまま見えます。
2. actor の token を貼り付けて **Sign in** を押します。
3. token は**一度だけ**送られ、ブラウザには保存されません（localStorage・sessionStorage・URL・cookie のどれにも入れません）。以後は HttpOnly・SameSite=Strict の短命な session cookie で動きます。
4. 誤った token は拒否されます。画面には「Could not sign in」と HTTP のステータスだけが出ます（サーバーの理由は出ません）。cookie は発行されません。actor が 1 人も登録されていない場合も、同じ 401 になります（2.2）。
5. ログインすると、操作の部品が有効になります（操作のたびに token の再入力は要ります。5 章）。
6. **Sign out** を押すと session が終わり、匿名の閲覧に戻ります。
7. session は、**操作がないまま 900 秒（15 分）**、または**ログインから 3600 秒（60 分）**で失効します。先に来た方で切れます。失効すると、閲覧は続き、操作だけがログインを求めます（○：ログインの応答の `expires_in_s` は 899）。
8. session はコンソールのプロセスの中だけに保たれます。コンソールを再起動すると、すべての session は消えます（コードの記述による△）。

role は台帳（actor の registry）から読まれます。画面から役割を選ぶことはできません。agent と service の token は、ログインできても操作は拒否されます（5 章）。

API で直接ログインする場合は、`POST /api/session` に `{"token": "<actor token>"}` を送り、`Origin: http://127.0.0.1:8300` を付けます（ブラウザは自動で付けます。記録 ○）。

### actor token の使い道

actor token は、コンソールの操作のログインのほか、非同期推論の `/v1/jobs`（`Authorization: Bearer <actor token>`）にも使います（[運用の手順書](../runbooks/operations.md)）。記録では、agent の token でも job の作成（202）が通りました（○）。token は画面・ログ・プロンプトに出さないでください。

確認：◎ 誤った token の拒否（Y10 の `flow.spec.ts`：「a wrong token is refused with a fixed sentence and nothing is stored; the console stays open to read」）。ログイン・概要・ログアウトの流れ（`flow.spec.ts`：「anonymous, sign in, overview, models, release, pipelines, stop and resume, sign out to anonymous」）が chromium で通った。

### 3.1 `--require-login`（閲覧にもログインを要する）

既定は閲覧の認証なしです。次のときは `--require-login` で起動します。

- 別の OS ユーザーがいる Mac、共有の Mac で使うとき。
- port をループバックの外へ転送する前。

このとき、閲覧にもセッションが要ります。`/api/*` の読取りと `/` は 401（`not_authenticated`）を返し、画面はログインの画面だけになります。ログインすると、全画面が見えます（それまでは何も見えません）。起動時の表示は `login required for reading too` です。

確認：◎ Y10 の `require-login.spec.ts`（別のプロセスを `--require-login` で起動し、読取りが 401、全面のログイン画面、失敗は固定文だけ）。◎ Y08 の `test_require_login_is_the_default_deny_again_and_gives_the_same_content`。

## 4. 画面

| 画面 | 見るもの | 操作 |
|---|---|---|
| 概要（Overview） | 状態、予算、kill switch、起動中の process | なし |
| ケース（Cases） | 6 ケースの契約と現在の候補 | なし |
| モデル／候補（Models） | digest、registry version、Model Card の要約、説明の要約、推論 backend | なし |
| release／配備（Release） | Blue/Green、A/B、permit、操作の履歴、実験 | なし |
| 推論（Inference）・非同期 job（Inference jobs） | 件数・遅延・エラーの集計。非同期 job（`/v1/jobs`）とバッチ job | なし |
| pipeline（Pipelines） | Temporal の workflow の stage ごとの状態、cache hit、所要時間、RSS | なし |
| 探索（Search） | Optuna の study（trial 表、目的値の推移、範囲、最良 trial）。「探索で選んだ値は楽観的」を常に表示 | なし |
| 開発（Development） | 実験 loop・開発 loop の進行（仮説、trial、予算、停止理由） | なし |
| 監視・人（Monitoring and review） | drift、feedback、review queue（件数と状態だけ。入力・ラベルは出ない） | なし |
| 台帳（Ledger） | job、予算の予約、イベント | なし |
| 操作（Operations） | 閲覧者には操作が無効（理由つき）。ログインした人の role にだけ操作が出る（agent・service の role には「読取り専用」の表示だけ） | kill switch の停止・解除、job の取消、workflow の取消、permit の確認・発行・失効、review の保留・却下 |

**操作はすべて「操作」の画面にあります**（他の画面は閲覧だけです）。ログインしなくても、どの画面も見えます。
値には状態（測定済み／未測定とその理由／拒否）と出所が付きます。**未測定の値は 0 や空欄では表示しません。**

確認：◎ 概要・モデル・release・pipeline の画面が、fixture の project から表示された（`flow.spec.ts`）。ログインなしの全画面の表示（`open.spec.ts`）。全画面（上の表の全部）を走査して、生のデータが無いことを確かめた（`scan.spec.ts`、匿名・人・agent）。

## 5. 操作

操作は、既存の処理（`policy.decide` と各 module）を呼びます。コンソールは判定を持ちません。**未ログインでは操作は無効です**（理由が画面に出ます）。ログインすると有効になります。

| 操作 | 必要な役割 | 注意 |
|---|---|---|
| kill switch の停止 | 人の role | 理由（reason）が必須 |
| kill switch の解除 | 人の role | 理由が必須（Y06 の検査で確認） |
| job の取消（`/v1/jobs`） | 人の role | 完了した job は取り消せない |
| workflow の取消（pipeline） | 人の role | SIGTERM、猶予、SIGKILL の順で止める。成果物は隔離する |
| permit の確認（preview） | 人の role | 評価報告と候補の両方の digest を見る |
| permit の発行 | 人の role（policy が判定） | `inconclusive` の候補には発行できない。評価報告と候補の両方の digest が要る（review 画面と同じ規則） |
| permit の失効 | 人の role（policy が判定） | 既存の失効の規則に従う |
| review の判定 | 人の role（policy が判定） | **保留と却下だけ**（理由コードを選ぶ）。ラベルの訂正・付与・second review は、従来の review 画面（`factory permit serve`、:8200）で行う。コンソールは項目の入力やラベルを表示しない |

- **書込みは、閲覧と違い、いつもログインを要します。** 匿名の閲覧者は、どの操作も 401 で拒否されます（書込みの処理には届きません）。
- **操作のたびに、actor の token を確認画面でもう一度入力します**（ログインした本人の token だけが通る。違うと `reauthentication_failed`、403）。
- **agent と service の token は、どの操作も拒否されます**（`read_only_role`、403）。
- すべての操作は、主体・役割・時刻・理由・対象の digest とともに監査の記録に 1 行ずつ残ります（承認の監査 log の hash 連鎖。`uv run factory permit verify` で検査できる。台帳の `factory db verify` は別の連鎖）。閲覧は監査に残しません。
- 同じ操作を二度送っても、結果は同じです（冪等）。

確認：◎ 停止と解除の流れ（`flow.spec.ts`：stop and resume）。◎ agent の役割では操作が出ず、書込みは server が拒否する（`agent.spec.ts`）。◎ 監査と操作の拒否（Y06 の検査、`tests/integration/test_y06_actions.py`、31/31 と 42/42）。◎ 匿名の書込みは 401（Y08 の `make verify`、Y10 の security 検査）。△ permit の発行と失効の画面からの実行は、この環境の記録に無い（acceptance が `inconclusive` のため、permit は 1 件も無い）。

## 6. 安全の仕組み（何を防ぐか）

| 防ぐもの | 仕組み | 確認 |
|---|---|---|
| token の盗難 | token はブラウザに保存しない。session cookie は HttpOnly・SameSite=Strict | ◎（flow.spec、Y09 の `test_s2_the_token_is_sent_once_and_kept_nowhere`） |
| 匿名の閲覧者による書込み | 書込みにはセッション・`X-CSRF-Token`・Origin・人の役割が要る。匿名は 401 | ◎（Y08 の `make verify`、Y10 の security 検査） |
| 別のサイトからの操作（CSRF）・別のサイトによる閲覧 | 書込みには `X-CSRF-Token` と Origin の検査が要る。CORS は許可しない（別のサイトのページは、読むこともできない） | ◎（attack.spec、X30。Y10 の実ブラウザ検査） |
| DNS rebinding | Host を検査する。loopback の名前と束縛した port だけを通す。読取りも `403 bad_host` | ◎（Y10：`--host-resolver-rules` による実 DNS rebinding が 403 `bad_host`。Y08 の `make verify`） |
| 偽の Origin・Host | Origin が無い、他の Origin、`Sec-Fetch-Site: cross-site`、rebinding の Host を拒否 | ◎（X30、Y10） |
| 画面への注入（XSS） | 表示は常にエスケープ。本文・画像を表示する部品は無い。CSP は `default-src 'self'`（外部の script・font を読まない） | ◎（scan.spec、X30） |
| 生データの表示 | 応答は許可された項目だけの型（未知の項目は拒否）。SMS 本文・画像・顧客履歴・評価ラベル・秘密・token は画面にもログにも出ない。匿名でも同じ | ◎（scan.spec、Y07 S2 25/25、Y10 の走査） |
| 大きすぎる要求 | 16 KiB を超える要求は 413 | ◎（X30） |

## 7. 検査（開発者と人が行う確認）

| 命令 | 内容 | ネットワーク | 結果 |
|---|---|---|---|
| `uv run factory console-check`（`make console-check`） | 型検査（tsc）、lint、単体 test（vitest）、build、API の drift の検査、配信物の検査。6 段階すべてが通って成功 | 不要 | ◎ exit 0（Y03〜Y07・Y09・Y10 の evidence） |
| `uv run factory console-e2e`（`make console-e2e`） | 実ブラウザ（Chromium）で、本物の loopback の HTTP に対して、flow・agent・attack・open・require-login・scan の各 spec を実行。取得はしない | 不要 | ◎ PASS（chromium r1254、Playwright 1.65.0、Node 22.14.0、headless。Y10 の記録は 14 spec すべて ok） |

`console-e2e` の終了コード：0 は全部通った、1 は spec か scan が失敗、16 は `@playwright/test` が無い、**17 は Chromium が無い（取得は人が `npx playwright install chromium` で行う）**、18 は fixture の構築の失敗、19 はコンソールのプロセスが起動しなかった。スキップは成功として数えません。

`console-check` の終了コード：0 は全部通った、1 は段階の失敗、3 は `console/` が無い、10 は Node が無い、11 は Node の版が範囲外、12 は npm が無い、13 は依存が無い（`make console-setup`）、14 は依存が lockfile と違う、15 は npm が古い。

`console-e2e` の fixture は、合成のデータだけを使います。生の SMS・画像・顧客履歴は、検査のための canary（偽の文字列）として入れて、画面とログに出ないことを確かめます。

## 8. 限界

- **閲覧は認証なしです。** `127.0.0.1:8300` に接続できる、同じ Mac のどのプロセス・どの OS ユーザーも、コンソールが出す内容（集計・状態・digest）を読めます。生データは含まれません。別の OS ユーザーがいる Mac、または port をループバックの外へ転送する構成では、`--require-login` を使ってください。
- 別のタブ・別のサイトのページは、読むことも書くこともできません（CORS を出さず、Host を検査する）。実ブラウザで確かめたのは headless の Chromium（r1254）だけです。
- 閲覧は監査に記録しません（書込みと拒否だけ）。匿名の読取りに速度制限はありません。
- `/api/%2e%2e/...` のような経路で、`console/dist` の中の静的ファイルが開くことがあります。`dist` の外へは出られません。`dist` は元から配信される公開物です。
- 絶対 URI 形式のリクエストは、authority の名前が別でも Host が正しければ、匿名の読取りとして通ります。ブラウザはこの形を送りません。
- Firefox・WebKit では確認していない。Chromium（headless）だけ。Intel Mac・他の OS でも確認していない（macOS arm64 だけ）。loopback 以外からの接続は範囲外です。
- 画面の文言は英語です（日本語化は未実施）。
- actor の id の検証規則は、まだ `actor-add` にありません（任意の文字列を受けます）。匿名の閲覧者の id `(anonymous)` は、そのまま actor として登録できないように扱っています（ログインを拒否します）。
- 登録ファイルの検査（Y11）は、`stat` の後に別に読む作りです。検査したファイルと読むファイルが同一とは限らず、所有者（uid）と親ディレクトリの権限は見ません。`.factory/operator/tokens/` が 0777 なら、別のユーザーが rename で差し込める窓が、マイクロ秒の間だけあります。親ディレクトリの緩い権限は `register_actor` が 0700 に直します。同じ UID の攻撃者は、`native` の論理分離の範囲外です（この性質は Y11 の前から同じです）。
- 正しい 0600 の実体への symlink の登録ファイルは通ります（壊れた symlink は拒否）。Y11 の前から同じです。
- 画面は「actor が未登録」の旨を示しません。ログインは固定の失敗になるだけです。起動時の案内と、この手順で案内します。
- Temporal の UI は埋め込まない。実行の詳細は Temporal の UI（loopback）を別に開く。
- `native` 実行は同一 UID の論理分離にとどまる。同じユーザーのプロセスは、session や token のファイルを読める可能性がある（[10-security](../../design/10-security.md)）。
- 監査の記録は application 上の追記専用で、外部の WORM ではない。
- npm の監査の記録（`console/AUDIT.md`）は 2026-11-20 のもの（286 packages、脆弱性 0 件）。その後に Y07 が加えた Playwright の 3 packages（`@playwright/test`・`playwright`・`playwright-core`、lock は計 289 packages）は監査していない。再作成は `make console-audit`（ネットワーク使用）で、人が行う。
- Y05 の「実行中」は台帳の記録に基づく。Temporal には問い合わせていないため、プロセスが生きているかは分からない。
- 実利用者での使い勝手は確認していない。

## 9. 確認状況

印の意味：◎ 実行、○ 記録、△ 記述（定義は README の「確認状況の印」）。

| 手順 | 印 | 根拠 |
|---|---|---|
| `make console-setup`（依存の取得） | △ | 人が実行する手順。M7 では実行の記録が無い（`console/node_modules` は既にある） |
| `factory console serve`（既定） | ◎ | Y01・Y08 の統合検査、Y10 の e2e が子プロセスとして起動 |
| `factory console serve --require-login` | ◎ | Y10 の `require-login.spec.ts`、Y08 の統合検査 |
| `console serve` の前提不足（台帳が無い、登録ファイルがあるのに壊れている、`--require-login` で actor が無い）→ 終了 4 | △ | コードの記述（`console/app.py`、`console/cli.py`）。Y11 の `make verify` は拒否の経路を含む（S2 62/62）。実機の記録は無い |
| actor 未登録でも既定の閲覧で起動し、後から登録するとログインできる | ◎ / ○ | ◎ `tests/integration/test_y11_open_start.py::test_a_console_without_actors_starts_shows_everything_and_signs_nobody_in`、`::test_an_actor_registered_after_the_start_signs_in_and_operates_without_a_restart`（Y11 の `make verify`、終了 0）。○ 実サーバで、再起動なしの登録からのログインを確認 |
| 登録ファイルが壊れた・権限が緩くなった運用中の状態で、ログインと書込みが 503、読取りは 200 | ◎ | `tests/integration/test_y11_open_start.py::test_a_registry_that_goes_bad_while_the_console_runs_fails_closed_and_reads_stay_open`（Y11 の `make verify` に含まれる） |
| ログインなしで全画面が読取り専用で見える | ◎ | Y10 の `open.spec.ts`（chromium r1254、14 spec PASS）、Y08 の `make verify` |
| 匿名の書込みが 401、agent が 403 | ◎ | Y08 の `make verify`（終了 0）、Y10 の security 検査 |
| 別のサイト・DNS rebinding の拒否（ブラウザから） | ◎ | Y10 の `attack.spec.ts`、実 DNS rebinding が 403 `bad_host` |
| ログイン・概要・モデル・release・pipeline・停止と解除・ログアウト | ◎ | `flow.spec.ts`（chromium、Y10 の記録） |
| agent の読取り専用 | ◎ | `agent.spec.ts`（chromium）、Y01・Y02 の検査 |
| CSRF・Origin の拒否（ブラウザから） | ◎ | `attack.spec.ts`（chromium）、X30（実 HTTP） |
| 画面の走査（生データの非表示） | ◎ | `scan.spec.ts`（匿名・人・agent） |
| `console-check` | ◎ | evidence Y03〜Y07・Y09・Y10（exit 0） |
| `console-e2e` | ◎ | evidence Y10（exit 0、14 spec ok）、log の PASS。Y07 の記録も残る |
| permit の発行・失効、review の保留・却下の画面操作 | △ | API の検査（Y06）は ◎。画面からの実操作は記録が無い（`flow.spec.ts` が実ブラウザで通したのは停止と解除） |
| `factory console openapi` | ◎ | Y01 の統合検査（`tests/integration/test_y01_console_app.py`）が、標準出力と `--output` の両方を実行 |
| `make console-build`（dist を作る） | △ | 記述。M7 の記録では `make console-build` を実行していない（ネットワークと Node を使う手順のため） |
| dist が無いときの `GET /`（404 `not_found`。`--require-login` では 401） | — | K06 の作業中に、fixture の project で確かめた。repo の記録・テストには入っていない（印を付けない理由） |
| session の失効（操作がないまま 900 秒、ログインから 3600 秒） | ○ | 実機の記録（C17）：ログインの応答の `expires_in_s` 899。失効の上限は `console/auth.py`（900 秒の無操作、3600 秒の絶対時間） |
| agent の token で kill switch の停止を送る → 403 | ○ | 実機の記録（C18）：`read_only_role` |
| 2 つ目の `console serve`（port 使用中） → 終了 5 | ○ | 実機の記録（C19）：`port_busy`、何も変えずに拒否 |
| `permit actor-add`（非対話で実行） → 終了 64 | ○ | 実機の記録（C37）。対話端末での作成は記述のみ（△） |
| Firefox・WebKit・Intel Mac | — | 未確認 |
