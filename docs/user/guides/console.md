# 管理コンソールの手順書（起動・閲覧・操作・検査）

ブラウザで、Getting Started・概要・ケース・モデル・release・推論・監視・台帳・操作・pipeline・検索（パラメータ探索）・開発・非同期 job の進み具合を見ます。quick の実行、MLflow の実験、評価の報告、データと記録、実行の時系列も読めます（[4.9](#49-開発実験推論の記録を読む)）。**ログインはありません。閲覧も操作も認証なしです。** 停止・解除・取消・review の操作は、起動時に決まる「操作の主体」（登録済みの人の role を持つ actor）の権限で行います。**状態の正本は台帳と証拠であり、コンソールは表示と操作の入口にすぎません。** 既存のダッシュボード（`factory dashboard build`）・審査画面（`factory permit serve`、:8200）・CLI は残っていて、どれも同じ元データを使います。

管理コンソールは、**状態を見るための画面**と、少数の**開いている操作**の入口です。機械学習の作業の主な入口は Claude Code で、コンソールはそれを補助する画面です。画面の言語は英語と日本語を切り替えられます（[4.7](#47-表示の言語英語日本語)）。

> [!CAUTION]
> **このMacの、`127.0.0.1:8300` に届く任意のプロセスが操作できます。** 別のユーザーのプロセス、Claude Code（agent）が実行する `curl` も含みます。人かどうかは区別されません。これは安全な仕組みではありません。このMacの利用者が、その限界を受け入れて使う検証用の入口です（[3 章](#3-操作の限界必ず読む)）。
>
> 単一の利用者が、このMacだけで使います。ポートを外へ転送する、リモートから接続する、複数の利用者で使う、といった構成には使わないでください。

確認状況は[末尾](#9-確認状況)にあります（◎ テストまたは記録が実行、○ 手作業の記録で確認、△ 記述のみ）。

## 画面を見ながら使う（クイックツアー）

この節の画像は、e2e の fixture（小さな**合成データ**のプロジェクト）で動かしたコンソールを撮ったものです。**実データでも、実際の学習の結果でもありません。** 画像の中の値（例：`0.4 usd`、`0.64`）は fixture の値です。画像の日付は撮影した時刻です。画面の日本語と英語の文言は、コンソールが自分で表示している文言です（この文書の訳ではありません）。

**画像が無い画面があります。** 画像は、クイック・トラッキング・評価・データとレポート・活動の画面を加える前に撮ったもので、左の一覧（ナビ）にこの 5 画面は写っていません。この 5 画面と、実験 loop の詳細、推論の内訳の画像はありません。使い方は [4.9](#49-開発実験推論の記録を読む) の文章で説明します。

先に読んでください（詳しくは [3 章](#3-操作の限界必ず読む)）。

- **このコンソールにはログインがありません。** 閲覧も操作も認証なしです。
- **`127.0.0.1:8300` に届くプロセスは、誰でも操作できます。** 同じ Mac の別のプロセスや、Claude Code の agent が実行する `curl` も含みます。人かどうかは区別されません。
- **permit（配備許可）の発行・失効は、このコンソールにはありません。** CLI の `factory permit issue` と `factory permit revoke`、または審査画面（`factory permit serve`、:8200）で行います。

1. **起動して、ブラウザで開く。** 次のコマンドで起動し、ブラウザで `http://127.0.0.1:8300/` を開きます。止めるときは Ctrl-C です（[2 章](#2-起動)）。

   ```bash
   uv run factory console serve
   ```

   画像は、操作の主体を `--as <actor-id>`（登録済みの人の actor）で指定して起動したコンソールで撮りました。登録された人の actor が無いとき（または複数あって `--as` が無いとき）は、コンソールは閲覧のみで起動し、上の帯は「操作は開放されています」ではなく「閲覧のみ」（英語表示では `Read-only.`）になります（理由と直し方は [2.1](#21-操作の主体起動時に決まる)）。

2. **はじめに（Getting Started）を読む。** 左の一覧の先頭です。できること・できないこと、3 分の案内、操作のしかたが書かれています。

   ![はじめの画面。上に「操作は開放されています」の帯があり、左の一覧の先頭に「はじめに」、本文に「できること」「できないこと」の箇条書きがある](images/console/01-getting-started.png)

   見る所：「できないこと」。受入評価は実行できず、モデルの昇格や配備（Blue/Green の切替え）も行えない、と書かれています。画像の「配備許可（permit）の発行・失効は、このコンソールでは行えません」の行にある `factory permit issue` と `factory permit revoke` は、コンソールの操作ではなく CLI のコマンドです。permit の発行・失効は CLI（その CLI は操作者の token が要ります）と審査画面（:8200）で行います。コンソールは token を使わず、入力欄もありません。

3. **概要で全体を見る。** 操作の主体、kill switch の状態、プロファイル、予算が出ます。値には「測定済み」か「未測定」の印が付きます。

   ![概要の画面。操作の主体 operator、役割 model_operator、状態の欄に「測定済み」の印、予算の欄に「未測定」の印が見える](images/console/02-overview.png)

   見る所：印の意味。「未測定」は測っていないという意味で、0 ではありません。

4. **Project と Model を選ぶ。** 上部の「プロジェクト」のドロップダウンから、ケースを選びます。プロジェクトを選ぶと、その隣に「モデル」のドロップダウンも出ます（画面の幅が狭いと下へ折り返します。手順 1〜3 の画像では、まだプロジェクトを選んでいないので「モデル」は出ていません）。選んだ値は URL の問い合わせだけに残り、サーバーには保存されません（[4.1](#41-project-と-modelケースの絞り込み)）。

   ![モデルと候補の画面。プロジェクトは anomaly、モデルは「anomaly のすべてのモデル」。kill switch はプロジェクトで絞られないという「全体の情報」の注記が出ている](images/console/04-models-project-selected.png)

   見る所：ケースに属さない情報には「全体の情報」と出ます。絞れないものを、絞ったように見せることはしません。

5. **説明チップ ⓘ を開く。** 見出しや項目名の横の小さな ⓘ に Tab で移り、Enter か Space を押すと説明が開きます。Esc で閉じます（[4.2](#42-説明チップ画面の言葉の意味を読む)）。

   ![説明チップが開いた操作の画面。停止の ⓘ の説明が出ていて、見出しは Stop (kill switch)、項目は意味・見方・注意・何が起きるか・誰が実行できる、の順に見える](images/console/05-explanation-chip-open.png)

   見る所：説明は記述です。合否や配備の判断の根拠にはなりません。

6. **言語を切り替える。** 上部の「Language / 言語」の欄を、ドロップダウンから選びます（English と 日本語）。選んだ言語は URL の `lang` だけに入り、保存されません（[4.7](#47-表示の言語英語日本語)）。

   ![英語表示の画面。ヘッダーの言語が English になり、帯が「Operations are open: they run as operator (model_operator)」と英語で出ている。左の一覧も英語](images/console/06-language-select-en.png)

   見る所：台帳と API の値（状態名、digest、コマンド）は、言語を替えても英語のままです。

7. **図を「表で表示」に切り替える。** 図の見出しの下の「表で表示」を押すと、同じ値が表になります。「図で表示」を押すと図に戻ります。

   ![ケースごとの候補数の図。図の見出しの下に「表で表示」のボタンがあり、anomaly の棒が 6、fraud などが 0 と書かれている](images/console/03-cases.png)

   ![探索の試行の値を表にした画面。列は 値（dev値、dev_metric）、95%区間の下端と上端、採用または保持。区間は「区間の記録なし」と書かれ、「図で表示」のボタンがある](images/console/14-chart-as-table.png)

8. **操作の画面で、kill switch の停止の確認の段まで進む。** 「操作」を開き、停止の「理由」に 3〜200 文字の 1 行を入れて、「確認へ進む」を押します。確認の段には、何が起きるか、誰が実行するか、戻せるか、監査に残るものが出ます。**「すべてを停止する」を押すまで、何も送信されません。** やめるときは「戻る」を押します。

   ![操作の画面の停止の欄。理由の入力欄があり、下の「確認へ進む」のボタンは理由が空の間は灰色に見える](images/console/07-operations-open.png)

   ![停止の確認の段。kill switch をただちに設定することと、実行中のジョブを止めることの説明、理由の一行、「戻る」と「すべてを停止する」のボタンが見える](images/console/08-operations-confirm.png)

   この画像は確認の段で撮りました。「すべてを停止する」は**押していません**。停止は工場全体に効き、誰かが再開するまで新しい作業を拒否します。解除には理由が要り、止めた job は解除しても再開されません。試しに押す操作ではありません。

9. **台帳・パイプライン・検索・推論を見る。** 台帳は予算の予約と上限、パイプラインは workflow の状態、検索は Optuna の試行、推論は呼び出しの集計です。

   **台帳**：予算の予約と上限、claude cost の値を見ます。

   ![台帳の画面。予算の表に limit 10、committed 0.4、held 0、remaining 9.6 の行があり、claude cost held usd の値は「未測定」と出ている](images/console/09-ledger.png)

   **パイプライン**：Temporal サーバーの状態と、workflow の一覧を見ます。撮影した fixture では、サーバーは stopped で、その旨が注記されています。

   ![パイプラインの画面。Temporal サーバーは stopped と表示され、「下の workflow の状態は、各 workflow の台帳の記録によるもので、Temporal 自身の履歴によるものではありません」と注記されている](images/console/10-pipelines.png)

   **検索**：ナビの「検索」（画面の見出しは「パラメータ探索」）です。Optuna の試行で、dev の値は「楽観的」と表示されます。受入評価の結果ではありません。

   ![パラメータ探索の画面。上に「探索で選ばれた値は楽観的です」の注意があり、探索の数 1、ケース forecast の探索の情報が見える](images/console/12-search.png)

   **推論**：件数、遅延、エラーの集計です。リクエストの入力と予測値は表示されません。この下に、候補・release・backend 別の内訳、job の結果の件数、説明の状態が続きます（下の画像には写っていません）。

   ![推論の画面。「集計のみ: リクエストの入力と予測値は表示しません」と書かれ、応答の遅延の棒グラフ（p50 と p95）が見える](images/console/13-inference.png)

10. **データが無い画面の読み方。** 「データなし」は、その図に描く記録が無いという意味です。「未測定」は測っていないという意味です。どちらも 0 ではありません。未測定の値は、0 や空欄では表示しません（[4 章](#4-画面)）。

    ![監視とレビューの画面。図の枠に「データなし」と書かれ、表の verdict の値は「未測定」（not measured）になっている](images/console/15-empty-state-monitoring.png)

### うまくいかないとき

- 画面が空白になる、または 404 の `not_found` が出る → `console/dist` がまだ無い可能性があります。`make console-build` で作ります（[1 章](#1-準備)）。
- 上の帯が「閲覧のみ」（英語表示では `Read-only.`）→ 操作の主体が決まっていません。理由と直し方は [2.1](#21-操作の主体起動時に決まる) にあります。
- 停止の確認の段を開いた直後は、確認のボタンが押せません（開いてから 600 ms の間）。少し待ってから押してください（[5 章](#5-操作)）。
- 操作で 403 が返る → 操作の主体の役割が、その操作の表に合っていません（[2.1](#21-操作の主体起動時に決まる) の注意）。`business_owner` は審査の役割で、コンソールの操作の役割ではありません。
- 概要・ケース・release・監視・台帳などが読み込めず、API が 503（`dashboard_unavailable`）を返す → 制御台帳か、`.factory` の下の `runtime/`・`events/predictions/`・`reports/`（評価・drift・batch の出力）・`replays/` に、シンボリックリンクや通常のファイルでないもの（FIFO など）がないか確かめます。`contracts/cases/<case>/data.yaml`・`evaluation.yaml` の場所が通常のファイル（またはそれを指すリンク）であることも確かめます。コンソールは、そのようなファイルを開きません。画面は、どのファイルが原因かを示しません。普通のディレクトリとファイルに戻すと、次の読み込みから表示されます。
- route、Temporal の状態、ケースの契約が「読めない」と出る → `.factory/runtime/routes/`、`.factory/temporal/server.json`、`contracts/cases/` に、通常のファイルでないものがないか確かめます（`.factory` の下では、シンボリックリンクも読みません）。
- 画面全体や停止の操作が応答しなくなる → 通常のファイルでないもの（FIFO など）を読もうとした要求が残ると、コンソール全体が止まることがあります。特に操作は、`contracts/policy/operations.yaml`、制御台帳の横のファイル、`.factory/temporal/server.json`（workflow の取消）の種類を確かめずに読みます。原因のファイルを普通のファイルに戻し、コンソールを起動し直します。

## 1. 準備

| 項目 | 内容 | 確認 |
|---|---|---|
| Node | 22.13 以上・25 未満（`package.json` の `engines`。`node -v` で確認）。**人が導入する**（`setup` は導入しない） | ◎（この環境は Node 22.14.0） |
| npm | 10 以上（Node に付属） | ◎（11.4.2） |
| 依存の取得 | `make console-setup`（ネットワーク使用。`npm ci --ignore-scripts`、lockfile どおり） | △（人が実行する手順） |
| 画面の本体（`console/dist`） | `make console-build`（`npm run build`）で作る。`console/dist` は gitignore 対象で、repo に入らない。無いと画面（HTML）は出ない（2 章） | △（`make console-build` の実行の記録は無い） |
| Chromium | 実ブラウザ検査にだけ要る。`npx playwright install chromium`（ネットワーク使用・一度だけ） | ◎（この環境では r1254 を使用） |
| 台帳と初期設定 | `make setup PROFILE=lite` が済んでいること（制御台帳 `.factory/control.sqlite` がある） | △（台帳が無いと `console serve` は終了 4 で止まる） |
| 操作の主体（actor） | **閲覧だけなら登録は要りません。** 操作をするには、**人の role** を持つ actor が 1 件あるか、`--as` で指定できる actor が要ります（2 章）。登録は `uv run factory permit actor-add --actor-id <id> --role <role>`（対話端末で実行。token は一度だけ表示）。**登録は起動時に読まれるので、登録の後はコンソールの再起動が要ります** | △（`permit actor-add` を対話端末で実行した記録は無い）。主体の解決そのもの（登録を読む、`--as`、閲覧のみでの起動）は ◎（開発者向け：`tests/integration/test_y11_open_start.py`、`tests/integration/test_y20_console_open.py`。登録はこれらの試験が `register_actor` で行う） |
| actor の token | `/v1/jobs`（非同期の推論）などで使う。**コンソールは token を使わない**（入力欄も無い） | △（コンソールの試験では、token を使わないことを確かめる。`/v1/jobs` の経路の確認は別の手順書） |

依存が無いときは、コンソールの検査が理由つきで止まります（成功を装いません）。例：`console_deps_missing`（`make console-setup` を実行）、`node_missing`（人が Node を導入する）。

## 2. 起動

```bash
uv run factory console serve                      # 既定：127.0.0.1:8300。閲覧も操作も認証なし（操作の主体は起動時に決まる）
uv run factory console serve --as <actor-id>      # 操作の主体を、登録済みの人の actor に指定する
uv run factory console serve --port 8310          # 別の port（使用中なら他のプロセスには触れず失敗する）
```

- ブラウザで `http://127.0.0.1:8300/` を開きます。ログインの画面はありません。止めるときは Ctrl-C。
- `--host` に指定できるのは loopback の値だけ（`127.0.0.1`、`localhost`、`::1`）。それ以外は拒否されます（終了 64）。
- 推論の API（`:8000` の router、`:8101`・`:8102` の worker）とは別のプロセス・別の port で動きます。
- 起動の行には、今の操作の主体が出ます（コードの記述どおり）。例：`console listening on http://127.0.0.1:8300 (loopback only; no login; operations run as <actor-id> (<role>); anyone who reaches this port can operate)`。主体が無いときは `READ-ONLY: no operating subject` と、直し方が出ます。

### 2.1 操作の主体（起動時に決まる）

主体は起動のときに 1 つだけ決まり、その後の書込みのたびに登録を読み直して確かめます。

| 状況 | 起動 | 操作 |
|---|---|---|
| `--as <actor-id>` で、登録済みの人の actor を指定 | 起動する | その actor の role で操作する |
| `--as` を省略し、登録済みの人の actor がちょうど 1 人 | 起動する。自動で選んだ旨を表示する（`auto_selected`。`--as` で固定できる） | その actor で操作する |
| 登録が 1 件も無い（ファイルが無い・空） | **閲覧のみ**で起動する | 無効。理由 `no_actor_registered`、対処 `factory permit actor-add` |
| 登録はあるが、人の actor が無い（agent・service だけ） | 閲覧のみで起動する | 無効。理由 `no_human_actor` |
| 人の actor が複数あり、`--as` が無い | 閲覧のみで起動する | 無効。理由 `several_human_actors`、対処 `--as <actor-id>` |
| `--as` が未登録の actor を指す | **起動を拒否**（終了 4、`subject_unknown`） | — |
| `--as` が agent・service の actor を指す | **起動を拒否**（終了 4、`subject_not_human`） | — |
| 登録ファイルが壊れている・権限が 0600 でない | **起動を拒否**（終了 4） | — |
| 起動の後に、その actor が登録から消えた、または role や token が変わった | 書込みは 403 `subject_changed`。コードは毎回の書込みで登録を読み直して起動時の値と比べるので、登録を起動時の状態に戻せば、再び書込みが通る | 登録を起動時の状態に戻す。主体を変えたいときは、コンソールを再起動して `--as` などで決め直す（画面の対処の文言は「restart the console」） |

`GET /api/me` は、`can_operate`、主体の `actor_id` と `role`、できない理由（`reason`）と直し方（`remedies`）を返します。

> [!WARNING]
> **`business_owner` の actor を 1 件だけ登録すると、主体として解決され、画面は「Operations are open」と出ます。しかし、5 つの操作はすべて役割の表で 403 になります。** `business_owner` は permit の審査（承認）の役割で、コンソールの操作の役割ではありません（`contracts/policy/operations.yaml`：停止・解除・取消は `model_operator`・`factory_admin`、review は `reviewer`）。コンソールで操作するには、`model_operator` か `factory_admin` の人の actor（停止・解除・取消）、または `reviewer` の人の actor（review）を登録してください。画面の上部の帯（「Operations are open」または「Read-only」）も、同じ答えを示します。

### 2.2 終了コード（起動を拒否したとき）

| 終了 | reason | 意味 | 対処 |
|---|---|---|---|
| 64 | `host_not_loopback`・`bad_port` | `--host` が loopback ではない、または port が範囲外 | loopback の値、1〜65535 の port を指定する |
| 3 | `no_project_root` | このディレクトリがプロジェクトのルートではない | プロジェクトのディレクトリで実行する |
| 4 | `actor_registry_permissions` | 登録ファイルの権限が 0600 ではない | ファイルの権限を 0600 に直す（場所は `.factory/operator/tokens/actors.json`） |
| 4 | `actor_registry_invalid` | 登録ファイルがあるのに壊れている（JSON でない・形が違う・role が不正・ディレクトリ・壊れた symlink など） | 登録ファイルを確かめる。無ければ作り直す（`factory permit actor-add`） |
| 4 | `subject_unknown`・`subject_not_human` | `--as` が未登録、または agent・service を指している | 登録済みの人の actor を `--as` で指定する |
| 4 | `ledger_missing` | 制御台帳が無い | `make setup PROFILE=lite` を実行する |
| 4 | `ledger_unavailable`・`ledger_invalid`・`ledger_audit_broken` | 制御台帳を開けない、形が違う、または承認の監査の連鎖が検証できない | 台帳のファイルを確かめる（`uv run factory db verify`、`uv run factory permit verify`） |
| 5 | `port_busy` | port が使用中 | `--port` で別の port を指定する（何も変えずに終わる） |
| 6 | `bind_failed` | port を開けない（使用中以外の理由） | 別の port を指定する |

## 3. 操作の限界（必ず読む）

- **ログインがありません。** 誰が操作しても、操作の主体（起動時に決まった actor）の名前で記録されます。コンソールは、人かどうかを確かめません。
- **このMacの任意のプロセスが操作できます。** `127.0.0.1:8300` に接続できれば、別のユーザーのプロセスでも、Claude Code の agent が実行する `curl` でも、kill switch の停止・解除、job と workflow の取消、review の保留・却下ができます。HTTP だけでは、人と agent を区別できません。
- Claude Code の hook（`console_write_attempt`）は、agent からコンソールの書込み API への直接の POST を補助的に拒みます。`bash -c` などで迂回でき、誤検知もあります。**保証ではありません。**
- 操作の主体は、登録ファイル（`.factory/operator/tokens/actors.json`）から決まります。同じユーザーのプロセスは、このファイルを編集できます。
- **防げるもの**：別のサイトのページからの操作（Origin・CSRF・CORS なし）、DNS rebinding（Host の検査）、permit の書込み（コンソールには無い）、生データの表示、監査の欠落（監査の意図行が書けなければ、操作は実行しない。`stop` を除く）。
- **防げないもの**：このMacの、同じ loopback に届くプロセスによる操作。agent の `curl` による自己承認（policy は人の役割を要求しますが、コンソールは呼び出し元を認証しません。コンソールで実行できるのは停止・解除・取消・review の保留・却下だけで、permit の承認や評価の実行はできません）。ポートの転送（外からも操作できるようになる。コンソールは loopback だけに束縛し、転送は禁止している。起動時に検査できるのは束縛だけで、転送するかどうかは利用者の責任です）。
- この限界は、決定の記録 **D-3**（2026-11-23）で、人が受け入れたものです（開発者向け：ADR-0073）。

## 4. 画面

ナビは 18 項目です（先頭が Getting Started）。

| 画面 | 見るもの | 操作 |
|---|---|---|
| Getting Started（`/getting-started`） | このコンソールで何ができ、何ができないか。3 分の案内、画面の地図、読み方、操作のしかた、用語集への入口 | なし |
| 概要（Overview） | 状態、予算、kill switch、起動中の process。直近7日に作成された quick の run の数と、MLflow の実験の数（削除済みと既定の実験を含み、トラッキングの画面の件数と同じ）。測れないときは「未測定」と理由を示し、0 とは示しません（quick の run のディレクトリが無いときは、測った 0 です） | なし（kill switch の操作は「操作」の画面） |
| ケース（Cases） | 6 ケースの契約と現在の候補。ケースの詳細（`/cases/:case`）は pipeline の段階と候補への移動。読めない（拒否した）候補の文書があると、どのケースのものか分からないので、全ケースの候補の数と最新の候補を「拒否」と示します。Model で絞った画面の件数は「未測定」になり、空の一覧を「無い」とは書きません | なし |
| モデル／候補（Models） | 候補の一覧。詳細（`/models/:digest`）は digest、registry version、Model Card の要約、説明の要約、推論 backend、系統図、記録された dev 指標（楽観的。記録が無いときはその理由）。読めない説明の報告があると、どの候補のものか分からないので、説明の件数は「拒否」になります。状態は、読めた報告に unfaithful があるときだけ示し、他は「拒否」として、読めた報告の状態を注記します | なし |
| release／配備（Release） | Blue/Green、A/B、permit、route 世代。詳細（`/releases/:release`）は操作の履歴 | なし |
| 推論（Inference） | 件数・遅延・エラーの集計と、その下に、応答した試行の候補・release・backend 別の内訳（試行・正常応答・エラー・timeout・拒否の件数と、正常応答の遅延。live と simulated は別の行）、バッチと非同期の推論 job の結果（保存先・ケース・状態ごとの件数だけ）、候補ごとの説明の状態（添付された説明報告の最も悪い状態。unfaithful は unfaithful と示します）とオンラインの説明の要求の件数。要求ごとの記録、入力、予測は出しません。backend は試行の記録には無く、候補の文書が記録しているものを示します。予約の前に拒否された要求は記録が無いので数えません。説明は診断で、原因や採否の根拠にはなりません。保存先が読めないときは「読めない」「拒否」と示し、「無い」や 0 とは示しません。割り当てられない記録があるときは件数を下限と示し、割合と遅延を出さないことがあります。記録が多すぎるときは、内訳を一部も出さず、その旨を示します | なし |
| 監視・人（Monitoring and review） | drift、feedback、review queue（件数と状態だけ。入力・ラベルは出ない） | なし |
| 台帳（Ledger） | job、予算の予約、イベント | なし |
| 操作（Operations） | kill switch の状態。停止・解除、job の取消、workflow の取消、review の保留・却下。permit の一覧（閲覧のみ） | §5 |
| pipeline（Pipelines） | Temporal の workflow の stage ごとの状態、cache hit、所要時間、RSS。詳細は `/pipelines/:workflow` | なし |
| 検索（Search。画面の見出しは「パラメータ探索」） | Optuna の study（trial 表、目的値の推移、範囲、最良 trial）。実験の詳細は `/experiments/:request` | なし |
| 開発（Development） | 実験 loop・開発 loop の進行（仮説、trial、予算、停止理由）。実験 loop の詳細（`/development/:loop`）は、提案ごとの結果（採用・維持・失敗・拒否など）と拒否の理由コード、dev の値と区間（楽観的）、停止理由、パラメータ探索の trial と推移。仮説の文は自由記述なので表示せず、内容の marker と文字数だけを示します。パラメータの値は、loop が調整できる範囲の内側のときだけ表示します。保存されていて読めない項目は「読めない」と示し、「記録なし」と区別して、そのイベントを数えます。使えないイベントがあるときは、それに依る件数を拒否し、結果の無い提案を「不明」と示します。仮説として持てない値は「有効でない」と示して表示しません。伏せた値と一覧の上限で省いた数も示します。探索するかどうかを読めない loop や読めない判定があるときは、「探索なし」「採用なし」とは示さず、不明と示します | なし |
| 非同期 job（Inference jobs） | 非同期 job（`/v1/jobs`）とバッチ job の状態。詳細は `/jobs/:job` | なし |
| クイック（Quick） | `factory quick run` の実行（run）の一覧（`/quick`）と詳細（`/quick/:run`）。10の手順の状態、分割と探索の件数、ダミー・線形との比較の判定（better・worse・no_detectable_difference・inconclusive の4語）と区間、警告、重要度、台帳の監査イベント、実行のコマンド（文字列だけで、コンソールは実行しません）。dev の評価だけで、受入・permit・配備・Registry には接続しません。MLflow に同じ名前の実験があれば、詳細からトラッキングの実験の画面へ移れます（無い・読めないときは、その状態を示します） | なし |
| トラッキング（Tracking） | MLflow に記録された実験の一覧と Model Registry（`/tracking`）、実験ごとの run（`/tracking/:experiment`）、run の詳細（`/tracking/runs/:run`。指標の最新の値と記録点、パラメータ、タグ）。quick の実験は quick の詳細へリンクします。知っている名前と値だけを表示し、path や artifact の場所は出しません（それ以外は marker か件数だけ）。dev と valid の値は「楽観的」と示します。MLflow の保管庫を読み取り専用で開き、書き換えません | なし |
| 評価（Evaluations） | 評価器の報告の保管場所にある評価報告と、受入評価の受付の行（`/evaluations`）、報告の詳細（`/evaluations/:report`）。記録された判定の語（pass・fail・inconclusive）と理由コード（同じコードは1回）、指標と区間、slice の判定、受付の行、その報告を名指しする permit を示します。報告は digest が内容と一致するものだけ内容を示します。ただし digest の一致は内容だけの確認で、誰が作ったかは分かりません。受付の行がすべて一致し、test hook の記録が無い報告だけを、評価器が受入の分割で計算した値と示し、それ以外には警告を出します。理由の文章、slice の値、保存された予測と評価ラベルは出しません。受入評価の実行も permit の発行・失効もしません | なし |
| データとレポート（Data & Reports。`/data`） | データの manifest（出典・ライセンス・fileの SHA-256・件数）、Data Card と Model Card の有無と節の見出し、`factory report case` と `factory report replay` が記録した手順の状態。manifest の SHA-256 は記録された値で、コンソールはデータの file を開いて照合しません。操作者の領域は、そこに記録された file の数だけを示します。カードの本文は表示せず、認識できる見出しと、カードが名指しする候補の digest だけを示します。`factory smoke` と `factory demo` を直接実行しても手順の記録は残らないので、ここには出ません。手順の「完了」はコマンドの成功の記録で、評価の判定ではありません。未生成・未実施・記録なし・0 を区別し、読めないものは読めないと示します。取得・分割・カードの作成・実行はせず、コマンドを文字列で示すだけです | なし |
| 実行の時系列（Activity。`/activity`） | 記録された実行を、新しい順の1つの一覧で示します：quick の run、pipeline の実行（workflow の実行ごとに1行。リンクの workflow の画面は最新の実行を表示します）、tuning（パラメータ探索を記録した実験 loop）、実験 loop、バッチ job、非同期 job、ケースの実行の手順の試行（1行は1回の試行で、実行全体ではありません）、受入評価の受付の行（受付の状態だけで、判定は示しません）。各行は時刻・種類・状態・ケースと、詳細画面へのリンクです（報告の無い受付の行は、リンクがありません）。引数、path、値、イベントの中身は出しません。開発 loop・運用 loop・factory loop、直接実行した `factory smoke` と `factory demo`、受付の前に拒否された受入評価の依頼は並びません。出所ごとに、読めた・存在しない・拒否・読めないと、記録の数・並べた数・並べていない数・読めない行の数を示します。読めない出所は 0 とせず「未測定」「未読」と示し、そのとき一覧は完全ではないと書きます。1つの出所で並べるのは新しい 2000 件（quick は 500 件）までです。使える時刻の無い行は最後に並べ、時刻は作りません。開始や停止はしません | なし |

値には状態（測定済み／未測定とその理由／拒否）と出所が付きます。**未測定の値は 0 や空欄では表示しません。** 全画面を走査して、生のデータが無いことを確かめています（[7 章](#7-検査開発者と人が行う確認)）。

各画面の例は、[クイックツアー](#画面を見ながら使うクイックツアー)の手順 2・3・7・9・10 にあります。

### 4.1 Project と Model（ケースの絞り込み）

- 画面の上部に **Project** と **Model** の選択があります。Project は **All projects** か、6 ケースのどれかです。Model は、選んだケースの比較モデルです（例：`anomaly` なら `robust-distance`・`iforest`、`fraud` なら `amount-rule`・`logreg-weighted`・`hgb-weighted`・`xgboost`・`lightgbm`）。
- 選択は、**URL の問い合わせ**（例：`?project=anomaly&model=iforest`）だけに持ちます。共有・再読込・戻るで保たれます。サーバーには保存しません。ブラウザに保存するのは、初回の案内の帯を閉じた、という既読だけです。
- ケースに属さない情報（kill switch、全体の予算など）は絞りません。その画面や項目には **「全体の情報（Projectで絞られません）」** と出ます。絞れたのに黙って絞らない、絞れないのに絞ったように見せる、は行いません。
- 未知のケース、そのケースに無いモデル、重複した値は、**All projects** に戻し、その旨を示します（黙って変えません）。
- Project は、台帳の新しい実体ではありません。ケースの絞り込みです。複数のケースをまとめる単位は、ありません。

画面の例は、[クイックツアー](#画面を見ながら使うクイックツアー)の手順 4 にあります。

### 4.2 説明チップ（ⓘ）：画面の言葉の意味を読む

見出し、表の列の名前、項目名、フォームの名前、操作の横にある小さな **ⓘ** のボタンが、説明チップです。押すと、その言葉の説明が開きます。説明は、画面の言語（4.7）に従って英語と日本語で示します。リソース名・列のキー・指標名（CLI と API の名前と同じにするため）は、言語に依らず英語のままです。

- **開く**：ⓘ に Tab で移り、**Enter** か **Space** を押します。hover だけでは開きません。
- **閉じる**：**Esc**（ⓘ にフォーカスが戻ります）、もう一度ⓘを押す、説明の外を押す、Tab でフォーカスを外へ移す、のどれかです。開くのは同時に 1 つだけです。
- **読み上げ**：ⓘ の名前は「Explain: 用語名」です。開くと、説明が ⓘ の直後に出て、`aria-describedby` で ⓘ に結び付きます。
- **説明の中身**：**意味**（その言葉が何か）、**見方**（どう読むか）、**注意**（読み違えやすい点）、**出典**（設計文書とその節）。操作のチップには、さらに「何が起きるか」「誰が実行できるか」「元に戻せるか」「監査に残るもの」が出ます。
- **表の中は「用語の凡例」が 1 つ**：表の各行にある状態の語・指標名は、行ごとにチップを付けません。表の上の **「Terms in this table」の ⓘ** を押すと、**その表に実際に出ている用語だけ**が、説明つきで並びます。
- **説明が無い言葉は隠しません**：用語集に説明が無い言葉には、「この用語の説明は、用語集にまだありません」と出ます。
- **説明は記述です。** 合否、配備してよいか、原因の根拠にはなりません。

画面の例は、[クイックツアー](#画面を見ながら使うクイックツアー)の手順 5 にあります。

説明の文言は 1 か所にあり、各項目は設計文書の節を指します。日本語の説明は、人の確認が要ります（[8 章](#8-限界)）（開発者向け：`console/src/glossary/entries/*.json`）。

### 4.3 数値と日時の表示

- **数値**：小数部が**4 桁以上**の数は、**小数第 3 位で四捨五入**して表示します（半分は 0 から遠ざける。10 進の文字列上で丸めます）。末尾の 0 は削ります。例：`0.16569` は `0.166`、`1.0005` は `1.001`、`-0.1255` は `-0.126`、`0.100` は `0.1`。
- 丸めると 0 になる、0 ではない値は **`<0.001`** と示します（0 と見せません）。`0.0004` は `<0.001` です。
- 整数・ID・digest・版・件数・バイト数は変えません。探索のパラメータは、極小の値もそのまま示します。
- **正確な値**は、表示にマウスを載せると出る title（`exact value: …`）と、`data-raw` 属性に残ります。表示だけを変えていて、保存・比較・閾値の判定は元の値のままです。
- **日時**：`yyyy-mm-dd hh:mm:ss (timezone)`、例：`2026-11-23 16:02:04 (JST)`。timezone は**ブラウザの時間帯**です。略称が得られなければ `UTC+09:00` の形、UTC は `UTC` と出ます。
- 日付だけの値（例：`2026-11-15`）は、時刻を作らず日付のまま示します。解釈できない値は `invalid date: <元の文字列>` と示し、空にはしません。
- 経過時間・期間（秒）は、日時ではないのでこの形にはしません。

### 4.4 図（グラフ・図解）

- 図は、手書きの SVG です（外部のグラフ・ライブラリは使いません）。棒（信頼区間のひげつき）、試行の推移、メーター（予算・割当）、段階の流れ、系統図（候補・permit・release）、Blue/Green の図、状態の時系列があります。
- **どの図にも「表で表示」の切替えがあります。** 同じ値の表が出ます。色だけに頼らず、形とラベルで読めます。
- **測っていない値は 0 として描きません。** 欠けとして示します。
- 図が描けない場所には、その旨が画面に書いてあります。例：
  - 候補の詳細の dev 指標の棒：候補の記録に dev 指標も信頼区間も実験の id も無いため、描きません。候補が名指しする追跡の run に記録された dev 指標があれば、表にします（楽観的な値で、受入評価の値ではありません）。探索の画面（試行の推移）へのリンクを置きます。
  - 評価の画面：図は描きません。ケースも指標も単位も異なる記録値を表にします。
  - release の A/B の割合：記録に無いので、描きません。
  - モデル一覧、操作、permit、ジョブの詳細、kill switch：数値の系列が無い、または 1 つの印なので、図は無いと書いています。
  - Tracking の画面：図は描きません。指標の記録点が 2 つ以上あるときは、step の順の表に並べます。
- 探索の試行の推移は、**楽観的な値**の表示を保ちます。試行が 2 つ未満のときは、推移とは言いません。

図の例は、[クイックツアー](#画面を見ながら使うクイックツアー)の手順 7（表への切替え）と手順 10（データなし）にあります。

### 4.5 リンクと詳細画面

- ID・digest・ケース名・モデル名・request・workflow・permit・job は、対応する詳細画面へのリンクです。詳細画面は、`/cases/:case`、`/models/:digest`、`/releases/:release`、`/permits/:permit`、`/pipelines/:workflow`、`/experiments/:request`、`/jobs/:job`、`/quick/:run`、`/tracking/:experiment`、`/tracking/runs/:run`、`/evaluations/:report`、`/development/:loop` です。
- 詳細画面のパンくずで、上位の一覧へ戻れます。リンクは `?project=` を保ちます。
- 移動先が無い、または読めないものは、リンクにせず、理由を示します。

例：パイプラインの workflow の詳細（撮影した fixture の値です。Temporal サーバーは stopped と出ています）。

![パイプラインの workflow の詳細。Temporal サーバーの stopped の注記、状態 failed、ケース anomaly、理由 other、試み 1、新しい学習 0、キャッシュヒット 0 が見える](images/console/11-pipeline-detail.png)

### 4.6 配色

**明るい配色だけ**です（`color-scheme: light`）。OS がダークモードでも、黒い背景にはなりません。kill switch などの状態の帯は、強い色を使いますが、状態は必ず言葉でも示します。

### 4.7 表示の言語（英語・日本語）

- **切替え**：画面の上部の **Language / 言語** のプルダウンで、**English** と **日本語** を選びます。選ぶと、表示の言語が変わり、値・比較・判定は変わりません。
- **URL に持つ**：選んだ言語は URL の問い合わせだけに入ります。`lang=ja` か `lang=en` の形です（例：`http://127.0.0.1:8300/#/models?lang=ja`。コンソールは `#` の後の経路で動くので、`lang` はその後の問い合わせです）。再読込・戻る・共有した URL で同じ言語になります。`lang` が 2 つ以上あるとき（例：`lang=ja&lang=en`）と、`en`・`ja` と完全に一致しない値（大文字の `JA`、`ja-JP` など）は、無視されます。無視されたときは、ブラウザの言語による既定に戻ります。
- **既定**：URL に `lang` が無いときは、ブラウザの言語（一覧の先頭）が `ja`、`ja-…`、`ja_…` で始まれば `ja`、それ以外は `en` です（大文字小文字は問いません）。
- **内部リンク**：リンクで別の画面へ進むとき、`lang` の無い URL に移ると、直前の `lang` が付け直されます（ブラウザの履歴の戻る・進むでは、そのアドレスのまま）。
- **保存しません**：言語は、サーバーにもブラウザの保存領域にも保存しません。ブラウザに保存するのは、Getting Started の帯を閉じた印だけです。バックエンドへの要求にも `lang` は含みません。
- **訳すもの**：コンソールが自分で書く文（見出し、項目名、ヒント、空の状態、ボタン、図の題と凡例、Getting Started、説明（ⓘ）と用語集）は、英語と日本語の両方があります。
- **訳さないもの**：台帳と API の値と識別子（状態名、リソース名、digest、理由の code、CLI のコマンド、ファイルパス）は訳しません。バックエンドが返すエラーの `message` も、バックエンドの文言のまま出ます。だから、言語を替えても、同じ値が同じ形で見えます。
- 数値と日時の形（4.3）は、言語に依りません。

画面の例は、[クイックツアー](#画面を見ながら使うクイックツアー)の手順 6 にあります。

### 4.8 画面の地図（ナビの順）

左の一覧（ナビ）は次の順です。Getting Started の画面の地図も、同じ 18 項目を同じ順で並べます。

| 順 | ナビの表示（日本語） | ナビの表示（英語） | 経路 |
|---|---|---|---|
| 1 | はじめに | Getting Started | `/getting-started` |
| 2 | 概要 | Overview | `/` |
| 3 | ケース | Cases | `/cases` |
| 4 | モデル | Models | `/models` |
| 5 | リリース | Release | `/release` |
| 6 | 推論 | Inference | `/inference` |
| 7 | 監視とレビュー | Monitoring and review | `/monitoring` |
| 8 | 台帳 | Ledger | `/ledger` |
| 9 | 操作 | Operations | `/operations` |
| 10 | パイプライン | Pipelines | `/pipelines` |
| 11 | 検索 | Search | `/search` |
| 12 | 開発 | Development | `/development` |
| 13 | 推論ジョブ | Inference jobs | `/async-jobs` |
| 14 | クイック | Quick | `/quick` |
| 15 | トラッキング | Tracking | `/tracking` |
| 16 | 評価 | Evaluations | `/evaluations` |
| 17 | データとレポート | Data & Reports | `/data` |
| 18 | 活動 | Activity | `/activity` |

操作（停止・解除・取消・review）の部品があるのは「操作」の画面だけです（[5 章](#5-操作)）。

### 4.9 開発・実験・推論の記録を読む

quick の実行、MLflow の記録、評価の報告、データと記録、実験 loop の中身、推論の内訳、実行の時系列を読む画面と欄の使い方です。**どれも読み取りだけです。** コンソールから、学習・探索・quick・バッチは始められません。実行は端末か Claude Code で行います。画面に出るコマンドは文字列で、コンソールは実行しません。

共通の読み方は次のとおりです。

- 記録の保存先が無い、拒否した、読めない、は区別して示します。読めないものを 0 や空の一覧にしません。数えられない件数は「未測定」です。
- 名前や値は、決まった形か決まった語のものだけを出し、他は `text-sha256` で始まる印（marker）にします。形の検査であり、意味は検査しません。列名やクラス名に、データの値を使わないでください。
- Project（ケース）の選択は、クイック・トラッキング・データとレポート・活動の一覧を絞りません（全体の情報です）。評価の一覧と推論の内訳は絞ります。
- 一覧には上限があります。上限を超える分は、並べていない件数を示すか、一部だけであると示します。

#### クイック（`/quick`、`/quick/:run`）

1. 端末で `uv run factory quick run --data <CSV または Parquet> --target <列>` を実行します（[quick の手順書](quick-modeling.md)）。
2. ナビの「クイック」で一覧（run id、状態、課題、主指標、test の値、dummy と linear への判定、作成時刻）を開き、run id から詳細へ移ります。
3. 詳細では、10 の手順の状態、分割と探索の件数、判定と区間、警告、特徴量の重要度（探索の段階のモデルの値）、モデルの族と digest、レポートの場所、台帳の監査イベント、実行のコマンドを読みます。MLflow に同じ名前の実験があれば、トラッキングの画面へ移れます。

- 判定は `better`・`worse`・`no_detectable_difference`・`inconclusive` の 4 語です。dev の評価だけで、受入評価・permit・配備・Registry には接続しません。小さい標本では、偽の `better` が出ることがあります。
- データの行と特徴量の値、レポートの本文、要求と手順ごとのファイル、保存したモデルの中身は出しません。目的変数のクラスの名前は、決まった条件を満たすときだけ件数つきで出ます。レポートは、画面に出る場所のファイルを開いて読みます。

#### トラッキング（`/tracking`、`/tracking/:experiment`、`/tracking/runs/:run`）

1. ナビの「トラッキング」で、MLflow の実験の一覧と Model Registry を開きます。
2. 実験を開くと run の一覧、run を開くと指標の最新の値と記録点、パラメータ、タグが出ます。quick の実験からは、quick の詳細へ戻れます。

- 専用の保管庫（`.factory/mlflow/mlflow.db`）を読み取り専用で直接読むので、MLflow の server を起動していなくても読めます。書き込みの途中は「読めない」と出ることがあります。
- dev と valid の指標は「楽観的」と示します。artifact の名前と場所、path は出しません。登録・昇格・削除はできません。

#### 評価（`/evaluations`、`/evaluations/:report`）

1. 受入評価は人が実行します（[受入評価の手順](../runbooks/acceptance-walkthrough.md)）。この画面を開いても、評価は始まりません。
2. ナビの「評価」で、評価報告の一覧と受付の行を開き、報告の詳細で、判定の語（`pass`・`fail`・`inconclusive`）、理由コード、指標と区間、slice の判定、受付の行、報告を名指しする permit を読みます。

- 台帳が裏づけない報告と、test hook の記録がある報告には、警告が出ます。裏づけが無い報告の値は、誰が計算したかが分かりません。
- 報告が現在も有効な証拠かどうかは、この画面では確かめません。理由の文章、slice の値、保存された予測、評価ラベルは出しません。
- 候補の dev の指標は、モデルの詳細（`/models/:digest`）に「楽観的」の値として出ます。受入評価の値ではありません。

#### データとレポート（`/data`）

1. データの manifest は `make fetch CASE=<case>` と `uv run factory data split --case <case>` が書きます。Data Card は `uv run factory data split --case <case>` と `uv run factory data eda --case <case>` が書きます。
2. ケースの実行の記録は、`uv run factory report case` と `uv run factory report replay` が残します。
3. ナビの「データとレポート」で、manifest（出典、ライセンス、SHA-256、件数）、カードの有無と節の見出し、手順の状態を読みます。

- コンソールが読むカードは、決まった場所のファイルだけです。`uv run factory report cards` の既定の出力先は読みますが、`--out` で別の場所に出したカードは並びません。
- SHA-256 は manifest に記録された値で、データのファイルを開いて照合しません。カードの本文とデータの行は出しません。
- `factory smoke` と `factory demo` を直接実行しても手順の記録は残らないので、この画面の実行の表には出ません。

#### 実験 loop の詳細（`/development/:loop`）

1. ナビの「開発」の一覧か、改善要求の詳細（`/experiments/:request`）で、実験 loop の id を押します。
2. 提案ごとの結果、拒否の理由コード、dev の値と区間（楽観的）、停止理由、パラメータ探索の trial と推移を読みます。

- 仮説の文は表示せず、印（marker）と文字数だけです。開発 loop（`devloop-` で始まる id）の詳細の画面はありません。

#### 推論の内訳（`/inference`）

1. ナビの「推論」で、件数・遅延・エラーの集計の下を読みます。
2. 候補・release・backend ごとの内訳（live と simulated は別の行）、バッチと非同期の推論 job の件数、候補ごとの説明の状態が続きます。

- 要求ごとの記録は出しません。backend は試行の記録には無く、候補の文書の記録です。記録が多すぎるときは、内訳を一部も出しません。
- 説明は診断です。原因や採否の根拠にはなりません。

#### 実行の時系列（ナビの表示は「活動」、`/activity`）

1. ナビの「活動」を開くと、記録された実行が新しい順に 1 つの一覧で出ます。種類は、quick の実行、pipeline の workflow、tuning（パラメータ探索を記録した実験 loop）、実験 loop、バッチ job、非同期 job、ケースの実行の手順、受入評価の受付です。
2. 行から、それぞれの詳細の画面へ移ります。

- 開発 loop、運用 loop、factory loop、直接実行した `factory smoke` と `factory demo`、受付の前に拒否された受入評価の依頼は並びません。
- 受入評価の行は受付の状態だけで、判定は示しません。読めない出所や、並べきれない出所があるときは、一覧は完全ではないと書きます。
- 概要の画面には、直近7日に作成された quick の実行の数と、MLflow の実験の数が出ます。

## 5. 操作

操作は、既存の処理（`policy.decide` と各 module）を呼びます。コンソールは判定を持ちません。

操作の画面の例は、[クイックツアー](#画面を見ながら使うクイックツアー)の手順 8 にあります。

- 操作の主体が解決されていれば、操作の部品は**常に有効**です。解決されていなければ**無効**で、理由と直し方が出ます（2.1）。操作の画面の冒頭の文は、解決されていれば「Operations are open: anyone who can reach this port can run them.」、解決されていなければ「Operations are not available on this console: it has no operating actor, so every control is disabled.」です（閲覧のみで起動した場合）。
- 画面の上部の帯は、主体が解決されているとき、**閉じられない**形で「Operations are open: they run as <actor> (<role>). Anyone who can reach this port can operate.」と出ます。
- 操作の前に、**確認の段**があります。何が起きるか、理由（reason）を確かめてから、確認を押します。確認の段は、開いてから 600 ms の間、確認のボタンが無効です（押し間違いの二重送信を防ぐため）。チップの説明も、確認の段に出ます。
- 操作の結果（完了、取消、拒否の理由）は、画面に残ります（kill switch を切り替えた後も、直前の操作の欄に残ります）。

| 操作 | 必要な役割（操作の主体の role） | 注意 |
|---|---|---|
| kill switch の停止（stop） | `model_operator` または `factory_admin` | 理由（reason）が必須。工場全体に効く。監査の行が書けなくても止まる（この操作だけ fail-open） |
| kill switch の解除（resume） | `model_operator` または `factory_admin` | 理由が必須。止めた job は、解除しても再開されない。監査に残る |
| job の取消（cancel_job） | `model_operator` または `factory_admin` | id を指定して 1 件。実行中の job は、台帳が自分の process だと示す場合だけ止まる。完了した job は取り消せない |
| workflow の取消（cancel_workflow） | `model_operator` または `factory_admin` | Temporal に、workflow 1 件の取消を依頼する。取消の後、実行中の stage の出力は隔離される。取消を取り消す操作は無い |
| review の保留・却下（review_decide） | `reviewer` | 保留（hold）か却下（reject）だけ。理由コードを選ぶ。ラベルの訂正・付与は、審査画面（`factory permit serve`、:8200）で行う |
| permit の発行・失効 | **コンソールには無い** | permit の一覧と詳細は閲覧だけ。発行は `factory permit issue`、失効は `factory permit revoke`（CLI）と、審査画面（:8200）で、それぞれの認証を保って行う |

- **役割の表は変えていません**（`contracts/policy/operations.yaml`）。判定は `policy.decide` が、操作の主体の role で行います。役割が合わなければ 403 と、policy の答えが返ります（その拒否も監査に残ります）。
- 1 つの actor は 1 つの role なので、同じ主体で停止（`model_operator`）と review（`reviewer`）を両方行うことはできません。
- **agent と service の role は主体になれません**（起動が拒否されます）。ただし、agent の `curl` を含む任意のローカルプロセスは、解決済みの主体として操作できます（3 章）。`read_only_role` の 403 は、読取り専用の役割の主体が直接渡された場合の防御で、起動時の解決では起きません。
- **同じ request id の二度目の送信は、一度だけ実行されます**（冪等）。結果は `replayed` として返ります。
- **監査**：すべての操作は、主体の actor id・role・時刻・理由・対象の digest とともに、承認の監査の連鎖に残ります（`via=console_open`。意図の行と結果の行の 2 つ）。検査は `uv run factory permit verify` です。閲覧は監査に残しません。

## 6. 安全の仕組み（何を防ぎ、何を防がないか）

| 防ぐもの | 仕組み | 防がないもの |
|---|---|---|
| 別のサイトのページからの操作（CSRF） | Origin の検査、`Sec-Fetch-Site` の検査、CSRF の二重送信（起動ごとに作る乱数を、cookie とヘッダの両方で送る） | 同じ Mac のプロセス（値は `GET /api/csrf` で取れる。CSRF は認証ではない） |
| 別のサイトからの読取り | CORS を出さない（別のサイトのページは、読むこともできない） | — |
| DNS rebinding | Host を検査する。loopback の名前と束縛した port だけを通す。読取りも書込みも 403 `bad_host` | — |
| 画面への注入（XSS） | 表示は常にエスケープ。本文・画像を表示する部品は無い。CSP は `default-src 'self'` | — |
| 生データ・秘密の表示 | 応答は、許可された項目だけの型（未知の項目は拒否）。SMS 本文・画像・顧客履歴・評価ラベル・秘密・token は、画面にもログにも出ない | — |
| permit の書込み | コンソールに無い（閲覧だけ） | — |
| agent の役割の actor | 主体になれない（起動を拒否）。ただし agent の `curl` は、解決済みの主体として通る | hook は補助（3 章）。`bash -c` などで迂回できる。保証ではない |
| 監査の欠落 | 監査の意図の行が書けなければ、操作を実行しない（`stop` を除く） | — |
| 大きすぎる要求 | 16 KiB を超える要求は 413 | — |
| 同じ操作の二重送信 | request id による冪等 | — |
| このMacの、同じ loopback に届くプロセスによる操作 | **防がない**（受け入れた限界。3 章） | 防げない |

## 7. 検査（開発者と人が行う確認）

| 命令 | 内容 | ネットワーク |
|---|---|---|
| `uv run factory console-check`（`make console-check`） | 型検査（tsc）、lint、単体試験（vitest）、build、API の drift の検査、配信物の検査 | 不要 |
| `uv run factory console-e2e`（`make console-e2e`） | 実ブラウザ（Chromium、headless）で、本物の loopback の HTTP に対して、画面と操作の検査を行う。取得はしない | 不要 |

- `console-check` の終了コード：0 は全部通った。1 は段階の失敗。10 は Node が無い。11 は Node の版が範囲外。12 は npm が無い。13 は依存が無い（`make console-setup`）。14 は依存が lockfile と違う。15 は npm が古い。
- **M9 の時点の実ブラウザの検査（Y23）**：verify で `factory console-e2e` が exit 0 になった。26 検査（7 つの spec ファイル：`m9.spec.ts` 8・`m9-self.spec.ts` 5・`open.spec.ts` 4・`attack.spec.ts` 3・`agent.spec.ts` 2・`flow.spec.ts` 2・`scan.spec.ts` 2）が、chromium r1254（macOS の arm64）で通った。Y22 時点の「12 spec」の記録は、この検査の数に置き換えられた（現在の数ではない）（開発者向け：`tasks/evidence/Y23.json`）。
- 画面を加えた後は、spec も増えています。今の検査の内容と数は、この手順書では述べません（開発者向け：`console/e2e/`、`tasks/evidence/`）。
- Y23 の検査が確かめないこと：Release（Blue/Green）、監視・人、非同期 job（Inference jobs）、release の詳細の図は、fixture に系列が無いため、「データが無い」の表示だけを確かめた（図の描画は確かめていない）。ホバーで開くチップが 2 フレームより遅れて開く場合は検出できない。Firefox・WebKit・macOS 以外の環境は確認していない。
- `console-e2e` の終了コード：0 は全部通った。1 は spec か走査が失敗。16 は `@playwright/test` が無い。**17 は Chromium が無い**（取得は人が `npx playwright install chromium` で行う）。18 は fixture の構築の失敗。19 はコンソールのプロセスが起動しなかった。スキップは成功として数えません。
- fixture は合成のデータだけを使います。生の SMS・画像・顧客履歴は、検査のための canary（偽の文字列）として入れ、画面とログに出ないことを確かめます。
- `uv run factory console openapi` は、OpenAPI 文書を書き出します（プロジェクトや台帳は不要）。

## 8. 限界

- **ログインが無く、認証なしで操作できます。** このMacの任意のプロセスが操作できます（3 章）。
- Firefox・WebKit では確認していません。Chromium（headless）だけです。Intel Mac・他の OS でも確認していません（macOS arm64 だけ）。
- ポートをループバックの外へ転送する、リモートから接続する、複数の利用者で使う構成は、範囲外です。
- 閲覧は監査に記録しません（操作と拒否だけ）。匿名の読取りに速度制限はありません。
- 別のタブ・別のサイトのページは、読むことも書くこともできません（CORS を出さず、Host を検査する）。
- 言語の切替えは、英語と日本語だけです（4.7）。ほかの言語はありません。台帳と API の値と識別子は、言語に依らず英語のままです。
- 説明（用語集）の日本語は、設計文書との照合を行いましたが、人の確認が要ります。出典のうち、設計 05〜11 は見出しまでしか指していません。
- 一部の API は `limit`・`offset` を受け付けますが、無視します（既知。`/api/cases`・`/api/overview`・`/api/ledger/budget`・`/api/kill-switch`）。
- Temporal の UI は埋め込まれていません。実行の詳細は、Temporal の UI（loopback）を別に開きます。
- Y05 の「実行中」は台帳の記録に基づきます。Temporal には問い合わせていないため、プロセスが生きているかは分かりません。
- `native` 実行は同一 UID の論理分離にとどまります。同じユーザーのプロセスは、登録ファイルを読み、編集できます（[10-security](../../design/10-security.md)）。
- 監査の記録は application 上の追記専用で、外部の WORM ではありません。
- npm の監査の記録は 2026-11-20 のものです。その後に加わった Playwright の packages は監査していません。再作成は `make console-audit`（ネットワーク使用）で、人が行います（開発者向け：`console/AUDIT.md`）。
- 実利用者での使い勝手は確認していません。
- クイック・トラッキング・評価・データとレポート・活動の画面と、実験 loop の詳細、推論の内訳は、利用者の実データでの表示を確かめていません。画像もありません。
- 記録の真正性は確かめません。同じユーザーのプロセスは、台帳・報告・manifest などの記録を書けます。名前や値の検査は形の検査で、意味は検査しません（4.9）。
- 画面の画像は、fixture の合成データを撮ったものです。画像は、開発者向けの撮影の道具で作り直せます（開発者向け：`docs/dev/runbooks/console-screenshots.md`、`scripts/dev/capture_console_screenshots.py`）。

## 9. 確認状況

印の意味：◎ 実行、○ 記録、△ 記述（定義は README の「確認状況の印」。◎ は実行した検査（テストまたは evidence）、○ は手作業の記録、△ は記述のみ、— は未確認）。根拠は、この文書の参照先です（開発者向け：`tasks/evidence/<ID>.json`）。

| 手順・主張 | 印 | 根拠 |
|---|---|---|
| 認証なしの閲覧と、ログイン経路の不在（`/api/session`、`--require-login` が無い） | ◎ | Y20 の verify（S1 17/17、S2 46/46、S3 73/73。`tasks/evidence/Y20.json`）。`tests/integration/test_y20_console_open.py::test_there_is_no_login_route_session_cookie_or_me_authentication`（開発者向け） |
| コンソールの起動（`uv run factory console serve`。`--as`、閲覧のみでの起動） | ◎ | `tests/integration/test_y01_console_app.py`、`tests/integration/test_y11_open_start.py`、`tests/integration/test_y20_console_open.py`（開発者向け） |
| 操作の主体の解決（既定、`--as`、閲覧のみでの起動、agent の拒否） | ◎ | `tests/integration/test_y20_console_open.py`、`tests/unit/test_y20_console_open.py`（開発者向け） |
| 5 つの操作（トークンなし・主体として）、監査の意図と結果の行 | ◎ | `tests/integration/test_y20_console_open.py::test_the_five_operations_run_without_a_token_as_the_subject_and_leave_intent_and_outcome_rows`（開発者向け） |
| permit の書込みの経路が無い | ◎ | `tests/integration/test_y20_console_open.py::test_there_is_no_permit_write_route_and_nothing_acts_on_a_permit`（開発者向け） |
| Host・Origin・CSRF・CORS の拒否（security 検査） | ◎ | `tests/security/test_y20_console_open.py`（Y20 の verify に含む）（開発者向け） |
| agent・service の主体を直接渡した場合、停止・解除が `read_only_role` の 403（起動時の解決では起きない防御） | ◎ | `tests/security/test_y20_console_open.py::test_an_agent_or_service_subject_is_refused_by_the_operations_themselves`（主体を直接作って呼ぶ試験）。起動の拒否は `tests/integration/test_y20_console_open.py::test_as_an_agent_a_service_or_an_unregistered_actor_refuses_the_start`（開発者向け） |
| 操作の画面（ログインの無い画面、警告の帯、確認の段）の描画 | ◎ | Y22 の verify（S1 22/22、S2 26/26、S3 22/22。`factory console-check` exit 0）。操作の画面の読取り専用時の文言を直した後に Y22 を再検証したことは、証拠から確認できません（開発者向け：`tasks/evidence/Y22.json`、`tasks/evidence/Y23.json`） |
| 実ブラウザで、操作の画面の確認（ログインなしで操作が有効。確認のボタンは、確認の段が開いてから待ち時間の後に有効になる。Y23 の計測は、ページの時計で 500 ms 以上） | ◎ | Y23 の verify（`factory console-e2e` exit 0）。Y22 時点の手元の「12 spec」の記録は、現在の数ではない。（開発者向け：`open.spec.ts`、`m9.spec.ts` の (9)、`tasks/evidence/Y23.json`） |
| 数値（4 桁以上は第 3 位で四捨五入、`<0.001`）と日時（`yyyy-mm-dd hh:mm:ss (tz)`）、明るい配色 | ◎ | Y12 の verify（S1 27/27、S2 27/27、S3 39/39） |
| 説明チップの網羅、用語集が設計文書の節を指す | ◎ | Y13 の verify（S1 40/40、S2 49/49、S3 51/51） |
| 説明チップの開閉（Enter・Space・Esc）と、hover に頼らないこと | ◎ | Y13 の verify（単体・統合）。実ブラウザの確認は、Y23 の verify（`factory console-e2e` exit 0）でリポジトリの e2e として行った（開発者向け：`console/e2e/m9.spec.ts` の (1)、`tasks/evidence/Y23.json`） |
| Project と Model の選択（URL だけに保存、不正な値の扱い）、絞れない情報の注記 | ◎（単体・統合） | Y14（S1 405/405、S2 445/445、S3 40/40）、Y15（S1 46/46、S2 37/37、S3 37/37） |
| 実ブラウザで、Project と Model を選んで画面が変わること（再読込・戻る・共有のURLで保たれる。不正な値は All projects に戻して言う） | ◎ | Y23 の verify（`m9.spec.ts` の (2)、`tests/integration/test_y23_console_m9_e2e.py::test_the_project_selection_changes_what_the_screens_show_and_says_when_it_cannot`）（開発者向け） |
| 図の部品と、各画面への図の適用、表への切替え | ◎ | Y16（S1 69/69、S2 69/69、S3 48/48）、Y17（S1 59/59、S2 12/12、S3 47/47） |
| 詳細画面と相互リンク、リンク切れの検査 | ◎ | Y18（S1 25/25、S2 26/26、S3 26/26） |
| Getting Started（ナビの先頭、操作の役割と policy の照合） | ◎ | Y19（S1 43/43、S2 61/61、S3 43/43） |
| 実ブラウザの最終検査（Y23） | ◎ | Y23 は done（`tasks/Y23.yaml`、`tasks/evidence/Y23.json`：S1 10/10、S2 21/21、`console-check` と `console-e2e` は exit 0）（開発者向け） |
| 全件回帰（T09） | — | この手順書は結果を主張しない。状態の正本は `tasks/T09.yaml`、結果は `tasks/evidence/T09.json`（開発者向け） |
| クイック・トラッキング・評価・データとレポート・活動の画面、実験 loop の詳細、推論の内訳（読み取り） | — | この手順書は結果を主張しない。状態の正本は `tasks/<ID>.yaml`、結果は `tasks/evidence/<ID>.json`（Y31〜Y38。開発者向け） |
| 図：Release（Blue/Green）、監視・人、非同期 job、release の詳細 | — | fixture に系列が無いので、「データが無い」の表示だけを確かめた。図の描画は確かめていない |
| Firefox・WebKit・Intel Mac・macOS 以外 | — | 未確認 |
| `make console-build`（dist を作る） | △ | 記述。実行の記録は無い（ネットワークと Node を使う手順） |
