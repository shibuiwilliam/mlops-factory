# 表形式データの素早い検証（quick modeling）の手順書

手元の CSV・TSV・Parquet の表で、**目的変数がどこまで予測できそうか**を、決まった手順で素早く確かめます。データの理解、分割、特徴量、ベースライン、探索、最終の評価、記録、レポートまでを一度に行い、結果を **dev の評価**として残します。

**主な入口は Claude Code です。** プロジェクトで `claude` を起動し、自然文で依頼します（[2 章](#2-claude-code-に依頼する)）。`uv run factory quick …` の CLI は**補助の入口**です（[3 章](#3-cli-で直接行う補助)）。

この機能は、6 ケースの仕組みとは**別の砂場**です。受入評価、holdout、permit、配備、Registry には接続しません。結果は「この 1 つの標本での dev の記述」であり、合格や配備してよいことの判定、因果、実データでの有効性を示すものではありません。

確認状況は[末尾](#9-確認状況)にあります。

## 1. 何ができて、何ができないか

| 項目 | 内容 |
|---|---|
| 対象の表 | CSV（ヘッダ行が必要）、TSV、Parquet。通常のファイルだけです。symlink と、`.factory` の下にあるファイルは拒否します |
| 課題 | 二値分類、多クラス分類（クラスは 50 以下）、回帰。`--task` を省くと、目的変数の分布から判定します |
| 比較 | 調整しない単純なモデル（`dummy` と `linear`）と、探索で選んだモデルを、同じ test で比べます |
| 位置づけ | dev の評価だけです。受入評価・permit・配備・Registry には接続しません |
| 結果の意味 | この標本での記述です。探索で選んだ値は楽観的です。test は 1 回だけ使います |
| 作るもの | 実行ごとの作業の場所、レポート、MLflow の実験、台帳の監査イベント（[6 章](#6-結果の場所と再開)） |

入力の上限は、profile ごとに次の目安です。既定は `lite` です。

| profile | ファイル | 行 | 列 |
|---|---|---|---|
| `lite` | 100 MiB | 500,000 | 300 |
| `standard` | 500 MiB | 2,000,000 | 500 |
| `extended` | 1 GiB | 5,000,000 | 1,000 |

- 行は 50 行以上が必要です。50 行未満は拒否します（終了 1）。200 行未満は警告を出して続けますが、判定は不安定になりやすいです（[7 章](#7-レポートの読み方)）。
- 上限を超えるとき、推定メモリが profile の目安を超えるとき、保存の上限を超えるときは拒否します（終了 1）。

## 2. Claude Code に依頼する

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：「（自分の CSV のパス）の（予測したい列）を目的変数にして、表形式データの素早い検証（クイックモデリング）をして。実行が最後まで成功したか、ベースラインとの判定、最後に 1 回だけ使う test の値を報告して。データの行や列の値は会話に出さないこと。」
> 型：「実行の識別子を私が伝える実行について、最後まで成功したか失敗したかと終了コードを報告したうえで、その要約を読んで、主指標、判定、レポートの場所を報告して。結論は dev の標本内の記述だと添えて。」
> 型：「止まった実行（実行の識別子）を続きから再開して、成功したかと今の状態を報告して。最初からやり直さないこと。」
> 型：「最近の実行を新しい順に並べて、それぞれの状態と主指標を報告して。」
> 型：「この結果は受入評価には使わないこと。配備の判断にも使わないこと。dev の評価だと明記して報告して。」

- 結果から受入評価や配備を決めるのは人です。Claude Code はそれを代行しません（[全体像](../../../MLOPS_FACTORY.md)の 2 章）。
- **データの行を会話に出さないでください。** `.factory` の外にある CSV を Claude Code が読むことは、技術的には止められていません（hook が止めるのは、`.factory` の下の読取り（許す場所を除く）と秘密のファイルだけです）。依頼では列名と要約だけを扱い、行の値を貼らないでください。

## 3. CLI で直接行う（補助）

Claude Code が裏で実行するのと同じ道具です。Claude Code を使わない人と、自動化が直接使えます。

**Claude Code に任せるときの許可（補助）**

- Claude Code が `factory quick …` を実行するには、許可が要ります。許可は人が設定します（開発者向け：`.claude/settings.json` の `permissions.allow`）。いま設定してある許可は、`uv run factory quick run`・`list`・`show`・`report` で始まるコマンドだけです。この許可に当たらない形のコマンドは、設定からは自動で許可されません。
- 引数がちょうど `start`・`done`・`verify`・`release`・`sweep` の 1 語のとき（たとえば `--target done`）は、Claude Code の subagent と loop の hook が拒否します。`start_date` のように語の一部として含むだけの列名は対象外です。対話の Claude Code では起きません。

```bash
uv run factory quick run --data <CSV または Parquet のパス> --target <目的変数の列>
uv run factory quick run --data <パス> --target <列> --task regression --metric mae --trials 40 --minutes 20
uv run factory quick run --resume <run id>
uv run factory quick list --limit 10
uv run factory quick show <run id>
uv run factory quick report <run id>
```

`run` のオプションは、`uv run factory quick run --help` の表示どおりです。

| オプション | 既定 | 意味 |
|---|---|---|
| `--data` | なし（`--resume` 以外では必須） | CSV・TSV・Parquet のファイル（`.factory` の下は不可） |
| `--target` | なし（`--resume` 以外では必須） | 予測する列 |
| `--task` | `auto` | `auto`・`classification`・`regression` のどれか |
| `--time-column` | なし | 時間順に分割する列（`--group-column` と同時には使えない） |
| `--group-column` | なし | 同じグループを同じ分割に入れる列 |
| `--exclude` | なし | 使わない列。繰り返し指定できる |
| `--metric` | 課題ごとの主指標（下の表） | 主指標。その課題で許す指標だけを受け付ける |
| `--trials` | 20 | 探索の試行の合計（1〜200） |
| `--minutes` | 10 | 実行全体の時間の目安。1 以上で、profile ごとの上限以下。時間で切られるのは探索だけです（[5 章](#5-実行の流れ10-手順)） |
| `--seed` | 42 | 分割・探索・再標本化・並べ替えの seed |
| `--profile` | `lite` | `lite`・`standard`・`extended`（資源の上限を決める） |
| `--resume` | なし | 止まった実行を続ける。ほかのオプションと併用できない |
| `--asset` | なし | 取り込み済みの Hugging Face の dataset を入力にする（`--data` と排他）。取得はしない |
| `--text-column` | なし | 文章の列を、固定した encoder で埋め込んで特徴量にする（`--encoder` と一緒に指定する） |
| `--encoder` | なし | 取得済みで許可一覧にある encoder（`hf:<id>`）。plugin の承認が要る（人が行う） |

Hugging Face の dataset と encoder を取り込んで使う手順は、[Hugging Face の取込み](huggingface.md)にあります（許可一覧の登録と plugin の承認は人が行います）。

課題ごとの指標は次のとおりです。

| 課題 | 既定の主指標 | 選べる指標 | 向き |
|---|---|---|---|
| 二値分類 | `average_precision` | `average_precision`・`roc_auc`・`f1`・`log_loss`・`accuracy` | `log_loss` は小さいほど良い。ほかは大きいほど良い（`f1` はしきい値 0.5） |
| 多クラス分類 | `macro_f1` | `macro_f1`・`accuracy`・`log_loss` | `log_loss` は小さいほど良い。ほかは大きいほど良い |
| 回帰 | `mae` | `mae`・`rmse`・`r2` | `mae`・`rmse` は小さいほど良い。`r2` は大きいほど良い |

- `--task` を明示したときは、その課題で許す指標だけを受け付けます。`--task` を省いたときは、どの課題にも無い指標だけを拒否します（終了 64）。
- 判定の後に課題に合わない指標だと分かった場合は、状態 `failed`（理由 `metric_not_allowed`、終了 1）として残ります。
- `--time-column` と `--group-column` を同時に指定すると、終了 64 で拒否します。

`list`・`show`・`report` の役目は次のとおりです。

- `list`：実行の一覧を新しい順に出します。`--limit` の既定は 20 です。
- `show <run id>`：1 つの実行の要約を出します。読むだけで、何も書きません。
- `report <run id>`：保存された結果からレポートを作り直します。何度作り直しても、同じ結果になります。同じ run id の処理と同時には動かず、ロックが取れないときは終了 73 です。

## 4. 出力と終了コード

`run`・`show`・`report` は、1 行の JSON を標準出力に出します。キーの順は並べ替えられ、未定義の値は `null` です。失敗や停止のとき、標準エラーには理由コードの 1 行だけが出ます。

| キー | 内容 |
|---|---|
| `run_id` | run id（[6 章](#6-結果の場所と再開)） |
| `run_created` | 実行の場所を作ったか。起動前に拒否したときは `false` |
| `state` | `succeeded`・`failed`・`stopped` のどれか。実行中の run を `show`・`report` や `--resume` で指したときは `running` も出ます |
| `task` | `binary`・`multiclass`・`regression` のどれか |
| `primary_metric` | 主指標の名前 |
| `test_value` | 最終モデルの test の主指標 |
| `dummy_value`・`linear_value` | ベースラインの test の主指標（どちらも test の値） |
| `best_family` | 選ばれたモデルの族（例：`hgb`・`logistic`・`ridge`・`lightgbm`・`xgboost`・`torch_mlp`。探索で完了した試行が無いときは `linear_baseline`） |
| `verdict_vs_dummy`・`verdict_vs_linear` | ベースラインとの比較の判定（[7 章](#7-レポートの読み方)の語） |
| `report`・`summary` | レポートと `summary.json` の場所（プロジェクトからの相対パス）。まだ無いときは `null` |
| `steps` | 10 手順の状態。`[{"step": 名前, "state": "pending" または "done" または "failed"}]` の形 |
| `warnings` | 警告の件数 |
| `exit_code`・`reason` | 終了コードと、失敗・停止の理由コード（成功のときは `null`） |

`list` は、`runs`（一覧）・`count`・`limit`・`exit_code` を返します。一覧の各行は、run id・state・task・主指標・作成時刻・reason です。manifest が読めない run は、state `unreadable`・reason `run_corrupt` で並びます。

出力には、データの値・行・列の値・データのパスを出しません。想定外の例外は、メッセージを出さず、理由 `internal_error` と、JSON のキー `exception`（クラス名）だけで示します。

終了コードは次のとおりです。

| 終了コード | 意味 | 理由コードの例 |
|---|---|---|
| 0 | 成功。`--resume` で成功済みの実行を指定したときは、保存した結果を返す | なし |
| 1 | 入力の拒否、または実行の失敗（`reason` を表示） | `path_refused`・`header_missing`・`too_few_rows`・`encoding_unreadable`・`unreadable_file`・`datetime_unparsed`・`split_too_small`・`class_too_small`・`group_split_unbalanced`・`split_invariant_violated`・`too_many_classes`・`single_class`・`too_large_for_profile`・`storage_cap_reached`・`no_model`・`test_already_used`・`run_corrupt`・`code_changed`・`not_resumable`・`kill_switch_unknown`・`internal_error`・`not_ready`（`report` を最終の評価の前に実行したとき） |
| 3 | project の外で実行した | `outside_project` |
| 64 | 使い方の誤り（必須の欠落、範囲外、列が無い、組合せ、run が無い） | `column_not_found`・`metric_not_allowed`・`time_group_conflict`・`resume_with_args`・`run_not_found`・`invalid_argument` |
| 73 | 学習の排他が取れない（ほかの学習が実行中）。実行の場所は作らない | `lease_busy` |
| 75 | kill switch により停止（状態 `stopped`）。`--resume` で続けられる | `kill_switch_set` |

## 5. 実行の流れ（10 手順）

下の図は、1 回の実行の 10 手順と、止まる点（kill switch と学習の排他）を示します。

```mermaid
flowchart TD
    pre{"引数・パス・ヘッダの検査の後、kill switch と学習の排他"}
    pre -->|"止まっている（75）"| st75["stopped（実行の場所は作らない）"]
    pre -->|"別の学習が実行中（73）"| ex73["拒否（実行の場所は作らない）"]
    pre -->|"取れた"| s1["1 intake 取り込みの安全"]
    s1 --> s2["2 profile 列の理解（目的変数に依らない）"]
    s2 --> s3["3 split 分割"]
    s3 --> s4["4 screen 目的変数との関係（train だけ）"]
    s4 --> s5["5 features 特徴量（train で決める）"]
    s5 --> s6["6 baseline dummy と linear"]
    s6 --> s7["7 tune 探索（valid で選ぶ）"]
    s7 --> ks{"各 trial の前後で kill switch"}
    ks -->|"立っている（75）"| st75b["stopped（--resume で続けられる）"]
    ks -->|"立っていない"| s8["8 final test は 1 回だけ"]
    s8 --> s9["9 record MLflow と台帳"]
    s9 --> s10["10 report 集計だけ"]
    s10 --> ok["succeeded（終了 0）"]
```

| 順 | 手順 | 内容（保存するのは集計だけ） |
|---|---|---|
| 1 | `intake` | 入力の安全検査（通常のファイル、拡張子、`.factory` の外、上限、最小の行数）。使う列だけを取り込んだ後のコピーに保存する |
| 2 | `profile` | 目的変数の欠損の行を落とし、課題を判定し、使わない列を除く（ID のような列、定数、欠損の多い列、文章のような列、日時として読めない列など）。目的変数の関係は見ない |
| 3 | `split` | 分割（train 70%・valid 15%・test 15%）。時間順、グループ、層化、無作為のどれか |
| 4 | `screen` | 目的変数と同じ情報を持つ列（等しい、単調、完全に決める）を除く。train だけを使う。リークの疑いは警告にする |
| 5 | `features` | 特徴量を作る。train だけで変換を決め、名前は `f0001` のような番号にする |
| 6 | `baseline` | `dummy` と `linear` を valid で評価する |
| 7 | `tune` | 使えるモデル族の探索。目的は valid の主指標 |
| 8 | `final` | 最良の設定を train と valid で再学習し、test を**1 回だけ**使って評価する。ベースラインとの差と区間を出す |
| 9 | `record` | MLflow（実験 `quick/<run id>`）と台帳（監査イベントだけ）に記録する |
| 10 | `report` | レポートを作る |

- kill switch は、図の点だけでなく、各手順の前にも確認します。
- 途中で止まったときは、完了した手順が残ります。`--resume` で続けると、完了した手順は飛ばします（[6 章](#6-結果の場所と再開)）。
- `--minutes` が切るのは探索だけです。探索に割り当てるのは、探索を始める時点の残り時間の一部で、最終の評価、記録、レポートは時間では切られません。実際の時間は `--minutes` を超えることがあります。

### モデルの族

探索（手順 `tune`）の候補になるモデルの族は、課題ごとに次のとおりです（[設計 18](../../design/18-quick-modeling.md) の 7.1 章）。族はコードの中の宣言（記述子）で、利用者が設定するものはありません。

| 族を使う課題 | 族 |
|---|---|
| 二値分類 | `logistic`・`hgb`・`lightgbm`・`xgboost`・`torch_mlp` |
| 多クラス分類 | `logistic`・`hgb`・`torch_mlp` |
| 回帰 | `ridge`・`hgb`・`lightgbm`・`xgboost`・`torch_mlp` |

- `lightgbm` と `xgboost` は、この環境で使えると判定したときだけ候補になります。使えないときは、警告 `booster_unavailable` を残して続けます。
- `torch_mlp` は、小さな PyTorch の MLP（CPU だけ）です。plugin `torch-tabular` として、別の process で動きます。候補になるのは、project の plugin の許可一覧（`contracts/plugins/allow-list.yaml`）が `torch-tabular` を載せているときだけです。このプロジェクトの許可一覧は、依頼者の承認により `torch-tabular` を載せています。許可一覧に載せるのは人の決定で、Claude Code は載せません。plugin のコードが変わると、承認し直すまで使われません。
- `torch_mlp` は、呼び出しのたびに torch を読み込む process を起動するので、そのたびに数秒かかります。ほかの族と同じく dev の評価だけで、探索の値は楽観的です。
- 許可一覧に載っているのに使えない族（plugin が無い、digest が合わない、torch が無いなど）は、候補から外し、警告 `family_unavailable` を理由コード（例：`plugin_missing`・`plugin_refused`・`dependency_missing`）つきで残します。実行は続きます。許可一覧に載っていない plugin の族は、候補にせず、警告も残しません。

## 6. 結果の場所と再開

実行ごとに、次の場所ができます。

| 場所 | 中身 | 読み方 |
|---|---|---|
| `.factory/reports/quick/<run id>/` | `.factory/reports/quick/<run id>/report.md`、`report.html`、`summary.json`、`.factory/reports/quick/<run id>/charts/` の図（PNG）。集計だけ | hook は、この場所の読取りを許します。`show` の `report` の欄に場所が出ます |
| `.factory/quick/<run id>/` | 作業の場所（要求、手順ごとの結果、取り込んだ後のコピー、探索の記録、保存したモデル、`manifest.json`） | Claude Code に読ませる場所ではありません。hook は、ここの `manifest.json`（run id・手順の状態・digest・件数・理由コードだけ）以外の読取りを拒否します。結果は `show` で読みます |
| MLflow の実験 `quick/<run id>` | ベースライン、各試行、最終の評価 | MLflow の手順は [MLflow の手順書](../runbooks/mlflow.md) にあります |
| 台帳（`.factory/control.sqlite`）の `quick_run` の監査イベント | 開始、手順の完了、終了、停止、失敗（件数・指標・理由コードだけ） | 台帳の扱いは [台帳の保守](../runbooks/control-ledger.md) にあります |

- hook が見るのは Read・Grep・Glob の読取りで、Bash の `cat` などは対象外です。hook は補助で、迂回できます。読ませない運用は人が守ります。
- **run id** は `{YYYYMMDD}-{uuid4}` の形です。先頭の 8 桁は実行した日（ローカルの日付）、その後に uuid4 の標準表記（小文字）が続きます。実行するたびに新しい id になります。
- **実行は互いに独立です。** 2 つの実行は、run id・作業の場所・MLflow の実験・レポートが別々です。1 つを消しても、ほかには影響しません。削除のコマンドはありません。人が消すときは、その run id の作業の場所とレポートの場所（上の表の `.factory/quick/<run id>/` と `.factory/reports/quick/<run id>/`）だけを対象にしてください。MLflow の実験と台帳の監査イベントを消す手順は、この手順書にはありません。
- **止まった実行の再開。** `factory quick run --resume <run id>` は、保存した要求と取り込んだ後のコピーを使います。元の CSV のパスは使いません。元のファイルを変えても、再開には影響しません。

再開の規則は次のとおりです。

| 状態 | 再開 |
|---|---|
| 停止（`stopped`）またはクラッシュした実行 | 続けます。完了した手順は飛ばします。停止の原因の kill switch は、人が解除してから再開します（`uv run factory resume --reason "<理由>"`。操作者 token が要ります） |
| 成功した実行（`succeeded`） | 続けません。保存した結果をそのまま返します（終了 0） |
| 失敗した実行（`failed`） | 続けません（終了 1、`not_resumable`）。新しい実行を始めてください |
| 版やライブラリの版が変わった実行 | 続けません（終了 1、`code_changed`）。新しい実行を始めてください |
| 保存した結果の digest が食い違う実行 | 続けません（終了 1、`run_corrupt`） |
| ほかの学習が実行中 | 続けません（終了 73） |

`--resume` は、ほかのオプションと一緒には使えません（終了 64）。存在しない run id も終了 64 です。

### 管理コンソールで見る

実行の一覧と詳細は、管理コンソールのブラウザの画面でも読めます。**読み取りだけです。** コンソールから quick は始められず、止めることも再開することもできません。起動の準備は[管理コンソールの手順書](console.md)にあります。

```bash
uv run factory console serve      # http://127.0.0.1:8300/ を開き、左の一覧の「クイック」を選ぶ
```

| 画面 | 読めるもの |
|---|---|
| クイック（`/quick`） | run id、状態、課題、主指標、test の値、dummy と linear への判定、作成時刻 |
| 実行の詳細（`/quick/:run`） | 10 手順の状態、分割と探索の件数、判定と区間、警告、重要度、モデルの族と digest、レポートの場所、台帳の監査イベント、実行のコマンド（文字列だけ） |
| トラッキング（`/tracking/:experiment`） | この実行の MLflow の実験。詳細からリンクします |
| 活動（`/activity`）と概要（`/`） | ほかの実行と並べた時系列と、直近に作成された quick の実行の数 |

- コンソールが読むのは、各実行の `manifest.json` と `summary.json`、台帳の監査イベント、MLflow の実験です。データの行と特徴量の値、レポートの本文は出しません（目的変数のクラスの名前は、決まった条件を満たすときだけ出ます）。レポートは、画面に出る場所のファイルを開いて読みます。
- 列名とクラス名は、決まった形のものだけを出し、他は印（marker）にします。形の検査なので、データの値と同じ語を列名にすると表示されます。
- コンソールにはログインがありません。同じ Mac の任意のプロセスが、表示された内容を読めます（[管理コンソールの手順書](console.md)の 3 章）。

## 7. レポートの読み方

レポートは `.factory/reports/quick/<run id>/report.md` にあります。同じ場所に、同じ内容の `report.html` と、同じ集計の機械可読版（丸めない値を含む）の `summary.json` があり、図は同じ場所の `.factory/reports/quick/<run id>/charts/` にあります。レポートは日本語で、次の 13 の節を、この順に並べています。

| 順 | 節 | 読むところ |
|---|---|---|
| 1 | 結論 | ベースラインとの比較の判定。dev の標本内の記述であること。標本が小さいときの注意 |
| 2 | 実行の情報 | run id、日付、課題、主指標、seed、profile、時間で切られたか |
| 3 | データの概要 | 行と列の数、目的変数の分布（分類はクラスごとの件数）、欠損 |
| 4 | 除外した列と理由 | 列名と理由コードだけ |
| 5 | 分割 | 方針、件数、比率、少数クラスの件数 |
| 6 | 特徴量の処理 | 元の列ごとの特徴量の数（名前は番号） |
| 7 | ベースライン | `dummy` と `linear`。`linear` は調整しないこと |
| 8 | 探索 | モデル族ごとの試行の数、valid の最良の値（楽観的な値）、注記 |
| 9 | 最終の test の結果 | test の主指標、区間（方法の名前つき）、ベースラインとの差 |
| 10 | 特徴量の重要度（診断） | 探索の段階のモデル（train だけで学習）を valid で測った、元の列ごとの重要度 |
| 11 | 警告 | 警告の一覧 |
| 12 | 再現の情報 | データの SHA-256、版、seed、引数 |
| 13 | 限界 | 6 つの文と、[8 章](#8-限界と確認していないこと)の要点 |

判定の語は次のとおりです。

| 判定 | レポートの文 | 条件 |
|---|---|---|
| `better` | ベースラインより良いことが示唆される | 改善の方向に区間が 0 を含まない |
| `worse` | ベースラインより悪い | 悪化の方向に区間が 0 を含まない |
| `no_detectable_difference` | 差は検出できない | 区間が 0 を含む |
| `inconclusive` | 標本が少なく判定できない | test が 30 行未満、または少数クラスが 5 件未満、または指標か区間が未定義 |

- 区間の方法は分割に合わせて決まり、レポートに名前が出ます（グループは `cluster_bootstrap`、時間順は `block_bootstrap`、そのほかは `paired_bootstrap`）。
- **test が 200 行未満のとき**は、結論に注意書きが付きます。この大きさでは、信号の無いデータでも `better` と述べることがあります。
- 特徴量の重要度は診断です。因果や重要性の判断の根拠ではありません。
- 判定は、dev の標本内の記述です。合格や不合格の判定ではありません。

## 8. 限界と確認していないこと

- **dev の評価だけです。** 受入評価ではありません。配備や permit の根拠にはなりません。
- **探索の値は楽観的です。** 探索では valid を選択に使っているため、valid の値は実際より良く見えます。
- **test は 1 回だけ使います。** 分割を変えて繰り返す hold-out は行いません。分割の偶然に左右されます。
- **実データでの有効性は示しません。** 因果、本番での性能も示しません。結果は 1 つの標本の結果です。
- **標本が小さいと判定できません。** test が 30 行未満なら、判定は常に `inconclusive` です。200 行未満では注意して読んでください。
- **指標に偏りがあります（[設計 18](../../design/18-quick-modeling.md) の 6.4 章の記述）。** 二値の `average_precision` は、信号の無い表でも事前確率より高く出るので、`dummy` に対して `better` と述べることがあります。多クラスの `macro_f1` は、信号の無い表でも `dummy`（最頻クラスだけを予測する）に対して `better` になりやすいので、`dummy` に対する `better` を信号の根拠にしないでください。多クラスでは `linear` との比較を主に読みます。ただし `linear` との比較でも、偽の `better` が起きないとは限りません。
- **`linear` は調整しません。** 探索で選んだモデルとの比較は、調整の差を含みます。
- **`--minutes` は探索の上限です。** 再開のたびに時計は数え直します。時間で切られた実行は、同じ結果を再現するとは主張しません（レポートに書かれます）。
- **決定性の主張は狭いです。** 同じデータ、引数、版、スレッド数で、時間で切られなければ、分割は同じで、指標は浮動小数の誤差の範囲で同じです。
- **できないこと。** 時系列の特性（季節、自己相関）の特徴量、文章や画像、深層学習（小さな MLP の族 `torch_mlp` を除く）、目的変数の複数化、アンサンブル、特徴量の選択の探索、モデルの配備と推論、データの取得（`make fetch` のような取得）は、この機能の範囲にありません。
- **確認していないこと。** 利用者の実データでの実行。Claude Code からの依頼に対する応答。Claude Code の許可（人が設定する）による実行。（[9 章](#9-確認状況)）

## 9. 確認状況

印の意味は、[README の確認状況の印](../../../README.md#確認状況の印)に従います（◎ 実行、○ 記録、△ 記述）。この手順書は、それに加えて **□（未確認）** を使います。□ は、試験も記録も無いことを表します。

◎ は、試験が同じ経路を実行したことを表すだけです。試験は合成のデータで行っていて、実データや実 Claude の応答の有効性を表すものではありません。

| 項目 | 印 | 根拠 |
|---|---|---|
| `run` の 10 手順（取り込みから報告まで） | ◎ | 試験（開発者向け：`tests/integration/test_a06_quick_pipeline.py`、`tests/integration/test_a01_quick_guard.py`） |
| 引数の検査と終了コード 64（列が無い、範囲外、組合せ、指標） | ◎ | 試験（開発者向け：`tests/unit/test_a06_quick_cli.py`、`tests/unit/test_a01_quick_core.py`） |
| 入力の拒否（終了 1）と、`.factory` の下の拒否 | ◎ | 試験（開発者向け：`tests/unit/test_a01_quick_core.py`、`tests/security/test_a07_quick_security.py`） |
| 学習の排他（終了 73）と kill switch（終了 75） | ◎ | 試験（開発者向け：`tests/unit/test_a06_quick_cli.py`、`tests/integration/test_a07_quick_failures.py`） |
| `--resume`（停止・クラッシュからの再開、成功済みの返却、失敗の拒否） | ◎ | 試験（開発者向け：`tests/integration/test_a01_quick_guard.py`、`tests/integration/test_a07_quick_failures.py`） |
| `list`・`show`・`report` の出力 | ◎ | 試験（開発者向け：`tests/unit/test_a06_quick_cli.py`） |
| 管理コンソールの `/quick` と `/quick/:run`（合成のデータの実行を表示） | ◎ | 試験（開発者向け：`tests/integration/test_y31_quick_console.py`、`tests/security/test_y31_quick_console_security.py`） |
| レポートの 13 の節の順と、判定の語 | ◎ | 試験（開発者向け：`tests/unit/test_a05_quick_report.py`） |
| 出力とレポートに、データの値を出さないこと | ◎ | 試験（開発者向け：`tests/security/test_a07_quick_security.py`、`tests/integration/test_a05_quick_record.py`） |
| `lightgbm`・`xgboost` の候補の学習（別の process で） | ◎ | 試験（開発者向け：`tests/integration/test_a03_quick_boosters.py`） |
| `torch_mlp` の候補の学習と記録（plugin の別の process で。試験の中で作った許可一覧で） | ◎ | 試験（開発者向け：`tests/integration/test_v06_torch_plugin.py`） |
| 多クラスの `macro_f1` の偏り（固定した 1 つの seed の信号の無い表で、`dummy` に対して `better`、`linear` に対して `better` でない） | ◎ | 試験（開発者向け：`tests/integration/test_a07_quick_evaluation.py`） |
| 二値の `average_precision` の偽の `better` の割合 | △ | 記述のみ。[設計 18](../../design/18-quick-modeling.md) の 6.4 章に書かれている。試験は、固定した少数の seed の表で、信号の無い表が `better` にならないことを確かめるだけ（開発者向け：`tests/integration/test_a07_quick_evaluation.py`） |
| 実データ（利用者の CSV）での実行 | □ | 記録も試験も無い |
| Claude Code からの依頼（型）の応答 | □ | 実 Claude の記録が無い |
| `.claude/settings.json` の許可による Claude Code からの実行 | □ | 許可の設定は確認した。Claude Code からの実行は記録が無い（開発者向け：`.claude/settings.json`） |
