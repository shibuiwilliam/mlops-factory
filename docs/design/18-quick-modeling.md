# Quick modeling（手元の表形式データを素早く検証する）

> 2026-11-28に追加（仕様。[ADR-0076](../dev/adr/0076-quick-modeling.md)、計画は[m11.md](../dev/plan/m11.md)）。2026-11-28に、仕様の持ち主の決定（decisions.md と、そのあとのレビューへの決定 decisions2.md）を本文へ反映した。決定の対応は§11.2の表にある。**この文書は仕様である。** 実装の範囲と限界は§13に書く（コードの所在と、各 task の証拠の参照。状態の正本は`tasks/<ID>.yaml`（H14・A01〜A07・K13・T11））。Claude Codeの扱いは[CLAUDE.md](../../CLAUDE.md)と[ADR-0074](../dev/adr/0074-claude-code-first-and-console-i18n.md)に従う。

## 1. 目的と位置づけ

- **目的**：手元の表形式データ（CSV・TSV・Parquet）で、「このデータで目的変数をどこまで予測できそうか」を、決まった手順で素早く検証する。依頼者の言葉は「データと目的変数、最小限のパラメータを指定することで、自動的に適切な手順でデータ分割、特徴量エンジニアリング、ベースラインモデル開発、ハイパーパラメータチューニング、評価、記録、レポートまで実行する機能」である（2026-11-28）。ベースラインとの比較で、モデル開発に進む価値があるかを判断する材料を出す。
- **6ケースの仕組みとは別**：anomaly_demo・fraud_demo など6ケースの契約・受入評価・permit・配備とは独立した、**devの評価だけ**の検証用の砂場である。受入評価・holdout・permit・配備・Registry・候補の固定には接続しない。保護 path は読み取りの再利用だけにする。評価基準・承認 policy・予算上限・契約v1・M5の証拠は変えない。
- **結果の意味**：探索で選んだ値は楽観的な値である。test は1回だけ使う（§5.10）。「合格」「配備してよい」「因果がある」とは書かない。実データでの有効性・本番での性能の証明ではない。
- **主な入口**：Claude Code（自然文で依頼する）。CLI（`uv run factory quick …`）は補助である（§3）。

## 2. 範囲と非目的

- **対象**：表形式の二値分類・多クラス分類・回帰。
- **非目的**（M21で、固定したencoderによる文章の列の埋め込みだけを§12Aで足した。ほかは変えていない）：時系列予測の専用機能、文章・画像の特徴量、深層学習、複数の目的変数、アンサンブル・スタッキング、特徴量選択の探索、モデルの配備・serve、管理コンソールからの実行（閲覧の画面は、この仕様とは別に[設計17](17-management-console.md)の§8.1に置いた。状態の正本は`tasks/<ID>.yaml`）、データの取得（`fetch`）、既存の6ケースの置き換え。

## 3. 入口（CLI と引数・出力・終了コード）

### 3.1 Claude Code と CLI

- 主な入口は Claude Code（自然文で依頼する）。CLI は補助である：`uv run factory quick run|list|show|report`。
- Claude Code は `factory quick …` を、設定の許可リストが無ければ、実行のたびに権限を確認する。自動では許可されない。許可は人が `.claude/settings.json` または `settings.local.json` で設定する。**2026-11-28 時点で、依頼者が `.claude/settings.json` の `permissions.allow` に次の4件を追加している**：`Bash(uv run factory quick run:*)`・`Bash(uv run factory quick list:*)`・`Bash(uv run factory quick show:*)`・`Bash(uv run factory quick report:*)`。この機能は許可の設定を変えない。
- **予約語**：コマンドの引数（列名の値を含む。`--target`・`--exclude` など）が、`start`・`done`・`verify`・`release`・`sweep` のどれかとちょうど一致する 1 語のとき、subagent・loop の hook が拒否する（`src/mlops_factory/harness/parallel.py` の `is_orchestrator_only` は語の完全一致で判定する。`start_date` のように含むだけの列名は対象外。対話の Claude Code では起きない）。この制限は手順書に書く（§11.1）。

### 3.2 `factory quick run`

`--data` と `--target` の2つは、`--resume` を使わないときに必須である。CLI の既定値は、引数の併用を検出するために `None` で受け取り、解決したあとに次の既定になる。

| 引数 | 必須 | 既定 | 規則 |
|---|---|---|---|
| `--data <ファイル>` | 必須（`--resume` 以外） | なし | CSV（ヘッダ行が必須）・TSV・Parquet。通常のファイルで、symlink でなく、realpath が `.factory/` の下に無いこと（§5.3） |
| `--target <列名>` | 必須（`--resume` 以外） | なし | 目的変数の列。列が無ければ終了64（`column_not_found`） |
| `--task auto\|classification\|regression` | 任意 | `auto` | 二値・多クラスは分類から自動で判定する（§5.4）。`--task` の明示が優先 |
| `--time-column <列>` | 任意 | なし | あれば時間順に分割する（日時または並べ替えられる数値）。列が無ければ終了64（`column_not_found`） |
| `--group-column <列>` | 任意 | なし | あれば同じグループを同じ分割に入れる。列が無ければ終了64（`column_not_found`）。`--time-column` と同時には使えない（終了64、`time_group_conflict`。§5.5） |
| `--exclude <列>` | 任意（繰り返し可） | なし | ID・リークの疑いなど使わない列。列が無ければ終了64（`column_not_found`） |
| `--metric <名前>` | 任意 | taskごとの主指標 | その task で許す指標のどれか（§6.1）。`--task` を明示したときはその task の許す指標で検査し、許さなければ終了64（`metric_not_allowed`）。`auto` のときは、どの task にも無い指標だけを終了64とする。判定後に task に合わない指標は、run を failed（終了1、`metric_not_allowed`）として残す（§3.7） |
| `--trials <N>` | 任意 | 20 | 探索の trial の総数。1〜200 の固定の範囲。profile では変えない（§7.4） |
| `--minutes <N>` | 任意 | 10 | 実行全体の時間の目安（探索の上限。最終の評価・記録・レポートは予算の外で、§10）。1〜profile の `max_request_minutes`（現在の値：lite 30・standard 120・extended 240。[profiles.py](../../src/mlops_factory/profiles.py) が正本） |
| `--seed <N>` | 任意 | 42 | 分割・探索・bootstrap・特徴量の並べ替えの seed |
| `--profile lite\|standard\|extended` | 任意 | `lite` | 資源の上限を決める（§10） |
| `--resume <run_id>` | 任意 | なし | 中断した実行を再開する。保存済みの要求を使う。**他のオプションとは併用できない**（併用は終了64、`resume_with_args`）。`--data`・`--target` は不要。run が無い・run id の形式が不正なら終了64（`run_not_found`）。再開の規則は§5.2.1 |
| `--asset hf:<id>` | 任意 | なし | 取り込み済みの Hugging Face の dataset を入力にする（`--data` と排他で、どちらか一方が必須）。取得済みで許可一覧の記載と一致するものだけを、取得せずに使う。1 file だけ。実行の記録に出所（repo・commit・file の digest・ライセンス・承認者）を残し、値は出さない。許可一覧にない・取得していない・変わっている・規則に反するものは終了1（`path_refused`）。M21（D06） |
| `--text-column <col>` | 任意 | なし | 文章の列を、固定した encoder で埋め込み、数値の特徴量にする（`--encoder` と一緒に指定する。列は1つ）。M21（D07） |
| `--encoder hf:<id>` | 任意 | なし | 取得済みで許可一覧にある `model` の項目（`model.safetensors`・`config.json`・`tokenizer.json`）。plugin `text-embed` が project の plugin 許可一覧で承認されていることが要る。拒否は終了1（`path_refused`、`encoder_*`・`plugin_*`・`text_*`）、使い方の誤りは終了64。M21（D07） |

### 3.3 補助の命令

| 命令 | 内容 |
|---|---|
| `factory quick list [--limit N]` | 実行の一覧（run id・状態・task・主指標・日時）。`--limit` の既定は 20。新しい順 |
| `factory quick show <run_id>` | 1実行の要約の JSON（読むだけ） |
| `factory quick report <run_id>` | 保存された結果からレポートを作り直し、場所を出す。冪等。共有ロック `quick-<run_id>.lock` を取り、`run` と競合しない |

### 3.4 出力

- 出力は1行の JSON（`sort_keys`、`ensure_ascii=False`、`allow_nan=False`）である。未定義の値は `null` にする。
- キーは次のとおり：`run_id`・`run_created`（真偽。起動前の拒否では `false` で、`--resume` はできない）・`state`（`succeeded`・`failed`・`stopped` のいずれか）・`task`・`primary_metric`・`test_value`・`dummy_value`・`linear_value`・`best_family`・`verdict_vs_dummy`・`verdict_vs_linear`・`report`（path）・`summary`（path）・`steps`・`warnings`（件数）・`exit_code`・`reason`（失敗・停止のとき）。
- `dummy_value`・`linear_value`・`test_value` は、すべて **test** の主指標の値である（train+valid で再学習したモデルの値）。
- `steps` は `[{"step": 名前, "state": "pending|done|failed"}]` の形である。
- 失敗・停止は理由コード（`reason`）つきで返す。
- 生の値・行を出力しない（§10）。想定外の例外は、メッセージを出さず、`{"state":"failed","reason":"internal_error","exception":"<クラス名>"}` と終了1で返す（§3.7）。

### 3.5 終了コード

| 終了コード | 意味 | 理由コードの例 |
|---|---|---|
| 0 | 成功（`--resume` で、succeeded の実行の保存した結果を返す場合を含む） | — |
| 1 | 入力の拒否・実行の失敗（`reason` つき） | `path_refused`・`header_missing`・`too_few_rows`・`encoding_unreadable`・`split_too_small`・`class_too_small`・`group_split_unbalanced`・`split_invariant_violated`・`too_many_classes`・`single_class`・`too_large_for_profile`・`storage_cap_reached`・`no_model`・`test_already_used`・`run_corrupt`・`code_changed`・`not_resumable`・`kill_switch_unknown`・`internal_error`・`metric_not_allowed`（auto の判定後） |
| 3 | project の外 | — |
| 64 | 使い方の誤り（必須の欠落・選択肢外・範囲外・列が無い・組合せ・run が無い） | `column_not_found`・`metric_not_allowed`・`time_group_conflict`・`resume_with_args`・`run_not_found` |
| 73 | 他の学習が実行中（排他リースが取れない）。run のディレクトリを作る前に判定する（§5.2） | — |
| 75 | kill switch により停止（状態 `stopped`） | `kill_switch_set` |

- **方針**：入力の中身による拒否は1、使い方の誤りは64、資源の競合（排他）は73、kill switch は75とする。
- **CLI だけの理由コード**：`outside_project`（終了3）と `not_ready`（終了1。`quick report` が、最終の評価の前の実行に対して返す。状態は実行の本当の状態〔`running`・`stopped`〕を出し、`failed` にしない）は、`errors.Reason` の列挙には無く、CLI（`quick/cli.py`・`quick/pipeline.py`）の出力だけに現れる。
- `--resume` も、排他リースと kill switch の規則は同じである。

### 3.6 既存の規約

- サブコマンド・値に `start`・`done`・`verify`・`release`・`sweep` の 1 語だけの引数を使わない（subagent・loop の拒否に当たるため。§3.1）。

### 3.7 確認の順序（終了コードの優先）

1. 引数の形（Click の使い方の誤りは `main()` が終了64にする）。`resume_with_args`・`run_not_found`・`time_group_conflict` は、ここで判定する。
2. 入力のパスの検査：通常のファイル・symlink でない・拡張子・realpath が `.factory/` の下でない（終了1、`path_refused`）。
3. ヘッダの読み（データの行は読まない）：列の存在（終了64、`column_not_found`）・ヘッダ行の有無（終了1、`header_missing`）・`--metric` の検査：`--task` を明示したときは、その task の許す指標で（終了64、`metric_not_allowed`）。`auto` のときは、どの task にも無い指標だけ（終了64）。
4. kill switch を読む（§5.2）。
5. 排他リースを取る。
6. run のディレクトリを作り、`request.json`・`manifest.json` を書く。以後の拒否（`too_few_rows` など）は、状態 `failed` の run として残る。

- 1〜5 で拒否した場合は、run のディレクトリを作らない。出力の `run_created` は `false` である。
- 「`--metric` が task に合うか」は、task の判定（目的変数の分布が要る）のあとでしか決まらない。`auto` で判定した task に合わない指標は、手順6の後に分かる。その場合は run のディレクトリが既にあるので、状態 `failed`・理由 `metric_not_allowed`・終了1で残す（§11.2 の 52）。

## 4. 実行の名前と保存

### 4.1 run id

- 形式は `{YYYYMMDD}-{uuid4}`。例：`20261128-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c`。
- 日付はローカルの実行日、uuid は `uuid.uuid4()` の標準表記（小文字）。
- 正規表現：`^\d{8}-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`
- run id は「project 名」に当たる。ただし台帳に project の実体は作らない。
- run id は、起動前に止まった場合も採番して出力に含める（`run_created: false`）。

### 4.2 1回の実行のファイル

```mermaid
flowchart LR
  rid["run id: YYYYMMDD-uuid4（1回の実行）"]
  subgraph run [".factory/quick/{run_id}/"]
    req["request.json 検証済みの要求"]
    man["manifest.json 状態・digest・件数・理由コード"]
    stp["steps/*.json 手順の結果と final_predictions.npz"]
    dat["data/frame.parquet 使う列だけの取込後のコピー"]
    stu["study.db Optuna（SQLite）"]
    mdl["models/ 保存したモデル（変換の状態を含む）"]
    log["logs/"]
  end
  subgraph rep [".factory/reports/quick/{run_id}/"]
    rmd["report.md"]
    rhtml["report.html"]
    rsum["summary.json"]
    chr["charts/*.png"]
  end
  subgraph mlf ["MLflow 実験 quick/{run_id}"]
    mb["baseline-dummy・baseline-linear"]
    mt["族-trial-NNN（各 trial）"]
    mf["final"]
  end
  subgraph led [".factory/control.sqlite"]
    ev["quick_run: started・step_done・finished・failed・stopped"]
  end
  rid --> run
  run --> rep
  run --> mlf
  run --> led
```

- **場所の意味**：`.factory/quick/{run_id}/` は再開と再現のための作業の場所であり、Claude Code の file tool から読めない（ただし `manifest.json` は読める。§10）。`logs/` は `.factory/logs/` ではなくこの中に置く。`.factory/reports/quick/{run_id}/` は Claude Code が読める、集計だけの場所である。MLflow（実験 `quick/{run_id}`）は実験と指標の記録である。`.factory/control.sqlite` の台帳は監査イベントだけを残す（job 行・予算予約は作らない。§8.2）。
- **独立**：2つの実行は run id・ディレクトリ・実験・study・レポートが別である。1つを消しても他に影響しない。削除は人が行う（`.factory/**` の編集は Claude Code に許さない）。コマンドは提供せず、手順書に場所を書く。
- **MLflow**：実験 `quick/<run_id>`、trial key は `quick-<run_id>-<step>`（小文字）。

## 5. 手順（checkpoint 付き。完了した手順は再開で飛ばす）

### 5.1 全体

手順は10。`intake` → `profile` → `split` → `screen` → `features` → `baseline` → `tune` → `final` → `record` → `report`。排他リースは run のディレクトリを作る前に取り、`intake` から `report` までの全体で保持する。kill switch は、排他リースを取る前と、実行中（各手順の前と、各 trial の前後）に確認する。

```mermaid
flowchart TD
  req["factory quick run（引数とヘッダの検査。run id を採番）"] --> pre{"起動前の検査（64・1。dir は作らない）"}
  pre -- "拒否" --> rej["終了64または1（reason）"]
  pre -- "通る" --> ks0{"kill switch を読む（排他の前）"}
  ks0 -- "読めない" --> rej1["拒否 kill_switch_unknown・終了1・failed を best-effort で記録"]
  ks0 -- "立っている" --> st75a["stopped・kill_switch_set・終了75（dir は作らない）"]
  ks0 -- "立っていない" --> lk{"排他リース training を取る"}
  lk -- "取れない" --> ex73["拒否・終了73（dir は作らない）"]
  lk -- "取れた" --> dir["run dir を作り request と manifest を書く"]
  dir --> s1
  subgraph lease ["排他リース training"]
    s1["1 intake 取り込みの安全（checkpoint）"] --> s2["2 profile label 非依存の理解（checkpoint）"]
    s2 --> s3["3 split quick 専用の分割（checkpoint）"]
    s3 --> s4["4 screen train だけで label の検査（checkpoint）"]
    s4 --> s5["5 features train だけで fit（checkpoint）"]
    s5 --> s6["6 baseline（checkpoint）"]
    s6 --> s7["7 tune 探索（checkpoint）"]
    s7 --> ks1{"各 trial の前後・各手順の前で kill switch"}
    ks1 -- "立っていない" --> s7
    ks1 -- "立っている" --> st75b["stopped・終了75（dir は残り --resume で再開）"]
    s7 --> s8["8 final test は1回（宣言・予測・指標）"]
    s8 --> s9["9 record MLflow と台帳（checkpoint）"]
    s9 --> s10["10 report 集計だけ（checkpoint）"]
  end
  s10 --> ok["succeeded・終了0"]
  ok -.-> human["人だけ：実行の削除（コマンドは無い）"]
```

- ひし形は kill switch の確認点と、起動前の検査である。囲みは排他リースの範囲で、`intake`（1）から `report`（10）までの全体を含む。点線は人の操作である。
- kill switch は、各手順の前にも確認する（図では `tune` の後の確認だけを描く）。

### 5.2 共通の規則

| 規則 | 内容 |
|---|---|
| 順序と名前 | `intake` → `profile` → `split` → `screen` → `features` → `baseline` → `tune` → `final` → `record` → `report`。`steps/<step>.json` のファイル名にも使う |
| checkpoint | 各手順は `steps/<step>.json` を原子的に書く（一時ファイル → fsync → rename）。`manifest.json` に、手順ごとの `{state, result_digest, attempt}` を持つ。再開のとき `done` の手順は飛ばす |
| manifest | `quick_format`（整数の版。この版は1）・ライブラリの版（numpy・pandas・scikit-learn・optuna）・`data_sha256`（元ファイルのバイト列の SHA-256。記録のみ）・手順ごとの状態・`state`（`running`・`succeeded`・`failed`・`stopped`）・`test_claim`・`ledger_emitted`。`request.json` と `manifest.json` は、run のディレクトリを作った直後（intake の開始）に、原子的に書く |
| 排他リース | `runtime.exclusive.hold(paths, "training", detail="quick:<run_id>")` を、run のディレクトリを作る前に取り、`intake` から `report` までの実行の全体で保持する。`--resume` も同じ。取れなければ終了73。その場合 run のディレクトリは作らない |
| kill switch（排他の前） | `orchestration.ledger.read_kill_switch(root)` を排他リースの前に読む。立っていれば、run のディレクトリは作らず、終了75、状態 `stopped`（出力の JSON に `reason: kill_switch_set`）、監査イベント `stopped` を1つ残す（run id は採番して記録する。`run_created: false`）。読めなければ（`sqlite3.Error`）`reason: kill_switch_unknown`、終了1。監査イベント `failed`（理由 `kill_switch_unknown`）を best-effort で1つ残す（台帳に書けないときは残さない） |
| kill switch（実行中） | 各手順の前と、各 trial の前後に読む。立っていれば、状態 `stopped`・終了75。ディレクトリは残り、`--resume` で再開できる |
| 監査 | 台帳に `started`・`step_done`・`finished`・`failed`・`stopped` を残す（§8.2）。**at-least-once**：手順の checkpoint のあとに出し、`ledger_emitted` に記録する。再開で出し直すことがあり、重複しうる（detail の `attempt` で区別する） |
| 上限 | `--minutes` は探索の上限で実行全体の目安（§10）。profile の `max_trial_minutes`（1 trial。trial の間で確認する soft な上限）と `cpu_threads`（スレッド）。trial の数は profile では変えない（§7.4） |
| 結果の出し方 | 手順の結果は集計だけ（列名・件数・比率・理由コード）。生の値・行を入れない。目的変数のクラスのラベルは §5.4.2 の条件のときだけ件数つきで出す |

#### 5.2.1 再開の規則

`--resume <run_id>` は、保存した `data/frame.parquet` と `request.json` から続ける。元のデータのパスは使わない（元ファイルが変わっても影響しない）。

| 状態 | 再開 | 結果 |
|---|---|---|
| `succeeded` | しない | 保存した結果をそのまま返す（終了0） |
| `stopped` | する（kill switch が立っていないことを確かめ、排他リースを取る） | 完了した手順を飛ばして続ける |
| `running` で排他リースが取れる | する（`crashed` とみなす） | 同上 |
| `running` で排他リースが他にある | しない | 終了73 |
| `failed` | しない | 終了1、`not_resumable`。新しい実行を始める |
| `manifest` の `quick_format` が違う、またはライブラリの版が主要版（numpy・pandas・scikit-learn・optuna）で変わった | しない | 終了1、`code_changed`。新しい実行を始める |
| 手順の `result_digest` が食い違う | しない | 終了1、`run_corrupt` |

- 再開するとき、`steps/final.json` が無い手順からの続きは、§5.10 の宣言の状態に従う。
- Optuna の study：再開のとき、RUNNING のまま残った trial は FAIL にし、完了済みの trial の数を数え直す。
- MLflow の記録は冪等である。凍結した run を書き換えない（§8.1）。
- 起動前の拒否（kill switch・排他・引数の誤り）では run のディレクトリを作らないので、`--resume` はできない。

### 5.3 intake（取り込みの安全）

| 規則 | 内容 | 失敗時 |
|---|---|---|
| 通常のファイル | symlink でない（`O_NOFOLLOW`）。通常のファイルである | 拒否（起動前。`path_refused`、終了1） |
| 拡張子 | `.csv`・`.tsv`・`.parquet`・`.pq` | 拒否（起動前。`path_refused`、終了1） |
| 置いてはいけない場所 | realpath が `.factory/` の下（`.factory/operator`・`.factory/data/raw`・`.factory/data/derived`・`.factory/data/labels`・`.factory/data/splits` などを含む）。同じ inode を含む | 拒否（起動前。`path_refused`、終了1） |
| ヘッダ | csv はヘッダ行が必須 | `header_missing`（起動前。終了1）。ヘッダが無いと、データの行が列名になるため |
| 文字コード | utf-8 の csv | `encoding_unreadable`（終了1） |
| サイズの爆弾 | parquet は metadata（行数・列数）を先に読む。csv はファイルの大きさを先に確かめ、10万行の chunk で行数の上限 + 1 まで読んでから全体を読む | 上限を超えたら `too_large_for_profile`（終了1） |
| 上限 | §5.3.1 の表。ファイルのバイト数・行・列の値を超えると拒否 | `too_large_for_profile`（終了1） |
| 推定メモリ（intake） | 行 × 列（`--exclude` を除く全列。profile の除外より前に数える）× 8 × 4 バイトが、profile の `rss_target_gib` の半分を超えると拒否。上限と推定メモリの**厳しい方が効く** | `too_large_for_profile`（終了1） |
| 推定メモリ（features の後） | 展開後の行列（train の行 × 特徴量の数 × 8 バイト）が `rss_target_gib` の35%を超えると拒否（§5.7） | `too_large_for_profile`（終了1） |
| 保存の上限 | データのコピーの前に、`.factory` の大きさ + コピーの推定が `storage_cap_gib` を超えるなら拒否（§5.3.1） | `storage_cap_reached`（終了1） |
| 最小の行数 | 50 行 | `too_few_rows`（終了1。50 未満は拒否） |
| 少ない行 | 200 行未満 | `small_data`（警告） |

- 拒否の文言には値・列の値を入れない。理由コード・件数・列名（安全な形のもの。§9.4）・上限だけを出す。
- 取り込み後、使う列（目的変数・時間・グループ・特徴量）だけを `data/frame.parquet` にコピーする（再現のため）。
- 元ファイルの SHA-256（バイト）を記録する。元ファイルが後で変わっても検出できる。

#### 5.3.1 profile 別の上限（目安）

| profile | ファイル | 行 | 列 | `rss_target_gib`（profiles.py） | `storage_cap_gib`（profiles.py の `Profile.storage_cap_gib`） | 推定メモリの規則から導く上限（※） |
|---|---|---|---|---|---|---|
| lite | 100 MiB | 500,000 | 300 | 2.0 | 3 | 1 GiB。行 × 列 × 32 バイト で約3,355万セル |
| standard | 500 MiB | 2,000,000 | 500 | 6.0 | 10 | 3 GiB。約1億セル |
| extended | 1 GiB | 5,000,000 | 1,000 | 10.0 | 20 | 5 GiB。約1億6,777万セル |

※ 最後の列は、推定メモリの式（行 × 列 × 8 × 4 バイト が rss/2 以下）から導いた換算である。仕様の文ではない。行と列の上限（表の値）は、この規則の下で同時には届かない。どちらも有効で、厳しい方が効く。`storage_cap_gib` は profiles.py の既存の項目（`Profile.storage_cap_gib`：lite 3・standard 10・extended 20 GiB）である（§11.2 の 27）。

### 5.4 profile（データの理解。label 非依存）

- `profile` は、モデルの学習や目的変数との関係の検査を含まない。使うのは、列の型・欠損・分布と、次の2つの目的変数の扱いだけである：(a) 目的変数の欠損の行を落とす（件数を記録する）、整数値の float（0.0・1.0 のような値）は整数へ変換する、(b) task の判定。
- **task の判定**（目的変数の分布だけを使う）：

| 目的変数の型 | 判定 |
|---|---|
| bool・文字列・カテゴリ | 分類 |
| 整数で異なる値が20以下 | 分類（警告 `numeric_as_class`：「数値だが分類として扱う」） |
| それ以外の数値 | 回帰 |

- 分類では、異なる値が2なら二値、3以上なら多クラス。`--task` の明示が優先する。
- クラスが50を超えると拒否（`too_many_classes`、終了1）。単一クラスは拒否（`single_class`、終了1）。
- 二値の正例の決め方は §5.4.3。

- **列の除外**（profile の段階）。除外の優先順位は次の順（上が先。1つの列には最初に当たった理由だけを付ける）：`user_excluded` > `split_key` > `high_missing` > `constant` > `id_like` > `text_like` > `datetime_unparsed`。除外した列と理由コードを結果とレポートに残す（列名と理由コードだけ）。`target_reproduction` は screen（§5.6）で検査する。

| 理由コード | 条件 |
|---|---|
| `user_excluded` | `--exclude` で指定された |
| `split_key` | 時間列・グループ列。分割に使うので、特徴量から自動で除外する |
| `high_missing` | 欠損が 60% を超える |
| `constant` | 欠損を除いた異なる値が 1 以下 |
| `id_like` | 異なる値の比が 0.98 以上、かつ異なる値が 50 を超え、文字列または整数 |
| `text_like` | 文字列で平均長が 50 を超え、かつ異なる値の比が 0.5 を超える（文章は特徴量にしない） |
| `datetime_unparsed` | 日時らしいが日時として解釈できない列（§5.4.1）。`--time-column` のとき終了1 |

- **警告**（列は残す）：

| 理由コード | 条件 |
|---|---|
| `class_imbalance` | 少数クラスの比が 5% 未満 |
| `small_data` | 200 行未満 |
| `duplicate_rows` | 特徴量と目的変数が完全に同じ行の比が 1% 以上 |
| `numeric_as_class` | 整数で異なる値が20以下（分類として扱う） |
| `many_missing` | 残した列に欠損が 30% を超える列がある（その列の数を出す） |

- **結果**：列ごとの型・欠損率・異なる値の数・処理方針（集計だけ）。生の値・行は結果に入れない。目的変数のクラスのラベルは、§5.4.2 の条件を満たすときだけ、クラスごとの件数とともに出す。

#### 5.4.1 日時の判定

- dtype が datetime64 の列は日時である。
- object の列は、欠損を除いた値の 95% 以上が `pandas.to_datetime(errors="coerce")` で解釈でき、かつ値が日付らしい（数字と `-` `/` `:` を含む）とき日時とする。
- 日時らしいが 95% 未満の object の列は `datetime_unparsed`。`--time-column` に指定された列が解釈できないときも `datetime_unparsed` であり、そのときは終了1。
- 日時の特徴量の基準日は、train の最小の日時である（fit は train だけ）。

#### 5.4.2 目的変数のクラスのラベルの出力

- 目的変数のクラスのラベルは、集計（クラスごとの件数）として出してよい。条件は次の3つをすべて満たすこと：クラスが20以下、各ラベルが40文字以下、ラベルが `^[A-Za-z0-9_.\- ]+$` に一致する。
- 条件を満たさないラベルは `class_<k>` と書く（k は件数の順の番号）。
- canary の試験は、**特徴量の値・カテゴリ名・列の値・ID の値**に置く（目的変数のクラスのラベルは対象外）。出力にデータの値を出さない規則は、ラベル以外のすべての値に適用する。

#### 5.4.3 二値の正例

- 正例の決め方：ラベルが {0, 1} なら 1、{False, True} なら True、それ以外は **train で少数のクラス**（同数なら並べ替えで後ろのクラス）。
- 決めた正例は `positive_label` として記録し、レポートにも書く（ラベルの出力の条件は§5.4.2）。
- 目的変数が 0/1 で NaN を含み float64 になる場合は、NaN を落としてから整数へ変換し、そのあとに task を判定する。

### 5.5 split（分割。quick 専用）

`data.split` は使わない（`SPLITS` の名前が `train`・`dev`・`acceptance` で、日単位の切りと層ごとの丸めが仕様と合わないため）。`quick/split.py` に書く。

- 比率：train 0.70・valid 0.15・test 0.15。件数は最大剰余法で整数にする。
- **キー**：各行の**特徴量（使う列。`split_key` の列を除く）の内容**のハッシュ（seed を込める。目的変数は含めない）を [0, 1) の値 u にする。同じ内容の行は同じ u になり、同じ分割に入る（重複行が分割をまたがない）。キーは行の順に依らない。
- **方針は次の優先順位で選ぶ**：時間 > グループ > 層化（分類）> 無作為（回帰）。

| 条件 | 方針 | 規則 |
|---|---|---|
| `--time-column` がある | 時間順 | `(時間, 元の行番号)` で安定ソートし、**行の比**で切る（最新15%が test、その前の15%が valid）。数値の時間列も可 |
| `--group-column` がある（時間列が無い） | グループ | グループの値の u の昇順に並べ、train の目標行数に達するまで丸ごと train に、次に valid に、残りを test に割り当てる |
| 分類（時間列・グループ列が無い） | 層化 | クラスごとに u の昇順に並べ、**クラスごとに正確な件数**（最大剰余法）で train・valid・test に切る |
| 回帰（時間列・グループ列が無い） | 無作為 | u の昇順で全体を 70・15・15 に切る |

- `--time-column` と `--group-column` の同時指定は拒否する（終了64、`time_group_conflict`）。
- **行の順への依存**：時間順の分割は、同時刻の行の間だけ行の順に依る（安定ソートの元の行番号による）。それ以外（層化・グループ・無作為）は行の順に依らない。同じデータ・seed で同じ分割になる。

- **検査**：

| 検査 | 内容 | 失敗時 |
|---|---|---|
| 行数 | train は 20 行以上、valid と test は各 10 行以上 | `split_too_small`（終了1） |
| クラス（train） | 分類は各クラスが train に 3 件以上 | `class_too_small`（終了1。件数は出してよい） |
| クラス（valid・test） | 二値は正例・負例、多クラスは各クラスが valid・test のそれぞれに 3 件以上 | `class_too_small`（終了1） |
| 実現した比 | グループ分割は目標の比から ±10 ポイント以上ずれたら拒否。ほかの分割は ±3 ポイント（端数の許容を含む） | グループは `group_split_unbalanced`（終了1）。ほかは `split_invariant_violated`（終了1） |
| 時間順 | train の最大 ≤ valid の最小 ≤ test の最小 | `split_invariant_violated`（終了1） |
| group | グループは分割をまたがない | `split_invariant_violated`（終了1） |
| 統計 | test の統計は train の fit に使わない | — |

- 実行できる最小のデータは約70行である（`too_few_rows` は50行未満。valid と test の各10行を、15%の比率で満たす行数）。
- 分割の結果（件数・比率・少数クラスの件数・方針）は、集計だけを `steps/split.json` に残す。

### 5.6 screen（label に依存する検査。train だけ）

`screen` は `split` の後に行い、**train だけ**を使う。test と valid の目的変数は見ない（M5）。

- **target_reproduction**（`data.validate.detect_target_reproduction` は使わない。遅く、仕様より狭いため）。train の各特徴量列（元の列。`split_key` を除く）について、次のどれかに当たれば `target_reproduction` として除外する（理由の優先：この段階では他の除外理由と重なった列はすでに profile で除外済み）：
  - (a) 目的変数と等しい。
  - (b) 数値どうしで絶対値の Spearman の順位相関が 0.999999 以上（目的変数と単調な関係）。
  - (c) 低カーディナリティ（異なる値の比 < 0.5）の列で、値ごとに目的変数が一定（完全に決める）。
  - 全部 NaN の列は対象外。
- 実行の時間の上限は `--minutes` の 20%。各列の前に kill switch を確認する。時間の上限に達したら、残りの列の検査を打ち切り、警告 `screen_time_cut` を残す（§11.2 の 30）。
- **leak_suspect**（列は残し、警告だけ）：1列だけの浅い木で目的変数を当てる。評価の方法は、train の中を hash の u の順で 3 : 1 に分け、前の部分で学習し後の部分で測る（§11.2 の 29）。警告の条件は次のとおり。
  - 二値：AP ≥ 0.99 かつ、prior（クラスの割合）の AP より +0.2 以上高い。
  - 多クラス：accuracy ≥ 0.99 かつ、dummy より 0.05 以上高い。多数クラスが 99% 以上でも、全列を警告しない。
  - 回帰：R² ≥ 0.99（dummy の R² は約0なので、差の条件は付けない）。
- 人は、警告を見て `--exclude` で列を決める（次の実行の判断。この実行の列は残す）。

### 5.7 features（特徴量。train だけで fit）

| 種類 | 処理 |
|---|---|
| 数値 | 中央値で補完。欠損が train に1件以上ある列は欠損フラグを足す。線形モデルには標準化 |
| カテゴリ（文字列・カテゴリ・低カーディナリティの整数） | 異なる値が20以下なら one-hot（未知は無視）。21以上なら出現頻度の順位による ordinal（未知は -1） |
| 日時 | 年・月・日・曜日・時（定数でないものだけ）・基準日（train の最小の日時）からの日数 |
| 真偽（bool） | 0 / 1 |

- **特徴量の名前は番号**（`f0001`・`f0002`…）。カテゴリの値を名前に入れない（`col=value` を作らない）。
- 元の列への対応表（どの列が、どの処理で、何個の特徴量になったか）だけを `features.json` に持つ。
- 変換の内部の状態（カテゴリの値の一覧を含む）は `models/` に保存し、出力に出さない。
- fit は train だけ（最終の再学習では train + valid）。
- 展開後の行列の大きさを検査する（§5.3 の表。train の行 × 特徴量の数 × 8 バイトが `rss_target_gib` の35%を超えたら `too_large_for_profile`）。

### 5.8 baseline（ベースライン）

| 名前 | 分類 | 回帰 |
|---|---|---|
| `dummy` | 二値は prior スコア（train の正例の割合）。多クラスは**クラスの事前確率**（予測確率。log_loss を計算できる。硬い予測は確率の最大のクラス＝最頻クラス） | train の中央値 |
| `linear` | ロジスティック回帰（C=1、`max_iter` は 1000 以上）。多クラスも同じ | Ridge（alpha=1）。どちらも調整しない単純なモデル |

- ベースラインは valid で評価する。最終では train + valid で再学習し、test で評価する（他のモデルと同じ条件）。
- `linear` は**調整しない**。探索で選んだ調整済みのモデルとの比較は、調整の差を含む（レポートに注記する）。

### 5.9 tune（ハイパーパラメータ探索）

- モデル族と探索空間は§7。目的関数は **valid の主指標**（train で fit し valid で測る）。
- **trial の割当**（§7.2）：利用できる族を優先順 `hgb`・線形（`logistic`／`ridge`）・`lightgbm`・`xgboost` に並べる。F = 利用できる族の数。各族に `floor(trials / F)` を割り当て、余りは優先順の先頭の族から1つずつ足す。合計はちょうど `--trials` になる。`trials < F` のときは、優先順の先頭 `trials` 個の族だけを探索し、残りは警告 `family_skipped_budget` を残して探索しない（ベースラインは常に評価する）。
- **時間の配分**：族ごとに、残りの時間を「その族の残りの trial 数 ÷ 全族の残りの trial 数」で配る。先の族が後の族の時間を使い切らない。
- **失敗**：valid の指標が未定義（None・NaN）、または trial が例外で終わったときは、その trial を Optuna の FAIL として数え、警告 `trial_failed`（件数）を残す。ある族の trial がすべて失敗したら、その族を除いて続け、警告 `family_failed`。全族が失敗したら `no_model`（終了1）。
- `--minutes` が尽きて1つも trial が完了しなければ、ベースライン（`linear`）を最終のモデルにして続け、警告 `no_trials_completed` を残す。
- 逐次（並列1）。各 trial の前後で kill switch を確認する（§5.2）。`max_trial_minutes` は trial の間で確認する soft な上限である（1回の fit の途中では止められない）。
- study は `.factory/quick/<run_id>/study.db`（SQLite。pickle 無し）。中断したら study DB から再開し、RUNNING のまま残った trial は FAIL にし、同じ trial を重ねない（§5.2.1）。
- 探索の値は**楽観的**と表示する（valid を選択に使っているため）。

### 5.10 final（最終の評価。test は1回だけ）

test の使用は、次の宣言と保存の順序で守る（B1）。

| 順 | 内容 | 記録 |
|---|---|---|
| (1) | 最良の設定とベースラインを train + valid で再学習する | — |
| (2) | モデルを原子的に保存し、digest を記録する | `models/`、manifest |
| (3) | **test の使用を宣言する**（test の X・y に触れる前）。宣言は、評価するモデルの digest の組と時刻 | manifest の `test_claim = {model_digests, at}`、fsync して書く |
| (4) | test の予測を計算し、予測値だけを原子的に保存する（データの値ではない） | `steps/final_predictions.npz` |
| (5) | 保存した予測から指標と区間を計算する | — |
| (6) | 結果を書く | `steps/final.json` |

- **再開の規則**：宣言が無ければ (3) から続ける（(1)(2) は済んでいる）。宣言があり予測が保存済みなら、予測を再利用する（再評価しない）。宣言があり予測が無いときは、宣言のモデル digest と保存済みのモデルが一致するなら、同じモデルの予測の再計算を許す（結果は同一で、testへの適応ではない）。一致しなければ `test_already_used`（終了1、再開不能）。
- testの使用を宣言する前に、trainとvalidだけで決まる処理（特徴量の重要度の計算）と、testの値を読まない検査（時間順の時刻キー・グループIDのNaNと長さ、class_orderの長さ、指標の許可）を済ませる。宣言の後に失敗してtestを使い切ることを避けるため。
- 宣言の後、宣言したモデルを保存したファイルから読み戻すときは、manifestの宣言のdigestの組と照合する。組が違えば `test_already_used`、ファイルが無ければ `run_corrupt`。
- `test_evaluations` は「異なるモデル digest の組での評価の回数」で、常に 1 である。manifest に記録する。
- **指標と区間**：主指標と補助の指標（§6）、信頼区間（§6.2）、最終とベースライン（dummy・linear）との対の差と、その区間。
- **特徴量の重要度（診断）**：train だけで fit した最良の設定のモデル（探索の段階のモデル）を **valid** で測った permutation importance（n_repeats = 5、seed 固定）。**元の列ごと**に、元の列を並べ替えてから変換する。最終モデル（train + valid で再学習したモデル）では計算しない（valid を見ていないモデルで測るため）。レポートには「探索の段階のモデル（train だけ）の重要度」と明記する。「重要度は診断であり、因果や重要性の判断の根拠ではない」とも明記する。

### 5.11 record・report（概要）

- `record`：MLflow（実験 `quick/<run_id>`）と台帳の監査イベントを残す。詳細は§8。
- `report`：`.factory/reports/quick/<run_id>/` に集計だけのレポートを作る。詳細は§9。
- 両方とも冪等である。

### 5.12 理由コードと警告の一覧

仕様が名前を挙げた理由コード（decisions.md・decisions2.md の文言）と、この版で名前を付けたもの（決定 53）を、手順ごとに並べる。

| 理由コード | 手順 | 種類 | 規則 | 終了コード |
|---|---|---|---|---|
| `path_refused` | 起動前 | 拒否 | 通常のファイルでない・symlink・拡張子・realpath が `.factory/` の下 | 1 |
| `header_missing` | 起動前 | 拒否 | csv にヘッダ行が無い | 1 |
| `too_few_rows` | intake | 拒否 | 行が 50 未満 | 1 |
| `too_large_for_profile` | intake・features | 拒否 | ファイル（バイト数）・行・列の上限を超える、推定メモリ（intake の規則、または features の後の35%）を超える | 1 |
| `storage_cap_reached` | intake | 拒否 | `.factory` の保存の上限を超える（コピーの前） | 1 |
| `encoding_unreadable` | intake | 拒否 | utf-8 の csv として読めない | 1 |
| `too_many_classes` | profile | 拒否 | クラスが 50 を超える | 1 |
| `single_class` | profile | 拒否 | 単一クラス | 1 |
| `split_too_small` | split | 拒否 | train が 20 行未満、または valid・test が各 10 行未満 | 1 |
| `class_too_small` | split | 拒否 | 分類で、train に 3 件未満のクラス、または valid・test の少数クラスが 3 件未満 | 1 |
| `group_split_unbalanced` | split | 拒否 | グループ分割の実現した比が目標から ±10 ポイント以上ずれた | 1 |
| `split_invariant_violated` | split | 拒否 | 時間順の逆転、group の分割またぎ、目標の比の大きなずれ（グループ以外） | 1 |
| `column_not_found` | 起動前（ヘッダ） | 使い方の誤り | `--target`・`--time-column`・`--group-column`・`--exclude` の列が無い | 64 |
| `metric_not_allowed` | 起動前（ヘッダ） | 使い方の誤り | `--task` を明示したときはその task の許す指標で、`auto` のときはどの task にも無い指標を `--metric` に指定した（判定後に task に合わないものは run を failed・終了1で残す） | 64（判定後は1） |
| `time_group_conflict` | 要求の検査 | 使い方の誤り | `--time-column` と `--group-column` を同時に指定した | 64 |
| `resume_with_args` | 要求の検査 | 使い方の誤り | `--resume` と他のオプションを併用した | 64 |
| `run_not_found` | 要求の検査 | 使い方の誤り | `--resume` の run が無い、または run id の形式が不正 | 64 |
| `not_resumable` | 再開 | 拒否 | `failed` の実行を再開しようとした（新しい実行を始める） | 1 |
| `code_changed` | 再開 | 拒否 | `quick_format` または主要なライブラリの版が変わった（新しい実行を始める） | 1 |
| `run_corrupt` | 再開 | 拒否 | 手順の `result_digest` が食い違う | 1 |
| `test_already_used` | final | 拒否 | 宣言されたモデルの digest と、保存済みのモデルが一致しない（再開不能） | 1 |
| `no_model` | tune | 拒否 | 全族の trial が失敗した | 1 |
| `internal_error` | 任意 | 失敗 | 想定外の例外（メッセージは出さず、クラス名だけを出す） | 1 |
| `kill_switch_set` | 起動前・実行中 | 停止 | kill switch が立っている（状態 `stopped`） | 75 |
| `kill_switch_unknown` | 起動前 | 拒否 | kill switch が読めない（`sqlite3.Error`）。監査 `failed` を best-effort で残す | 1 |
| `constant` | profile | 除外 | 欠損を除いた異なる値が 1 以下 | —（実行は続く） |
| `id_like` | profile | 除外 | ID 様の列 | —（実行は続く） |
| `high_missing` | profile | 除外 | 欠損が 60% を超える | —（実行は続く） |
| `text_like` | profile | 除外 | 文章様の列 | —（実行は続く） |
| `datetime_unparsed` | profile | 除外 | 日時らしいが解釈できない（§5.4.1）。`--time-column` のときは終了1 | —（実行は続く） |
| `user_excluded` | profile | 除外 | `--exclude` で指定 | —（実行は続く） |
| `split_key` | profile | 除外 | 時間列・グループ列（分割に使うため） | —（実行は続く） |
| `target_reproduction` | screen | 除外 | 目的変数と同一・単調・完全に決める（§5.6） | —（実行は続く） |
| `leak_suspect` | screen | 警告 | 1列の浅い木で指標が高すぎる（列は残す） | —（実行は続く） |
| `class_imbalance` | profile | 警告 | 少数クラスの比が 5% 未満 | —（実行は続く） |
| `small_data` | intake・profile | 警告 | 200 行未満 | —（実行は続く） |
| `duplicate_rows` | profile | 警告 | 特徴量と目的変数が完全に同じ行の比が 1% 以上 | —（実行は続く） |
| `numeric_as_class` | profile | 警告 | 整数で異なる値が20以下（分類として扱う） | —（実行は続く） |
| `many_missing` | profile | 警告 | 残した列に欠損が 30% を超える列がある | —（実行は続く） |
| `screen_time_cut` | screen | 警告 | screen の時間の上限（`--minutes` の20%）で、残りの列の検査を打ち切った | —（実行は続く） |
| `booster_unavailable` | tune | 警告 | libomp・パッケージが無い、または無効化されている。ブースター族を外す（どの族か書く） | —（実行は続く） |
| `family_unavailable` | tune | 警告 | ブースター以外の門（gate）を持つ族を、この process が使えない（V05）。その族を外し、`<族> <理由コード>` を書く。理由コードは閉じた一覧（`plugin_refused`・`plugin_missing`・`dependency_missing`・`not_on_allow_list` など）で、probe の文は記録しない。plugin の族は、許可一覧にその plugin の id が**載っているのに**使えないときだけ警告し、載っていないときは候補にせず何も記録しない（§7.1） | —（実行は続く） |
| `family_skipped_budget` | tune | 警告 | `trials` が利用できる族の数より少なく、優先順の後ろの族を探索しない | —（実行は続く） |
| `trial_failed` | tune | 警告 | 失敗した trial の件数 | —（実行は続く） |
| `family_failed` | tune | 警告 | ある族の trial がすべて失敗し、その族を除いた | —（実行は続く） |
| `no_trials_completed` | tune | 警告 | `--minutes` が尽き、完了した trial が無い（ベースラインを最終にする） | —（実行は続く） |

- 理由コードの名前は、列名や値を含まない。

## 6. 指標と比較（verdict 語）

### 6.1 指標

| task | 既定の主指標 | 許す指標（`--metric`） | 向き |
|---|---|---|---|
| 二値 | `average_precision` | `average_precision`・`roc_auc`・`f1`（しきい値 0.5）・`log_loss`・`accuracy` | `log_loss` は小さいほど良い。他は大きいほど良い |
| 多クラス | `macro_f1` | `macro_f1`・`accuracy`・`log_loss` | `log_loss` は小さいほど良い。他は大きいほど良い |
| 回帰 | `mae` | `mae`・`rmse`・`r2` | `mae`・`rmse` は小さいほど良い。`r2` は大きいほど良い |

- `--metric` は、その task で許す指標のどれかを選ぶ。選んだものが主指標になり、残りは補助として報告する。許さない指標は終了64（`metric_not_allowed`）。
- 計算の場所：`average_precision`・`macro_f1`・`accuracy`・`mae`・`rmse` は `evaluation.metrics` を、`roc_auc`・`f1`・`log_loss`・`r2` は `sklearn.metrics` を使う。`quick/metrics.py` で、この2つを統一した関数にする。
- `macro_f1` は `n_classes` を渡す（再標本でクラスを欠いても、クラス数を固定する）。
- **未定義の扱い**：
  - 指標が未定義（None・NaN）の値は記録しない（省く）。JSON では `null` にする。
  - sklearn の `roc_auc`・`log_loss` は、単一クラスの再標本で None を返す薄い関数で包む。
  - 信頼区間の再標本で、クラスを欠く再標本または未定義の再標本が 1% を超えるとき、区間は未定義（`undefined`）とし、verdict は `inconclusive`。

### 6.2 信頼区間と対の差

- 区間の方法は分割に合わせる（M11）：グループ分割は `cluster_bootstrap`（クラスタ = test のグループ）、時間順は `block_bootstrap`（ブロック長 ⌈√n⌉）、その他（層化・無作為）は `paired_bootstrap`。方法の名前をレポートに書く。
- いずれも percentile の bootstrap、1000回、95%。seed を固定する。`evaluation.bootstrap` の既存の部品は読み取りで再利用してよい（編集しない）。
- 最終とベースライン（dummy・linear）との対の差と、その区間を出す（対の差は、同じ再標本の上で計算する）。
- 指標の値は test の値である（§3.4）。

### 6.3 verdict 語（比較ごと）

| verdict | 条件 | レポートの日本語 |
|---|---|---|
| `better` | 改善の方向に区間が 0 を含まない | ベースラインより良いことが示唆される |
| `worse` | 悪化の方向に区間が 0 を含まない | ベースラインより悪い |
| `no_detectable_difference` | 区間が 0 を含む | 差は検出できない |
| `inconclusive` | test の行数が 30 未満、または test の少数クラスが 5 件未満、または指標が未定義、または区間が未定義 | 標本が少なく判定できない |

- 少数クラスの定義：二値は test の正例・負例のうち件数の少ない方、多クラスは test の最小のクラス。
- verdictは、最終とベースラインとの対の差の信頼区間だけから決まる（`metrics.verdict`）。区間とは別の第二の検定（例：ラベルの置換検定）によって上書きされることはない。
- **合格・不合格・配備可・因果の語は使わない。** verdict 語に合否を使わない。
- レポートの結論は、dev の標本内の記述であることを明記する（§9）。

### 6.4 標本が小さいとき

- test が 30 行未満なら verdict は常に `inconclusive` である。`n < 200` では、test がこの下限を下回りうる（15% の test）。
- 分割の偶然の影響は大きい。反復の hold-out は将来の検討とし、この版は行わない。
- Average Precision の点推定は小標本で偏る。ランダムなスコアでも事前確率より高く出る。区間はこの偏った点推定のまわりの percentile bootstrap であるため、信号のないデータでも `better` と判定することがある（n_test=100の模擬では、片側の名目2.5%に対して約11%）。testが200行未満（定数 `SMALL_SAMPLE_CAUTION_N = 200`）のときは、結果を注意して読む。ラベルの置換検定による追加の歯止めは試したが、rmse・mae・log_loss・r2で予測の分散に依存して校正が崩れ、`worse`・`better` が出なくなるため、この設計には入れない。
- **A07 の評価で測った限界（仕様は変えない）**：(1) 信号の無い表で、n_test = 450 でも二値の Average Precision が dummy に対して `better` と述べる割合は 30 表中 4 表（約13%）あった（`roc_auc`・accuracy・MAE・RMSE は各 1/30）。200 行以上でも偽の `better` は起きうる。(2) 多クラスの `macro_f1` は、信号の無い表でも dummy（最頻クラスだけを予測し、macro-F1 は約 1/クラス数）に対して 30 表中 30 表で `better` になった。linear との比較では 8/30 だった。dummy の定義（§5.8）が弱いためで、多クラスでは **linear との比較を主にして読み**、dummy に対する `better` を信号の根拠にしない。この2点は、レポートの限界と利用者向けの手順書（K13）に書く。

## 7. 候補モデルと探索空間

### 7.1 モデル族

| task | 族 | 注 |
|---|---|---|
| 二値分類 | `logistic`・`hgb`（HistGradientBoosting）・`lightgbm`・`xgboost` | ブースター（lightgbm・xgboost）は `available_boosters()` が使えると判定したときだけ（§10） |
| 多クラス分類 | `logistic`・`hgb` | boosters の objective は binary と regression だけのため、多クラスではブースターを使わない |
| 回帰 | `ridge`・`hgb`・`lightgbm`・`xgboost` | ブースターは同上。線形は `ridge` |
| 二値・多クラス・回帰 | `torch_mlp`（plugin。V06） | 人が許可一覧（`contracts/plugins/allow-list.yaml`）に plugin `torch-tabular` を載せた project でだけ候補になる。別 process で動く |

- ブースターが使えないときは、警告 `booster_unavailable`（どの族か）を残して続ける。使えない族は F（族の数）に数えない（§7.2）。
- `hgb` の `random_state` は seed から導き、`early_stopping=False` とする（決定性のため。§11.1）。

**plugin の族 `torch_mlp`（V06、[設計19](19-ports-and-plugins.md) §4）**：小さな PyTorch の MLP（CPU だけ。標準化した `linear` の特徴量を読む）。コードは plugin `torch-tabular`（`plugins/torch_tabular/`。data だけの manifest と1つの entry file）で、quick の process は torch を import しない。fit と予測は、それぞれ plugin host の1回の実行（`python -I -S -B` の別 process、許可一覧の id と配布物の digest で許可、file だけの受け渡し：`config.json`・`train.npz`・`rows.npz`・`model.npz`・`scores.npz`）である。manifest の `environment = "project"` により、host が工場の固定された環境の site-packages を子 process の path に足すので、numpy と torch を使える。工場自身のパッケージは既定の path に無い（`-S` のため `.pth` が自動では動かない）が、これは強制ではない（同じ OS のユーザーの process で sandbox は無く、plugin が自分で `site` を動かせば届く）。人が許可一覧で、確認した code を digest で承認することが統制である（[設計19](19-ports-and-plugins.md) §4、ADR-0083）。この値は digest に含まれ、変えると許可一覧の承認をやり直す。モデルは配列だけの `.npz`（`torch.save`・pickle は使わない）で、読み込みは digest の一致と構造の検査の後だけ。決定性は seed・`torch.use_deterministic_algorithms`・スレッド数（profile の `cpu_threads`）による。探索空間は幅 8〜64（対数・整数）、層 1〜2、学習率 1e-4〜1e-1（対数）、L2（weight decay）1e-6〜1e-2（対数）、エポック 10〜100。割当の順と同点の順はどちらも既存の族の後ろである。

**plugin の族が候補になる条件（警告の方針）**：族の宣言はコードに組み込みだが、実行の間だけ、その project の許可一覧が plugin の id を**載せている**ときに登録する。載っていなければ「求められていない」ので候補にせず、警告も記録もしない（このため、許可一覧に載せない project の実行の記録は V06 の前と同じである）。載っているのに使えない（digest が違う・ファイルが無い・torch が無い・host が環境を用意できない・一覧が壊れている）ときは、候補だが使えない族として外し、警告 `family_unavailable`（§5.12）を理由コードつきで残す。許可一覧に載せるのは人の決定で、エージェントは載せない。

### 7.2 trial の割当

- `--trials` は全族の合計で、合計はちょうど `--trials` になる。
- **割当の優先順**：`hgb`、線形（`logistic`／`ridge`）、`lightgbm`、`xgboost`。F は利用できる族の数。
- 各族に `floor(trials / F)` を割り当てる。余りは優先順の先頭の族から1つずつ足す。
- `trials < F` のときは、優先順の先頭 `trials` 個の族だけを探索し、残りは警告 `family_skipped_budget` を残して探索しない。ベースラインは常に評価する。
- 既定の 20 のままである。4族のとき、1族あたり 5 trial（開始の trial は 2）になり、無作為探索に近い。レポートにこれを注記し、`--trials` を増やすことを案内する。
- 逐次（並列1）。
- サンプラ：`TPESampler(seed=derive_sampler_seed(seed, trial_number), n_startup_trials=startup_trials(cap))`（`tuning/study.py` の純粋な関数を読み取りで使う）。`cap` はその族に割り当てた trial 数である。
- study は `.factory/quick/<run_id>/study.db`（SQLite・pickle 無し）。study 名は族ごとに分ける。
- 目的関数は valid の主指標（train で fit し valid で測る）。

### 7.3 探索空間（範囲の内側）

探索空間の名前は**概念名**である。実際の引数名と範囲の許容は `src/mlops_factory/tabular/params.py` が正本であり（`extra=forbid`）、ブースターの範囲はその上限の内側に置く。例：LightGBM の引数は `min_data_in_leaf`・`bagging_fraction`・`feature_fraction`・`lambda_l2` などである。

| 族 | 概念名 | 範囲 |
|---|---|---|
| `hgb` | 学習率 | 0.01〜0.3（対数） |
| `hgb` | 反復回数 | 50〜400 |
| `hgb` | 葉の最大数 | 8〜64 |
| `hgb` | 葉の最小サンプル数 | 5〜50 |
| `hgb` | L2 の正則化 | 1e-3〜10（対数） |
| `lightgbm` | 木の数 | 50〜500 |
| `lightgbm` | 学習率 | 0.01〜0.3（対数） |
| `lightgbm` | 葉の数 | 8〜64 |
| `lightgbm` | 葉の最小データ数 | 5〜50 |
| `lightgbm` | 行の抽出率 | 0.6〜1.0 |
| `lightgbm` | 列の抽出率 | 0.6〜1.0 |
| `lightgbm` | L2 の正則化 | 1e-3〜10（対数） |
| `xgboost` | 木の数 | 50〜500 |
| `xgboost` | 学習率 | 0.01〜0.3（対数） |
| `xgboost` | 木の深さ | 2〜8 |
| `xgboost` | 子の最小の重み | 1〜10 |
| `xgboost` | 行の抽出率 | 0.6〜1.0 |
| `xgboost` | 列の抽出率 | 0.6〜1.0 |
| `xgboost` | L2 の正則化 | 1e-3〜10（対数） |
| `logistic` | 逆の正則化の強さ C | 1e-3〜100（対数） |
| `ridge` | alpha | 1e-3〜1000（対数） |
| `torch_mlp` | 幅（隠れ層の unit 数） | 8〜64（対数・整数） |
| `torch_mlp` | 層の数 | 1〜2 |
| `torch_mlp` | 学習率 | 1e-4〜1e-1（対数） |
| `torch_mlp` | L2 の正則化（weight decay） | 1e-6〜1e-2（対数） |
| `torch_mlp` | エポック数 | 10〜100 |

### 7.4 上限と選択

- **trial の数**：`--trials` は 1〜200 の固定の範囲（既定 20）。profile の `max_trials_per_request` は6ケースの要求の上限であり、quick には適用しない。
- **profile が決めるもの**：ファイル・行・列・メモリの上限（§5.3.1）、`--minutes` の上限（`max_request_minutes`）、1 trial の時間（`max_trial_minutes`、soft）、スレッド（`cpu_threads`）、`.factory` の保存上限（`storage_cap_gib`）。
- **時間**：`--minutes`（実行全体）。超えたら新しい trial を始めず、そこまでの最良で続ける（§5.9 の時間の配分）。`--minutes` が上限を持つのは探索（screen と tune）で、探索の後の最終の評価（再学習・区間・重要度）・記録・レポートには予算がなく、その分だけ実際の所要時間は `--minutes` を超えうる（実装の測定：150,000行×20列・`--minutes 1`・`--trials 200` で約89秒）。再開すると時計は再開の実行ごとに数え直すので、`--minutes` は1回の実行ごとの上限であり、累積ではない。
- **スレッド**：`threadpoolctl` は guard つきで import する。使えるときは `threadpoolctl.threadpool_limits(limits=cpu_threads)` で制限する（`profile.thread_env` は numpy の import の後に効かないため、それだけでは不十分）。使えないときは、子 process の環境変数を `cpu_threads` にし、ブースターの `n_jobs` ≤ `cpu_threads` に絞る（§10）。
- **profile の値**（[profiles.py](../../src/mlops_factory/profiles.py)）：

| profile | `rss_target_gib` | `cpu_threads` | `max_trial_minutes` | `max_request_minutes` |
|---|---|---|---|---|
| lite | 2.0 | 2 | 10 | 30 |
| standard | 6.0 | 4 | 30 | 120 |
| extended | 10.0 | 4 | 60 | 240 |

- **選択**：全族の trial のうち、valid の主指標が最良のもの。同点は単純な族を優先する（logistic・ridge、hgb、lightgbm、xgboost の順）。割当の順（§7.2）とは別の順である。
- 探索の値は**楽観的**と表示する（valid を選択に使っているため）。
- 選んだ調整済みのモデルは、調整しない `linear` ベースラインと比べる（§5.8）。

## 8. 記録（MLflow・台帳・ファイル）

### 8.1 MLflow

| 項目 | 内容 |
|---|---|
| 実験 | `quick/<run_id>`（実行ごとに独立） |
| run | `quick-<run_id>-baseline-dummy`・`quick-<run_id>-baseline-linear`・`quick-<run_id>-<族>-trial-<NNN>`（各 trial）・`quick-<run_id>-final` |
| params | 要求・族・設定（キーは小文字） |
| metrics | valid・test・区間・資源（`Resources` の型で渡す：wall 秒・`peak_rss_mib_process`）。未定義の値は省く |
| データ | データの digest（`DatasetRef`、`sha256:`） |
| tags | `quick=1`（`factory.`・`mlflow.` で始まるタグは `TrialRecord` が拒否するので使わない）・task・分割方針 |
| artifact | report・summary（`store.client`（`MlflowClient`）で書く） |
| Registry | 登録しない |
| 読むもの | **record は checkpoint に保存した値（wall 秒・RSS）だけを読む**。`TrackingConflict` を避けるため |
| 冪等 | 同じ実行の再記録で重複しない。凍結した run は書き換えない |

- `peak_rss_mib_process` は process の最大値（`ru_maxrss`）であり、手順ごとの値ではない。
- モデルの保存：sklearn は skops（`mlops_factory.skops_io`）、ブースターは `tabular.save_model`（native 形式）。digest を記録する。pickle・joblib は使わない。
- MLflow は `MlflowTracking.local` を使う（ネットワークを使わない）。

### 8.2 台帳（監査イベントだけ。at-least-once）

`Ledger.record("quick_run", <run_id>, kind, actor, **detail)` で残す（control の台帳。`.factory/control.sqlite`）。

| kind | 内容（detail は digest・件数・指標・理由コードだけ。`attempt` を含む） |
|---|---|
| `started` | 要求の digest・データの digest |
| `step_done` | 手順の digest・件数 |
| `finished` | 主指標・verdict |
| `failed` | 理由コード（`kill_switch_unknown` は best-effort。§5.2） |
| `stopped` | 理由コード（`kill_switch_set`。排他の前の停止と、実行中の停止の両方） |

- **at-least-once**：監査イベントは、手順の checkpoint のあとに出す。`ledger_emitted` に出したものを記録する。再開で出し直すことがあり、重複しうる。
- **job の行は作らない。予算の予約は使わない。** 理由（ADR-0076 決定4）：
  - `profile:lite` の trial 数は6ケースと共有されている。
  - `budgets.yaml` は保護された設定である。上限は quick が profile の値から自分で守る（§7.4）。
  - 未登録の job は kill switch と reconcile が誤って扱う。

### 8.3 ファイル

場所は§4.2のとおり。

## 9. レポート

### 9.1 場所と形式

- 場所：`.factory/reports/quick/<run_id>/`。`report.md`・`report.html`・`summary.json`・`charts/*.png`。Claude Code が読める場所であり、集計だけを置く。
- 図：matplotlib（Agg）。ベースラインと最終の比較（区間つき）、探索の推移、特徴量の重要度（元の列ごと）、クラスごとの precision・recall、混同行列（件数）、回帰の残差の分位点。軸の名前は §9.4 の規則。
- HTML は標準ライブラリの `html` で escape し、外部の資源を読まない。jinja2 は宣言されていないので使わない。
- 冪等：`factory quick report <run_id>` は保存された結果から作り直す。

### 9.2 内容（この順）

| 順 | 節 | 内容 |
|---|---|---|
| 1 | 結論 | ベースラインとの比較の verdict の記述。dev の標本内の記述であること。`n < 200` では、判定の限界を注記する |
| 2 | 実行の情報 | run id・日付・task・主指標・seed・profile・`time_cut`（時間で切られたか） |
| 3 | データの概要 | 行・列の数、目的変数の分布（分類はクラスごとの件数。§5.4.2 の条件のときのラベル）、正例（二値）、型の内訳、欠損 |
| 4 | 除外した列と理由 | 列名と理由コードだけ（`split_key`・`target_reproduction`・`leak_suspect` の警告を含む） |
| 5 | 分割 | 方針・件数・比率・実現した比率・少数クラスの件数。分割のばらつきの注意（分割の偶然に左右される） |
| 6 | 特徴量の処理 | 元の列ごとの特徴量の数。特徴量の名前は番号（`f0001`…） |
| 7 | ベースライン | dummy・linear。`linear` は調整しないことを注記 |
| 8 | 探索 | 族ごとの trial 数・valid の最良・推移。**楽観的な値**の注記。`family_skipped_budget`・`trial_failed`・`family_failed`・`no_trials_completed` の注記。trial 数が少ないときの注記（§7.2） |
| 9 | 最終の test の結果 | 区間（方法の名前）・ベースラインとの比較。valid と test の主指標を並べて示す |
| 10 | 特徴量の重要度 | 「探索の段階のモデル（train だけ）」の permutation importance（valid で計算。元の列ごと）。診断であることの明記 |
| 11 | 警告 | §5.12 の警告 |
| 12 | 再現の情報 | データの SHA-256・版・seed・コマンドの引数。`time_cut: true` のときは、再現を主張しないと明記する（§11.1） |
| 13 | 限界 | 下の6文（必ず入れる）と、§11.1 の限界の要点 |

### 9.3 限界の文（必ず入れる）

1. dev の評価だけで、受入評価ではない。
2. 配備・permit の根拠ではない。
3. 探索の値は楽観的である。
4. test は1回だけ使った。
5. 実データでの有効性・因果・本番の性能を示さない。
6. 1つの標本の結果である。

### 9.4 集計だけ

- 生の値・行・カテゴリ名・少数クラスの値を入れない。ただし、目的変数のクラスのラベルは、§5.4.2 の条件（クラスが20以下、各ラベルが40文字以下、`^[A-Za-z0-9_.\- ]+$` に一致）を満たすときだけ、クラスごとの件数とともに出す。条件を満たさないラベルは `class_<k>` と書く。混同行列も同じ規則。
- 特徴量の値・カテゴリ名・列の値・ID の値は、どの条件でも出さない（canary の対象）。
- **列名の規則**：`^[A-Za-z0-9_.\- ]{1,80}$` に一致する列名だけをそのまま出し、それ以外は `col_<k>` と書く。図（PNG）の軸の名前も同じ規則。ヘッダ行は必須である（§5.3）。

## 10. 資源と安全

| 項目 | 規則 |
|---|---|
| 学習の同時数 | 1件。排他リースは run のディレクトリを作る前に取り、`intake` から `report` まで保持する。取れなければ終了73（ディレクトリは作らない） |
| kill switch | 排他の前に読む（立っていれば終了75、ディレクトリは作らない。読めなければ終了1、`kill_switch_unknown`。監査 `failed` を best-effort で残す）。実行中は各手順の前と各 trial の前後で読む（立っていれば終了75、ディレクトリは残り `--resume` で再開できる） |
| ブースターの process | `torch` を読まない process で動かす（`mlops_factory.tabular` を先に import）。plain な `skops.io` を import しない。`quick/cli.py` は import を軽く保ち、`tabular`・`mlflow`・`orchestration.ledger` を最上位で import しない（コマンドの中で遅延 import）。pytest の process では xgboost・lightgbm の import が禁止されているため、ブースターの試験は `python -I` の子 process で行う。A06・A07 に、ブースターありの end-to-end を子 process で1つ通す |
| `available_boosters()` | `quick/boosters.py` に置く。例外を投げない。`ImportError`・libomp が無い・pytest の tripwire・環境変数 `FACTORY_QUICK_DISABLE_BOOSTERS=1` のとき空を返し、警告 `booster_unavailable` を残す |
| ネットワーク | 使わない（`FACTORY_NO_NETWORK=1` で動く）。MLflow は `MlflowTracking.local` |
| 製品コードの境界 | `mlops_factory.testing`・`mlops_factory.harness` を import しない。保護 path を編集しない。`pyproject.toml`・`uv.lock` を変えない（新しい依存を足さない） |
| スレッド | `threadpoolctl` は guard つきで import する（`try`／`except ImportError`）。使えるときは `threadpoolctl.threadpool_limits(limits=cpu_threads)`。使えないときは、子 process の環境変数（`OMP_NUM_THREADS`・`OPENBLAS_NUM_THREADS`・`MKL_NUM_THREADS`）を `cpu_threads` にし、ブースターの `n_jobs` を `cpu_threads` 以下に絞る。`threadpoolctl` は scikit-learn の推移的な依存で、pyproject には宣言しない（新しい依存を足さない。§11.2 の 54） |
| 出力 | stdout・stderr・ログ・MLflow・台帳・レポート・summary にデータの値を出さない（canary の試験で確かめる）。目的変数のクラスのラベルは §5.4.2 の条件のときだけ例外。想定外の例外は、メッセージを出さず、クラス名だけを出す（§3.7） |
| `manifest.json` の内容 | run id・手順の状態・digest・件数・理由コードだけを入れる。列名もデータの値も入れない（§11.2 の 5） |
| Claude Code の file tool | `.factory/quick/**` は読めない（`.factory/**` の読取りの規則）。ただし hook の許可（`**/manifest.json`）により、quick の `manifest.json` は読める。`.factory/reports/quick/**` は読める |
| Claude Code の許可 | `.claude/settings.json` の `permissions.allow` に、`factory quick run・list・show・report` の Bash の許可が4件ある（2026-11-28、依頼者が追加）。この機能は許可を自動で付けない |
| 利用者の CSV | `.factory` の外のファイルを Claude Code が読むことは、技術的に止められていない（§11.1）。手順書は「データの行を会話に出さない」と書き、人の運用で守る |
| 資源の上限 | §5.3.1（取り込み・保存）、§5.7（展開後の行列）、§5.9・§7.4（時間・スレッド）、§5.2（kill switch） |
| 削除 | 人が行う。`.factory/**` の編集は Claude Code に許さない。コマンドは提供しない（手順書に場所を書く）。実行は互いに独立 |

## 11. 限界

### 11.1 仕様の限界

- Claude Code の file tool が、利用者の CSV を直接読むことを技術的に止められていない（生の行が会話に入る）。手順書の「データの行を会話に出さない」は人の運用で守る。
- 実データでの有効性は示さない。
- 1つの標本からの推定で、分割の偶然に左右される。`n < 200` では、test が30行未満になり、verdict は `inconclusive` になりうる（§6.4）。
- 探索の値は楽観的である。選んだ調整済みのモデルと、調整しない `linear` の比較は、調整の差を含む。
- **決定性の主張は狭い**：同じデータ（SHA-256）・引数・ライブラリの版・スレッド数で、`--minutes` に切られなければ、分割は同一で、指標は浮動小数の誤差の範囲で同じ。時間で切られたときは `time_cut: true` を記録し、再現を主張しない。`hgb` は `random_state` を seed から導き `early_stopping=False`。ブースターの決定性は `tabular/params.py` のフラグに従う。
- 多クラスにはブースターを使わない。
- **plugin の族（`torch_mlp`）は dev の評価だけ**である。値は他の族と同じく楽観的で、受入評価・holdout・permit・配備・Registry には接続しない（plugin host は `dev` 以外の stage を拒否する）。許可一覧への登録は人の決定である（2026-12-05 に依頼者が承認し、`torch-tabular` は今の digest で許可一覧にある。この project の quick の run では `torch_mlp` が候補になる）。子 process は本体と同じ OS のユーザーで動き、OS の sandbox は無い（[設計19](19-ports-and-plugins.md) §4 の限界）。
- **plugin の族の費用と時間**：呼び出しごとに torch を import する process を起動する（Mac で1回に数秒）。trial は fit と予測の2回である。最終の評価は、探索段の fit・permutation importance の予測（全ての並べ替えの行列を1回の process でまとめて予測する。1回の入力は float32 で 48 MiB、出力は 48 MiB までに分け、超える分だけ process が増える）・再学習・test の予測で、列の数によらず4回である（実装の測定、合成の160行・`--trials 3`：12列でも40列でも最終の評価の process は4回、約11〜18秒。まとめる前は12列で64回・約162秒だった）。kill switch は最終の評価のモデルの呼び出しの間ごとに確かめ、立っていれば次の呼び出しを始めずに止める（再開できる）。permutation importance の予測は `--minutes` の残りで打ち切り、時間が尽きていれば残りの列の重要度を記録せず（値なし）、`time_cut: true` を記録する（探索の打ち切りと同じ記録）。探索の呼び出しは trial の時間の配分で打ち切られ、失敗した trial になる。この process 内で動く族（scikit-learn・ブースター）の重要度は従来どおりで、この打ち切りを受けない。
- **plugin への入力の大きさ**：plugin host は1回の入力を合計 256 MiB までに制限する。fit の入力は train の行列（float32、行 × 列 × 4 バイト）と目的変数なので、train の行 × 特徴量の列がおよそ 6,000 万を超えると fit が拒否され、その trial は失敗する。予測は行列ごとに同じ制限を受ける。
- 時系列の特性（季節・自己相関の特徴量）は作らない。
- **引数の列名の予約語**：`--target`・`--exclude` などの列名が `start`・`done`・`verify`・`release`・`sweep` のどれかと完全に一致すると、subagent・loop の hook が拒否する（語の一部として含むだけなら対象外。対話の Claude Code では起きない）。手順書に書く。
- Claude Code の許可は人が設定する。この機能は許可を自動で付けない（§3.1 の4件は依頼者が追加した事実である）。

### 11.2 この版で決めたこと

2026-11-28、仕様の持ち主の決定（decisions.md の1〜20、そのあとのレビューへの決定 decisions2.md の B1・B2・M3〜M14・構成・小さな指摘）を、次の表にまとめる。決定の内容は、反映先の節の本文に書いてある。**出典**欄は、決定の文書の番号（`d` は decisions.md、`r` は decisions2.md）。

| 番号 | 決定（要旨） | 反映先 | 出典 |
|---|---|---|---|
| 1 | 時間順は `(時間, 元の行番号)` の安定ソート。時間順の分割だけ、同時刻の行の間で行の順に依る。ハッシュの分割は行の順に依らない | §5.5 | d1 |
| 2 | trial の割当は `floor(trials/F)`、余りは優先順の先頭から1つずつ。合計はちょうど `--trials`。`trials < F` は先頭 `trials` 個の族だけを探索（`family_skipped_budget`）。「最小3回」の規則は廃止 | §5.9・§7.2 | d2 |
| 3 | 特徴量の重要度は、探索の段階のモデル（train だけ）を valid で測る（n_repeats = 5、seed 固定）。**元の列ごと**。最終モデルでは計算しない | §5.10・§9.2 | d3・r（M8） |
| 4 | クラスのラベルは、クラス20以下・各40文字以下・`^[A-Za-z0-9_.\- ]+$` のとき件数として出してよい。canary は特徴量の値・カテゴリ名・列の値・ID の値に置く | §5.4.2・§9.4 | d4 |
| 5 | `manifest.json` には、run id・手順の状態・digest・件数・理由コードだけを入れる。列名もデータの値も入れない | §5.2・§10 | d5・追加の決定 |
| 6 | kill switch は排他リースの前に確認。立っていれば、dir は作らず終了75、`stopped`（`kill_switch_set`）、監査 `stopped` を1つ（run id は採番して記録）。読めなければ終了1（`kill_switch_unknown`）と、監査 `failed` を best-effort で。実行中は各手順の前と各 trial の前後で確認し、立てば `stopped`・終了75、dir は残って再開できる | §5.1・§5.2 | d6・追加の決定 |
| 7 | `--trials` は 1〜200 の固定（既定 20）。profile の `max_trials_per_request` は quick に適用しない。profile が決めるのは、ファイル・行・列・メモリ、`max_request_minutes`、`max_trial_minutes`（soft）、`cpu_threads`、`storage_cap_gib` | §3.2・§7.4 | d7・r（M13） |
| 8 | 行・列・ファイルの値は上限。推定メモリ（行 × 列 × 8 × 4 バイト）が `rss_target_gib` の半分を超えるとき、または上限を超えるとき拒否。厳しい方が効く。features の後は展開後の行列が35%を超えたら拒否 | §5.3・§5.7 | d9′・r（M9） |
| 9 | 終了コード：入力の拒否は1（`reason` つき）。使い方の誤り（必須の欠落・選択肢外・範囲外・`column_not_found`・`metric_not_allowed`・`time_group_conflict`・`resume_with_args`・`run_not_found`）は64。排他は73（dir を作る前に取り、実行の全体で保持。`--resume` も同じ）。kill switch は75 | §3.5・§3.7・§5.12 | d10 |
| 10 | 分割の最小：train 20 行以上、valid・test は各 10 行以上。満たさなければ `split_too_small`（終了1）。実行できる最小は約70行 | §5.5 | d11 |
| 11 | 警告の閾値と除外の優先順位。`many_missing`＝残した列に欠損30%超、`duplicate_rows`＝特徴量と目的変数が完全に同じ行の比1%以上、`constant`＝欠損を除いた異なる値が1以下。除外の優先順位は `user_excluded` > `split_key` > `high_missing` > `constant` > `id_like` > `text_like` > `datetime_unparsed`（`split_key` の位置は本書の判断。§11.2 の 31） | §5.4 | d12・r（M5・小さな指摘） |
| 12 | 日時の判定：datetime64 は日時。object は値の95%以上が `pandas.to_datetime(errors="coerce")` で解釈でき、日付らしい（数字と `-` `/` `:`）とき日時。日時の基準日は train の最小の日時 | §5.4.1・§5.7 | d13 |
| 13 | `--time-column` と `--group-column` の同時指定は拒否（64、`time_group_conflict`）。方針の優先順位は時間 > グループ > 層化（分類）> 無作為（回帰） | §3.2・§5.5 | d14 |
| 14 | `--metric` は task の許す指標から選ぶ（§6.1）。選んだものが主、残りは補助。方向：`log_loss`・`mae`・`rmse` は小さいほど良い。計算は `evaluation.metrics`（`average_precision`・`macro_f1`・`accuracy`・`mae`・`rmse`）と `sklearn.metrics`（`roc_auc`・`f1`・`log_loss`・`r2`）。`quick/metrics.py` で統一 | §6.1 | d15 |
| 15 | JSON の `dummy_value`・`linear_value`・`test_value` は、すべて test の主指標。`steps` は `[{"step": 名前, "state": ...}]`。`list` の `--limit` の既定は 20（新しい順） | §3.3・§3.4 | d16 |
| 16 | `inconclusive`：test の行数 30 未満、または test の少数クラス（二値は正例・負例の少ない方、多クラスは最小）5 件未満、または指標が未定義、または区間が未定義 | §6.3 | d17・r（M6） |
| 17 | `--resume` は他のオプションと併用できない（64、`resume_with_args`）。`--data`・`--target` は不要。run が無い・形式が不正なら 64（`run_not_found`）。再開の状態表 | §3.2・§5.2.1 | d18・r（M3） |
| 18 | `startup_trials(cap)` の cap は、その族に割り当てた trial 数 | §7.2 | d19 |
| 19 | ブースターが使えないとき、族の数（F）に数えない。利用できる族だけで割り当てる。警告 `booster_unavailable`（どの族か） | §5.9・§7.1 | d20 |
| 20 | 推定メモリの「使う列」は、intake の時点で `--exclude` を除く全列を数える（profile の除外より前）。保守的な読み | §5.3 | 追加の決定 1 |
| 21 | 上限の超過（ファイルのバイト数・行・列・推定メモリ）は、すべて `too_large_for_profile`（終了1） | §5.3・§5.12 | 追加の決定 4 |
| 22 | 分割の内部の不変条件の違反（時間順の逆転、group の分割またぎ）は `split_invariant_violated`（終了1） | §5.5・§5.12 | 追加の決定 5 |
| 23 | B1：test は1回。final の順序は (1) 再学習 → (2) モデルの保存 → (3) test の使用の宣言（`test_claim`、fsync）→ (4) 予測の保存 → (5) 指標 → (6) 結果。再開は宣言の状態で分岐し、モデル digest が違えば `test_already_used`。`test_evaluations` は常に 1 | §5.10 | r（B1） |
| 24 | B2：分割は quick 専用（`data.split` は使わない）。キーは特徴量の内容のハッシュ（seed 込み、目的変数を含まない）。分類は層ごとの正確な件数、時間順は行の比、グループは丸ごと（±10ポイントで `group_split_unbalanced`）、回帰と時間なしは全体の70・15・15 | §5.5 | r（B2） |
| 25 | M3 再開：`request.json` と `manifest.json` は run dir を作った直後に原子的に書く。状態表（`succeeded` は結果を返す、`stopped` と `running`（排他が取れる）は再開、`failed` は `not_resumable`）。`quick_format`・主要な版の変化は `code_changed`、result_digest の食い違いは `run_corrupt`。再開は保存したデータのコピーを使う。RUNNING の trial は FAIL にして数え直す。台帳は at-least-once（`attempt`） | §5.2・§5.2.1・§8.2 | r（M3） |
| 26 | M4 MLflow：タグは `quick=1`（`factory.`・`mlflow.` のタグは**自分では付けない**。冪等のためにトラッキングのアダプタ自身が書く `factory.trial_key`・`factory.baseline`・`factory.dataset.*` は残る。失敗した trial は `FINISHED` に `trial_state=fail` のタグで残す）。資源は `Resources` の型。record は checkpoint の値だけを読む。peak RSS は process の最大値（`peak_rss_mib_process`）。未定義の指標は省く。artifact は `store.client`（`MlflowClient`）で書く | §8.1 | r（M4） |
| 27 | `storage_cap_gib` は profiles.py の既存の項目 `Profile.storage_cap_gib`（lite 3・standard 10・extended 20 GiB）を使う。解釈ではない | §5.3.1 | 追認（決定 5） |
| 28 | M5 手順の順序：`intake → profile → split → screen → features → baseline → tune → final → record → report`（10手順）。`profile` は label 非依存（分布と task の判定だけ）。label に依存する検査は `screen`（train だけ） | §5.1・§5.4・§5.6 | r（M5） |
| 29 | `screen` の leak 検査は、train を hash の u で 3 : 1 に分け、前の部分で学習（fit）し後の部分で測る（probe）。仕様に無かった方法を追認する | §5.6 | 追認（決定 2） |
| 30 | `screen` の時間の上限は `--minutes` の 20%。超えたら残りの列を打ち切り、警告 `screen_time_cut` | §5.6・§5.12 | r（M10）＋本書の判断（警告の名前） |
| 31 | `split_key` を profile の除外に加え、優先順位の位置を `user_excluded` の直後とする | §5.4 | r（小さな指摘）＋本書の判断 |
| 32 | M6 探索の失敗：trial の失敗は FAIL（`trial_failed`）。族の全失敗は `family_failed` で除外。全族の失敗は `no_model`。時間切れで完了 trial が無いときは `linear` を最終に（`no_trials_completed`）。時間は族の残り trial 数で配る。多クラスの `macro_f1` は `n_classes` を渡す。区間が未定義（再標本の 1% 超）なら `inconclusive` | §5.9・§6.1・§6.3 | r（M6） |
| 33 | 多クラスの dummy はクラスの事前確率（log_loss を計算できる）。硬い予測は最頻クラス | §5.8 | r（M6） |
| 34 | M7 ラベル：二値の正例は {0,1} なら 1、{False,True} なら True、それ以外は train の少数のクラス。`positive_label` を記録。0/1 の NaN を含む float は、NaN を落として整数へ変換してから task を判定 | §5.4.3 | r（M7） |
| 35 | M7 leak：多クラスは accuracy ≥ 0.99 かつ dummy より 0.05 以上高いとき（多数クラスの偏りで全列を警告しない）。二値は AP ≥ 0.99 かつ prior より +0.2 以上。回帰は probe 上の R² ≥ 0.99 のみ（dummy との差の条件は付けない。追認） | §5.6 | r（M7）・追認（判断） |
| 36 | M8 名前：特徴量は番号（`f0001`…）。元の列への対応表だけを持つ。カテゴリの値を名前に入れない | §5.7 | r（M8） |
| 37 | M8 列名：`^[A-Za-z0-9_.\- ]{1,80}$` に一致する列名だけを出し、それ以外は `col_<k>`。図の軸も同じ。ヘッダ行は必須（`header_missing`） | §5.3・§9.4・§5.12 | r（M8）＋本書の判断（`header_missing`） |
| 38 | M9 入力：`--data` の realpath が `.factory/` の下なら拒否（`path_refused`）。symlink は拒否。parquet は metadata、csv は chunk（10万行）で行数の上限 + 1 まで読んで確かめる。保存の上限（`storage_cap_reached`）はコピーの前に確かめる | §5.3 | r（M9）＋本書の判断（`path_refused`） |
| 39 | M10 target_reproduction：`data.validate.detect_target_reproduction` は使わない。(a) 等しい、(b) 絶対値の Spearman の順位相関が 0.999999 以上、(c) 低カーディナリティで値ごとに目的変数が一定、の3つ。全 NaN の列は対象外。kill switch を各列の前に確認 | §5.6 | r（M10） |
| 40 | M11 区間：グループ分割は `cluster_bootstrap`、時間順は `block_bootstrap`（ブロック長 ⌈√n⌉）、その他は `paired_bootstrap`。レポートに方法を書く | §6.2 | r（M11） |
| 41 | M12 CLI：Click の使い方の誤りは `main()` が64。各オプションの既定は `None` で受け、併用を検出する。最上位で例外を捕まえ、メッセージを出さず `internal_error`（クラス名）と終了1。JSON は `allow_nan=False`。列とヘッダの検査（`column_not_found`・`metric_not_allowed`）は、kill switch・排他・dir の前に行い、64 は dir を作らない（ただし `metric_not_allowed` の task 別の検査は行 52） | §3.2・§3.4・§3.7 | r（M12） |
| 42 | M13 import と process：`quick/cli.py` は遅延 import。`quick/boosters.py` の `available_boosters()` は例外を投げない（無効化の環境変数 `FACTORY_QUICK_DISABLE_BOOSTERS=1` を含む）。スレッドは `threadpoolctl`（guard つき。行 54）。`max_trial_minutes` は soft | §10・§5.9 | r（M13） |
| 43 | M14 決定性：主張を狭める（§11.1）。`time_cut: true` のときは再現を主張しない。`hgb` は `random_state`（seed から導く）と `early_stopping=False`。探索空間の名前は概念名で、正本は `tabular/params.py` | §7.1・§7.3・§11.1 | r（M14） |
| 44 | 構成：モジュールの担当（§12）。`quick report` は共有ロック `quick-<run_id>.lock` を取り、`run` と競合しない。A07 の後に K13（A07 と K13 は並行しない） | §3.3・§12 | r（構成） |
| 45 | 既定の trial 20 のまま。4族のとき1族5 trial（開始 2）は無作為探索に近いと注記し、`--trials` を増やすよう案内する。n < 200 の判定の限界を注記する | §6.4・§7.2 | r（小さな指摘） |
| 46 | 探索で選んだ調整済みのモデルは、調整しない linear と比べる（調整の差を含む）ことを注記する | §5.8・§7.4 | r（小さな指摘） |
| 47 | 引数の列名の予約語（`start`・`done`・`verify`・`release`・`sweep`。完全一致の 1 語）は hook が拒否する。手順書の限界に書く | §3.1・§11.1 | r（小さな指摘） |
| 48 | `logistic` の `max_iter` は 1000 以上。`logs/` は `.factory/quick/<id>/logs/` に置く | §5.8・§4.2 | r（小さな指摘） |
| 49 | レポートに追加：クラスごとの precision・recall（件数）、混同行列（件数）、回帰の残差の分位点、valid と test の主指標の並置、分割のばらつきの注意、時間で切られたかの記録 | §9.2 | r（小さな指摘） |
| 50 | `docs/design/11-commands.md` に `factory quick` を足すのは K13 | §13 | r（小さな指摘） |
| 51 | 確認の順序：引数の形 → パス → ヘッダ（列・ヘッダ行・`--metric` の全 task 検査）→ kill switch → 排他 → dir。以後の拒否は `failed` の run として残る | §3.7 | 本書の判断（r M12 から導く） |
| 52 | `metric_not_allowed`：`--task` を明示したときは、その task の許す指標で検査（終了64。dir を作らない）。`auto` のときは、どの task にも無い指標だけ終了64（dir を作らない）。判定後に task に合わない指標は run を failed（終了1、dir あり）。「64 は dir を作らない」は守る | §3.2・§3.5・§3.7・§5.12 | 追認（決定 1） |
| 53 | 理由コード `path_refused`・`header_missing`・`screen_time_cut`・`internal_error` を、名前のある理由コードとして使う（※ の印は外す） | §5.12 | 追認（決定 3） |
| 54 | `threadpoolctl` は pyproject に宣言しない（scikit-learn の推移的な依存）。import は guard つき（`try`／`except ImportError`）。使えるときは `threadpool_limits(limits=cpu_threads)`。使えないときは子 process の環境変数（`OMP_NUM_THREADS`・`OPENBLAS_NUM_THREADS`・`MKL_NUM_THREADS`）を `cpu_threads` にし、ブースターの `n_jobs` を `cpu_threads` 以下に絞る | §10・§7.4 | 追認（決定 4） |
| 55 | `storage_cap_gib` は `profiles.Profile.storage_cap_gib`（既存の項目。3・10・20 GiB）を使う | §5.3.1 | 追認（決定 5） |
| 56 | `split_key` の優先順は `user_excluded` の直後（行 31）。回帰の leak は dummy の差の条件なしで、probe 上の R² ≥ 0.99 | §5.4・§5.6 | 追認（判断） |
| 57 | 多クラスの dummy の硬い予測は最頻クラス（確率はクラスの事前確率。行 33）。screen の時間の上限は `--minutes` の 20%（行 30） | §5.6・§5.8 | 追認（判断） |


## 12. モジュール構成（実装の分担）

`src/mlops_factory/quick/`（製品コード。開発用のモジュールを import しない。[ADR-0066](../dev/adr/0066-separate-dev-and-user-materials.md)）。

| タスク | モジュール | 内容 |
|---|---|---|
| A01 | `__init__.py` | パッケージの入口 |
| A01 | `ids.py` | run id |
| A01 | `request.py` | `QuickRequest`（検証済みの要求） |
| A01 | `errors.py` | 理由コードの型（§5.12 の表の名前） |
| A01 | `limits.py` | profile 別の上限（ファイル・行・列・メモリ・保存・時間・スレッド） |
| A01 | `intake.py` | 入力の取り込みと安全検査（§5.3） |
| A01 | `manifest.py` | `RunManifest`（正準 JSON と digest、原子的な書込み） |
| A01 | `results.py` | 手順の結果の型：`ColumnRoles`・`ProfileResult`・`SplitResult`・`FeatureResult`・`TuneResult`・`FinalResult` |
| A01 | `steps.py` | checkpoint・再開の規則（§5.2・§5.2.1） |
| A01 | `guard.py` | 排他リース・kill switch・監査（at-least-once） |
| D06 | `asset.py` | `--asset hf:<id>` の入力の解決と検証（取得しない。M21） |
| D07 | `text_embed.py` | `--text-column`・`--encoder`：固定した encoder で文章の列を埋め込む（M21） |
| A02 | `profile.py` | label 非依存の理解（§5.4）と `screen`（§5.6） |
| A02 | `split.py` | quick 専用の分割（§5.5） |
| A03 | `features.py` | 特徴量（train だけで fit。番号の名前と対応表。§5.7） |
| A03 | `models.py` | ベースラインと候補モデル |
| A03 | `metrics.py` | 指標（統一した関数）・未定義の扱い・信頼区間の方法 |
| A03 | `boosters.py` | `available_boosters()`（§10） |
| V05 | `families.py` | 族の宣言（`FamilyDescriptor`・`FamilyRegistry`・門と probe・`FamilyContext`） |
| V06 | `torch_family.py` | plugin の族 `torch_mlp`（plugin host での fit・予測・保存・読込み、許可一覧による登録。§7.1） |
| A04 | `tune.py` | 探索（Optuna。trial の割当・失敗・時間の配分。§5.9） |
| A04 | `final.py` | 最終の評価（test は1回。宣言と保存の順序。区間・重要度・verdict。§5.10） |
| A05 | `record.py` | MLflow と台帳の記録（§8） |
| A05 | `report.py` | レポート（Markdown・HTML・JSON。§9） |
| A05 | `charts.py` | 図（matplotlib、Agg） |
| A06 | `pipeline.py` | 10手順の統合 |
| A06 | `cli.py` | `quick_app`（run・list・show・report。共有ロック `quick-<run_id>.lock`） |
| A07 | （試験と評価） | シナリオ・セキュリティ・品質の評価。verify に A01〜A06 の試験を含める |

- 統合：`src/mlops_factory/cli/main.py` に `app.add_typer(quick_app, name="quick")` を足す（共有ファイル。主セッションが統合する）。`cli/panels.py` への登録は A06。
- 試験：`tests/unit/test_a0N_*`、`tests/integration/…`、`tests/security/test_a07_quick_security.py`。
- 公開の名前：`QuickRequest`・`RunManifest` とモジュールの名前は、この表に従う。その他の関数の名前は、この仕様が固定しない。実装で決め、公開するなら、この文書へ追記する変更として扱う。

## 12A. Hugging Faceのdatasetと文章の埋め込み（M21）

> 2026-12-14に追加（[ADR-0087](../dev/adr/0087-huggingface-import.md)、D05〜D08）。**この章は、コードにあるものを書く。** 状態の正本は`tasks/<ID>.yaml`（D05〜D08・T21）。取り込みの許可一覧・関門・取得は[設計04](04-cases-data.md)、脅威と境界は[設計10](10-security.md)、利用者向けの手順は[手順書](../user/guides/huggingface.md)。**hubへの実接続は未確認である**（12A.7）。§2の「文章・画像の特徴量」の非目的は、この章で、固定したencoderによる**文章の列の埋め込みだけ**を足した。ほかは変えていない。

### 12A.1 入口

`uv run factory quick run`に、次の3つのオプションを足した（コードは`src/mlops_factory/quick/`の`asset.py`・`text_embed.py`・`request.py`・`cli.py`）。

| オプション | 意味 |
|---|---|
| `--asset hf:<id>` | `--data`の代わりに、取得済みで許可一覧にあるdatasetを入力にする。`--data`とはちょうど一方だけを指定する。取得はしない（`factory fetch --asset hf:<id>`は別の命令） |
| `--text-column <column>` | 文章の列を、固定したencoderの埋め込みにして特徴量にする。1列だけ。`--encoder`と一緒に指定する |
| `--encoder hf:<id>` | 取得済みで許可一覧にあるencoder（`kind: model`）。`--text-column`と一緒に指定する。pluginの承認が要る（人が行う） |

- `--asset`と`--encoder`は、`.factory/data/raw/hf-<id>/`の木と許可一覧を読んで検証するだけで、取得はしない（取得は`factory fetch --asset hf:<id>`）。これは、この経路のcodeが接続を持たないという意味であり、通信を技術的に塞ぐ意味ではない。
- どちらも、6ケース・受入評価・holdout・permit・配備・Registryに接続しない。dev評価の砂場のままで、探索の値は楽観的、testは1回だけである。

### 12A.2 `--asset`

- 解決はオフラインで、開始時と、再開のintake手順のたびにやり直す。再開したrunは同じbytesを読むか、`asset_changed`で止まる。
- 項目は`kind: dataset`で、data fileがちょうど1つ（ParquetまたはCSV）でなければならない。複数のfileは、連結せずに拒否する（`asset_file_count`）。
- 関門は取得のときと同じ（ライセンス・gated・個人データ・file名と大きさ。理由は`asset_license`・`asset_gated`・`asset_personal_data`・`asset_file_kind`・`asset_file_too_large`・`asset_file_collision`）。
- 木が項目と完全に同じ（余分なfile・link・別のcommit・別のライセンスが無く、全digestが一致）でなければ`asset_changed`。取得していなければ`asset_not_fetched`、一覧に無ければ`asset_not_listed`、一覧が読めなければ`asset_allow_list_invalid`、datasetでなければ`asset_not_a_dataset`、fileに別の名前（hard link）があれば`asset_linked`、repo名が`..`を含めば`asset_repo`。
- **出所の記録**（`AssetProvenance`）：`asset`・`repo`・`commit`・fileの`name`・`size`・`sha256`・`license`・`approver`・`approved_on`・項目のdigest。データの値とpathは持たない（承認者は安全な文字のときだけ表示し、`purpose`と`personal_data`は持たない）。run manifest・開始の監査イベント・レポート・要約・trackingのparamsに入る。`approver`は、安全な文字だけのときに限り表示し、それ以外は`<redacted>`。

### 12A.3 `--text-column`と`--encoder`

- **組合せの規則**（終了64、`invalid_argument`）：片方だけの指定、`--time-column`・`--group-column`と同じ列（`split_column`）、`--exclude`にある列（`excluded`）、`hf:<id>`の形でない参照（`bad_ref`）は拒否する。列がtableに無ければ`column_not_found`（終了64）。
- **encoder**：`kind: model`で、`model.safetensors`・`config.json`・`tokenizer.json`を全て（rootに）持つ項目。ほかのfileは検証するが使わない。`model.safetensors`が192 MiBを超えれば`encoder_too_large`。pluginが扱うのは、`model_type`が`bert`で、WordPieceのtokenizerを持ち、重みがF32・F16・BF16のencoderだけで、ほかは`encoder_unsupported_config`・`encoder_unsupported_weights`・`encoder_unsupported_tokenizer`で拒否する（推測しない）。
- **plugin**：`text-embed`（`plugins/text_embed/`）を、projectのplugin許可一覧（`contracts/plugins/allow-list.yaml`）で、runの前（run directoryを作る前）に検査する。載っていない・digestが違う・pluginが無い・環境を用意できない場合は、`plugin_not_allowed`・`plugin_digest_mismatch`・`plugin_missing`・`plugin_environment`・`plugin_refused`で拒否する。**拒否の順は、入力（`--asset`・file・列）、encoder（`encoder_*`）、plugin（`plugin_*`）である**（`text_embed.prepare`は、encoderを先に検査し、その後にpluginを許可一覧と照らす）。**このpluginの項目は、この章を書いた時点（2026-12-14）の許可一覧には無い**。この時点では、Hugging Faceの許可一覧（`contracts/hf/allow-list.yaml`）も空なので、`--encoder`の最初の拒否は`encoder_not_listed`で、`plugin_not_allowed`は、encoderを登録して取得した後に初めて現れる。pluginの項目は、人が、pluginのcodeを読み、そのdigestを承認して追加する。
- **pluginの性質**：別processで動き、「network無しと宣言し、レビューする」もの。**hostは通信を塞がないので、強制ではない。本当の管理は、人がcodeを読んでdigestを承認すること。** pluginは入力のfileを読み、出力のfileを書くだけで、何も取得しない。
- **埋め込み**：intake手順で1回だけ行う。文章の列は、その位置で、`text_emb_0000`から始まる数値の列（幅`dim`、最大1,024）に置き換わり、以降の手順は普通の数値のtableを見る。BERT tokenの平均をL2正規化したもの（`mean_l2`）。encoderは固定で、各文章は他の行に依存しないので、分割をまたいだ漏れは起きない。欠けたセルは空の文章として埋め込み、`n_missing`に数える。元の文章は、このrunのどこにも保存せず、出力しない（埋め込みは、runの`data/frame.parquet`にだけ入る）。ほかの列に`text_emb_`で始まる名前があれば`encoder_column_name`で拒否する。
- **出所の記録**（`TextEmbeddingProvenance`）：encoderの項目（id・repo・commit・3つのfileの`size`と`sha256`・ライセンス・承認者・日付・項目のdigest）、pluginの`id`・`version`・distribution digest、件数（`n_texts`・`n_missing`・`dim`・`max_tokens`・`n_calls`）。文章・埋め込みの値・pathは持たない。

### 12A.4 上限（拒否し、切り捨てない）

| 上限 | 値 | 超えたときの`why` |
|---|---|---|
| 行（文章の件数） | 50,000 | `text_too_many_rows` |
| 1文の文字数 | 4,000 | `text_too_long` |
| 1文のtoken数（`[CLS]`・`[SEP]`を含む） | 512（encoderの`max_position_embeddings`が小さければそれ） | `text_too_many_tokens` |
| 埋め込みの幅 | 1,024 | encoderの設定で拒否（`encoder_unsupported_config`） |
| `model.safetensors` | 192 MiB | `encoder_too_large` |
| 1回のplugin呼び出しの行 | 2,000 | 超えるときは分けて呼ぶ |

- **quickのprofileの上限と時間**：`--asset`のfileにも、`quick run`のprofileの上限（`limits.py`の`_SIZE_LIMITS`）が掛かる。ファイル・行・列は、`lite`が100 MiB・500,000行・300列、`standard`が500 MiB・2,000,000行・500列、`extended`が1,024 MiB・5,000,000行・1,000列である。取得の上限（datasetの1fileは512 MiB）より小さいので、**取得できたdatasetでも、`quick run --asset`が`too_large_for_profile`（`reason`。終了1）で拒否されうる**（`lite`で100 MiBを超えるとき、など）。さらに、行×使う列×8 bytes×4が`rss_target_gib`の半分（`lite`は2.0 GiBの半分で、33,554,432セル）を超えると、同じ`reason`で拒否する。埋め込みでは、列が`dim`列になるので、呼び出しの前にencoderの`hidden_size`で、後に実際の`dim`で検査する。特徴量にした後の行列がtrainの行×特徴量の数×8 bytesで`rss_target_gib`の35%を超える場合も同じである。
- **時間**：1回のplugin呼び出しの上限は、`PLUGIN_TIMEOUT_S`（900秒）と、runの`--minutes`の残り（既定10分、`lite`は30分まで。残りが10秒より少なくても10秒）の短いほうである。超えるとpluginが止められ、`internal_error`（`plugin_failed_timeout`）になる。50,000行をnumpyで埋め込むのに掛かる時間は測っていないので、`--minutes`に収まるかは未確認である。
- **分割の規則**：文章は、UTF-8のJSONにしたbytesで区切り、1回の呼び出しは2,000行以下で、plugin hostの入力上限（256 MiB）からencoderのfileを引いた残りに収まる大きさにする。したがって呼び出しの回数は、少なくとも`ceil(rows / 2000)`である。残りが64 KiB未満なら、encoderが大きすぎて文章の置き場が無いので`encoder_too_large`で拒否する。1つの文章が1回の予算に入らなければ`text_input_too_large`。
- **token数の上限は呼び出しの中で見つかる**：文字数と行数は呼び出しの前に検査するが、token数はtokenizerを動かしたpluginが数える。だから、超える文章は、その文章を含む呼び出しで拒否され、それより前の呼び出しは実行済みである（早くは検査しない。前もって検査するにはpluginに別の操作を足す必要があり、digestが変わるので人の決定になる）。失敗して閉じる（fail-closed）。
- **文章の作業copy**：呼び出しごとに`<run>/work/text_embed/`へ置き、呼び出しの後と`finally`で消す。killや電源断では消せないので、**開始と再開のたびに**、学習の排他を取った後・データを読む前に、全runの`work/text_embed`を消す（`sweep_stale_texts`。文章の列が無いrunでも行う）。消せなければ`internal_error`（`text_work_not_removed`）で、runは始まらない。

### 12A.5 理由コード

標準出力のJSONには`reason`と終了コードだけが出る。標準エラーの1行は`quick: <reason> <why>`で、`why`が出るのは、`asset_`・`encoder_`・`plugin_`・`text_`で始まる識別子のときだけである（`cli.py`の`_refusal`）。次の表の`invalid_argument`の`bad_ref`・`split_column`・`excluded`と、`column_not_found`のオプション名は、エラーのdetailにだけあり、標準出力にも標準エラーにも出ない。

| `reason`（終了コード） | `why` |
|---|---|
| `invalid_argument`（64） | 画面に出るのは`reason`だけ。detailの値は、`bad_ref`（`field`が`asset`または`encoder`）、`split_column`・`excluded`（`field`が`text_column`）。`--asset`と`--data`の指定の誤り、`--text-column`と`--encoder`の片方だけ |
| `column_not_found`（64） | `--text-column`の列が無い（オプション名`text_column`はdetailにだけあり、画面には出ない） |
| `path_refused`（1） | `asset_not_listed`・`asset_not_fetched`・`asset_changed`・`asset_allow_list_invalid`・`asset_not_a_dataset`・`asset_file_count`・`asset_linked`・`asset_repo`・`asset_license`・`asset_gated`・`asset_personal_data`・`asset_file_kind`・`asset_file_too_large`・`asset_file_collision` |
| `path_refused`（1） | `encoder_not_listed`・`encoder_not_a_model`・`encoder_files`・`encoder_too_large`・`encoder_not_fetched`・`encoder_linked`・`encoder_changed`・`encoder_allow_list_invalid`・`encoder_repo`・`encoder_column_name`・`encoder_license`・`encoder_gated`・`encoder_personal_data`・`encoder_file_kind`・`encoder_file_too_large`・`encoder_file_collision`・`encoder_unsupported_config`・`encoder_unsupported_weights`・`encoder_unsupported_tokenizer` |
| `path_refused`（1） | `plugin_not_allowed`・`plugin_digest_mismatch`・`plugin_missing`・`plugin_environment`・`plugin_refused`・`plugin_input_refused` |
| `path_refused`（1） | `text_too_many_rows`・`text_too_long`・`text_too_many_tokens`・`text_not_text`・`text_input_too_large` |
| `internal_error`（1） | `plugin_failed_<code>`（pluginが異常終了）・`plugin_outputs`（pluginの出力が形・型・有限性の検査に通らない）・`text_work_not_removed` |

- `text_input_too_large`と`plugin_input_refused`：呼び出しの入力がplugin hostの上限（256 MiB）を超える拒否は`text_input_too_large`、hostがそれ以外の入力の規則で拒否したものは`plugin_input_refused`。
- `encoder_too_large`は、`model.safetensors`が192 MiBを超えるときと、encoderのfileを渡すと文章の置き場が残らないときの両方を指す。

### 12A.6 扱わないこと

- encoderのfine-tuning。埋め込みは固定のencoderの出力で、データに合わせて学習しない。
- 画像・音声、入れ子の列、複数の文章の列。
- private・gatedのrepo（tokenを送らない）。
- 取り込んだdataset・modelを、6ケース・固定・受入評価・permit・配備・Registryへ接続すること。
- `datasets`ライブラリ、loading script、`trust_remote_code`。

### 12A.7 未確認

- **hubへの実接続は確認していない。** 許可一覧は空である。通常の検査は偽の転送を使い、通信しない。
- fileのredirect先のhost（`HF_DOWNLOAD_HOSTS`）と、`factory hf inspect`が読むmetadata APIの応答の形は、実測していない仮定である。
- 実接続の確認は、人が許可一覧に公開repoを1つ登録して行う。手順と記録する項目は[手順書](../user/guides/huggingface.md)の末尾に書いた。
- Claude Codeからの依頼への応答、利用者の実データでの文章の埋め込みの実行は、記録が無い（未確認）。

## 13. 実装状況

- 状態の正本は`tasks/<ID>.yaml`である（[H14](../../tasks/H14.yaml)・[A01](../../tasks/A01.yaml)〜[A07](../../tasks/A07.yaml)・[K13](../../tasks/K13.yaml)・[T11](../../tasks/T11.yaml)）。証拠は`tasks/evidence/<ID>.json`にある。この節は、コードの所在と限界を書く。検証の結果は、この節ではなく証拠と`tasks/`が正本である。
- **コードにあるもの**：`src/mlops_factory/quick/` に、§12 の表のモジュールがある。取り込みの安全（§5.3）、label に依存しない理解と分割（§5.4・§5.5）、`screen`（§5.6）、特徴量、ベースラインと候補モデル、指標と区間（§6）、探索（§5.9・§7）、test を1回に保つ最終の評価（§5.10）、MLflow と台帳の記録（§8）、レポート（§9）、10 手順の統合（§5.1）、`factory quick` の4つの命令（§3、[11-commands](11-commands.md)）。ブースターは、`available_boosters()` が使えると判定したときだけ使う（§10）。
- **試験の所在**：A01〜A07 の試験は、`tests/unit/`・`tests/integration/`・`tests/security/` の `test_a0N_quick_*` にある（§12）。試験は合成のデータで、CLI の経路、排他（73）、kill switch（75）、再開、出力に値を出さないことを含む。試験の数は書かない。
- **確認していないこと**：利用者の実データでの実行、Claude Code からの依頼への応答、`.claude/settings.json` の許可による Claude Code からの実行は、記録が無い（未確認）。
- **測定された限界**：§6.4 の二つの偏り（二値の Average Precision と、多クラスの macro-F1）は、A07 の評価で測ったものとして §6.4 に書いてある。利用者向けの手順書（[quick の手順書](../user/guides/quick-modeling.md) の 8 章）にも同じ限界を書く。
- **族の宣言と plugin の族（M16）**：V05 の族の宣言（`families.py`）と、V06 の plugin の族 `torch_mlp`（`torch_family.py`・`plugins/torch_tabular/`）のコードがある。状態の正本は [V05](../../tasks/V05.yaml)・[V06](../../tasks/V06.yaml) である。V06 の試験（`tests/integration/test_v06_torch_plugin.py`）は試験の中で作る許可一覧を使う。実際の許可一覧には、2026-12-05 に依頼者の承認で `torch-tabular` を載せた（変えたら承認をやり直す）。
- **残り**：全件回帰（T11）の結果は`tasks/T11.yaml`が正本である。
