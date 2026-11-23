# ADR-0066: 開発用の資料と利用用の資料を分ける（配置・コード境界・入口）

- 状態：採用（2026-11-19、M6）
- 対象：K01–K04・T06（[m6.md](../plan/m6.md)）
- 関連：ADR-0001（プロジェクト境界）、ADR-0002（文書の分割）、ADR-0005（操作policy・保護path）、ADR-0014（並列開発）、ADR-0033（task単位の検証）、ADR-0064（bookkeeping）

## 背景

工場を**作る**側の資料（タスク定義・証拠・計画・ADR・引継ぎ・回帰検査・開発用のhook／subagent）と、**使う**側の資料（README・手順書・runbook・ケース契約・pipeline・Model/Data Card）が、`docs/`・ルート・`scripts/`・`src/`・`factory --help`で混ざっていた（棚卸しは[m6.md](../plan/m6.md)）。利用者は開発の台帳に埋もれ、開発者は利用の手順と区別できず、製品コードがtest補助や開発loopの定数に依存していた。

調査で確かめた事実：

- Gitには初期commitの3ファイルしかなく、ほぼ全体が未追跡である（移動で履歴は失われない）。
- 各ケースの`contracts/cases/*/autonomy.yaml`が、`contracts/**`・`src/mlops_factory/{evaluation,policy,harness,control}/**`・`.claude/**`・`tasks/*.yaml`・`tasks/evidence/**`・`assets/audit-exceptions.yaml`を**保護path**にしている。動かすには契約の新しい版と独立した受入検査が要り、M5の候補・評価の証拠に波及する。
- 完了の判定（`task done`）は`task_spec_digest`と`source_digest`を**done時点で**だけ照合し、報告のcoverageは`code_digest`と回帰taskだけで判定する。完了済みタスクの`inputs`の文字列を直しても、既存の証拠は無効にならない（証拠のファイルは書き換えない）。
- 製品コード→開発用コードの`import`は、CLIの登録、7つの`testkit.py`、`loops/operations`の1定数、実験loopの`harness/claude_adapter`、検証報告（`report/coverage`）のharness読取りだけだった。

## 決定

### 1. 分類

| 分類 | 意味 | 例 |
|---|---|---|
| 利用（user） | 利用者が工場を動かす・使うために読む／使う | `README.md`、`docs/user/`、利用の命令、`scripts/user/` |
| 開発（dev） | 開発者（とClaude Code）が工場を作る・検証するために使う | `DEVELOPMENT.md`、`CLAUDE.md`、`tasks/`、`tests/`、`docs/dev/`、開発の命令、`.claude/` |
| 共有（shared） | 両方が依存する | 製品コード、`contracts/`、`pipelines/`、`assets/`、`docs/design/`、`fixtures/` |
| 実行時・個人 | 生成物・端末固有 | `.factory/`、`.venv`、cache、`.vscode/` |

### 2. 配置（旧→新）

| 旧 | 新 | 分類 |
|---|---|---|
| `docs/guides/` | `docs/user/guides/` | 利用 |
| `docs/runbooks/`（acceptance-walkthrough・control-ledger・human-review・isolated-profile・mlflow・operations・retention） | `docs/user/runbooks/` | 利用 |
| `docs/cards/` | `docs/user/cards/` | 利用（工場が生成するData Card） |
| `docs/runbooks/`（parallel-development・failure-regression） | `docs/dev/runbooks/` | 開発 |
| `docs/plan/`、`docs/adr/`、`docs/handoff/` | `docs/dev/plan/`、`docs/dev/adr/`、`docs/dev/handoff/` | 開発 |
| `docs/report/` | `docs/dev/report/` | 開発（工場の検証報告） |
| `PLAN.md` | `docs/dev/PLAN.md` | 開発 |
| `REPORT.md`（gitignore済み） | `docs/dev/research/REPORT.md` | 開発（設計の根拠） |
| `scripts/b02_lock_checks.sh` | `scripts/dev/b02_lock_checks.sh` | 開発 |
| `scripts/case_sample_request.py` | `scripts/user/case_sample_request.py` | 利用 |
| `probe_db/`（`t(a,b)`表1つ、768行、参照0の過去の実験の残骸） | 除く（内容は確認済み、復元用のバックアップあり） | — |
| `docs/design/` | 変えない | 共有（仕様の正本。利用者も開発者も参照する） |
| `docs/README.md`（新規） | 誰が何を読むかの地図 | 共有 |

ルートには`README.md`（利用者向け）、`DEVELOPMENT.md`（開発者向け。後から追加、下の「入口の分け方」）、`CLAUDE.md`（開発契約。Claude Codeがルートから読む）、設定ファイルだけが残る。

### 3. 動かさないもの

`tasks/`・`contracts/`・`.claude/`・`assets/`・`src/mlops_factory/`のパッケージ構成・`tests/`・`fixtures/`の位置。理由：保護pathであること（上記）、`tests/`はPythonの慣習でtaskのverify commandに数百件の参照があること、`fixtures/`は`make smoke`（利用）とtest（開発）の両方が読むこと。保護pathの内容は変えない。M6で`contracts/`に起きる変更は、`task.v1`のschemaが`M6`を受け付けるための再生成（`contracts/schemas/v1/task.v1.schema.json`）だけで、ケース契約・policy・評価基準・予算には触れない。

### 4. コード境界

- 規則：**製品のモジュールは、開発用のモジュールをimportしない。** 開発用 = `harness/`（`claude_adapter`を除く）、`loops/{dev,checks,protected,prompt,scripted_claude,store,testkit}`と`loops/factory/`、`testing/`、`spike`。CLIの登録（`cli/main.py`）・実験loopの`claude_adapter`・検証報告の`report/coverage`は理由つきの許可とし、その一覧を検査で固定する。
- 整理：(a) 開発loopの定数`ENV_REFUSALS`を中立の場所（`loops/refusals.py`）へ移し、製品の`loops/operations`が開発loopに依存しないようにする。(b) 製品パッケージ内の7つの`testkit.py`（`approval`・`feedback`・`release`・`labeling`・`loops`・`bench`・`tracking`）を`testing/kits/`へ移す（相対importは絶対importへ直す）。(c) `harness/claude_adapter.py`は製品の実験loopが使う共有の基盤で、`harness/**`は保護pathのため動かさず、許可として理由つきで記録する。
- 検査：ASTでimportを集め、許可の一覧の外の依存があれば失敗する（許可の一覧は理由を持ち、使われなくなった許可も失敗する）。

### 5. 入口

- `factory --help`を「利用」と「開発」のパネルに分ける。**命令名は変えない**（Makefile・hook・手順書・taskのverify commandを壊さない）。`make help`も同様。
- `README.md`＝利用者向けREADME、`DEVELOPMENT.md`＝開発者向けREADME、`CLAUDE.md`＝Claude Codeが読む開発契約、`docs/README.md`＝どちらを読むかの地図。利用向けの文書は、開発向けの文書へ**必須の参照**を持たない（補足として「開発者向け」と示した参照は許す）。

### 6. 履歴の扱い

- ADR・引継ぎ・完了済みタスクの本文にある**過去のコードの位置**の記述は書き換えない。docs内の移動した文書へのリンクと`docs/...`の参照は、辿れるように更新する。証拠（`tasks/evidence/`）は書き換えない。
- 完了済みタスクの`inputs`・`allowed_paths`のうち、移動した文書を指すものは新しい位置へ更新した（完了の判定には使われず、開発loopがagentへ渡す参照の正しさのため）。この更新で、完了済みtaskの`task_spec_digest`は証拠のものと一致しなくなる。coverageは`code_digest`と回帰taskで判定するため影響しない。再検証するときは新しい証拠が取られる。

## 却下した案

| 案 | 却下の理由 |
|---|---|
| `tasks/`・`harness/`を`dev/`や`devtools/`へ移す | 保護pathの宣言（契約）を変える必要があり、M5の候補・評価の証拠に波及する。新しい版と独立した受入検査なしに行えない |
| `tests/`を`dev/tests/`へ移す | 全taskのverify commandの書き換えが要る。Pythonの慣習から外れる。分類表で開発用と示すほうが安全 |
| `docs/design/`を`docs/dev/`に入れる | 設計は仕様の正本で、利用者も運用の根拠として読む。共有として残す |
| 命令名を`factory dev ...`へ変える | Makefile・hook・orchestrator専用命令の検出・手順書・taskが旧名を使う。panelで十分 |

## 検証

K01–K04のtest（配置・境界・分類・入口）と、T06（全件回帰と`factory check`）。M5の候補（`factory candidate verify`）とケース契約のdigestが変わらないことを、引継ぎに記録する。

## 限界

- 製品コードと開発用コードは、1つのPythonパッケージ（`mlops_factory`）の中にある。物理的な分離ではなく、**規則と検査**による分離である。配布物を分ける場合は、保護pathの契約の改版から始める必要がある。
- `harness/claude_adapter`は製品が使う共有の基盤だが、保護path（`harness/**`）の下にある。

## レビューの指摘と対応（2026-11-19、読み取り専用のreviewer）

| 指摘 | 対応 |
|---|---|
| `layout.py`（SHARED_PATHSと`code_digest`の除外集合を作る）・`testing/kits/loops.py`（旧`loops/testkit.py`）・`materials.yaml`が保護groupにない | `loops/protected.py`のharness groupと`SHARED_PATHS`へ追加。`test_files_that_feed_protected_lists_are_protected`で固定 |
| 工場改善loopの保持タスク集合（`fixtures/factory_tasks`）を版を上げずに編集した | `taskset.yaml`の`version`を2へ。変更は各taskの`inputs`のplanファイルの位置だけ（comment済み）。版1は移動前の集合 |
| 古い参照を見逃す検査（絶対path・`.json`）、検証報告のcard path、`.gitignore`のcomment | 検査を強め、検証報告を再生成、comment・index jsonを直した。migrationの`.sql`のコメントは履歴として残す（checksumの対象になり得る） |
| 境界の検査が相対importと文字列のmodule名を見ない（`control/executor`、`factory smoke`の`testing`依存） | 相対importの解決と、module名そのものの文字列の走査を追加。2件は理由つきの許可にした |
| 利用の命令`smoke`が開発用の`testing/<case>`に依存 | 許可の理由に明記。**限界**：利用の命令の1つがtest足場に乗っている |
| 分類表がfail open（`loops/`直下の新しい開発用moduleが製品になる） | `loops/*.py`は既定で開発。`optional`はruntime・personalに限る |
| 利用文書が開発文書へ必須の参照を持つ（`human_decisions.yaml`の書込み先、文章中のpath） | `human_decisions.yaml`を`docs/user/`へ移し（`layout.HUMAN_DECISIONS`）、文章中の`docs/dev/`参照も検査する（ADR・検証報告の読取りは許す） |
| 完了済みtaskの`allowed_paths`・notesに旧testkit・旧scriptの名前 | 新しい名前へ更新（完了の判定には使われない） |

限界（追記）：`factory smoke`（利用）が`testing/`に依存すること、`control/executor.proc_operations`がtest helperをmodule名で持つことは、境界の例外として残る。

## 追補（2026-11-19）：入口の分け方

利用者は「MLOps Factoryを使って機械学習の開発をする人」、開発者は「MLOps Factory自体を開発する人」と定義し直した。`README.md`は利用者向けに書き直し（タスク・証拠・開発ループの記述を除き、開発の入口への1行の案内だけを残す）、開発者向けのREADMEをルートの`DEVELOPMENT.md`に新設した。`docs/dev/development.md`は`DEVELOPMENT.md`へ統合して削除した。`DEVELOPMENT.md`は分類が`dev`（`docs/dev/materials.yaml`に規則を追加）で、`CLAUDE.md`は引き続きClaude Codeがルートから読む短い契約として残す。
