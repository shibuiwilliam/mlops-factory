# 資料の分類表（開発用と利用用）

> 生成物。`docs/dev/materials.yaml`から`uv run python scripts/dev/render_materials.py`が生成する。手で編集しない。決定と理由は[ADR-0066](adr/0066-separate-dev-and-user-materials.md)、配置は[layout.md](plan/layout.md)。

リポジトリの全ファイルは、次の規則のどれかに当たる（上から順に最初に当たった規則が決める）。未分類のファイルがあると`tests/unit/test_materials.py`が失敗する。製品のモジュールは、分類が「開発」のモジュールをimportしない（`tests/unit/test_architecture_boundaries.py`）。

| 分類 | 意味 |
|---|---|
| 利用（user） | 利用者が工場を動かす・使うために読む／使う |
| 開発（dev） | 開発者（とClaude Code）が工場を作る・検証するために使う |
| 共有（shared） | 両方が依存する（製品コード・契約・仕様・設定） |
| 実行時（runtime） | 実行時の生成物・環境・cache（Gitに入れない） |
| 個人（personal） | 端末ごとの設定 |

## 利用（user）

| パス | 説明 |
|---|---|
| `README.md` | 利用者向けREADME（MLOps Factoryを使ってML開発をする人の入口） |
| `README.en.md` | READMEの英語版（K17。正本は日本語。scripts/dev/doc_i18n.pyが鮮度を検査） |
| `docs/en/user/**` | 利用者向けの手順書の英語版（K18） |
| `docs/en/MLOPS_FACTORY.md` | 利用者向けの全体像の英語版（K17） |
| `MLOPS_FACTORY.md` | 利用者向けの全体像（ML・MLOps開発の流れ、自動と人の決定、各段階の証拠、できないこと） |
| `docs/user/**` | ケース別手順書・運用のrunbook・Data Card |
| `scripts/user/**` | 利用の補助（合成の入力を作る） |

## 開発（dev）

| パス | 説明 |
|---|---|
| `docs/en/*.md` | 開発者向けの文書の英語版（DEVELOPMENT・ARCHITECTURE・CONTRIBUTING。K20） |
| `CLAUDE.md` | 開発の入口（Claude Codeがルートから読む契約。factory agents renderの生成物：G11） |
| `AGENTS.md` | OpenAI Codex・OpenCodeがルートから読む契約（CLAUDE.mdと同じ正本からfactory agents renderで生成：G11） |
| `DEVELOPMENT.md` | 開発者向けREADME（開発の進め方・構成・守るもの） |
| `ARCHITECTURE.md` | 開発者向けの全体像（層・依存の向き・状態機械・ポート・保護path・拡張の入口） |
| `docs/dev/**` | 計画・ADR・引継ぎ・検証報告・開発のrunbook・設計の根拠 |
| `tasks/**` | タスク定義と完了証拠（保護path） |
| `tests/**` | 単体・性質・統合・故障注入・security検査 |
| `scripts/dev/**` | 開発の補助（lockの検査） |
| `.claude/**` | hook・subagent・設定（保護path） |
| `.codex/**` | OpenAI Codexのprojectのhookとguardのshim（factory agents renderの生成物・保護path。G12） |
| `.opencode/**` | OpenCodeのguardのplugin（factory agents renderの生成物・保護path。G13） |
| `opencode.json` | OpenCodeのprojectの設定（共有の無効化。factory agents renderの生成物。G13） |
| `src/mlops_factory/harness/**` | タスク検証・証拠・hook・並列開発・trace・故障の登録（保護path） |
| `src/mlops_factory/testing/**` | test補助・fixture生成・smokeの駆動・test kit |
| `src/mlops_factory/spike.py` | 依存のspike |
| `src/mlops_factory/loops/*.py` | 開発loopの機構（dev・checks・protected・prompt・scripted_claude・store）。loops直下の新しいmoduleは既定で開発用（製品はimportできない） |
| `src/mlops_factory/loops/prompts/**` | 開発loopのprompt template |
| `src/mlops_factory/loops/factory/**` | 工場改善loop（L03） |
| `plugins/**` | 合成のtoy plugin（P09。pluginのhostの試験が使う。製品はimportしない） |

## 共有（shared）

| パス | 説明 |
|---|---|
| `docs/en/design/**` | 設計文書の英語版（K19） |
| `docs/en/README.md` | 英語版の置き場・鮮度・対訳表の規則（K16） |
| `docs/en/docs-map.md` | docs/README.mdの英語版（K18） |
| `src/mlops_factory/harness/claude_adapter.py` | 製品の実験loopも使うClaude起動の基盤（保護path配下のため動かさない） |
| `src/mlops_factory/loops/__init__.py` | loopsパッケージ（製品のloopが親packageとして読む） |
| `src/mlops_factory/loops/refusals.py` | loopがClaudeのsession内で動かない規則（製品loopと開発loopが共有） |
| `src/**` | 製品コード |
| `console/**` | 管理コンソールのfrontend（TypeScript。node_modules・distはGit対象外・snapshotから除外。ADR-0071） |
| `contracts/**` | ケース契約・policy・schema・pluginの許可一覧（保護path） |
| `pipelines/**` | ケース別のpipeline定義（pipeline.yaml）とparams |
| `assets/**` | 出典・license・revisionの台帳 |
| `fixtures/**` | 小さな非機密・再生成可能入力（smokeとtestが読む） |
| `plugins/torch_tabular/**` | torchの表形式モデルのplugin（V06。quickが許可一覧に載せたprojectでplugin hostの別processで実行する。製品はimportしない） |
| `docs/design/**` | 仕様の正本（利用者も開発者も参照する） |
| `docs/README.md` | どちらを読むかの地図 |
| `LICENSE` | ライセンス |
| `Makefile` | 入口のcommand |
| `pyproject.toml` | 依存・tool設定 |
| `uv.lock` | 依存のlock |
| `.python-version` | Pythonの版 |
| `.gitignore` | Gitに入れないもの |

## 実行時（runtime）

| パス | 説明 |
|---|---|
| `.factory/**` | 台帳・MLflow・データ・候補・証拠（実行時にすべて生成） |
| `.venv/**` | 仮想環境 |
| `.git/**` | Gitの内部 |
| `.mypy_cache/**` | 型検査のcache |
| `.ruff_cache/**` | lintのcache |
| `.hypothesis/**` | 性質検査のcache |
| `.pytest_cache/**` | pytestのcache |
| `**/__pycache__/**` | bytecode |

## 個人（personal）

| パス | 説明 |
|---|---|
| `.vscode/**` | 端末ごとのeditor設定 |
| `.idea/**` | 端末ごとのeditor設定 |
| `blog/**` | 端末ごとの記事の下書き（.gitignore済み。Gitに入れない） |
| `**/.DS_Store` | macOSのFinder |
