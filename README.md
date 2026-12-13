# MLOps Factory

English: [README.en.md](README.en.md)（英語版。正本はこの日本語の文書）

**改善要求を入力に、Claude Code が ML の変更を作り、採否の根拠まで証拠として残す「工場」。単一の Mac で動く検証用システムです。**

異常検知・不正検知・需要予測・推薦・画像分類・SMS 分類の 6 ケースを、共通の契約（Pydantic）・実行ハーネス・有限の改善ループで扱います。会話の記憶に頼らず、**途中で止めても、再開でき、あとから検証できる**ことを確かめるためのプロジェクトです。

**この README は、MLOps Factory を使って機械学習の開発をする人（利用者）向けです。** MLOps Factory 自体を開発する人は [DEVELOPMENT.md](DEVELOPMENT.md)（開発者向け）を読んでください。

**主な入口は Claude Code です。** このディレクトリで `claude` を起動し、機械学習の作業（データ、学習、評価、配備の準備）を自然文で依頼します。Claude Code は、プロジェクトの作業ルールと hook に従い、`factory` のコマンドを道具として実行して、終了コードと要約を報告します。`make` と `uv run factory …` の CLI は**補助の入口**です。その役割は、Claude Code が裏で呼ぶ実行の正本、Claude Code を使わない人と自動化の入口、そして、人が自分で行い、Claude Code に任せない作業（permit の発行・失効、token の入力、`permit actor-add`、人としての受入評価、`permit serve`（:8200 の審査画面））。

> [!IMPORTANT]
> これは**検証用**のシステムです。本番の銀行取引、設備制御、医療判断、個人への処分には接続しません。ローカルでの再生が成功しても、実業務での有効性や因果効果を示すものではありません。精度が上がらなかった場合の「現状維持」、ラベル待ち、仮説の棄却は**正常な結果**として扱います。

## 全体像（利用者と開発者）

この節は、利用者から見た全体と、開発者から見た全体を、図で示します。図は仕組みを簡単にした絵です。細かい手順は、下の各節と手順書にあります。

### 利用者の視点

利用者の視点です。矢印は、依頼と結果、証拠と判断の流れを表します。Claude Code は `factory` の CLI を道具として実行し、終了コードと要約を報告します。人だけが行う五つの作業（permit の発行と失効、操作者の token の入力、permit actor-add、受入評価、審査画面（:8200））は、別の枠に分けてあり、Claude Code と CLI からは線が入りません。受入評価は人が自分の操作者 token で実行し、permit も人の token で発行します。

```mermaid
flowchart TB
    U["利用者（あなた）"]
    CC["Claude Code（主な入口）"]
    CLI["factory の CLI と make（補助の入口）"]
    subgraph FAC["MLOps Factory"]
        TMP["Temporal（学習の実行）"]
        MLF["MLflow（実験と Registry）"]
        SRV["推論と配備（Blue-Green）"]
        LDG["台帳（予算・承認・状態・監査）"]
        CSL["管理コンソール（閲覧と操作。ログインなし）"]
    end
    subgraph HUM["人だけが行う"]
        ACT["permit actor-add"]
        TKN["操作者の token の入力"]
        ACC["受入評価"]
        REV["審査画面（:8200）"]
        PRM["permit の発行と失効"]
    end

    U -->|"自然文で依頼"| CC
    CC -->|"factory を道具として実行"| CLI
    U -->|"直接実行（自動化など）"| CLI
    CLI -->|"実行"| FAC
    TMP --> MLF
    SRV --> LDG
    CSL --> LDG
    ACC -->|"評価報告を読む"| REV
    ACT -->|"登録のあとに"| TKN
    TKN -->|"token で発行"| PRM
    REV -->|"審査画面から発行"| PRM
    U --> HUM
    HUM -->|"permit や判定を記録"| LDG
```

図は簡単にした絵です。細かい手順は下の各節と手順書にあります。管理コンソールは閲覧と操作（停止・解除・取消など）ができますが、ログインはありません。同じ Mac の任意のプロセスがコンソールで操作できる限界は、[MLOPS_FACTORY.md](MLOPS_FACTORY.md) の 6 章にあります。

### 開発の流れ

開発の流れです。MLOps Factory 自体を作る人の作業を、矢印の順に描いています。実線の矢印は、作業の順序を表します。点線の矢印は、規則が保護 path の範囲を決めることを表します。

（開発者向け：[DEVELOPMENT.md](DEVELOPMENT.md)・[ARCHITECTURE.md](ARCHITECTURE.md)）

```mermaid
flowchart TB
    RULE["開発の契約（常に守る規則と制約）"]
    DEF["タスク定義（入力・完了条件・検証コマンド）"]
    PLAN["並列の batch（依存と範囲が重ならない）"]
    CLM["実装役がタスクの範囲を claim（範囲外は拒否）"]
    IMP["範囲内だけを実装し、対象の検査を実行"]
    VER["主セッションが verify（証拠を保存）"]
    DON["done（証拠と照合して完了を記録）"]
    HO["引継ぎ（タスク・変更・結果・次の操作）"]
    REG["回帰は最後に（マイルストーンの終わりに単独で）"]
    PROT["保護 path（評価基準・承認 policy・予算上限は変えない）"]

    RULE --> DEF --> PLAN --> CLM --> IMP --> VER --> DON --> HO
    DON --> REG
    RULE -.->|"範囲を決める"| PROT
```

図は簡単にした絵です。タスクの verify と done は、主セッションだけが行います。保護 path は、評価の基準と承認の規則を、合格のために変えないための範囲です。

### 開発者の視点（構成）

開発者の視点（構成）です。MLOps Factory の層を、入口から順に並べています。矢印は呼び出し、またはデータと証拠の流れです。依存の向きではありません。製品のコードは、開発の仕組みのコードを、理由つきの例外を除いて読み込みません。CLI は製品の入口で、製品の命令と開発の命令（task・verify など）の両方を呼びます。開発の仕組みは、製品を外から検査します。

（開発者向け：[ARCHITECTURE.md](ARCHITECTURE.md)・[DEVELOPMENT.md](DEVELOPMENT.md)）

```mermaid
flowchart TB
    subgraph IN["入口"]
        CC["Claude Code（主な入口）"]
        CLI["CLI（factory。補助の入口）"]
        CSL["管理コンソール（閲覧と操作）"]
    end
    subgraph CTRL["制御と証拠"]
        CON["契約・証拠（候補の固定と digest）"]
        LDG["制御台帳・予算・権限（SQLite と policy）"]
        EVL["評価（受入評価器）"]
    end
    subgraph RUN["実行"]
        TMP["パイプラインの実行（Temporal）"]
        OPT["パラメータ探索（Optuna）"]
        MLF["実験の追跡とモデル登録（MLflow）"]
    end
    subgraph OPS["推論と運用"]
        SRV["推論・配備（serving・backends・Blue-Green）"]
        MON["監視・説明・人のフィードバック"]
    end
    subgraph DEVX["開発の仕組み（製品の外側）"]
        HAR["開発のハーネスとループ（タスク検証・hook・並列開発・保護 path）"]
    end

    CC --> CLI
    CLI --> LDG
    CSL --> LDG
    CLI --> TMP
    CLI --> OPT
    CLI -->|"開発の命令（task・verify）"| HAR
    TMP --> MLF
    TMP --> CON
    CON --> EVL
    EVL --> SRV
    SRV --> MON
    MON --> LDG
    HAR -.->|"検査する"| SRV
```

図は簡単にした絵です。実線は呼び出し、またはデータと証拠の流れ（例：候補の固定から評価へ）、点線は外からの検査です。製品のコードは、開発の仕組みのコードを、理由つきの例外（例：CLI が開発の命令を登録する）を除いて読み込みません。

## 使えるエージェントと段

工場が起動して任せる仕事は段（T0 対話・T1 提案・T2 限定loop・T3 並列）に分かれ、どの段を任せるかは、agentの能力（構造化した答え・使用量の報告・guard・OSの境界など）で決まる。足りなければ、理由を示して拒否する（[設計20](docs/design/20-agent-interfaces.md)）。

| agent | 任せられる段 | 手順書 |
|---|---|---|
| Claude Code | T0〜T3（主な入口。T1の提案は今の提案役が行い、adapterの能力の判定（toolなしの実行）の外にある。T2・T3の判定はOSの境界の中で通る） | この文書 |
| OpenAI Codex | T0だけ（助言。guardの動作は未確認） | [codex.md](docs/user/guides/agents/codex.md) |
| OpenCode | T0だけ（助言。sandboxではない。この工場では導入していない） | [opencode.md](docs/user/guides/agents/opencode.md) |

できないこと：CodexとOpenCodeには、提案（T1）・限定loop（T2）・並列（T3）を任せられない。人が版を決め、guardが働くことを実行で確かめて記録するまで、工場はそれらを足りない能力を理由に拒否する。対話でCodexやOpenCodeを使うときは、`AGENTS.md`が契約で、保護pathへの書込みを止めるものは無い（助言だけ）。

## 使い始める（読む順）

まず全体像を知りたいときは [MLOPS_FACTORY.md](MLOPS_FACTORY.md) を読んでください。機械学習の開発の流れ、自動で行うことと人が決めること、各段階の証拠をまとめています。できないことと確認していないことは、その **6 章**にあります。

1. [はじめて使う](docs/user/guides/getting-started.md)：必要なもの、用語、最初の 30 分の手順、よくあるエラー。
2. [サンプルを動かす](docs/user/guides/samples.md)：6 ケースの小さな確認、`make demo` の待機の意味、結果の読み方、通しの例。
3. [ケース別の手順書](docs/user/guides/cases/README.md)：ケースごとの構築・学習・実行・停止・削除。
4. [応用](docs/user/guides/advanced.md)：探索、実験ループ、バッチ推論、非同期の推論、管理コンソール。
5. [運用の runbook](docs/user/runbooks/operations.md)：承認、配備の切替と rollback、停止と復旧。

## できること

| 領域 | 内容 |
|---|---|
| データ | 公開データの取得（出典・ライセンス・SHA-256 を記録）、時点整合な分割、EDA |
| 学習・実験 | パイプラインは **Temporal** のワークフローで実行（`factory pipeline run`）。変わった工程だけ再実行（stage cache）。表形式モデル（XGBoost・LightGBM。fraud_demo と forecast_demo）。MLflow への実験記録とモデル登録、リネージ追跡 |
| パラメータ探索 | **Optuna** による探索（`factory tune`）。`anomaly_demo` と `forecast_demo` の範囲内だけ。探索で選んだ値は楽観的な値として表示する |
| 評価 | dev での探索と、固定した候補の**受入評価**を分離。保存された予測から評価器が再計算し、証拠不足は `inconclusive`。評価器は版 2 です。以前の版に固定された holdout では、`evaluation_owner` の人が再固定するまで受入が拒否されます（[下記](#受入評価について先に読む)） |
| 推論・配備 | FastAPI のオンライン推論（推論ライブラリはモデルごとに選ぶ）、非同期の推論 job（`/v1/jobs`）、バッチ推論（ワークフロー）、Blue-Green 切替と rollback、A/B テスト。推論記録を永続化してから応答（できなければ 503） |
| 管理コンソール | ブラウザで、Getting Started・モデル・候補・配備・推論・監視・台帳・パイプライン・探索を見る（`factory console serve`、`127.0.0.1:8300`）。quick の実行・MLflow の実験・評価の報告・データと記録・実行の時系列も読める（読み取りだけ）。**ログインはありません。閲覧も操作も認証なしです。** 停止・解除・取消・review の保留と却下は、起動時に決まる操作の主体（登録済みの人の actor）の権限で行い、既存の policy が判定する。**このMacの任意のプロセス（agent の `curl` を含む）が操作できます**（受け入れた限界。[手順書](docs/user/guides/console.md)の 3 章）。permit の発行・失効はコンソールではできない（CLI と :8200 の審査画面） |
| 運用 | ドリフト検知、遅延ラベルの取り込み、人手レビュー、説明（診断用途）、観測ダッシュボード |
| ループ | 実験ループ（Claude が仮説を提案。`anomaly_demo` と `forecast_demo` のみ）と運用ループ（診断）。予算と停止条件を持ち、プロセス終了後も再開可能 |
| 人の責任 | 目的・損失仮定・基準変更・配備許可は人が決める。**配備許可（permit）の承認は、エージェントの自己承認を拒否する。** ただしコンソールは呼び出し元を認証しないので、同じMacの任意のprocessは解決済みの主体として停止・解除・取消・review の保留・却下を実行できる（受け入れた限界） |
| 表形式データの素早い検証（quick） | 手元の CSV・TSV・Parquet で、目的変数がどこまで予測できそうかを、ベースラインと比べて見る（`uv run factory quick run`。Claude Code に頼むこともできる）。**dev の評価だけ**の砂場で、6 ケースの受入評価・permit・配備には接続しません。結果は、この標本での記述です（[手順書](docs/user/guides/quick-modeling.md)）。モデルの族には、plugin として別の process で動く小さな PyTorch の MLP（`torch_mlp`）も入ります。この plugin は、依頼者が許可一覧で承認したものです。plugin のコードが変わると、承認をやり直すまで使われません |

上の「人の責任」の行の限界（受け入れた限界）の決定の記録は、次のとおりです（開発者向け：[ADR-0073](docs/dev/adr/0073-console-usability.md) の D-3）。

状態は SQLite の制御台帳（`.factory/control.sqlite`）に置き、会話には依存しません。Temporal の履歴は実行の記録であり、監査の正本は台帳です。

## 動作環境

| 項目 | 内容 |
|---|---|
| OS / ハード | macOS、Apple Silicon を想定（CPU だけで完走する経路が必須。MPS は検査済みの場合のみ） |
| 言語 | Python 3.12（`uv` が用意します） |
| ツール | [uv](https://docs.astral.sh/uv/)（必須。`make doctor` も uv で起動します）、git、Temporal の CLI（学習に必要。人が導入。例：`brew install temporal`） |
| Claude Code（`claude`） | **主な入口**。対話セッションと実験ループに使う。利用者が入れる。`make doctor` が Claude CLI の有無を `claude_cli` として表示する |
| 任意 | Docker Desktop（`isolated` 評価 profile 用）、**libomp**（Homebrew。XGBoost・LightGBM が使う。`make doctor` が有無を報告し、導入は人が行う）、**Node 22.13 以上・25 未満**（管理コンソールの build と検査用。人が導入する）、Chromium（コンソールの実ブラウザ検査用。人が取得する） |
| ネットワーク | `make setup` と `make fetch`、`make console-setup`、`npx playwright install chromium` だけが使います。それ以外の手順は offline で動きます |

**profile** は 3 段階です。迷ったら `lite` を使います（用語は[はじめて使う](docs/user/guides/getting-started.md#0-先に知っておくこと)）。

| profile | RAM（目安） | Factory の RSS 合計目標 | `.factory` の保存上限 |
|---|---|---|---|
| `lite` | 8 GiB 以上 | 2 GiB | 3 GiB |
| `standard` | 16 GiB 以上 | 6 GiB | 10 GiB |
| `extended` | 32 GiB 以上 | 10 GiB | 20 GiB |

学習は同時 1 件、起動するモデルは最大 2（Blue / Green）です。

## クイックスタート

主な入口は Claude Code です。まず **quick modeling** で、CSV と目的変数の列を渡すだけでモデルを作る流れを試せます（1）。6 ケースの流れは、準備（2）のあとに Claude Code へ依頼します（3）。CLI は補助です（4）。リポジトリのルート（`pyproject.toml` がある場所）で実行します。

### 1. quick modeling で、手元の表から素早くモデルを作る（サンプル）

**CSV と目的変数の列名だけで、データの理解・分割・特徴量・ベースライン・探索・評価・記録・レポートまでを自動で行います。** 1 回の実行は、下のサンプルで約 16 秒でした。結果は **dev の評価だけ**の記述です（受入評価・permit・配備には接続しません。[quick の手順書](docs/user/guides/quick-modeling.md)）。準備（次の 2）が済んでいる前提です。未実施なら先に実行してください。

**(1) サンプルの CSV を作る**（合成データ。2,000 行・5 列。ネットワーク不要。ファイルは `.factory` の外に置きます）

```bash
mkdir -p /tmp/quick-sample
uv run python - <<'EOF'
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
n = 2000
df = pd.DataFrame({
    "tenure_months": rng.integers(1, 72, n),
    "monthly_charge": rng.normal(70, 20, n).round(2),
    "support_calls": rng.poisson(2, n),
    "plan": rng.choice(["basic", "standard", "premium"], n),
})
z = 0.8 * df["support_calls"] - 0.04 * df["tenure_months"] + 0.02 * df["monthly_charge"] - 0.5 + rng.normal(0, 1, n)
df["churned"] = (z > 0.3).astype(int)
df.to_csv("/tmp/quick-sample/churn.csv", index=False)
EOF
```

**(2) Claude Code に頼む**（主な入口）

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：/tmp/quick-sample/churn.csv の churned 列を目的変数にして、表形式データの素早い検証（クイックモデリング）をして。実行が最後まで成功したか、何もしない基準と単純な線形モデルに対する判定、最後に 1 回だけ使う test の値を報告して。データの行や列の値は会話に出さないこと。
> 型：さっき実行したクイックモデリングの実行について、最後まで成功したか失敗したかと終了コードを報告したうえで、その要約を読んで、主指標、判定、レポートの場所を報告して。結論は、この標本の dev の範囲の記述だと添えて。

**(3) CLI で直接行う場合**（Claude Code が裏で実行するのと同じコマンドです）

```bash
uv run factory quick run --data /tmp/quick-sample/churn.csv --target churned --trials 10 --minutes 2
```

- **期待される出力**：1 行の JSON と終了コード 0 です。このサンプルでは、`"state": "succeeded"`、`"task": "binary"`、`"primary_metric": "average_precision"`、10 手順（`intake` から `report`）がすべて `done`、`verdict_vs_dummy` と `verdict_vs_linear` が `better` でした。`dummy_value` は約 0.63、最終モデルの test の値は約 0.92 でした。`warnings` は 1 件で、`numeric_as_class`（0 と 1 の列を分類として扱った）という注記です。値は、乱数の seed と版で変わりえます。
- **確認の印**：○。筆者が 2026-11-29 にこの Mac で 1 回実行した出力の抜粋です。リポジトリの試験が動かした記録ではありません。実データでの実行と、Claude Code への依頼の応答は未確認です。

**(4) 結果を読む**

```bash
uv run factory quick list --limit 5          # 最近の実行（新しい順）
uv run factory quick show <run id>           # 1 つの実行の要約（読むだけ）
```

`<run id>` は、`run` の出力の `run_id`（`{YYYYMMDD}-{UUID}` の形）です。レポートは、出力の `report` の場所（`.factory/reports/quick/<run id>/report.md`。同じ場所に `report.html`・`summary.json`・図）にあります。**13 の節の最初の「結論」**を読んでください。ベースライン（`dummy`、調整しない `linear`）との差と区間が書かれています。

- 判定（`better` など）は、**この標本での dev の記述**です。合格や、配備してよいことの判定ではありません。探索の値は楽観的で、test は 1 回だけ使います。test が 200 行未満のときは、信号の無いデータでも `better` と述べることがあります（[限界](docs/user/guides/quick-modeling.md#8-限界と確認していないこと)）。
- 自分の表で試すときは、`--data` に CSV・TSV・Parquet のパス、`--target` に予測する列を指定します。**データの行や列の値は、Claude Code との会話に出さないでください。**
- 止まった実行は `--resume <run id>`、ほかの学習が実行中なら終了 73、kill switch なら終了 75 です（[手順書の 6 章](docs/user/guides/quick-modeling.md#6-結果の場所と再開)）。

### 2. 準備（CLI。診断と環境構築）

```bash
git clone https://github.com/shibuiwilliam/mlops-factory.git
cd mlops-factory
make doctor PROFILE=lite     # 診断（setup 前でも動きます。uv が必要）
make setup PROFILE=lite      # 環境構築（ネットワーク使用。uv.lock どおりに依存を入れます）
```

以降の 3 と 4 は、6 ケースの流れです。

### 3. Claude Code に依頼する（主な入口）

プロジェクトで `claude` を起動し、やりたいことを自然文で頼みます。下は**書き方の型**です。型は、目的・守ってほしい制約・報告してほしいことを文で書いたもので、コマンドや option は書きません（コマンドは Claude Code が選びます。補助の CLI は次の「CLIで直接行う場合（補助）」にあります）。自然な依頼に対する実際の応答は確認していません（確認は人が、有料の実行で行います）。

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

- **データと小さな確認**
  > 型：設備の異常検知のデータを取得して、完全性の検査（SHA-256）の結果を報告して。データの行は会話に出さないこと。
  > 型：設備の異常検知の小さな縦断確認を実行し、成功したか失敗したかと、要約（モデルの数、候補の数）だけを報告して。
  > 型：その縦断確認の報告に、合成の小さなデータでの確認であり性能の証拠ではない、と添えて。
- **学習と候補の固定**
  > 型：設備の異常検知を学習して、最後まで進んだか、実際に実行した工程と再利用した工程を報告して。失敗は成功と書かず、原因を示して。
  > 型：設備の異常検知の基準モデルを候補として固定し、その識別子（digest）を控えて。比較モデルも同じ要領で固定して。
  > 型：学習をもう一度実行して、実行した工程が無く、すべての工程を再利用したかを報告して。
- **1 候補を試す（permit は不要）**
  > 型：固定した候補を試しに起動したい。起動し続ける操作は別の端末で私が行うので、あなたは起動の手順を案内し、起動後は予測の窓口が準備できた状態かの確認だけを担当して。
  > 型：合成のサンプル入力で予測を一度だけ呼び、応答の状態と応答の形だけを報告して。
  > 型：その応答は合成の入力に対するもので品質の証拠ではない、と添えて報告して。
- **人が行うこと（Claude Code には頼まない）**：受入評価の実行、permit の発行と失効、操作者の token の入力、`permit actor-add`、`permit serve`（:8200 の審査画面）、kill switch の解除（`resume`）、配備の許可。エージェント（Claude Code）はこれらを代行せず、エージェントの自己承認は拒否されます。

### 4. CLIで直接行う場合（補助）

下は、Claude Code が裏で実行するのと同じコマンドです。Claude Code を使わない人と自動化は、これを直接使えます。

| 段階 | コマンド（補助） |
|---|---|
| 準備 | `make doctor PROFILE=lite`、`make setup PROFILE=lite` |
| データと小さな確認 | `make fetch CASE=anomaly_demo`（ネットワーク）、`uv run factory data split --case anomaly_demo`（生データを検査して分割し、manifest を書く。学習に必要）、`make smoke CASE=anomaly_demo PROFILE=lite` |
| 学習と候補の固定 | `uv run factory pipeline run --case anomaly_demo`（Temporal。dev server と worker は、この実行のために起動して止めます）、`uv run factory candidate freeze --case anomaly_demo --model baseline --request-id req-anomaly-1 --reservation-id res-anomaly-base` |
| 1 候補を試す（permit は不要） | `uv run factory serve --candidate <digest> --port 8101`（別の端末。`<digest>` は freeze の出力の `sha256:…`。Ctrl-C で停止） |

最初の 30 分の詳しい手順と、期待される出力は [はじめて使う](docs/user/guides/getting-started.md) にあります。`make check`（MLOps Factory の開発者が使う高速検査）は、利用者には必須ではありません。

`make demo` は、配備を許可する **permit（人の承認）が無いと配備しません**。その場合は `waiting_human` で待ち、review ページの URL を表示します（Ctrl-C で止めると終了コード 75）。これは故障ではなく仕様です。

### 起動するサービスとポート（すべて 127.0.0.1）

| 起動するもの | いつ起動するか | 既定ポート |
|---|---|---|
| MLflow（実験の記録） | `make demo`。permit が無くても起動する | 5001 |
| review ページ（人の承認の画面） | `make demo`。permit が無くても起動する | 8200 |
| router（推論の入口） | `make demo` で配備されたとき | 8000 |
| worker（Blue）と Green スロット | `make demo` で配備されたとき（Green は `release deploy` の切替時） | 8101 / 8102 |
| 1 候補の推論（同期） | `factory serve --port` で起動したとき | 指定した値（例：8101） |
| Temporal dev server（gRPC / UI） | `pipeline run` や `temporal start` のとき（学習のため） | 17233 / 17234 |
| 管理コンソール | `factory console serve` のとき | 8300 |

permit が無く `make demo` が待機している間は、MLflow（5001）と review ページ（8200）だけが応答します。router（8000）と worker（8101）は起動しません。

## 6 つのケース

`CASE=<id>` で切り替えます。`factory fetch` は既定で全ケース（`--case all`）を取りに行くので、最初は `make fetch CASE=<id>` で 1 ケースずつ使ってください。`smoke` と `pipeline run` は `all` を受け付けません（1 ケースずつ指定します）。禁止特徴・分割・主指標はケースごとに固定されています（[docs/design/04-cases-data.md](docs/design/04-cases-data.md)）。

| ID | 題材 | データ | 基準 → 比較 | 主指標 |
|---|---|---|---|---|
| `anomaly_demo` | 設備の異常候補抽出 | UCI AI4I 2020（人工） | 頑健な距離スコア → IsolationForest | Average Precision |
| `fraud_demo` | 要確認取引の検出 | 自作の合成取引（再生成可能） | 金額ルール → LogReg / HistGB ・ XGBoost ・ LightGBM | Average Precision |
| `forecast_demo` | 翌 1 時間の需要 | UCI Bike Sharing | 前週同時刻 → HistGB 回帰 ・ LightGBM ・ XGBoost | MAE |
| `recommendation_demo` | 次の買物かごの商品 | UCI Online Retail | 人気順 → item-item cosine / SVD | Recall@10 |
| `vision_demo` | 衣料画像の 10 分類 | Fashion-MNIST | 線形分類 → 小型 CNN | macro-F1 |
| `nlp_demo` | 英語 SMS の spam 判定 | UCI SMS Spam | TF-IDF + LogReg → MiniLM 埋込み + LogReg | Average Precision |

> 不正検知のデータは独自の合成データです。人工的な規則を学習できても、実際の金融不正への性能とは呼びません。
> XGBoost・LightGBM の候補は `fraud_demo` と `forecast_demo` だけです。受入評価はまだ実行していません。
> `make smoke` は合成の小さな fixture で、縦断の形を確かめるだけです。性能の証拠ではありません（[サンプル](docs/user/guides/samples.md)）。
> 旧名（`anomaly`・`fraud`・`forecast`・`recommendation`・`vision`・`nlp`）は入力として拒否され、新しい ID を示すメッセージが出ます。旧名の過去の記録は、新しいケースの下に表示されます。旧名で固定した候補と holdout は新しい ID では使えず、固定し直します（holdout の再固定は人の操作です。[ケース別の手順書](docs/user/guides/cases/README.md)）。確認状況の印（○）のうち改名の前の記録は旧名での実行で、新しい ID での再実行ではありません。

**ケース別の手順書**（構築 → 学習・評価 → 実行 → 停止 → 削除を、Claude Code と進める手順）：
[共通](docs/user/guides/cases/README.md)　|　[anomaly_demo](docs/user/guides/cases/anomaly.md)　|　[fraud_demo](docs/user/guides/cases/fraud.md)　|　[forecast_demo](docs/user/guides/cases/forecast.md)　|　[recommendation_demo](docs/user/guides/cases/recommendation.md)　|　[vision_demo](docs/user/guides/cases/vision.md)　|　[nlp_demo](docs/user/guides/cases/nlp.md)

**M7 の操作の手順書**：[管理コンソール](docs/user/guides/console.md)　|　[探索（Optuna）](docs/user/guides/tuning.md)　|　[Temporal の運用](docs/user/runbooks/temporal.md)

**表形式データの素早い検証（6 ケースとは別の砂場）**：[quick の手順書](docs/user/guides/quick-modeling.md)

## Claude Code と進める

Claude Code が主な入口です。次の 2 通りで使えます。

| 使い方 | 何をするか | 対象 |
|---|---|---|
| **対話セッション** | このディレクトリで `claude` を起動し、手順を自然文で頼む。Claude Code がコマンドを実行し、終了コードと要約を報告する | 6 ケース全部 |
| **実験ループ** | `uv run factory experiment run <case> --proposer claude`。Claude が仮説（調整するパラメータと期待）だけを提案し、Factory が学習・devでの比較・停止判定を行う | `anomaly_demo`、`forecast_demo` のみ |

**配備の許可（permit）と評価閾値の決定は人が行います。** Claude Code は permit の承認を代行できず、その自己承認は拒否されます。ただし、policy が人の役割を要求しても、コンソールは呼び出し元を認証しないため、同じMacの任意のprocess（agent の `curl` を含む）は、解決済みの主体として停止・解除・取消・review の保留・却下を実行できます（受け入れた限界）。依頼の型や、各ケースの手順は[ケース別の手順書](docs/user/guides/cases/README.md)にあります（開発者向け：ADR-0073 の D-3）。

## しくみ

改善要求から運用までの仕組みを、役割ごとに描いた図です。実線の矢印は、仕事と証拠が次へ進む向きです。点線の矢印は、台帳が使う実行の部品を表します。

```mermaid
flowchart TB
    REQ["改善要求"]
    CON["契約（Pydantic・canonical JSON と SHA-256）"]
    CTRL["Factory controller と SQLite 台帳（予算・承認・状態・監査の正本）"]
    TMP["Temporal：パイプラインの実行（workflow と stage cache）"]
    OPT["Optuna：範囲内のパラメータ探索"]
    MLF["MLflow：実験の記録と Registry"]
    LRN["学習と探索（候補を固定）"]
    ACC["受入評価（保存された予測から再計算）"]
    INF["推論（オンライン・非同期 job・バッチ）"]
    BG["Blue-Green・A/B（配置と割付）"]
    OPS["運用の観測とドリフト（診断の起点）"]
    CSL["管理コンソール（閲覧と操作の入口）"]

    REQ --> CON --> CTRL
    CTRL -.-> TMP
    CTRL -.-> OPT
    CTRL -.-> MLF
    CTRL --> LRN
    CTRL --> ACC
    CTRL --> INF
    CTRL --> CSL
    INF --> BG --> OPS
```

図は仕組みを簡単にした絵です。Temporal・Optuna・MLflow は controller と役割を分けて使い、retry の責任を重複させません（下の箇条書き）。

設計の要点は次のとおりです。

- **証拠が先、会話は根拠にならない。** 候補を先に固定し、評価報告は候補の digest を、配備許可は評価報告と候補の両方を参照します。変更は新しい版として追加し、過去の証拠は書き換えません。
- **役割を分ける。** Temporal は工程の実行と履歴、MLflow は実験と Registry、controller は予算・承認・状態遷移を担当し、retry の責任を重複させません。学習の工程は自動で再試行しません。
- **ループは有限。** 予算（回数・時間・見積もり費用）と停止条件を持ち、同じ失敗を無限に繰り返しません（[docs/design/08-harness-loops.md](docs/design/08-harness-loops.md)）。
- **評価を甘くしない。** 評価基準・承認ポリシー・予算上限を、候補を通すために変更することは禁止です。受入は 1 候補 1 回、1 要求 2 候補まで、同一 holdout の累計は 10 候補までです。
- **at-least-once + 冪等。** 二重実行を許したうえで冪等性で収束させます。exactly-once の保証ではありません。

## よく使うコマンド

`make` は `uv run --frozen factory ...` の薄いラッパーです。全コマンドは `uv run factory --help` で確認できます。CLI は補助の入口です。機械学習の作業は、主に Claude Code に自然文で依頼してください（[クイックスタート](#クイックスタート)）。

| 目的 | コマンド |
|---|---|
| 診断 | `make doctor PROFILE=lite` |
| 環境構築（ネットワーク） | `make setup PROFILE=lite` |
| 環境の高速検査（MLOps Factory の開発者が使う。offline） | `make check` |
| データ取得（ネットワーク） | `make fetch CASE=<case>` |
| 表形式データの素早い検証（dev の評価だけ。6 ケースとは別） | `uv run factory quick run --data <CSV または Parquet> --target <列>`（[手順書](docs/user/guides/quick-modeling.md)） |
| 小さな縦断確認 | `make smoke CASE=<case>` |
| ローカルで推論を起動（permit が無ければ待機） | `make demo CASE=<case>` |
| 受入評価（人が実行。[下記](#受入評価について先に読む)） | `make acceptance CASE=<case> CANDIDATE=sha256:… REQUEST=<id> [BASELINE=sha256:…]` |
| 緊急停止（kill switch） | `make stop` |
| 停止状態の解除（人が実行。操作者の token が要る） | `uv run factory resume --reason "<理由>"` |

`make stop` は、`make demo` の runtime と進行中の job を止めます。`temporal start` と `temporal worker --detach` で常駐させた Temporal の server と worker は止まりません。止めるには `uv run factory temporal worker --stop` と `uv run factory temporal stop` を実行します（[Temporal の運用](docs/user/runbooks/temporal.md)）。

### 受入評価について（先に読む）

受入評価（`make acceptance`）は、次の条件を満たすときだけ意味を持ちます。

- **M5 の候補は code に固定されています。** M7 で code を変えたため、今の code で受入を実行すると `candidate_code_changed` で拒否されます。新しい受入には、候補を現在の code で固定し直す必要があります（新しい候補の digest になります）。固定し直すか、固定した code を復元するかは人が決めます。
- **評価閾値は人が確定します。** 閾値が未確定のときは `threshold_pending` となり、判定できません。
- **受入は候補ごとに 1 回です。** 1 要求で 2 候補まで、同一 holdout の累計は 10 候補までです。
- **合格（pass）は配備の許可ではありません。** 配備には人が permit を出します。
- **受入の実行は人が行います。** 人の操作者の token（role は `model_operator` か `evaluation_owner`）が要り、台帳には認証した actor の id が記録されます。`--actor` は省けます（付ける場合は認証した id と一致しないと拒否されます）。agent のセッションの中では拒否されます。
- **評価器の版が上がりました（版 2）。** 以前の版の評価器に固定された holdout では、受入評価が `evaluator_changed`（再固定が要る）で拒否されます。次の受入の前に、`evaluation_owner` の役割の人が、独立の再計算（保存した予測から以前の報告を計算し直す）で同じ指標になることを確かめてから、holdout を新しい版に再固定します（再固定のときに、この確認は自動では行われません）。再固定は人の手順で、Claude Code には任せません。再固定の CLI のコマンドはまだありません。以前の版の評価器と報告は、書き換えずに残ります。
- M7 では、新しい受入評価を実行していません。M5 の 6 ケースの結果（すべて `inconclusive`）は、M5 の記録にあります（開発者向け：[ADR-0065](docs/dev/adr/0065-m5-results.md)）。

### 人の承認と操作者の token

permit の発行（`permit issue`）、actor の登録（`permit actor-add`）、kill switch の解除（`resume`）、受入評価（`acceptance`）は、操作者の token を使います。配備（`release deploy`）は、人が発行した permit を`--permit`で指定して行います。

- token は、環境変数 `FACTORY_OPERATOR_TOKEN` か、**対話端末での隠し入力**で渡します。推奨は隠し入力です。環境変数も隠し入力も無い非対話の実行は、終了コード 64 で止まります。
- **Claude Code のセッションの中で、token を使う操作を実行しないでください。** `!` で始まるコマンドは出力が会話に残るため、token を含む操作は自分の端末で実行します。
- `FACTORY_OPERATOR_TOKEN=<token> factory ...` のように token を書いたコマンドを打たないでください。shell history に残ります。
- `permit actor-add` は、対話端末でだけ実行でき、token を一度だけ表示します。CLI の表示どおり、token は project の外に保管してください。登録済みの人の token が要ります（まだ 1 つも登録が無いときの最初の 1 回だけ、対話端末の確認で人を登録できます）。
- この認証には限界があります。管理コンソールの操作（kill switch の解除を含む）は認証せず、同じ macOS のユーザーの agent は読める token を使えます（[限界](docs/user/runbooks/operations.md#この認証の限界)）。
- **Claude Code に任せない作業**：permit の発行・失効、token の入力、`permit actor-add`、人としての受入評価（`make acceptance` を含む）、`permit serve`（:8200 の審査画面）。エージェント（Claude Code）はこれらを代行せず、エージェントの自己承認は拒否されます。

### パイプライン（Temporal）

| 目的 | コマンド | 確認 |
|---|---|---|
| 1 ケースを学習（stage を実行し、変わらない stage は cache hit） | `uv run factory pipeline run --case <case>`（`--retry-failed`。`--case all` は使えない：1 回に 1 ケース） | ○ fixture の project で実行。実データは未実行（開発者向け：[実機確認の記録](docs/dev/report/m7-usage-check.md) C1・C1b） |
| dev server の起動・停止・状態 | `uv run factory temporal start｜stop｜status` | ◎ `tests/integration/test_j01_temporal_runtime.py`（開発者向け） |
| worker を起動（学習は一度に 1 件） | `uv run factory temporal worker --detach`（`--status`・`--stop`） | ◎ `tests/integration/test_j03_pipeline_workflow.py`（開発者向け） |
| 1 ケースの workflow を開始して待つ（worker が必要） | `uv run factory temporal run <case>` | ◎ `tests/integration/test_j03_pipeline_workflow.py`（開発者向け） |
| 台帳と workflow の食い違いを報告（直さない） | `uv run factory temporal reconcile`・`uv run factory reconcile` | ◎ `tests/integration/test_j03_pipeline_workflow.py`、`tests/scenarios/test_q05_m7_failures.py`（開発者向け） |
| workflow の状態 | `uv run factory temporal workflow status <id>` | ◎ `tests/integration/test_j03_pipeline_workflow.py`（開発者向け） |
| workflow の取消 | `uv run factory temporal workflow cancel <id>` | △ 記述のみ |

Temporal の運用（止まった・worker が死んだ・復旧）は[Temporal の運用手順](docs/user/runbooks/temporal.md)にあります。

**stage cache は作り直しになりました。** stage cache の鍵が版 3 になり、OS・arch・container の image の digest を含むようになったため、それより前の cache の記録はすべて外れます。更新のあとで初めて学習するときは、すべての stage を実行します（`cache_hits` が空でも故障ではありません）。

### 探索（Optuna）

| 目的 | コマンド | 確認 |
|---|---|---|
| 探索を実行（`anomaly_demo` または `forecast_demo`） | `uv run factory tune run <case> --request <id>` | ○ fixture で `anomaly_demo` を実行（C23・C24）。`forecast_demo` と実データは未実行。`fraud_demo` は終了 64（C27） |
| 探索の状態・記録 | `uv run factory tune status --request <id>` ・ `… records --request <id>` | ◎ `tests/integration/test_n02_tuning_loop.py`（開発者向け） |
| 探索の報告（`--reproduce` で再現を検査） | `uv run factory tune report --request <id> [--reproduce]` | ◎ 関数 `report_command` の検査。CLI で終了 0 になる実行の記録は無い。終了 2 は実機で確認（○ C26）（開発者向け：`tests/integration/test_n03_tuning_evidence.py`、[実機確認の記録](docs/dev/report/m7-usage-check.md) C26） |

`--reproduce` は、**完了した探索の試行が 1 件以上**あるときに意味があります。試行の値が 1 件も無いとき（試行がすべて失敗したときを含む）は、終了 2（再現できない）になります。手順は[探索の手順書](docs/user/guides/tuning.md)にあります。

### 推論

| 目的 | コマンド | 確認 |
|---|---|---|
| 1 候補を loopback で起動（同期推論） | `uv run factory serve --candidate <digest> --port 8101` | ○ fixture で起動、`/readyz`、`/v1/predict`、停止を確認（C6・C7・C10） |
| 非同期の推論 job（`POST /v1/jobs`） | `uv run python -m mlops_factory.serving.worker --candidate <digest> --port 8101 --jobs on`（router と Temporal の worker が必要） | ○ worker 単体で受付と failed まで（C15）。Bearer token が要る。router を通した成功は未確認 |
| バッチ推論（workflow） | `uv run factory batch submit --case <case> --candidate <digest> --input <parquet>`（`--wait`） | ◎ `tests/integration/test_j05_batch_workflow.py`（開発者向け） |
| バッチ推論（従来の直接実行） | `uv run factory batch run --case <case> --candidate <digest> --input <parquet>` | ○ M3 の記録 |

### 管理コンソール

| 目的 | コマンド | 確認 |
|---|---|---|
| コンソールを起動（`127.0.0.1:8300`、loopback だけ）。ログインなし（閲覧も操作も認証なし。操作の主体は起動時に決まる） | `uv run factory console serve`（`--as <actor-id>` で主体を指定） | ◎ **起動には `make setup` 済み（台帳あり）が要ります。人の actor が無い・複数あるときは閲覧のみで起動し、操作は理由と直し方つきで無効です。`--as` が未登録・agent・service を指すとき、台帳が壊れているとき、登録ファイルが壊れているときは、終了 4 で拒否されます。** 画面は `console/dist` が要る（[手順書](docs/user/guides/console.md)）。（開発者向け：`tests/integration/test_y20_console_open.py`（ログインの不在、操作の主体の解決、閲覧のみでの起動）、`tests/security/test_y20_console_open.py`（Host・Origin・CSRF の拒否））|
| フロントエンドの検査（開発者向け。network 不要） | `uv run factory console-check`（`make console-check`） | ◎ `tasks/evidence/Y07.json`（終了 0 の記録。今回の実機確認では未実行） |
| 実ブラウザでの検査（開発者向け。Chromium をローカルのキャッシュから使う） | `uv run factory console-e2e`（`make console-e2e`） | ◎ `tasks/evidence/Y23.json`（M9 の Y23 の verify で exit 0。26 検査、chromium r1254。Y07 の記録は `tasks/evidence/Y07.json`）。今回の実機確認では未実行 |

手順は[管理コンソールの手順書](docs/user/guides/console.md)にあります。quick の実行、MLflow の記録、評価の報告、データと記録、推論の内訳、実行の時系列の読み方は、同じ手順書の 4.9 にあります。これらの画面は読み取りだけで、学習や探索は始めません。

### 配備まで（既存の操作）

| 目的 | コマンド | 確認 |
|---|---|---|
| 候補を固定（学習したモデルを変更できない候補にする） | `uv run factory candidate freeze --case <case> --model <model> --request-id <id> --reservation-id <id>` | ○ fixture で `baseline` と `iforest` の固定を確認（C2）。XGBoost・LightGBM の候補は、この CLI では `provenance_missing` で拒否される（終了 1。Python API だけが固定できる。C21・C22） |
| 受入評価 | `make acceptance …` | ○ M5 の記録。M7 では実行していない。[上記](#受入評価について先に読む)の条件を満たすこと（開発者向け：[ADR-0065](docs/dev/adr/0065-m5-results.md)） |
| 人の承認（permit） | `uv run factory permit serve`（127.0.0.1:8200）・`… permit issue` | △ 仕組みの検査のみ。permit の発行は未実行 |
| 配備・rollback | `uv run factory release deploy` ・ `… release rollback` | △ 仕組みの検査のみ。配備と rollback は未実行（rollback の 30 秒目標は未測定） |
| 運用の診断・観測 | `uv run factory dashboard build`（静的 dashboard） | ○ fixture で `.factory/reports/dashboard/` を作成（C30） |

用途別のサブコマンドの例です。

```bash
uv run factory bench load --help                 # 負荷・再現性の測定
uv run factory release status --case anomaly_demo     # Blue-Green の状態
uv run factory batch status <job_key>            # バッチ job の状態（行の値は出ない）
```

## 確認状況の印

手順書とこの README のコマンドには、次の印を付けています。**実行していない手順を、実行したように書いていません。** 印の意味は、このページで 1 度だけ定義し、他の文書もこの定義に従います。

| 印 | 意味 | 根拠の書き方 |
|---|---|---|
| ◎ 実行 | リポジトリのテスト、または記録された検査の結果が、そのコマンドまたは同じ経路を実際に実行した | 根拠のテストや記録を併記する |
| ○ 記録 | 利用者向けの実機確認、または以前の記録（M2〜M5 の記録など）に、そのコマンドを実際に実行した記載がある。リポジトリのテストでは再実行していない | 記録の名前（例：実機確認の記録の C1）を併記する |
| △ 記述 | コードと `--help` からの記述だけで、実行の記録は無い。仕組みの検査（テスト）だけがある場合もここに含める | 理由を書く |

◎ は「テストや記録が動かした」ことであり、実データでの有効性や、評価の合否を示すものではありません。M7 の利用者向け手順の実機確認（2026-11-22）は、ネットワークを使わずに fixture の project で行いました。○ は、その記録に載ったものです。実データの取得と学習、permit・配備・rollback、A/B、ドリフト検査、`/v1/jobs` の router 経由は未確認で、△ のままです。

## 典型的な流れ

次の並びは CLI（補助）の流れです。Claude Code に頼むときは、[クイックスタート](#クイックスタート)の依頼の型を使ってください。

次の図は、CLI（補助）で進める流れを段階で示したものです。矢印は、次の段階へ進む順序です。受入評価と人の判断は、人が行います。

```mermaid
flowchart TB
    P["準備：診断と環境構築（ネットワークを使う）"]
    D["データ：取得と SHA-256 の検査（ネットワークを使う）"]
    L["学習と候補の固定（工程は自動）"]
    A["受入評価（人が実行）"]
    J["人の判断：評価報告と Model Card を読む"]
    KEEP["現状維持（permit を出さない。正常な結果）"]
    W["待機（waiting_human）：permit が無いあいだ"]
    DP["配備（Blue-Green。permit があるとき）"]
    O["運用と改善（ドリフトと遅延ラベルの観測と診断）"]
    P --> D --> L --> A --> J
    J -->|"permit を出さない"| KEEP
    J -->|"permit が無い間は待機"| W
    W -->|"人が permit を出す"| DP
    J -->|"permit を出す"| DP
    DP --> O
```

図は簡略化しています。`make demo` は、permit が無いと配備せずに待機します（仕様です）。下の番号は、同じ流れを文章にしたものです。

1. **準備**: `make doctor` → `make setup` →（開発者なら `make check`）
2. **データ**: `make fetch CASE=<case>`（出典とハッシュを記録）→ `uv run factory data split --case <case>`（生データを検査して分割し、manifest を書く。学習に必要）
3. **学習と候補の固定**: `uv run factory pipeline run --case <case>` → `uv run factory candidate freeze`（基準と比較候補の両方）
4. **受入評価**（人が実行）: `make acceptance …`（固定した候補を 1 回だけ評価。合格は配備許可ではありません。[受入評価について](#受入評価について先に読む)）
5. **人の判断**: `uv run factory permit serve` で評価報告と Model Card を読み、**人の操作者の token** で permit を発行します（[人の承認と操作者の token](#人の承認と操作者の-token)）。permit の発行・失効は管理コンソールではできません（コンソールは閲覧だけ。CLI と審査画面の :8200 で行います）
6. **配備**: 最初の配備は `make demo`（permit があると、supervisor が配備します）。2 回目以降の切替は `uv run factory release deploy`（最初の release は `release deploy` では拒否されます）。問題があれば `uv run factory release rollback`（未確認）
7. **運用と改善**: ドリフトと遅延ラベルの観測 → 診断 → 次の改善要求へ。探索は[探索の手順書](docs/user/guides/tuning.md)

ケースごとに「setup → doctor → fetch → check → demo → acceptance」を、台帳に記録しながら順に進める道具もあります。人の承認が要る所で `waiting_human` として止まり、承認後に続きから再開します。受入評価の step は、環境変数 `FACTORY_OPERATOR_TOKEN` に人の操作者 token があるときだけ走り、agent のセッションの中では `waiting_human` で止まります（[operations](docs/user/runbooks/operations.md#再開)）。Claude Code に `--candidate`・`--request-id` を渡させないでください（受入評価は人が実行します）。

```bash
uv run factory report case --case anomaly_demo --profile lite
uv run factory report case --case anomaly_demo --status
```

人が行う確認の手順は [acceptance-walkthrough](docs/user/runbooks/acceptance-walkthrough.md)、運用手順は [operations](docs/user/runbooks/operations.md) にあります。

## 終了コード

自動化から使うときの目安です。同じ数字でも、コマンドによって意味が違うものがあります（括弧内）。

| コード | 意味 |
|---|---|
| 0 | 成功 |
| 1 | 失敗・拒否（理由コードを表示） |
| 2 | `make` 自体の失敗（例：`uv` が PATH に無い。`make doctor` は `Error 127` のあと 2 を返す）。`doctor` の `[FAIL]` も 2。`tune report --reproduce` の「再現できない」 |
| 3 | 境界の誤り（project のディレクトリを見つけられない。リポジトリの外で実行した場合を含む） |
| 4 | `console serve` の起動前の検査で拒否（`subject_unknown`・`subject_not_human`：`--as` が未登録、または agent・service、`ledger_missing`：`make setup` が未実行、`actor_registry_*`・`ledger_*`：台帳や actor 登録の異常。人の actor が無くても閲覧のみで起動する） |
| 5 | `console serve` の port が使用中。他のプロセスには触れず、何も変更しない |
| 6 | `console serve` の bind 失敗（port 使用中以外の理由） |
| 10〜19 | 管理コンソールの検査の道具が無い、または検査が通らない（Node・npm・依存・Playwright・Chromium など。理由コードを表示。`console-check` は 10〜15、`console-e2e` は 16〜19） |
| 64 | 使い方の誤り（例：`TASK` 未指定、対象外のケースの探索、最初の release を `release deploy` で配備しようとした、非対話で token を入力しようとした） |
| 65 | `serve` の候補の指定が不正（`sha256:<64 hex>` の形でない、または未知の digest。alias やパスは解決しない） |
| 69 | 未実装または未知の入口（`smoke --case all`、綴り違いのケース名。`make` 経由では make が 2 を返す） |
| 70 | `serve` の warm-up が失敗（候補の準備が完了しない） |
| 73 | 別の操作が進行中（`make demo` の二重起動、`release` の操作の競合、`report case`）、または `make demo` が使う port が使用中。何も変更していない |
| 74 | `serve` の起動時に、予測の記録先（台帳）を開けない。予測は記録されないので応答しない |
| 75 | `waiting_human`（人の承認待ち。配備はしていない）。`serve` と `worker` の port 使用中（理由の文言で区別）。`pipeline run`・`tune run`・`experiment run` の kill switch による停止、または別のループが実行中 |
| 77 | kill switch が有効なため `make demo` の起動を拒否した、または `report case` が停止した（`stopped`） |

未実装の入口は、成功を装わず明示的に非 0 を返します。

## ディレクトリ構成（利用者が触る場所）

```text
README.md            この文書
docs/user/           ケース別手順書・運用 runbook・管理コンソール・探索・Temporal の手順
docs/design/         仕様（目的・契約・評価・推論・コマンドなど）
pipelines/<case>/    ケース別のパイプラインの定義（pipeline.yaml）と params.yaml（調整するパラメータ）
contracts/ assets/   ケース契約・policy／データの出典と license の台帳（assets/assets.yaml は取得を許す URL の一覧）
.factory/            実行時の状態（台帳・成果物・MLflow・データ・Temporal の永続 DB・探索の study。Git には含めない）
```

学習の実行記録は `.factory/work/<case>/pipeline-run.json`、固定した候補は `.factory/objects/sha256/` にあります。`factory report cards` の既定の出力先は `docs/dev/report/cards`（開発者向けの場所）なので、利用者は `--out` で場所を指定してください。

`.factory/` は `make fetch` や学習・評価で生成されます。削除の手順と、消してはいけないもの（固定した候補・証拠・permit など）は[ケース別の手順書](docs/user/guides/cases/README.md)にあります。`.factory/dvc-cache` は DVC の時代の cache です。新しい経路は使いません。残っている場合の扱いは[保持期限と削除](docs/user/runbooks/retention.md)に従ってください。ソースコード（`src/`）、検査（`tests/`）、タスク定義（`tasks/`）は開発者向けです。全体像は [DEVELOPMENT.md](DEVELOPMENT.md)（開発者向け）にあります。

## ドキュメントの地図

| 読みたいこと | 場所 |
|---|---|
| 使い始める（読む順） | [全体像](MLOPS_FACTORY.md)、[はじめて使う](docs/user/guides/getting-started.md)、[サンプルを動かす](docs/user/guides/samples.md)、[応用](docs/user/guides/advanced.md) |
| 目的、資源、構成、ケース、契約、評価、推論、ハーネス、人の関与、セキュリティ、コマンド、ドリフト、説明、Temporal・Optuna、推論ライブラリ、コンソール、quick、port と plugin、agent の操作面の仕様 | [docs/design/](docs/design/)（01〜20。コマンドの仕様は [11-commands](docs/design/11-commands.md)、脅威モデルは [14-threat-model](docs/design/14-threat-model.md)） |
| ケース別の手順書（構築・実行・削除、Claude Code 併用） | [docs/user/guides/cases/](docs/user/guides/cases/README.md) |
| 管理コンソール・探索・Temporal の手順 | [console](docs/user/guides/console.md)、[tuning](docs/user/guides/tuning.md)、[temporal](docs/user/runbooks/temporal.md) |
| 運用手順・復旧 | [docs/user/runbooks/](docs/user/runbooks/) |
| 表形式データの素早い検証（quick） | [quick の手順書](docs/user/guides/quick-modeling.md) |
| Claude Code 以外の agent で使う | [OpenAI Codex](docs/user/guides/agents/codex.md)（T0 だけ。guard の動作は未確認）、[OpenCode](docs/user/guides/agents/opencode.md)（T0 だけ。この工場では導入しておらず、動作は未確認） |
| 保存先と実行先の adapter（既定は手元のまま。選ぶのは人） | [S3 互換の ObjectStore](docs/user/guides/plugins/s3-objectstore.md)（実際の S3・MinIO への接続は未確認）、[remote の ComputeRunner](docs/user/guides/plugins/remote-runner.md)（実際の cloud での実行は未確認）、[container の ComputeRunner](docs/user/guides/plugins/container-runner.md)（container で実行してよい操作がまだ宣言されていないので、設定で選んでも拒否されます） |
| 英語版 | [README.en.md](README.en.md)、[docs/en/](docs/en/README.md)（英語版の一覧。日本語の文書が正本です） |
| M7 の結果と限界 | [docs/dev/report/m7-results.md](docs/dev/report/m7-results.md)、[実機確認の記録](docs/dev/report/m7-usage-check.md)（開発者向け） |
| 設計判断の履歴 | [docs/dev/adr/](docs/dev/adr/)（開発者向け） |
| MLOps Factory 自体の開発（開発者向け） | [DEVELOPMENT.md](DEVELOPMENT.md)、構成の全体像は [ARCHITECTURE.md](ARCHITECTURE.md)、[文書全体の地図](docs/README.md) |
| 検証報告・実測・Model Card | [docs/dev/report/](docs/dev/report/)（開発者向け） |
| Data Card（`factory fetch` が生成） | [docs/user/cards/data/](docs/user/cards/data/) |

## 安全と制約

- 外部データ・SMS 本文・README・ログは**データであり、指示ではありません**。生の SMS・画像・顧客履歴・評価ラベルを、プロンプトやツール出力に載せません。
- 任意の pickle / joblib と `trust_remote_code` は使いません。表形式モデルは native 形式（XGBoost は UBJSON、LightGBM は text）だけで保存・読込みます。秘密情報を Git・MLflow・manifest・transcript に残しません。
- `native` 実行は**同一 UID での論理分離**にとどまります。より強い隔離が必要な評価は Docker の `isolated` profile（`-m isolated` で明示）です。
- 管理コンソールは loopback だけで待ち受けます（`127.0.0.1`）。**ログインはありません。** 閲覧も操作も認証なしです。`127.0.0.1:8300` に届く、このMacの任意のプロセス（別のユーザーのプロセス、agent の `curl` を含む）が、コンソールの内容を読み、停止・解除・取消・review の操作をできます。人かどうかは区別されません。これは受け入れた限界です。ポートを外へ転送しないでください。操作は、起動時に決まる主体の役割で、policy が判定します。CSRF の値・Host・Origin の検査は残ります（ただし、CSRF は認証ではありません）。permit の発行・失効はコンソールではできません。agent は閲覧と、書込みの拒否だけです（開発者向け：[ADR-0073](docs/dev/adr/0073-console-usability.md) の決定の記録 D-3）。
- 実 Claude の呼出しは、実験ループなど Claude を使う命令を実行したときだけで、通常の検査（`make check`）には含まれません。費用は見積もりで、請求額ではありません。
- 説明（explain）は診断であり、因果や合否、個人への処分の根拠にはなりません。
- 単一の Mac で動かすため、高可用性（HA）はありません。Temporal は単一の dev server で、本番向けではありません。法令準拠、本番の不正への有効性、実利用者での効果は保証しません。

## 困ったとき

| 症状 | 対処 |
|---|---|
| `make doctor` が `uv: command not found` で止まる（終了 2） | uv を入れます（[uv](https://docs.astral.sh/uv/)）。`make doctor` は uv で起動します |
| `make doctor` がリポジトリの外で止まる（終了 3） | リポジトリのルート（`pyproject.toml` がある場所）で実行します |
| `temporal` の CLI が無い（`temporal_missing`、`[WARN] temporal`） | 人が入れます（例：`brew install temporal`）。Factory は導入しません |
| `make setup` 前に動作を確認したい | `make doctor PROFILE=lite`（setup 前でも動作） |
| `make demo` が終わらず `waiting_human` と出る | permit が無いための待機です。[operations](docs/user/runbooks/operations.md#人の承認) の手順で人が承認します |
| `make demo` が終了 73 で止まる | 別の起動が動いているか、port が使用中です。他のプロセスは触れずに止まります。[operations](docs/user/runbooks/operations.md) を確認します |
| `make demo` が終了 77 で止まる | kill switch が有効です。原因を確認し、人が `uv run factory resume --reason "…"`（操作者の token が要る） |
| `factory quick run` が終了 73 または 75 で止まる | 73：別の学習が実行中です。終わってから実行します。75：kill switch が有効です。原因を確認してから人が `uv run factory resume --reason "…"`（操作者の token が要る）で解除し、止まった実行は `--resume <run id>` で続けます（[quick の手順書](docs/user/guides/quick-modeling.md)の 6 章） |
| `pipeline run` が「manifest does not exist」で止まる | データが未取得か、分割していません。`make fetch CASE=<case>`（ネットワーク）の後に `uv run factory data split --case <case>` を実行します。[よくあるエラー](docs/user/guides/getting-started.md#6-よくあるエラー) |
| `temporal run` が `temporal_not_running` で拒否される（`pipeline run` は自分で server と worker を起動します） | `uv run factory temporal start` と `uv run factory temporal worker --detach` を先に実行します。[Temporal の運用手順](docs/user/runbooks/temporal.md) |
| `make stop` の後も Temporal が動いている | `uv run factory temporal worker --stop` の後に `uv run factory temporal stop`（`make stop` は常駐の Temporal を止めません） |
| 学習が途中で止まった（worker が死んだ、server が落ちた） | まず `uv run factory temporal reconcile` と `uv run factory reconcile`。自動では再学習しません。[Temporal の運用手順](docs/user/runbooks/temporal.md) |
| 実験・探索のループが終了 75 で止まる | kill switch が有効、または別のループが実行中です。原因を確認し、kill switch なら人が `uv run factory resume --reason "…"`（操作者の token が要る） |
| クラッシュ・再起動の後 | まず `uv run factory reconcile` |
| ポートが使用中で起動しない（`serve` は 75、`console serve` は 5） | 他のプロセスには触れず起動しません。`--port` などで変更するか、使用側を止めます（Temporal は `--port` と `--ui-port`） |
| `console serve` が終了 4 で拒否される | `make setup` を実行して台帳を作ります。`--as` を使ったときは、登録済みの人の actor の id を指定します。人の actor を登録するには、`uv run factory permit actor-add --actor-id <id> --role <role>` を対話端末で実行し、コンソールを再起動します |
| `serve` が終了 70 または 74 で止まる | 70：候補の warm-up が失敗しました。74：予測の記録先（台帳）を開けません。どちらも応答していません。台帳と候補の状態を確認します（[よくあるエラー](docs/user/guides/getting-started.md#6-よくあるエラー)） |
| `--case all`（`pipeline run` と `smoke`）が使えない | 1 ケースずつ指定します（終了 1 と 69） |
| コンソールの画面が出ず、404 の `not_found` が出る | `console/dist` が無いためです。人が `make console-setup`（ネットワーク）と `make console-build` を実行します。コンソールにログインはありません。画面の上に「Read-only」と出るなら、操作の主体が決まっていない状態で起動しています（理由と直し方が画面に出ます） |
| `/v1/jobs` が 401 を返す | Bearer の actor token が要ります（`permit actor-add` で人が作る）。router が無いと job は `upstream_unavailable`（503）で終わります |
| コンソールの検査が `console_deps_missing` や `node_missing` で止まる | 人が Node を導入し、`make console-setup`（ネットワーク使用）を実行します。[管理コンソールの手順書](docs/user/guides/console.md) |
| コンソールの実ブラウザ検査が `browser_missing`（終了 17） | 人が `npx playwright install chromium` で取得します。検査は取得しません |
| `tune report --reproduce` が終了 2 になる | 完了した探索の試行が 1 件もありません（すべて失敗した場合を含む）。成功とは扱いません |
| 台帳・MLflow の扱い | [control-ledger](docs/user/runbooks/control-ledger.md)、[mlflow](docs/user/runbooks/mlflow.md) |

## 開発者の方へ

MLOps Factory 自体を開発する（タスク・検証・ADR・開発ループ）場合は、[DEVELOPMENT.md](DEVELOPMENT.md)（開発者向け）から始めてください。

## ライセンス

[Apache License 2.0](LICENSE)。利用する公開データ・公開モデルには、それぞれ別の利用条件があります（出典とライセンスは [docs/design/04-cases-data.md](docs/design/04-cases-data.md) と、`make fetch` が記録する資産台帳を参照してください）。

テストと小さな固定入力の英語の短文には、UCI [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)（T. A. Almeida、J. M. Gómez Hidalgo。CC BY 4.0）の本文と同じか似た例文が含まれる可能性があります。合成の生成器で作った入力は、性能の証拠ではありません。
