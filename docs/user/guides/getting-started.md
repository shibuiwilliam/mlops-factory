# はじめて使う（入門）

MLOps Factory を初めて使う人のための手順です。Mac で、6 ケースのどれか 1 つを「診断 → 構築 → 検査 → 学習 → 候補の固定 → 試す → 停止」まで動かし、各段階で何が出るかを確かめます。

**主な入口は Claude Code です。** プロジェクトのルートで `claude` を起動し、自然文で依頼します（依頼の型は [4 章](#4-最初の-30-分)の冒頭）。この文書の `make` と `uv run factory …` の手順は、**補助の入口**です。Claude Code が裏で実行するのと同じ道具で、Claude Code を使わない人と自動化が直接使うものでもあります。

- **対象**：機械学習の作業（データ、学習、評価、承認、配備）を、記録を残しながら試したい人。Claude Code と進めるのが主な使い方です。
- **対象外**：本番の業務への適用。MLOps Factory 自体を開発する人は [DEVELOPMENT.md](../../../DEVELOPMENT.md)（開発者向け）を読んでください。

次に読むもの：[サンプルを動かす](samples.md)。ケース別の詳しい手順は[ケース別の手順書](cases/README.md)にあります。

各手順の印は次の意味です（◎ 実行、○ 記録、△ 記述）。定義は [README の確認状況の印](../../../README.md#確認状況の印) にあります。○ は、実機確認の記録で実行したもの（fixture の project、ネットワークを使わない設定）。△ は未確認で、理由を書いています（開発者向け：[実機確認の記録](../../dev/report/m7-usage-check.md)）。

## この文書の進め方

手順は 1 から 11 の順に進みます。ネットワークが要るのは、手順 2 と 5 だけです。図の 1 は手順の流れ、図の 2 は、あなた・Claude Code・CLI・台帳の関係です。

```mermaid
flowchart TB
    S1["1 診断（ネットワーク不要）"]
    S2["2 環境の構築（ネットワークが要る）"]
    S3["3 高速検査（開発者が使う。利用者は省略できる）"]
    S4["4 小さな縦断確認（合成の小さな fixture）"]
    S5["5 1 ケースのデータ取得（ネットワークが要る）"]
    S6["6 学習"]
    S7["7 候補の固定"]
    S8["8 候補の検査と由来"]
    S9["9 1 候補を起動（端末を 2 つ使う）"]
    S10["10 予測を送る（端末 B）"]
    S11["11 停止"]
    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9 --> S10 --> S11
```

図 1 は、手順の順序です。ネットワークを使うのは 2 と 5 だけです。手順 3 は、MLOps Factory の開発者が使う検査で、利用者は省略できます。

図 2 は、あなた・Claude Code・CLI・台帳の関係です。受入評価と permit の発行は、あなたの端末で行い、Claude Code には頼みません。

```mermaid
sequenceDiagram
    participant U as あなた
    participant CC as Claude Code（主な入口）
    participant CLI as factory CLI（補助）
    participant LG as 台帳と .factory
    U->>CC: 型の依頼を自然文で出す
    CC->>CLI: 診断・検査・学習・候補の固定を実行
    CLI->>LG: 状態と証拠を記録
    CLI-->>CC: 終了コードと要約
    CC-->>U: 終了コードと要約を報告
    Note over U,LG: あなたの端末で行う（Claude Code には頼まない）
    U->>CLI: 受入評価（人の操作者 token で認証）
    U->>CLI: permit の発行（操作者の token を隠し入力）
    CLI->>LG: permit と監査の記録
```

## 使えるエージェントと段

工場が起動して任せる仕事は段（T0 対話・T1 提案・T2 限定loop・T3 並列）に分かれ、どの段を任せるかは、agentの能力（構造化した答え・使用量の報告・guard・OSの境界など）で決まる。足りなければ、理由を示して拒否する（[設計20](../../../docs/design/20-agent-interfaces.md)）。

| agent | 任せられる段 | 手順書 |
|---|---|---|
| Claude Code | T0〜T3（主な入口。T1の提案は今の提案役が行い、adapterの能力の判定（toolなしの実行）の外にある。T2・T3の判定はOSの境界の中で通る） | この文書 |
| OpenAI Codex | T0だけ（助言。guardの動作は未確認） | [codex.md](../../../docs/user/guides/agents/codex.md) |
| OpenCode | T0だけ（助言。sandboxではない。この工場では導入していない） | [opencode.md](../../../docs/user/guides/agents/opencode.md) |

できないこと：CodexとOpenCodeには、提案（T1）・限定loop（T2）・並列（T3）を任せられない。人が版を決め、guardが働くことを実行で確かめて記録するまで、工場はそれらを足りない能力を理由に拒否する。対話でCodexやOpenCodeを使うときは、`AGENTS.md`が契約で、保護pathへの書込みを止めるものは無い（助言だけ）。

## 0. 先に知っておくこと

- **検証用のシステムです。** 本番の銀行取引、設備制御、医療判断、個人への処分には使いません。
- 扱うデータは公開データか、作った合成データです。ここで「動いた」は、仕組みが最後まで動いたことの確認であり、実業務で効くことの証明ではありません。
- 精度が上がらない、`inconclusive`（判定できない）、現状維持は、いずれも**正常な結果**です。
- **配備の許可（permit）は人が出します。** Claude Code は代行できず、その自己承認は拒否されます。
- permit の発行・失効、`permit actor-add`、kill switch の解除（`factory resume`）、人としての受入評価（`make acceptance` を含む）、`permit serve`（:8200 の審査画面）は、人が行います。Claude Code には頼みません。CLI のこれらの操作は、人の操作者 token で認証します（最初の actor の登録は、対話端末の確認だけです）。
- 生の SMS、画像、顧客の履歴、評価ラベルを、チャットやプロンプトに貼らないでください。
- token は Claude Code のセッションに入力しないでください。操作者の token は、自分の端末の隠し入力で渡します（[README の人の承認と操作者の token](../../../README.md#人の承認と操作者の-token)）。

### 用語

| 用語 | 意味 |
|---|---|
| project root | MLOps Factory のディレクトリ。環境変数 `FACTORY_PROJECT_ROOT`、または `[tool.mlops-factory] root = true` のある `pyproject.toml` で決まる。リポジトリのルートで作業すれば通常は自動で見つかる |
| case | 6 ケースの ID（`anomaly_demo`、`fraud_demo`、`forecast_demo`、`recommendation_demo`、`vision_demo`、`nlp_demo`）。旧名（`anomaly` など）は入力として拒否される（[ケース別の手順書](cases/README.md)） |
| profile | 資源の区分（`lite`、`standard`、`extended`）。迷ったら `lite`。[README の動作環境](../../../README.md#動作環境) |
| candidate | 学習して固定したモデル。`sha256:…` の digest で識別し、固定後は変更できない |
| 受入評価（acceptance） | 固定した候補を、保存された予測から評価器が再計算する評価。合格は配備の許可ではない |
| permit | 人が候補の配備を許可した記録。操作者の token で発行する |
| release | 配備された候補（`make demo` や `release deploy` で配備される） |
| 台帳（ledger） | `.factory/control.sqlite`。予算・承認・状態・監査の正本。`make setup` で作られる |
| kill switch | 実行を止めるための印。`make stop` や `factory stop` で立て、`factory resume --reason "…"` で解除する（人が実行する。操作者 token が要る） |

## 1. 必要なもの

| 項目 | 必要か | 入れ方と確認 |
|---|---|---|
| uv | 必須 | 公式の案内（<https://docs.astral.sh/uv/>）で入れる。`uv --version`。Python 3.12 は uv が用意します |
| git | 推奨 | `git --version` |
| Temporal（`temporal` コマンド） | 学習（`pipeline run`）に必須 | 人が入れる。例：`brew install temporal`。`temporal --version`（確認した版は 1.6.1）。見つからないと `make doctor` が `[WARN] temporal` を出します。Factory は入れません |
| libomp | 任意。XGBoost・LightGBM（fraud_demo と forecast_demo の学習）に必要 | Homebrew で入れる（`brew install libomp`）。`make doctor` の `libomp` の行で確認 |
| Node 22.13 以上・25 未満 | 任意。管理コンソールの build と検査だけに使う | 人が入れる。`node -v`。エラー表示は「^22.13 か ^24」と書きますが、23.x は避けてください |
| Claude Code（`claude`） | 主な入口 | 利用者が入れる。`claude --version`。対話セッションと実験ループに使う。`make doctor` が Claude CLI の有無を `claude_cli` として表示する |

足りないものは、最初の診断（手順 1）で分かります。

## 2. ネットワークが要るところ

| 手順 | ネットワーク | 理由 |
|---|---|---|
| `make setup` | 要る | PyPI から `uv.lock` どおりに依存を入れる |
| `make fetch CASE=<case>` | 要る（fraud_demo は合成データを手元で作るため不要の見込み。未確認） | 公開データや固定モデルを取得し、SHA-256 を検査する |
| `make console-setup`・`npx playwright install chromium` | 要る（管理コンソールを使うときだけ） | npm の依存と、ブラウザ検査用の Chromium |
| 診断・検査・smoke・学習・候補の固定・推論・停止 | 要らない | 記録の実機確認は、ネットワークを使わない設定（`FACTORY_NO_NETWORK=1`）で行いました |

注意：`make doctor` は `uv run --python 3.12` で起動します。Python 3.12 を持たない新しい Mac では、uv が Python を取得するためネットワークが要る可能性があります（未確認）。

## 3. 資源の目安（Mac、profile は `lite`）

- **メモリ**：8 GiB 以上。学習は同時に 1 件、起動するモデルは最大 2 つ（Blue と Green）。
- **Factory のプロセスの RSS（常駐メモリ）の目標**は 2 GiB。測ったのは Temporal server、pipeline worker、console、推論 worker の 4 つで、それぞれのピークの和は **883 MiB**（目標の 43%）でした。これは **fixture 規模**（合成の小さな project）での測定で、実データでの値ではありません。MLflow、router、supervisor は未測定なので、全体が目標内かは分かりません。
- **`.factory` の保存上限**は 3 GiB。`du -sh .factory` で大きさを確かめられます。
- **取得データの大きさ**は、ケースによって約 1 MB（anomaly_demo）から約 45 MB（recommendation_demo）。nlp_demo と vision_demo は、埋込みモデルや backbone の約 10〜90 MB が加わります（[ケース別の手順書](cases/README.md)）。
- 時間の目安は、負荷が高い（load average 約 22、CPU 18）Mac での値です。上限として読んでください。

## 4. 最初の 30 分

まず、リポジトリを手元に置き、そのルート（`pyproject.toml` がある場所）に移動します。リポジトリの外で `make doctor` を実行すると、終了コード 3 で止まります。

```bash
git clone https://github.com/shibuiwilliam/mlops-factory.git
cd mlops-factory    # リポジトリのルート
```

ネットワークを使う手順 2 と 5、および**実データでの学習**（手順 6 を `make fetch` の後の実データに対して行う場合。未測定）を除くと、手順 1 から 11 は計測した Mac（負荷が高い状態）で約 3〜4 分です。この計測は、すべて fixture の project（合成の小さな縦断）で行いました。

### Claude Code に頼む（主な入口）

**まず quick modeling で、サンプルの表からモデルを作ってみる（任意。6 ケースの手順とは別。下の手順 1〜2 の診断と環境構築が済んでいること）**

quick modeling は、CSV と目的変数の列名だけで、データの理解・分割・特徴量・ベースライン・探索・評価・記録・レポートまでを自動で行います。サンプルの実行は約 16 秒でした。結果は **dev の評価だけ**の記述で、受入評価・permit・配備には接続しません（[quick の手順書](quick-modeling.md)）。

1. サンプルの CSV を用意します（合成データ。2,000 行・5 列。ネットワーク不要）。作り方は、下の「quick modeling を CLI で直接行う場合（補助）」にあります。

2. Claude Code に頼みます。

   **型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

   > 型：/tmp/quick-sample/churn.csv の churned 列を目的変数にして、表形式データの素早い検証（クイックモデリング）をして。実行が最後まで成功したか、何もしない基準と単純な線形モデルに対する判定、最後に 1 回だけ使う test の値を報告して。データの行や列の値は会話に出さないこと。
   > 型：さっき実行したクイックモデリングの実行について、最後まで成功したか失敗したかと終了コードを報告したうえで、その要約を読んで、主指標、判定、レポートの場所を報告して。結論は、この標本の dev の範囲の記述だと添えて。

3. 結果は、頼んだ内容の報告として返ります。出力の読み方と期待される出力は、下の「quick modeling を CLI で直接行う場合（補助）」にあります。

次に、6 ケースを Claude Code に頼むときの型は、段階ごとに次のとおりです。型は、目的・守ってほしい制約・報告してほしいことを文で書き、コマンドや option は書きません。下の手順の CLI を、Claude Code が裏で実行します。ケースは自然な名前（例：設備の異常検知）で呼べます。Claude Code が ID（`anomaly_demo` など）に直して実行します。

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

- **準備（手順 1〜2）**
  > 型：このプロジェクトの診断をして、失敗の行があれば対処を提案して。環境の構築はネットワークを使うので、実行の前に私に確認を求めて。
  > 型：診断の出力から、ワークフロー基盤（Temporal）とメモリの行だけを報告して。
  > 型：環境の構築の前に、ネットワークを使う手順を一覧にして示して。
- **確認（手順 3〜4）**
  > 型：高速検査と小さな縦断確認を 1 つずつ実行し、それぞれ成功したか失敗したかと、要約（モデルの数）だけを報告して。
  > 型：高速検査が失敗したら、最初に失敗した段階と原因を報告して。成功と書かないこと。
  > 型：小さな縦断確認の要約に、合成データであることと、精度を見ていないことを添えて報告して。
- **取得と学習（手順 5〜6）**
  > 型：設備の異常検知のデータを取得して、完全性の検査（SHA-256）の結果を報告して。次に設備の異常検知を学習して、最後まで進んだか、実行した工程と再利用した工程を報告して。
  > 型：取得の記録（manifest）が置かれた場所を報告して。
  > 型：学習をもう一度実行して、実行した工程が無く、すべての工程を再利用したかを報告して。
- **候補と起動（手順 7〜10）**
  > 型：設備の異常検知の基準モデルを候補として固定して、その識別子（digest）を控えて。その候補の起動は別の端末で私が行うので、あなたは起動後の応答（準備できた状態か、予測の応答の形）の確認だけを担当して。
  > 型：固定した候補の由来が欠けずにたどれるかを確かめて、結果を報告して。
  > 型：起動が 3 秒以内に準備できた状態にならないときは、使おうとした番号の通信口が使用中かを報告して。
- **停止（手順 11）**
  > 型：別の端末で起動した候補を私が止めたあと、使っていた通信口が空いたことを確認して報告して。
  > 型：学習のために起動したワークフロー基盤（Temporal）が止まっているかを確かめて報告して。

### quick modeling を CLI で直接行う場合（補助）

Claude Code が裏で実行するのと同じ道具です。Claude Code を使わない人は、そのまま実行できます。

1. サンプルの CSV を作ります（`.factory` の外に置きます）。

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

2. quick modeling を実行して、結果の要約を読みます。

   ```bash
   uv run factory quick run --data /tmp/quick-sample/churn.csv --target churned --trials 10 --minutes 2
   uv run factory quick show <run id>
   ```

3. 出力を読みます。1 行の JSON と終了コード 0 が返ります。このサンプルでは、`"state": "succeeded"`、`"task": "binary"`、`"primary_metric": "average_precision"`、10 手順がすべて `done`、`verdict_vs_dummy` と `verdict_vs_linear` が `better` でした。`dummy_value` は約 0.63、最終モデルの test の値は約 0.92 です（値は seed と版で変わりえます）。`<run id>` は出力の `run_id` です。レポートは `.factory/reports/quick/<run id>/report.md` の「結論」の節から読みます。○（筆者が 2026-11-29 にこの Mac で 1 回実行した出力の抜粋。リポジトリの試験が動かした記録ではありません。実データでの実行と Claude Code の応答は未確認）。

判定の `better` は、**この標本での dev の記述**で、合格や配備してよいことの判定ではありません。自分の表で試すときは、`--data` と `--target` を替えます（データの行や列の値を会話に出さないでください）。

### CLIで直接行う場合（補助）

下の各手順は、Claude Code が裏で実行するのと同じ CLI です。Claude Code を使わない人は、そのまま実行できます。

### 手順 1：診断

```bash
make doctor PROFILE=lite
```

- **所要**：約 4 秒。ネットワーク不要。○
- **期待される出力**：次のような行が並び、終了コードは 0 です（実機の抜粋。2 回の実行の行を並べています。負荷が高いときは `host_load` が `[WARN]` になります）。

  ```text
  [ok  ] platform         Apple Silicon arm64, macOS 27.0.1
  [ok  ] memory           RAM 128.0 GiB / liteは8 GiB以上が必要
  [ok  ] temporal         temporal version 1.6.1 (Server 1.30.1, UI 2.45.3)
  [info] device           MPS利用可（任意の別実験のみ）
  [WARN] host_load        load average 22.1 > CPU 18
  ```

- `[ok  ]` は問題なし、`[info]` は情報、`[WARN]` は警告です。警告があっても終了コードは 0 のままです。`[FAIL]` が出たら、その行の対処を先に行ってください（終了コードは 2）。

### 手順 2：環境の構築（ネットワーク）

```bash
make setup PROFILE=lite
```

- **所要**：未測定（ネットワークと PyPI の速さによる）。△ ネットワークが要るため、実機確認では実行していません。
- **期待される出力**：`uv sync --frozen`（`uv.lock` どおりの依存の導入）と、環境の記録が続きます。台帳（`.factory/control.sqlite`）もこのときに作られます。出力の細かい形は未確認です。

### 手順 3：高速検査

```bash
make check
```

- **所要**：約 164 秒（上記の高い負荷の Mac で測定）。○ ネットワーク不要。
- **期待される出力**：整形、lint、型検査、スキーマの検査、速いテストの順に進み、終了コードは 0。
- 管理コンソールの依存（`make console-setup`、ネットワーク使用）を入れていないと、それを要する試験が失敗します。開発者は先に実行してください。
- これは MLOps Factory の開発者が使う検査です。利用者は省略できます。同じく開発者が使う `make console-check` と `make console-e2e` も、利用者には必須ではありません。

### 手順 4：小さな縦断確認

```bash
make smoke CASE=anomaly_demo PROFILE=lite
```

- **所要**：約 16 秒。○
- **期待される出力**：JSON の要約。`models` に `baseline` と `iforest`、候補の digest が 2 件、予測の件数などが出ます。一時フォルダに合成の小さな fixture を作って動かすので、`.factory` は使いません。合成データなので、精度は見ていません（[サンプル](samples.md)）。

### 手順 5：1 ケースのデータ取得（ネットワーク）

```bash
make fetch CASE=anomaly_demo
uv run factory data split --case anomaly_demo   # offline：生データを検査して分割し、manifest を書く（手順 6 に必要）
```

- **所要**：未測定（取得データは約 1 MB）。△ ネットワークが要るため、実機確認では実行していません。
- **期待される動き**：公開データを取得し、SHA-256 を検査します。その結果は次に残ります。
  - `assets/assets.lock.json`：取得元と SHA-256 の固定値（資産の台帳の固定版）。
  - `.factory/data/manifests/`：取得したデータの manifest。
  - `assets/assets.yaml` は、取得を許す URL と host の一覧（allow-list）です。ここに無い URL は取得しません。
  
  出力の細かい形は未確認です。
- **注意**：`uv run factory fetch` を引数なしで実行すると、既定の `--case all` で 6 ケースすべてを取りに行きます。最初は `make fetch CASE=<case>` で 1 ケースだけにしてください。

### 手順 6：学習

```bash
uv run factory pipeline run --case anomaly_demo
```

- **所要**：fixture での初回は約 13 秒（○）。2 回目は、変わらない stage が cache hit になり約 3〜4 秒。実データでの所要は未測定（△）。
- **期待される出力**：JSON。`"state": "succeeded"`、`"ran": ["validate", "split", "features", "train", "predict_dev"]` が見えます。2 回目は `ran` が空になり、`cache_hits` に stage が並びます。同じ内容が `.factory/work/anomaly_demo/pipeline-run.json` にも残ります。
- Temporal の dev server と worker は、この実行のために起動し、終わると止めます。手動で常駐させる必要はありません。
- `--case all` は使えません（終了コード 1）。1 ケースずつ実行します。

### 手順 7：候補の固定

```bash
uv run factory candidate freeze --case anomaly_demo --model baseline \
    --request-id req-anomaly-1 --reservation-id res-anomaly-base
```

- **所要**：約 4 秒。○
- **期待される出力**：`candidate: sha256:…` と `created: true`。この `sha256:…` が候補の digest です。控えておいてください。
- 同じ内容をもう一度固定すると、同じ digest になり `created: false` になる、と手順書は書いています（記述。実機では再固定を確かめていません）。
- `--request-id` と `--reservation-id` は、自分で決めた一意の文字列です。このコマンドは台帳の存在を検査しません。
- 比較用の候補も同じ要領で固定します（例：`--model iforest --reservation-id res-anomaly-cand`）。受入評価では、基準と比較候補の両方が要ります。

### 手順 8：候補の検査と由来

```bash
uv run factory candidate verify <digest> --data
uv run factory lineage trace <digest>
```

- **所要**：検査は約 2 秒、由来の表示は 1 秒未満。○
- **期待される出力**：`verify` は `ok: true`。`--data` を付けると、データの由来も検査しますが、受入データ（holdout）は中身を読まず `skipped` になります。`lineage trace` は、候補からパイプラインの実行、データまでの経路を出し、`complete: true` なら経路が途切れていません。

### 手順 9：1 候補を起動する（端末を 2 つ使う）

端末 A で起動します。

```bash
uv run factory serve --candidate <digest> --port 8101
```

端末 B で、起動を確かめます。

```bash
curl -s http://127.0.0.1:8101/readyz
```

- **所要**：起動まで 3 秒以内。○
- **期待される出力**：`/readyz` が `{"status":"ready",...}` を返します。
- `serve` は permit を使いません。人の承認なしで 1 候補を試せますが、これは配備ではありません。待ち受けは `127.0.0.1`（この Mac だけ）です。
- port が使用中なら起動せず、終了コード 75 で止まります。`--port` を変えてください（[よくあるエラー](#6-よくあるエラー)）。

### 手順 10：予測を送る（端末 B）

```bash
uv run --frozen python scripts/user/case_sample_request.py anomaly_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

- **所要**：応答は 0.02 秒。○
- **期待される出力**：HTTP 200 と、`{"candidate": "sha256:…", "predictions": [{"anomaly_score": …, "threshold": …, "review_recommended": …}]}`。
- 入力は合成の値です。応答の数字は、モデルの品質の証拠ではありません。
- 推論は、台帳へ記録してから応答します。記録できなければ 503 になります。

### 手順 11：停止

端末 A で Ctrl-C を押します。

- **期待される出力**：`Application shutdown complete` の表示の後、port が空きます（端末 B の `curl` が失敗する）。○
- 学習のために自動で起動した Temporal は、`pipeline run` が終わると止まっています。確かめるには `uv run factory temporal status` を使います（記録では `--text` なしで実行。`--text` は `--help` で確認）。○
- `make demo` を使った場合の止め方は、[停止と後始末](#8-停止と後始末)を見てください。

## 5. 受入評価と配備許可の範囲

ここまでの手順は、候補を試すところまでです。受入評価（`make acceptance`）と配備の許可（permit）は、次の条件を満たすときだけ意味を持ちます。詳しくは [README の受入評価について](../../../README.md#受入評価について先に読む) を読んでください。

- M5 の候補は code に固定されています。M7 で code を変えたため、今の code では受入が `candidate_code_changed` で拒否されます。新しい受入には、候補の固定のし直しが要ります（人が決めます）。また、M17 で評価器の版を上げたため、前の版の評価器に固定された holdout では受入が `evaluator_changed` で拒否されます。holdout を今の評価器に固定し直すのは人（evaluation_owner）です（[受入評価の手順](../runbooks/acceptance-walkthrough.md)）。
- 評価閾値は人が確定します。未確定なら `threshold_pending` で判定できません。
- 受入は候補ごとに 1 回です。1 要求で 2 候補まで、同一 holdout の累計は 10 候補までです。
- 受入の実行は人が行います。人の操作者 token（`model_operator` か `evaluation_owner`）で認証し、記録には認証した人の id が残ります。
- permit の発行には操作者の token が要ります。token は対話端末の隠し入力で渡し、Claude Code のセッションや、token を書いたコマンドの中では扱わないでください（README の[人の承認と操作者の token](../../../README.md#人の承認と操作者の-token)）。
- M7 の記録では、受入評価も permit の発行も実行していません（△）。

## 6. よくあるエラー

文言の多くは M7 の実機確認で実際に出たものです。ただし、終了コード 70・73・74 の行、console の 4・6 の行、`permit issue` の token の行は、コードの定義から書いたもので、実機では出していません（文言は抜粋）。

| 出た文言（抜粋） | 終了コード | 意味と対処 |
|---|---|---|
| `/bin/bash: uv: command not found`（`make doctor`） | 2 | uv が入っていません。uv を入れてから、もう一度 `make doctor` を実行します |
| `make doctor` がリポジトリの外で止まる | 3 | project root が見つかりません。リポジトリのルートで実行します |
| `temporal: [temporal_missing] no temporal binary on PATH` | 1 | Temporal の CLI が無い。人が入れます（例：`brew install temporal`）。Factory は入れません |
| `temporal: [port_in_use] gRPC port 127.0.0.1:8105 is already in use` | 1 | 別のプロセスが使用中。他のプロセスには触れずに止まります。`--port` と `--ui-port` を変えるか、使用側を止めます。Temporal の既定の 7233 と 8233 は Docker などが使うことが多いので、Factory は 17233 と 17234 を使います |
| `serving: refused to start: port 8105 on 127.0.0.1 is already in use` | 75 | `serve` の port が使用中。`--port` を変えます。終了コード 75 は `waiting_human` と同じ値なので、文言で区別してください |
| `serving: ... warm-up` が失敗する | 70 | 候補の warm-up が完了しませんでした。候補と台帳を確認し、`serve` を起動し直します |
| `serving: ... record store` が開けない | 74 | 予測の記録先（`.factory/control.sqlite`）を開けません。予測は記録されないため応答しません。台帳を確認します（[control-ledger](../runbooks/control-ledger.md)） |
| `console refused: reason=subject_unknown`（または `subject_not_human`） | 4 | `--as` で指定した actor が登録されていない、または agent・service の actor を指しています。人の actor を登録し（`uv run factory permit actor-add --actor-id <id> --role <role>`、対話端末）、その id を `--as` で指定します。actor が 1 件も無いだけなら、コンソールは閲覧のみで起動します（操作は無効で、理由が出ます） |
| `console refused: reason=ledger_missing` | 4 | 台帳がありません。`make setup` を実行します |
| `console refused: reason=port_busy: 127.0.0.1:8300 is already in use` | 5 | 管理コンソールの port が使用中。`--port 8310` などで起動します |
| `console refused: reason=bind_failed` | 6 | port 使用中以外の理由で bind できません。アドレスと port を確認します |
| `pipeline request invalid: PipelineSpecError: .factory/data/manifests/model-all-minilm-l6-v2.manifest.json does not exist`（nlp_demo の例） | 1 | データが未取得です。`make fetch CASE=<case>` を実行します。manifest の名前はケースごとに違います。分割の manifest が無いときは `uv run factory data split --case <case>` を実行します |
| `pipeline request invalid: PipelineSpecError: case 'all' has no default params` | 1 | `pipeline run` は 1 回に 1 ケースだけです。ケース名を指定してください |
| `factory smoke --case all` が `not implemented yet` と表示 | 69 | `smoke` は 1 ケースずつです。`all` は未実装です |
| `make smoke CASE=foo`（綴り違い） | 2（make）、69（factory） | 綴りを直します。メッセージは「未実装」と書きますが、実際は未知のケース名です |
| `serving: refused to start: 'anomaly-latest' is not a candidate digest` | 65 | `serve` に渡せるのは `sha256:` で始まる digest だけです。別名（alias）やパスは使えません。`candidate freeze` の出力の digest を使います |
| `candidate freeze --model xgboost` が `provenance_missing` で拒否 | 1 | XGBoost と LightGBM の候補は、この CLI では固定できません（仕様）。fraud_demo の `hgb` は固定できます（記録で確認） |
| `make demo` が `waiting_human: no servable release for anomaly_demo` | 75（止めたとき） | 仕様です。permit（人の承認）が無いので配備せず、review のページを表示して待ちます。Ctrl-C で止めます |
| `make demo` が終了 73 で止まる | 73 | 別の起動が動いているか、`make demo` の port が使用中です。何も変更していません。他方のプロセスを確かめてから、もう一度実行します |
| `make demo` が終了 77 で止まる | 77 | kill switch が有効です。原因を確かめ、人が `uv run factory resume --reason "<理由>"` で解除します（操作者 token が要ります） |
| `release deploy` が `the first release is served by the supervisor` | 64 | 最初の release は `make demo` で行います。`release deploy` は 2 回目以降に使います |
| `POST /v1/jobs` が `401 unauthorized` | 401 | 非同期 job には Bearer の actor token が要ります（`permit actor-add` で人が作る） |
| `http://127.0.0.1:8300/` が `{"error":"not_found"}`（画面が出ない） | HTTP 404 | コンソールの画面（`console/dist`）が未ビルドです。`make console-build` で作ります。コンソールにログインはありません。[管理コンソールの手順書](console.md)を見てください |
| 画面の上に「Read-only」と出て、操作ボタンが無効 | — | 操作の主体が決まらないまま起動しています（人の actor が無い、または複数ある）。`uv run factory permit actor-add --actor-id <id> --role <role>` で人の actor を登録し、`uv run factory console serve --as <id>` で起動し直します（[手順書の 2.1](console.md#21-操作の主体起動時に決まる)） |
| `permit actor-add` が `needs an interactive terminal` | 64 | token は対話端末でだけ作れます。自分の端末で実行します |
| `permit issue` が `set FACTORY_OPERATOR_TOKEN or run in a terminal` | 64 | 操作者の token を入力できる端末で実行します。token は隠し入力で入ります |
| `tune report --reproduce` が `not_reproducible` | 2 | 完了した探索の試行が 1 件もありません（すべて失敗した場合を含む）。成功とは扱いません |
| `tune run fraud_demo` が `case_not_supported` | 64 | 探索は `anomaly_demo` と `forecast_demo` だけです |
| 終了コード 77（`stopped`） | 77 | kill switch が有効です（`make demo` の起動時）。原因を確かめ、人が `uv run factory resume --reason "<理由>"` で解除します（操作者 token が要ります）。実験・探索のループの kill switch による停止は 75 です |

## 7. どこに何が残るか

`.factory/` の中身を、消さないもの（証拠）と作り直せるもの（派生物）に分けて示します。`assets/assets.lock.json` は `.factory/` の外（リポジトリの資産台帳）にあるため、図には入れていません。この図は分類の図で、項目どうしに順序や流れはありません。場所の詳細は下の表にあります。

```mermaid
flowchart LR
    subgraph KEEP["消さない（証拠）"]
        CTL["control.sqlite（台帳。予算・承認・監査）"]
        OBJ["objects の sha256（固定した候補と評価報告）"]
        MLF["mlflow と temporal（実験の記録と履歴）"]
    end
    subgraph REBUILD["作り直せる（派生物）"]
        WRK["work の各ケース（学習の作業場所）"]
        DAT["data の raw と manifests（make fetch で取り直す）"]
        REP["reports（dashboard などの出力）"]
    end
```

| 場所 | 中身 | 注意 |
|---|---|---|
| `.factory/` | 実行時の状態すべて（既定の場所） | Git には入れません |
| `.factory/control.sqlite` | 制御台帳（予算、承認、イベント、監査） | 証拠なので消さない |
| `.factory/data/raw/<asset>` | 取得した公開データ | `make fetch` で取り直せる |
| `.factory/data/manifests/` | 取得データの manifest | `make fetch` で作り直せる |
| `.factory/work/<case>/` | 学習の作業場所。`pipeline-run.json`（学習の実行記録）もここ | 消すと次の `pipeline run` で作り直す |
| `.factory/objects/sha256/` | 固定した候補と評価報告（内容で識別） | 証拠なので消さない |
| `.factory/reports/` | `dashboard build` の出力など | 例：`.factory/reports/dashboard/` |
| `.factory/temporal/`、`.factory/mlflow/` | Temporal の履歴の DB、MLflow の実験記録 | 証拠なので消さない |
| `assets/assets.lock.json` | 取得元と SHA-256 の固定値 | リポジトリの資産台帳。変更は `make fetch` の結果だけにする |
| `report cards` の出力先 | Model Card と Data Card | 既定の `docs/dev/report/cards` は開発者向けの場所です。`--out` で場所を指定してください |

容量は `du -sh .factory` で確かめます。消してよいものと消してはいけないものは、[ケース別の手順書の削除の節](cases/README.md#6-削除共通)にあります。

## 8. 停止と後始末

| 状況 | 操作 | 後始末 |
|---|---|---|
| `serve` を試している | その端末で Ctrl-C | なし |
| `make demo` を動かしている | Ctrl-C、または `make stop` | `make stop` は kill switch を立てます。人が `uv run factory resume --reason "<理由>"`（操作者 token が要ります）で解除します |
| 常駐の Temporal を `temporal start` や `temporal worker --detach` で起動した | `uv run factory temporal worker --stop` の後に `uv run factory temporal stop` | `factory stop`（`make stop`）は常駐の Temporal を止めません |
| 途中で落ちた、再起動した | `uv run factory reconcile` | 台帳を整理します。学習は自動でやり直しません |

## 9. 次に読むもの

- [サンプルを動かす](samples.md)：6 ケースの小さな確認、`make demo`、結果の読み方、通しの例。
- [ケース別の手順書](cases/README.md)：ケースごとの構築、学習、実行。Claude Code への依頼の型もあります。
- [応用](advanced.md)：探索、実験ループ、バッチ推論、非同期の推論、管理コンソール。
- [表形式データの素早い検証（quick）](quick-modeling.md)：手元の CSV で、目的変数がどこまで予測できそうかを dev の評価として素早く見る。6 ケースとは別の砂場です。
- [管理コンソール](console.md)：状態の閲覧に加えて、quick の実行、MLflow の記録、評価の報告、データと記録、推論の内訳、実行の時系列をブラウザで読む（これらは読み取りだけ）。
- [運用の runbook](../runbooks/operations.md)：承認、配備の切替と rollback、停止と復旧。
