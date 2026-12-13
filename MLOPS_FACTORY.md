# MLOps Factory で行う機械学習・MLOps 開発の全体像

**この文書は、MLOps Factory を使って機械学習の開発をする人（利用者）向けです。** 何が自動で行われ、何を人が決めるのか、Claude Code と進める流れ、各段階でどんな証拠が残るか、6 つのケース、できないことと確認していないことを、一つにまとめます。

- 手を動かす手順は [はじめて使う](docs/user/guides/getting-started.md) から始めてください。
- 主な入口は **Claude Code** です。このプロジェクトのディレクトリで `claude` を起動し、やりたいことを自然文で頼みます。`make` と `uv run factory …` の CLI は**補助の入口**です。
- この文書の依頼例は**書き方の型**です。Claude Code の応答は保証しません。実際の応答は確認していません。
- 用語（候補、profile、台帳、permit など）は、[はじめて使う](docs/user/guides/getting-started.md) の「用語」の表にあります。
- 英語版は [docs/en/MLOPS_FACTORY.md](docs/en/MLOPS_FACTORY.md) です。この日本語の文書が正本です。

> [!IMPORTANT]
> これは**検証用**のシステムです。本番の銀行取引、設備制御、医療判断、個人への処分には使いません。ローカルでの再生が成功しても、実業務での有効性や因果効果の証明にはなりません。

## 1 MLOps Factoryとは

MLOps Factory は、**改善要求を入力に、Claude Code が機械学習の変更を作り、その採否の根拠を証拠として残す**ソフトウェアの工場です。単一の Mac で動きます。

- 中心にあるのは、**途中で止めても、あとで再開でき、あとから検証できる**ことです。会話の記憶には頼りません。状態はローカルの台帳（`.factory/control.sqlite`）に保存します。
- データの取得、学習、候補の固定、評価、推論、配備の準備、運用の診断までを、一つの流れとして扱います。
- この文書で使う用語のうち、次の四つは、手順の途中で何度も出てきます。
  - **digest**：内容から計算した SHA-256 の識別子（`sha256:…`）です。内容が変われば、別の値になります。
  - **manifest**：ファイルの一覧と、それぞれの digest を並べた文書です。取得データの manifest（DataManifest）は、出典、ライセンス、ファイルの digest を持ちます。候補の manifest は、データ、分割、モデルなどの digest を参照として持ちます。
  - **由来（lineage）**：候補が、どの学習の実行、データ、分割から作られたかの記録です。`factory lineage trace <digest>` で辿れます。
  - **Blue-Green**：配備の方式です。今動いている候補（Blue）と、切替先の候補（Green）の二つの slot を持ち、経路（route）を切り替えます。切替のあとも、旧い slot は復旧のために残します。
- 学習の結果が良くならない場合も、それは**正常な結果**です。精度が上がらなければ**現状維持**、判定に必要な根拠が足りなければ **inconclusive**（判定できない）、仮説が成り立たなければ**仮説の棄却**として記録します。どれも失敗ではなく、次に何をするかを決める材料です。

## 使えるエージェントと段

工場が起動して任せる仕事は段（T0 対話・T1 提案・T2 限定loop・T3 並列）に分かれ、どの段を任せるかは、agentの能力（構造化した答え・使用量の報告・guard・OSの境界など）で決まる。足りなければ、理由を示して拒否する（[設計20](docs/design/20-agent-interfaces.md)）。

| agent | 任せられる段 | 手順書 |
|---|---|---|
| Claude Code | T0〜T3（主な入口。T1の提案は今の提案役が行い、adapterの能力の判定（toolなしの実行）の外にある。T2・T3の判定はOSの境界の中で通る） | この文書 |
| OpenAI Codex | T0だけ（助言。guardの動作は未確認） | [codex.md](docs/user/guides/agents/codex.md) |
| OpenCode | T0だけ（助言。sandboxではない。この工場では導入していない） | [opencode.md](docs/user/guides/agents/opencode.md) |

できないこと：CodexとOpenCodeには、提案（T1）・限定loop（T2）・並列（T3）を任せられない。人が版を決め、guardが働くことを実行で確かめて記録するまで、工場はそれらを足りない能力を理由に拒否する。対話でCodexやOpenCodeを使うときは、`AGENTS.md`が契約で、保護pathへの書込みを止めるものは無い（助言だけ）。

## 2 自動で行うことと人が決めること

自動で行うことと、人が決めることを、流れに沿って一つの図にまとめます。左から右へ、自動（Factory）、人が行う、自動の枠を並べ、人が決める四つの項目は点線で、それが前提になる段階に結びます。細かい内容は、下の 2.1 と 2.2 にあります。

```mermaid
flowchart LR
    subgraph AUTO1["自動（Factory）"]
        A1["データの取得と検査（出典・SHA-256）"]
        A2["dev の比較と探索、学習と候補の固定"]
    end
    subgraph HUM1["人が行う"]
        H1["受入評価の実行と評価報告を読む"]
        H2["配備の許可（permit）"]
    end
    subgraph AUTO2["自動（Factory）"]
        B1["配備の切替と推論（記録してから応答）"]
        B2["運用の診断（ドリフトなど）"]
    end
    subgraph DEC["人が決める"]
        D1["目的と損失の仮定"]
        D2["データの権利"]
        D3["評価の閾値と基準の変更"]
        D4["削除（記録と取得データ）"]
    end
    A1 --> A2 --> H1 --> H2 --> B1 --> B2
    D1 -.-> A1
    D2 -.-> A1
    D3 -.-> H1
    D4 -.-> B2
```

図は簡単にした絵です。受入評価と permit は人が行い、技術的に人の役割に限られているのは permit の承認です（2.2 の注）。

### 2.1 自動で行うこと

| 領域 | 自動で行うこと |
|---|---|
| データ | 公開データの取得、出典とライセンスと SHA-256 の記録と検査、時点を揃えた分割、探索的な分析（EDA）の報告 |
| 学習 | 学習の工程の順序、変わった工程だけの再実行（cache）、実験の記録と、モデルの登録 |
| 候補 | 学習したモデルを、digest で識別できる**固定した候補**にする。固定後は変えられない |
| 評価（dev） | 開発中の比較。保存された予測から指標を再計算し、信頼区間をつける |
| 推論 | 1 候補の推論、推論の記録を永続化してから応答（記録できないときは 503）、バッチ推論、Blue-Green の切替と rollback |
| 運用 | ドリフトの診断、遅延ラベルの取り込み、人手レビューの抽出、観測のダッシュボード |
| 探索 | 範囲が決められたパラメータ探索（`anomaly_demo` と `forecast_demo` だけ）。探索で選んだ値は楽観的な値として表示します |
| 実験ループ | Claude が仮説を提案し、Factory が学習、dev での比較、停止の判定を行う（`anomaly_demo` と `forecast_demo` だけ） |

上の表は、機能として用意されているものの一覧です。**実データで実行した記録がないものがあります。** Blue-Green の切替と rollback、ドリフトの診断、A/B、非同期推論（`/v1/jobs`）の router 経由は、実機で確かめていません（README の確認状況の印で △ または未確認）。詳しくは 6.2 を見てください。

配置と割付は、別の仕組みです。Blue-Green は、モデルを載せる slot の配置の方式です。A/B は、トラフィックを振り分ける割付の方式です。起動するモデルは同時に最大 2 つ（Blue と Green）で、学習は同時に 1 件だけ動きます。

配置（Blue-Green）と割付（A/B）を、図で分けて示します。配置の枠は、どのモデルを載せるかを表します。割付の枠は、どの要求をどちらの群へ送るかを表します。矢印は、経路がどちらを指すかを表します。A/B は、実機で確かめていません（6.2）。

```mermaid
flowchart LR
    subgraph PLACE["配置：Blue-Green"]
        BLUE["Blue：今動いている候補"]
        GREEN["Green：切替先の候補（起動して検査してから切り替える）"]
        ROUTE["経路（route）：どちらへ向けるか"]
        ROUTE -->|"今は Blue"| BLUE
        ROUTE -.->|"切替のあとは Green"| GREEN
    end
    subgraph SPLIT["割付：A/B"]
        RULE["安定した hash で振り分ける（同じ要求は同じ群）"]
        GA["群 A"]
        GB["群 B"]
        RULE --> GA
        RULE --> GB
    end
```

図は、配置と割付が別の仕組みであることを示す簡単な絵です。

### 2.2 人が決めること

次の項目は、**人が確定します。** 運用の決まりとして、Claude Code には決めさせません。配備の承認（permit）だけは、コードでも人の役割に限っています（6.3）。

- **目的**：何のために作るのか。
- **損失の仮定**：誤りの費用をどう見積もるか。
- **データの権利**：そのデータを使ってよいか。
- **基準の変更**：評価の閾値、主指標、受入の基準を変えるか。
- **受入評価の実行**：人が行います（運用の決まりです。Claude Code には頼みません。6.3 を見てください）。
- **配備の許可（permit）**：候補ごとに、配備を許すかどうかを人が決めます。
- **削除**：記録や取得データを消すかどうかも人が決めます。
- **評価器の再固定**：評価器の版が変わったあと、holdout を新しい版に固定し直すかどうか。`evaluation_owner` の役割の人が決めて行います（3.4）。
- **保存先と実行先、plugin**：S3 互換の保存先、remote や container の実行先を選ぶか、どの plugin を許可一覧に載せるか。既定は手元のままです（7 章の手順書）。

> [!NOTE]
> 配備の許可（permit）は、人の役割の操作者の token で出します。agent の token では承認できません（`native` の実行は同じ OS ユーザーの中での論理的な分離で、隔離ではありません）。
> 評価閾値、損失の仮定、受入評価の実行は、人が行う**運用の決まり**です（技術的に強制されているのは、主に permit の承認です）。permit の発行と失効、操作者の token の入力、`:8200` の審査画面は、人が自分の端末で行います。

## 3 Claude Codeと進める流れ

全体の流れは次のとおりです。次の図は、Claude Code に頼むこと、自動で動くこと、人が決めることを枠で分け、矢印で順序を示します。

```mermaid
flowchart TB
    subgraph CCASK["Claude Code に依頼"]
        C1["データの取得と検査を依頼"]
        C2["学習と候補の固定を依頼"]
        C3["改善の実験ループを依頼（anomaly_demo と forecast_demo のみ）"]
    end
    subgraph AUTO["自動"]
        A1["学習の工程（順序と cache）"]
        A2["候補の固定（digest で識別）"]
        A3["配備（permit があるとき）"]
        A4["運用の診断（ドリフトは診断の起点）"]
    end
    subgraph HUMAN["人が決める"]
        H1["受入評価（人が実行）"]
        H2["permit（配備の許可）"]
        H3["評価閾値と損失の仮定"]
    end
    C1 --> A1
    C2 --> A1
    A1 --> A2 --> H1 --> H2 --> A3 --> A4
    A4 --> C3
    H3 --> H1
```

以降の各段階は、「何をするか」「Claude Code への依頼の型」「補助の CLI」「人の関与」の順に書いています。依頼の型は、**Claude Code の応答を保証しない書き方の例**です。型は、目的・守ってほしい制約・報告してほしいことを文で書き、コマンドや option は書きません。コマンドは「補助の CLI」の行にあります。

### 3.1 データ

データを取得し、検査の結果を確かめる段階です。取得データの行は、会話に出さないでください。

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：設備の異常検知のデータを取得して、完全性の検査（SHA-256）の結果を報告して。データの行は会話に出さないこと。
> 型：設備の異常検知の取得の記録（manifest）の場所と、検査の結果だけを報告して。

- 補助の CLI：`make fetch CASE=anomaly_demo`（ネットワークを使います）。
- 人の関与：データを使う権利の確認は人が行います。

### 3.2 学習

選んだケースを学習し、工程の結果を確かめる段階です。学習は同時に 1 件だけ動きます。

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：設備の異常検知を学習して、最後まで進んだか、実際に実行した工程と再利用した工程を報告して。失敗は成功と書かず、原因を示して。
> 型：学習をもう一度実行して、実行した工程が無く、すべての工程を再利用したかを報告して。

- 補助の CLI：`uv run factory pipeline run --case anomaly_demo`。学習の工程は Temporal のワークフローで動き、dev server と worker はこの実行のために起動して止めます。

### 3.3 候補の固定

学習したモデルを、digest で識別できる候補にする段階です。固定した候補は、あとから変えられません。

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：設備の異常検知の基準モデルを候補として固定し、その識別子（digest）を控えて。
> 型：固定した候補の由来（どのデータ・コード・学習から作られたか）が欠けずにたどれるかを確かめて、結果を報告して。

- 補助の CLI：`uv run factory candidate freeze --case anomaly_demo --model baseline --request-id <自分で決めた一意の文字列> --reservation-id <自分で決めた一意の文字列>`。
- 候補は `sha256:…` の digest で識別されます。同じ内容をもう一度固定すると同じ digest になる、と手順書は書いています（記述です。実機では再固定を確かめていません）。

### 3.4 受入評価（人が実行する）

固定した候補を、**あらかじめ定めた基準で**評価する段階です。評価器は、保存された予測から指標を計算し直します。候補が自分で申告した値は使いません。

- **人が実行します。** Claude Code には頼みません。`factory acceptance` は、人の操作者 token で認証し、承認 policy の `evaluate` の人の役割（`model_operator`・`evaluation_owner`）を持つ人の主体だけを受け付けます。agent のセッションの中では拒否します。記録の実行者は、認証した人の id です。同じ Mac ユーザーの agent が token を読める場合は、防げません。
- 判定は、`pass`（基準を満たした）、`fail`（満たさなかった）、`inconclusive`（判定に必要な根拠が足りない）のどれかです。`inconclusive` は、閾値が決まっていないときや、標本が少ないときにも出ます。
- 合格は**配備の許可ではありません。** 次の段階で人が判断します。
- **評価器は版 2 です。** 以前の版の評価器に固定された holdout では、受入評価が `evaluator_changed`（再固定が要る）で拒否されます。次の受入の前に、`evaluation_owner` の役割の人が、独立の再計算（保存した予測から以前の報告を計算し直す）で同じ指標になることを確かめてから、holdout を新しい版に再固定します。再固定は人の手順で、Claude Code には頼みません。再固定の CLI のコマンドはまだありません。以前の版の評価器と報告は、書き換えずに残ります。
- 補助の CLI（人が実行する）。基準を、baseline なしで評価します。

```bash
uv run factory acceptance --case <case> --candidate <基準のdigest> --request-id req-<case>-1
uv run factory acceptance --case <case> --candidate <候補のdigest> --request-id req-<case>-1 --baseline <基準のdigest>
```

- 下のコマンドは、比較候補を基準と並べて評価します。実行すると、操作者 token の入力を求めます（環境変数 `FACTORY_OPERATOR_TOKEN` でも渡せます。引数には書きません）。
- 出力は判定、理由コード、集計した指標だけで、行やラベルは含みません。

Claude Code に読んでもらう（判定の要約だけ）のは構いません。

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：人が出した固定した候補の評価報告を読んで、判定と理由コードだけを要約して報告して。判定を変えたり閾値を動かしたりしないこと。

### 3.5 人の承認（permit）

候補を配備してよいかを、人が決める段階です。

- 人は、評価報告と Model Card を読みます。Model Card の「採否と現状」の欄を見てください。
- 人が、操作者の token を自分の端末で入力して、permit を発行します。発行は CLI（`factory permit issue`）か、ローカルの審査画面（`127.0.0.1:8200`）で行います。どちらも操作者の token を使います。
- **Claude Code には頼みません。** token を Claude Code のセッションに入力しないでください。

### 3.6 配備

人が許可した候補を、Blue-Green の方式で配備する段階です。permit が無いときは、配備せずに待機します。この段階の配備と rollback は、実データでは実行していません（6.2）。

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：デモの起動の状態（待機か配備済みか）を、承認の有無を含めて報告して。待機のときは、待っている理由を示して。起動し続ける操作は別の端末で私が行う。配備の許可には触れないこと。

- 補助の CLI：`make demo CASE=anomaly_demo PROFILE=lite`。permit が無いと `waiting_human` で止まり、審査画面の URL を表示します。これは故障ではなく仕様です。
- 配備の切替は、人が許可した permit を条件に行われます。切替の前後で、候補と経路の状態が記録されます。

### 3.7 運用

配備した候補の状態を見守り、変化があれば診断する段階です。

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：設備の異常検知のドリフトの診断をして、信号の名前と件数だけを報告して。診断であり、再学習や昇格の判断ではないと添えて。
> 型：人手レビューの待ちの件数と、ラベルの不足の有無を報告して。

- 補助の CLI：`uv run factory drift check --case <case>`、`uv run factory review status`、`uv run factory dashboard build`。
- ドリフトは**診断の起点**です。ドリフトだけを理由に、再学習や昇格はしません。ラベルが足りないものは、人手レビューに回します。

### 3.8 改善

実験ループで仮説を試し、次の候補を作る段階です。

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：設備の異常検知の改善の実験を、予算の上限の内で 1 回だけ回して、停止の理由と試行の数を報告して。現状維持になっても正常な結果として書くこと。
> 型：その改善の実験の状態（仮説、試行、停止の理由）を報告して。

- 補助の CLI：`uv run factory experiment run anomaly_demo --proposer claude`（`anomaly_demo` と `forecast_demo` だけ）。
- 改善が止まったら、無理に続けず、現状維持を正常な結果として扱います。やり直す場合は、新しい試行または新しい候補として記録します。

### 3.9 CLI の役割（補助）

CLI（`make` と `uv run factory …`）は、次の三つの役割を持ちます。

1. **Claude Code が裏で呼ぶ、決定的な実行の正本**です。依頼の結果は、CLI の終了コードと要約で報告されます。
2. **Claude Code を使わない人と、自動化の入口**です。
3. **人が自分で行う作業の入口**です。permit の発行と失効、操作者の token の入力、`permit actor-add`、kill switch の解除、受入評価、審査画面（`:8200`）。これらは人の操作者 token で認証します（最初の actor の登録は、対話端末の確認だけです）。コンソールの操作は認証しません。

## 4 各段階の証拠

段階ごとに、何が残り、どこで確かめられるかをまとめます。証拠には、生の SMS・画像・顧客の履歴・評価ラベルを載せない方針です。

証拠の連鎖を図にします。矢印は、前の証拠から、それを参照する後の証拠への向きです。候補を先に固定し、評価報告は候補の digest を、permit は候補と評価報告の両方を参照します。循環はありません。

```mermaid
flowchart TB
    DATA["取得データの manifest（出典・SHA-256）"]
    RUN["学習の実行の記録（工程と cache）"]
    CAND["固定した候補（digest で識別）"]
    REP["受入評価の報告（判定と理由コード）"]
    PERM["permit（人の承認）"]
    REL["配備の記録（経路と切替）"]
    PRED["推論の記録（応答の前に台帳へ記録）"]
    FB["フィードバック（遅延ラベルとレビュー）"]
    DATA --> RUN --> CAND --> REP --> PERM --> REL --> PRED --> FB
    CAND -.->|"permit も候補を参照"| PERM
```

| 段階 | 残るもの | 場所 | 読み方 |
|---|---|---|---|
| データ | 取得の記録、SHA-256 の検査、manifest、EDA の報告 | `.factory/data/manifests/`、`.factory/data/raw/`、`.factory/reports/eda/<case>/report.html`。出典の台帳は、プロジェクト直下の `assets/assets.lock.json` | 検査が通ったかと、除外した行と理由 |
| 学習 | 学習の実行の記録、工程ごとの cache | `.factory/work/<case>/pipeline-run.json`、`.factory/work/<case>/.stage-cache/` | `state`、`ran`（実行した工程）、`cache_hits`（再利用した工程） |
| 候補の固定 | 固定した候補（内容の digest で識別） | `.factory/objects/sha256/` | 同じ digest なら同じ内容。`factory candidate verify <digest> --data` で検査 |
| 由来 | 候補がどの学習から来たかの系統 | `.factory/lineage/`。`factory lineage trace <digest>` で辿る | 由来が完全かどうか |
| 受入評価 | 評価報告（指標、信頼区間、判定の理由） | `.factory/reports/evaluation/reports/` | 判定（`pass`・`fail`・`inconclusive`）と理由コード |
| Model Card と Data Card | 候補の用途、限界、評価の件数、採否と現状 | `factory report cards --case <case> --candidate <digest> --out <自分の出力先>` で作る | 既定の出力先は開発の記録の場所なので、必ず `--out` を指定します |
| 人の承認 | permit と、承認の監査の連鎖 | 台帳（`.factory/control.sqlite`）。`factory permit verify` で検査 | 発行と失効の記録 |
| 配備 | 配備の記録、経路（どの候補へ向けたか）、切替の結果 | `.factory/runtime/` | 現在の release と、待機の理由 |
| 推論 | 推論の記録（台帳）、推論イベントの export | 台帳。`.factory/events/predictions/` | 記録してから応答したか。記録できなかった件数 |
| 運用 | ドリフトの報告、ダッシュボード | `.factory/reports/dashboard/`、台帳 | 診断の結果。判断は人が行う |
| 全体 | 台帳と監査の連鎖 | `.factory/control.sqlite`。`factory db verify` で検査 | 監査の連鎖が壊れていないか |

- 台帳（`.factory/control.sqlite`）が、予算、承認、状態、監査の**正本**です。Temporal の履歴は実行の記録で、監査の正本ではありません。
- 管理コンソール（`factory console serve` で起動し、`http://127.0.0.1:8300` を開く）は、主に状態を見る画面です。ログインなしで、停止・解除、ジョブと workflow の取消、review の保留・却下も操作できます。ただし、起動時に操作者が解決できた場合だけです。解決できない場合は閲覧だけで起動し、操作はすべて 403 で拒否されます（6.3 を見てください）。コンソールに permit の発行や失効はありません。
- コンソールでは、quick の実行、MLflow の実験と run、評価の報告と受付の行、データの manifest とカード、推論の内訳、記録された実行の時系列も読めます。これらは読み取りだけで、コンソールから学習・探索・quick・バッチは始めません（[管理コンソールの手順書](docs/user/guides/console.md)の 4 章）。
- 証拠を消すと、あとから検証できなくなります。`.factory/` の削除は、検証用の環境を捨てるときだけにしてください（[ケース別の手順書の削除の章](docs/user/guides/cases/README.md)）。

## 5 6つのケース

6 つのケースは、題材、データ、基準と比較、主指標がそれぞれ固定されています。禁止する特徴、分割の方法、主指標は、ケースごとに決まっています。

| ケース | 題材 | データ | 基準 → 比較 | 主指標 | Claude Code の実験ループ |
|---|---|---|---|---|---|
| `anomaly_demo` | 設備の異常候補の抽出 | UCI AI4I 2020（人工データ。CC BY 4.0） | 頑健な距離スコア → IsolationForest | Average Precision | あり |
| `fraud_demo` | 要確認取引の検出 | 独自の合成取引（再生成できる） | 金額ルール → LogReg・HistGB・XGBoost・LightGBM | Average Precision | なし |
| `forecast_demo` | 翌 1 時間の需要予測 | UCI Bike Sharing（時間ごと） | 前週の同時刻 → HistGB 回帰・LightGBM・XGBoost | MAE | あり |
| `recommendation_demo` | 次の買物かごの商品の推薦 | UCI Online Retail | 人気順 → item-item cosine・SVD | Recall@10 | なし |
| `vision_demo` | 衣料画像の 10 分類 | Fashion-MNIST | 線形分類 → 小型 CNN（公開モデルの転移学習も比較） | macro-F1 | なし |
| `nlp_demo` | 英語 SMS の spam 判定 | UCI SMS Spam Collection | TF-IDF と LogReg → 固定の MiniLM 埋込みと LogReg | spam の Average Precision | なし |

- **`anomaly_demo`**：基準は正常な学習データから作ります。故障の種類を表す列と目的変数は、入力から除きます。人工データであり、現実の設備の記録ではありません。
- **`fraud_demo`**：独自に作った合成の取引です。人工的な規則を学習できても、現実の金融不正への性能とは呼びません。顧客や端末の履歴は、その時点までの情報だけを使います。
- **`forecast_demo`**：予測の起点から 1 時間の需要を予測します。将来の実測の天気や、予測の対象の区間の値は入力に使いません。XGBoost と LightGBM の候補は、`fraud_demo` と `forecast_demo` だけです（扱いは 6.3）。
- **`recommendation_demo`**：請求書の単位で分割します。購入済みの商品の再推薦を許す仕様です。新しい顧客には、人気順に戻します。
- **`vision_demo`**：公式の訓練データの中で訓練と検証を分けます。公式のテストは受入用です。
- **`nlp_demo`**：同じ文や、ほぼ同じ文を同じ分割に入れます。SMS の本文は会話や画面に出さないでください。日本語への有効性は対象外です。

**ケースの名前。** ケースの ID は上の表の `<case>_demo` です。コマンドと Claude Code への依頼では、この ID か、自然な名前（例：設備の異常検知）で呼びます。旧名（`anomaly`・`fraud`・`forecast`・`recommendation`・`vision`・`nlp`）は、入力としては拒否され、新しい ID を示すメッセージが出ます。旧名で書いた過去の記録は書き換えず、新しいケースの下に表示されます。旧名で固定した候補と holdout は、新しい ID では使えず、新しい ID で固定し直します。holdout の再固定は人の操作です（`factory evaluation refreeze`）。

ケースごとの手順は、[ケース別の手順書](docs/user/guides/cases/README.md) と、各ケースの手順書（[anomaly_demo](docs/user/guides/cases/anomaly.md)、[fraud_demo](docs/user/guides/cases/fraud.md)、[forecast_demo](docs/user/guides/cases/forecast.md)、[recommendation_demo](docs/user/guides/cases/recommendation.md)、[vision_demo](docs/user/guides/cases/vision.md)、[nlp_demo](docs/user/guides/cases/nlp.md)）にあります。

表形式データの素早い検証（quick）は、この 6 ケースとは別の砂場です。手元の CSV の目的変数を、ベースラインと比べて dev の評価として見ます。受入評価、permit、配備には接続しません（[quick の手順書](docs/user/guides/quick-modeling.md)）。実行の一覧と詳細は、管理コンソールでも読めます。モデルの族には、plugin として別の process で動く小さな PyTorch の MLP（`torch_mlp`）も入ります。この plugin は依頼者が許可一覧で承認したもので、dev の評価だけに使われます。

## 6 できないこと・確認していないこと

### 6.1 目的として、できないこと

- **本番への適用はできません。** 銀行取引、設備制御、医療の判断、個人への処分には使いません。
- **因果効果や実業務での有効性は示しません。** ローカルの再生が成功しても、それは仕組みが最後まで動いたことの確認です。
- **説明は診断です。** 説明（候補の出力がどの入力に反応したか）は、合否や因果の根拠にしません。忠実性の検査を通らない説明は、そう示します。
- **候補の精度の保証はしません。** 基準を満たさなければ、現状維持になります。

### 6.2 確認していないこと

- **実機の範囲。** 実測は Apple M5 Max（RAM 128 GiB、macOS）の 1 台だけです。Intel Mac、`standard`・`extended` の profile、MPS は未確認です。
- **実データでの取得と学習。** 手順の多くは、合成の小さな fixture で確かめた記録です。実データの取得（`make fetch`）と、実データでの学習と所要時間は未測定です（[はじめて使う](docs/user/guides/getting-started.md) の 3 章）。
- **配備と rollback。** 実行していません（△。仕組みの検査だけがあります）。
- **A/B、実データでのドリフトの検査、`/v1/jobs` の router 経由。** 未確認です。
- **受入評価の結果。** 以前の記録では、6 ケースの評価はすべて `inconclusive` でした。今のコードで受け直した記録はありません。以前に固定した候補は、コードを変えたため、今の受入評価では拒否される見込みです（記述による。実行はしていません）。ケースの名前を `<case>_demo` に改めたため、旧名で固定した候補は新しい ID では使えません。評価の閾値と損失の仮定は、人の決定待ちです。
- **独自のケースとデータ。** 独自のデータやケースを足す手順は、まだ文書化していません。用意しているのは、この文書の 5 章の 6 ケースだけです。
- **配備の時間の目標。** rollback の時間の目標は、未測定です。MLflow・router・supervisor を含む profile 別の RSS 合計も、未測定です。`standard` と `extended` は確認していません。
- **人による承認。** 配備の許可（permit）は、記録上まだ出ていません。人による review・承認は、まだ行われていません。
- **Claude Code の応答。** この文書の依頼の型は、書き方の例です。実際の Claude Code の応答は、確認していません。
- **ブラウザの確認。** 管理コンソールの実ブラウザの確認は chromium だけです。Firefox と WebKit は未確認です。
- **日本語の訳。** 管理コンソールの英語と日本語の表示は、機械的な検査を通しています。訳文の自然さは、人が確認する項目です。
- **コンソールの記録の画面。** quick、トラッキング、評価、データとレポート、活動の画面は、利用者の実データでの表示を確かめていません。
- **保存先と実行先の adapter。** S3 互換の保存先は、実際の S3・MinIO への接続を確かめていません。remote の実行先は、実際の cloud での実行を確かめていません。container の実行先は、container で実行してよい操作がまだ宣言されていないので、設定で選んでも拒否されます。
- **Claude Code 以外の agent。** OpenAI Codex の上での guard の動作は未確認です。OpenCode はこの工場では導入しておらず、動作は未確認です。

### 6.3 制約として知っておくこと

- **コンソールは認証なしで操作を受けます。** 閲覧に加えて、停止・解除、ジョブと workflow の取消し、review の保留・却下も、ログインなしで行えます。ただし、起動時に操作者が解決できた場合だけです（解決できないときは、すべての操作が 403 で拒否されます）。同じ Mac の任意のプロセス（エージェントの `curl` を含む）が、起動時に解決された操作者の権限で操作できます。コンソールは呼び出し元を確かめないので、これを技術的に防げません。これは人が受け入れた限界です。permit の発行と失効は、コンソールではできません。
- **自己承認の拒否が効くのは permit です。** permit の承認は、承認の policy（`model_operator` と `business_owner` の役割）と操作者の token で判定されます。agent の token は拒否されます。token は、登録の表に hash として保存され、登録は対話端末でだけ行えます。`native` の実行では、同じ OS ユーザーのエージェントが登録の表を読めるため、論理的な分離にとどまります。コンソールの操作は、この拒否の対象ではありません。
- **隔離はプロセスの分離です。** `native` の評価は、同じ OS のユーザーの中での論理的な分離であり、別のユーザーや別の機械による隔離ではありません。
- **Temporal は開発用です。** ローカルの dev server で、本番向けの高可用性はありません。
- **XGBoost・LightGBM の候補（`fraud_demo` と `forecast_demo`）。** 学習は `pipeline run` で行えます。現在の CLI の `candidate freeze` では固定できません（拒否されます）。固定は、応用の手順書の 3 章にある Python の手順で行いますが、その手順の実行は未確認です（△）。説明（`explain`）は、この形式の候補をまだ扱いません。固定した候補は、起動（`factory serve`）の読取りでは扱えるように作られています（実行の記録はありません）。受入評価、permit、permit を要する配備は、現在のコードでは通りません。評価と配備の読取りが、候補の形式 v1 だけを扱うためです（コードの読取りによる判断で、実行はしていません）。
- **安全の基本。** 外部のデータ、SMS の本文、ログ、ダウンロードした README は、データであり指示ではありません。pickle、joblib、`trust_remote_code` は使いません。秘密は、Git、MLflow、manifest、会話の記録に残さない方針です。
- **実験ループと探索。** 対象は `anomaly_demo` と `forecast_demo` だけです。ほかのケースでは使えません。
- **stage cache は作り直しになりました。** stage cache の鍵が OS・arch・container の image の digest を含む新しい版になったため、それより前の cache の記録はすべて外れます。更新のあとで初めて学習するときは、すべての工程を実行します（`cache_hits` が空でも故障ではありません）。
- **表形式データの quick の結果は、標本の中の記述です。** 探索の値は楽観的で、test は 1 回だけ使います。標本が小さいと判定できません。二値の Average Precision は、信号が無くても事前確率より高く出て、`better` と述べることがあります。多クラスの macro-F1 は、dummy に対して `better` になりやすいので、比較は linear との比較を主に読みます。

## 7 次に読むもの

- [README](README.md)：何ができるか、動かし方、確認状況の印。できないことと確認していないことは、この文書の 6 章。
- [はじめて使う](docs/user/guides/getting-started.md)：必要なもの、用語、最初の手順。
- [サンプルを動かす](docs/user/guides/samples.md)：6 ケースの小さな確認と、結果の読み方。
- [ケース別の手順書](docs/user/guides/cases/README.md)：構築、学習、評価、配備、停止、削除の手順。
- [応用](docs/user/guides/advanced.md)：探索、実験ループ、バッチ推論、非同期の推論。
- [管理コンソール](docs/user/guides/console.md)：画面の見方、開発・実験・推論の記録の読み方、英語と日本語の切替。
- [探索（Optuna）](docs/user/guides/tuning.md)：パラメータ探索の使い方と、楽観的な値の読み方。
- [表形式データの素早い検証（quick）](docs/user/guides/quick-modeling.md)：手元の表で目的変数を素早く見る dev の評価。6 ケースとは別です。
- [OpenAI Codex](docs/user/guides/agents/codex.md)、[OpenCode](docs/user/guides/agents/opencode.md)：Claude Code 以外の agent で使うときの、できることとできないこと（どちらも T0 の助言だけ）。
- [S3 互換の ObjectStore](docs/user/guides/plugins/s3-objectstore.md)、[remote の ComputeRunner](docs/user/guides/plugins/remote-runner.md)、[container の ComputeRunner](docs/user/guides/plugins/container-runner.md)：保存先と実行先の adapter の設定と限界（6.2）。
- [運用の runbook](docs/user/runbooks/operations.md)：承認、配備の切替と rollback、停止と復旧。
- [受入評価の手順](docs/user/runbooks/acceptance-walkthrough.md)：人が受入評価を行うときの手順。
- [人手レビュー](docs/user/runbooks/human-review.md)、[台帳の保守](docs/user/runbooks/control-ledger.md)、[保持と削除](docs/user/runbooks/retention.md)、[Temporal の運用](docs/user/runbooks/temporal.md)。
- [Data Card](docs/user/cards/data/)：ケースごとのデータの出典、分割、EDA の要約。

（開発者向け：構成の全体像は [ARCHITECTURE.md](ARCHITECTURE.md)。）
