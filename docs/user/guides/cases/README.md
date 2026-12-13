# ケース別 手順書：構築・実行・停止・削除（Claude Code を使う）

6 つのケースを、**構築 → 学習・評価 → 実行 → 運用 → 停止 → 削除**まで、Claude Code と一緒に進めるための手順書です。ケース固有の内容は個別の文書にあり、この文書は 6 ケース共通の前提と手順を持ちます。全体像は[README](../../../../README.md)、設計の根拠は[docs/design/](../../../design/)にあります。

各段階は、まず Claude Code への依頼の型（書き方の例）を示し、そのあとに CLI（補助）のコマンドを書いています。Claude Code が主な入口で、CLI は補助の入口です。

| ケース | 題材 | 手順書 | Claude Code が回せる実験ループ |
|---|---|---|---|
| `anomaly_demo` | 設備の異常候補抽出 | [anomaly.md](anomaly.md) | あり |
| `fraud_demo` | 要確認取引の検出 | [fraud.md](fraud.md) | なし |
| `forecast_demo` | 翌 1 時間の需要予測 | [forecast.md](forecast.md) | あり |
| `recommendation_demo` | 次の買物かごの推薦 | [recommendation.md](recommendation.md) | なし |
| `vision_demo` | 衣料画像の 10 分類 | [vision.md](vision.md) | なし |
| `nlp_demo` | 英語 SMS の spam 判定 | [nlp.md](nlp.md) | なし |

> [!IMPORTANT]
> 検証用の手順書です。本番の取引・設備・医療・個人への処分には使いません。精度が上がらないときの「現状維持」は正常な結果です。**配備の許可（permit）と評価閾値の決定は人が行います。** 受入評価も人が実行します。Claude Code は代行しません。

> [!NOTE]
> **ケースの名前**：6 ケースの ID は、上の表の `<case>_demo` です。`--case`、`make` の `CASE=`、`scripts/user/case_sample_request.py` には、この ID を渡します。旧名（`anomaly`・`fraud`・`forecast`・`recommendation`・`vision`・`nlp`）は、入力としては拒否され、新しい ID を示すメッセージが出ます。旧名で書いた過去の記録（候補・台帳・lineage など）は書き換えず、読むときは新しいケースの下に表示されます。
>
> **旧名で固定した候補と holdout（M5 の候補など）は、新しい ID では使えません。** 新しい ID で固定し直します。holdout の再固定（`factory evaluation refreeze`）は人（evaluation_owner）の操作で、独立の再計算が一致しないと固定しません。同じ holdout の受入の累計（上限 10 候補）は、改名で数え直しません。
>
> 手順書の file 名（`anomaly.md` など）は旧名のままです。Claude Code への依頼では、ケースを自然な名前（例：設備の異常検知）で呼べます。Claude Code が上の表の ID に直して実行します。

## 1. 確認状況の見方

各手順書の末尾に、手順ごとの確認状況を表で載せています。**実行していない手順を、実行したように書いていません。** 印の意味は、[README の確認状況の印](../../../../README.md#確認状況の印)と同じです。

| 印 | 意味 |
|---|---|
| ◎ | リポジトリのテスト、または記録された検査の結果が、そのコマンドまたは同じ経路を実際に実行した |
| ○ | 利用者向けの実機確認、または以前の記録（M2〜M5 の記録など）に、そのコマンドを実際に実行した記載がある。リポジトリのテストでは再実行していない。表の根拠の欄で、どちらの記録か（M7 の実機確認、2026-11-22、または M5）を示す。**改名（`<case>_demo`）の前の記録は、旧名での実行である。コマンドを新しい ID に書き換えてあっても、新しい ID での再実行ではない** |
| △ | コードと `--help` からの記述だけで、実行の記録は無い。仕組みの検査（テスト）だけがある場合もここに含める（特に削除と配備は、実行の記録が無い） |

確認した環境は Apple M5 Max（RAM 128 GiB、macOS 27.0.1）の `lite` profile だけです。

## 2. 全体の流れ

①〜⑨ の流れです。矢印は次の段階へ進む順序です。枠は、誰が行うかを分けています（自動・Claude Code に依頼・人が実施）。

```mermaid
flowchart TB
    subgraph CCASK["Claude Code に依頼"]
        S1["① 構築（診断・環境の構築・データの取得）"]
        S2["② 学習と候補の固定（工程は自動で動く）"]
        S4["④ 試す（1 候補を起動。permit は不要）"]
        S8["⑧ 停止（make stop か Ctrl-C）"]
    end
    subgraph AUTO["自動"]
        S6["⑥ 配備（permit があるときだけ）"]
        S7["⑦ 運用（診断は自動）"]
    end
    subgraph HUMAN["人が実施"]
        S3["③ 受入評価（人が実行）"]
        S5["⑤ 承認（人が permit を発行）"]
        S9["⑨ 削除（人が自分の端末で）"]
    end
    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9
```

（⑦ のレビューと遅延ラベルの判断は、人が行います。）

| 段階 | 主なコマンド | ネットワーク | 人の関与 |
|---|---|---|---|
| ① 構築 | `make doctor` / `setup` / `fetch` / `check` / `smoke` | `setup`・`fetch` のみ | 不要 |
| ② 学習・候補固定 | `factory pipeline run` / `factory candidate freeze` | 不要 | 不要 |
| ③ 受入評価 | `factory acceptance`（人が実行） | 不要 | **人が実行**（操作者 token が要る）。閾値と損失の仮定を人が決めてから（未決なら `inconclusive`） |
| ④ 試す | `factory serve`（1 候補を直接起動） | 不要 | 不要（permit なしで試せる） |
| ⑤ 承認 | `factory permit show` / `issue` | 不要 | **人が実施** |
| ⑥ 配備 | `make demo` / `factory release deploy` | 不要 | permit が必要 |
| ⑦ 運用 | `drift` / `feedback` / `review` / `ops` / `dashboard` | 不要 | レビューは人 |
| ⑧ 停止 | `make stop` / Ctrl-C | 不要 | 不要 |
| ⑨ 削除 | 次章以降 | 再取得のときだけ | **人が実施** |

## 3. 共通の前提

| 項目 | 内容 |
|---|---|
| 機種 | Apple Silicon の Mac。`make doctor PROFILE=lite` が通ること（setup 前でも動く） |
| ツール | [uv](https://docs.astral.sh/uv/)、git。Python 3.12 は uv が用意する |
| 空き容量 | `lite` の保存上限は `.factory` で 3 GiB。ケースごとの目安は各手順書 |
| Claude Code | `claude` CLI を導入してログイン済みであること（`claude --version`）。依頼の相手は Claude Code（主な入口）です。CLI（補助）は Claude Code を介さずに直接実行できます。`make doctor` は Claude CLI の有無を `claude_cli` として表示します |
| 同時実行 | 学習は同時 1 件。起動するモデルは最大 2（Blue / Green）。**ケースを並行して学習しない** |
| ポート | 8000 router、8101 Blue、8102 Green、8200 review、5001 MLflow。使用中なら起動を拒否する（他のプロセスには触れない） |

作業はすべてこのプロジェクトのディレクトリで行います。以降のコマンドは、そこからの相対です。

## 4. Claude Code の使い方（共通）

### 4.1 三つの使い方

| 使い方 | 何をするか | 対象 |
|---|---|---|
| **A. 対話セッション** | プロジェクトで `claude` を起動し、手順を自然文で依頼する。Claude Code がコマンドを実行し、終了コードと要約を報告する | 6 ケース全部 |
| **B. 実験ループ** | `factory experiment run <case> --proposer claude`。Claude が**仮説（調整するパラメータと期待）だけ**を提案し、Factory が学習・devでの比較・停止判定を行う | `anomaly_demo`、`forecast_demo` のみ |
| **C. 開発ループ** | `factory loop <TASK>`。リポジトリのタスク（コードの変更）を Claude に回させる | ケースの運用ではなく**この工場自体の開発**。この手順書では扱わない |

`fraud_demo`・`recommendation_demo`・`vision_demo`・`nlp_demo` に B を実行すると拒否されます（`reason: case_not_supported`、終了コード 64）。`fraud_demo` での拒否は実機の記録で確認済みです（`tune run fraud_demo` の記録。○）。`experiment run` も同じ判定をコードで行います（△）。パラメータは `pipelines/<case>/params.yaml` にありますが、これらのケースでは対話セッション（A）か人が変更を検討します。

### 4.2 対話セッションの始め方（A）

```bash
cd <このプロジェクト>
claude                      # 起動時にフックが、作業ルールと対象タスクを読むよう促す
```

最初の依頼の型です（ケース名だけ置き換えます）。**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：このプロジェクトの作業ルールに従って、（ケース名）ケースを小さい資源の設定（lite）で構築して。診断、環境の構築、データの取得、データの検査と分割、高速検査、小さな縦断確認の順に、1 つずつ実行し、各手順の成功・失敗と所要時間を表で報告して。失敗は成功と書かず、原因と再現手順を示して。生のデータ行・SMS・画像・ラベルは会話に出さないこと。ネットワークを使う手順は、実行の前に私に確認して。

依頼のコツです。

- **コマンドを 1 つずつ、終了コード付きで報告させる。** 「うまくいった」という要約だけを根拠にしない。判断はコマンドの出力と、完了の証拠で行います（開発者向け：`tasks/`）。
- **ネットワークを使うコマンド（`make setup`・`make fetch`）は、実行前に確認を求める。** Claude Code の権限確認の画面で内容を見てから許可します。
- **集計値だけを読ませる。** 評価の結果は、人が実行した受入評価の評価報告（指標・信頼区間・判定理由）だけを読ませます。データは EDA の報告と manifest だけを使います。
- **失敗は再現ケースにする。** 同じ失敗を無限に再試行させません（最大 3 回の修正、同一失敗 2 回で止める設計です）。

### 4.3 Claude Code にできること・できないこと

| 操作 | Claude Code | 理由 |
|---|---|---|
| `doctor`・`setup`・`fetch`・`check`・`smoke` の実行 | できる | 開発操作の包括許可の範囲 |
| `pipeline run`、`candidate freeze` の実行 | できる | 同上（`freeze` を含む） |
| `acceptance`（受入評価）の実行 | **できない（人が行う）** | 閾値と損失の仮定は人が決めてから、人が操作者 token で実行する（③ 参照）。agent のセッションの中では拒否される |
| `permit actor-add`、`resume`（kill switch の解除） | **できない（人が行う）** | 人が自分の端末で、操作者の token で認証して行う（最初の登録だけは対話端末の確認）。agent のセッションの中では拒否される（[限界](../../runbooks/operations.md#この認証の限界)） |
| `serve` / `demo` の起動、サンプル入力での確認 | できる | ローカルのみ（127.0.0.1） |
| 実験ループ B の提案 | できる（`anomaly_demo`・`forecast_demo`） | ツール無し・集計値だけのプロンプトで、仮説の JSON を返すだけ |
| 評価閾値・損失仮定・データ権利の確定 | **できない** | 人が決める項目。Claude の自己承認は拒否される |
| permit の発行、承認の記録（`report case --approve`） | **できない** | permit の発行は、人の権限の操作者 token を使って人が行う。承認の記録（`--approve`）は人の操作で、role 名が `agent`・`service` なら拒否されるだけ。token は使わず、呼び出し元は認証しない（だから Claude Code に任せない） |
| `ops resolve`（事故の解決） | **できない** | Claude のセッション内（`CLAUDECODE=1` などの agent のセッションの印がある環境）からは拒否される |
| 評価の基準・予算・保護された評価器の変更 | **できない** | 変更は新しい版と独立した検査が要る。候補の合格のために変えない |
| `.factory/**` の編集・削除、`.factory/operator/**` の読取り | **できない** | 拒否。削除の操作権限も agent にはない（開発者向け：`.claude/settings.json`） |
| 受入データ（holdout）の閲覧 | **できない** | 評価器だけが読む |

人の操作（permit・承認・削除）は、**自分の端末で**実行します。Claude Code のセッションの中で `!` で始めるコマンドを使うと、その出力がセッションの記録に入るため、使わないでください。

### 4.4 実験ループ（B）の使い方と費用

`anomaly_demo` と `forecast_demo` だけが対象です。

```bash
uv run factory experiment run anomaly_demo --request req-001 --proposer claude --max-trials 1
uv run factory experiment status --request req-001
uv run factory experiment search --case anomaly_demo --outcome kept
```

- 実行前に `make doctor` と、`claude` が使えることを確認します。
- 費用は**見積もり**で、請求額ではありません。既定の上限は 1 要求あたり推定 2 USD、15 分です。初めて使うときは `--max-trials 1` で始め、費用の見積もりを出力の `budget.used.llm_usd_estimated` で確認します。
- 出力の `final.outcome` は `incumbent_kept`（現状維持）などです。**現状維持は失敗ではありません。** ここでの改善は dev での探索結果で、受入評価の合格ではありません。
- 実行を途中で止めても、同じ `--request` で再開できます（台帳から続きを行う）。
- 終わったループの作業領域は `factory experiment clean [--request <id>]` で消せます（出力・ログ・凍結した仕様・台帳の記録・MLflow の記録は残る）。

`--proposer deterministic`（既定）は Claude を使わず、パラメータの格子か `--hypotheses <json>` の固定リストを順に試します。費用はかかりません。

### 4.5 人の操作と operator token

permit の発行・取消、actor の登録、kill switch の解除（`resume`）、受入評価、review の書出しなど、人が行う操作の一部では、**operator token** が要ります。

- 受入評価は `model_operator` か `evaluation_owner`、permit の発行は `model_operator` か `business_owner` の role が要ります（承認 policy）。1 人で両方を行うなら `model_operator` を登録します。
- actor の登録（`permit actor-add`）は、登録済みの人の token が要ります。まだ 1 つも登録が無いときだけ、対話端末の確認で最初の人を登録できます（[最初の登録](../../runbooks/operations.md#最初の登録操作者が-1-人もいないとき)）。
- agent のセッションの中では、actor の登録・`resume`・受入評価は、token があっても拒否されます。ただし、管理コンソールの操作（kill switch の解除を含む）は認証せず、同じ macOS のユーザーの agent は読める token を使えます（[限界](../../runbooks/operations.md#この認証の限界)）。

- token は、コマンドの引数では渡せません。次のどちらかで渡します。
  1. **推奨**：環境変数 `FACTORY_OPERATOR_TOKEN` を設定せず、自分の端末で実行します。コマンドが `operator token:` と尋ねるので、入力は表示されずに入ります。
  2. 環境変数で渡す場合は、シェルの履歴に残らない方法で設定します（△：未確認）。例：`read -rs FACTORY_OPERATOR_TOKEN` で隠して入力し、`export FACTORY_OPERATOR_TOKEN` で渡し、作業の後に `unset FACTORY_OPERATOR_TOKEN` で消します。
- token は、**プロジェクトの外**に保管してください（`permit actor-add` が token を表示するときの案内と同じです）。
- token を、コマンドの文字列に直接書いたり、`FACTORY_OPERATOR_TOKEN=<token> factory ...` の形でシェルの履歴に残したり、Claude Code の会話や文書に貼ったりしないでください。

## 5. 共通の手順（各手順書のコマンドの意味）

`<case>` を各ケースの ID に置き換えます。

### ① 構築

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：（ケース名）を小さい資源の設定で構築して。各手順を 1 つずつ実行し、成功したか失敗したかを表で報告して。

```bash
make doctor PROFILE=lite          # 診断（setup 前でも動く）
make setup PROFILE=lite           # ネットワーク：uv.lock どおりに依存を入れる
make fetch CASE=<case>            # ネットワーク：許可リストの公開データ・固定モデルを取得して SHA-256 を検査
uv run factory data split --case <case>   # offline：分割して manifest を書く（学習に必要）
make check                        # 静的検査＋速いテスト（offline。先に make console-setup が要る）
make smoke CASE=<case>            # 小さな縦断確認
```

`fetch` は `--offline` を付けると、取得済みのファイルの検査だけを行います（`uv run factory fetch --case <case> --offline`）。

### ② 学習・候補固定

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：（ケース名）を学習して、基準と比較候補を固定し、それぞれの識別子（digest）を控えて。受入評価は人が行うので、実行しないこと。
> 型：学習と固定の結果を読んで、各工程が最後まで進んだか、固定した候補の由来が欠けずにたどれるかを報告して。判定や合格には触れないこと。

```bash
uv run factory pipeline run --case <case>        # Temporal の workflow（validate→split→features→train→predict_dev。変わらない stage は cache hit）
uv run factory candidate freeze --case <case> --model <model> \
    --request-id req-<case>-1 --reservation-id res-<case>-1
```

- `pipeline run` は、実行した stage と cache hit を報告します。入力が同じなら 2 回目は cache hit になり、約 2.5〜4 秒で終わります（fixture での実測。実データの時間は未記録）。Temporal の起動と worker の起動は、この実行のために自動で行われます（[Temporal の運用手順](../../runbooks/temporal.md)）。
- `freeze` は、学習したモデルを**変更できない候補**にします。出力の `candidate`（`sha256:...`）を控えます。**同じ内容なら同じ digest になります**（`created: false`。△：実機では再固定を確かめていません。仕組みの検査はリポジトリのテストにあります）。
- `--request-id` は改善要求の識別子、`--reservation-id` は予算予約の識別子です。手動で freeze するときは自分で決めた一意の文字列を渡します（このコマンドは台帳の存在を検査しません）。
- 基準（baseline）の候補と、比較したい候補の**両方**を freeze してください。受入評価で差を見るために使います。

### ③ 受入評価（人が実行する）

受入評価は、**人が**実行します。Claude Code は実行しません。実行の前に、閾値と損失の仮定を人が決めて契約に反映しておきます。手順と注意の全体は [受入評価の手順](../../runbooks/acceptance-walkthrough.md) にあります。

判定の流れを示します。合格（pass）は配備の許可ではありません。拒否と inconclusive は、判定が出ない、または根拠が足りない場合です。

```mermaid
flowchart TB
    A["受入評価（人が実行。操作者 token で認証）"]
    V["判定"]
    P["pass：合格（配備の許可ではない）"]
    F["fail：基準を満たさない"]
    I["inconclusive：判定に必要な根拠が足りない"]
    RC["拒否：candidate_code_changed（固定の後にコードが変わった）"]
    RL["拒否：試行の上限（1 候補 1 回・1 要求 2 候補・累計 10 候補）"]
    H1["人が判断：評価報告と Model Card を読んでから permit を出すか決める"]
    H2["人が決める：閾値（threshold_pending のときは未決。閾値を合格のために変えない）"]
    H3["人が決める：再固定（新しい候補）か、固定したコードの復元か"]
    KEEP["現状維持（permit を出さない。正常な結果）"]
    A --> V
    A -->|"今のコードで固定されていない"| RC
    A -->|"上限に達している"| RL
    V --> P
    V --> F
    V --> I
    P --> H1
    I --> H2
    RC --> H3
    F --> KEEP
```

図は判定の流れの要点です。閾値・損失の仮定・再固定は、人が決めます。
```bash
# まず基準を（baseline なしで）。operator token を尋ねます
uv run factory acceptance --case <case> --candidate <基準のdigest> --request-id req-<case>-1 --actor <自分のid>
# 次に比較候補を、基準を指定して
uv run factory acceptance --case <case> --candidate <候補のdigest> --request-id req-<case>-1 --baseline <基準のdigest> --actor <自分のid>
```

- **自分の操作者 token が要ります**（[4.5](#45-人の操作と-operator-token)。role は `model_operator` か `evaluation_owner`）。記録の実行者は、認証した actor の id です。`--actor` は省けます（付ける場合は、認証した id と一致しないと拒否されます）。`make acceptance` でも同じように認証します。
- **今のコードで固定された候補だけを評価できます。** M5 で固定した候補は、M7 でコードを変えたため、今の受入評価では `candidate_code_changed` で拒否される見込みです（△：コードの記述による。M7 では受入評価を実行していません）。再固定（新しい候補。各ケースの holdout の枠は約 8 件残る）か、固定したコードの復元かは、人が決めます。
- 出力は `verdict`（`pass` / `fail` / `inconclusive`）、`reason_codes`、集計指標だけです（行やラベルは出ません）。
- **受入は 1 候補 1 回、1 要求あたり 2 候補まで、同じ holdout の累計は 10 候補までです。** 試行の回数を使い切ると、それ以上は評価できません。気軽に何度も回さないでください。
- `threshold_pending` は、人が評価閾値を決めていないことを意味します。**閾値を決めるまで、多くのケースは `inconclusive` になります。** 合格にするために閾値を変えないでください。
- 合格は配備許可ではありません。

### ④ 試す（permit なしで 1 候補を動かす）

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：固定した候補を試しに起動したい。起動し続ける操作は別の端末で私が行い、止めるのも私が行う。あなたは起動後の応答（準備できた状態か、合成の入力への予測の応答の形）の確認だけを担当して。応答の中身は品質の証拠ではないと添えること。

```bash
uv run factory serve --candidate <digest> --port 8101       # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz                          # {"status":"ready",...}
uv run --frozen python scripts/user/case_sample_request.py <case> > /tmp/req.json   # 合成のサンプル入力
curl -s -X POST http://127.0.0.1:8101/v1/predict -H 'content-type: application/json' -d @/tmp/req.json
```

- 入力は `{"records": [ {...}, ... ]}` の形です。応答は `{"candidate": ..., "predictions": [...]}`。
- サンプル入力は**すべて合成値**で、モデルが応答することだけを示します。**応答の中身（スコアや分類）は、モデルの品質の証拠ではありません。**
- 推論は `.factory/control.sqlite` に記録されてから応答されます（記録できなければ 503）。ここで試した推論の記録も、保持期間（30 日）の対象です。
- 同じ `Idempotency-Key` ヘッダでの再送は、同じ結果を返します。違う入力で再利用すると 409 です。
- 説明（診断用）：`POST /v1/explain`（同じ本文）、またはコマンドで `uv run factory explain local --candidate <digest> --input record.json`（本文ではなくレコード 1 件の JSON）。説明は因果や合否の根拠ではありません。

### ⑤ 人の承認（permit）

人が、別の端末で行います。token の渡し方は [4.5](#45-人の操作と-operator-token) を参照してください。

```bash
uv run factory permit actor-add --actor-id <自分のid> --role model_operator   # token は1回だけ表示。対話端末のみ
uv run factory permit serve                                                  # 127.0.0.1:8200 の review 画面とAPI
uv run factory permit show --report <評価報告のdigest> --card model-card.md   # 審査資料。--review に渡す digest も表示
uv run factory permit issue --report <評価報告のdigest> --review <showのdigest>   # operator token が要る
```

| コマンド | 印 | 注意 |
|---|---|---|
| `uv run factory permit actor-add --actor-id <自分のid> --role model_operator` | ○ | token は一度だけ表示され、対話端末でだけ作れる。非対話で実行すると終了 64 で拒否（M7 の記録）。同じ actor の既存の token がある場合は `create a new token for <id> (<role>)? an existing one stops working [y/N]` と確認し、yes にすると既存の token は使えなくなる（記録の表示文言）。登録済みの actor がいるときは、人の operator token も尋ねる（△：記録は認証の追加より前） |
| `uv run factory permit serve` | △ | 127.0.0.1:8200 の review 画面と API。M7 では `make demo` が 8200 で review を起動したことだけ確認（○）。`permit serve` の直接の実行は未実行 |
| `uv run factory permit show --report <評価報告のdigest> --card <file.md>` | △ | 未実行。審査資料と `--review` に渡す digest を表示する |
| `uv run factory permit issue --report <評価報告のdigest> --review <showのdigest>` | △ | 未実行。operator token が要る |

評価報告の指標・信頼区間・判定理由と Model Card を読み、**性能が上がっていない・`inconclusive` なら permit を出さず、現状維持にします。** 手順の詳細は [operations](../../runbooks/operations.md#人の承認)・[acceptance-walkthrough](../../runbooks/acceptance-walkthrough.md)。

### ⑥ 配備

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：デモの入口は起動し続ける操作なので、別の端末で私が起動する。配備の許可が無いうちは、配備せずに人の承認を待つ状態で止まっているはずなので、あなたはその状態と待っている理由の確認だけを担当して。配備の許可には触れないこと。

**最初の配備は `release deploy` ではなく、`make demo`（supervisor が行う）です。** permit を出した後に、この順で行います。

```bash
make demo CASE=<case> PROFILE=lite                  # 最初の配備：MLflow→review→worker→router の順に起動（常駐）。permit が無いと waiting_human で待機
uv run factory release deploy --case <case> --candidate <digest> --permit <permit-id> --shadow-input <parquet>   # 2 回目以降の切替（記録された release がある場合）
uv run factory release status --case <case>
uv run factory release rollback --case <case> --reason "<理由>"      # 前のリリースへ戻す
```

`make demo` は permit が無いと**配備せず**、`waiting_human`（終了コード 75）で止まります。これは故障ではありません。`--shadow-input` は入力レコードの Parquet です。

- 実機の記録（○）：permit が無い状態で最初の `release deploy` を実行すると、終了コード 64 で `anomaly_demo has no recorded release: the first release is served by the supervisor` と拒否されました。
- 実機の記録（○）：配備の前の `release status` は `deployed: null`、`consistent: false` を返します。コードでは、`consistent` は配備の記録と router の経路が同じ release を指すときだけ `true` になります（△：記述。配備後の表示は M7 の記録に無い）。
- `release deploy` は Green を起動・検査し、permit の下で route を切り替え、Blue を drain します（△：切替の実行は M7 の記録に無い）。

### ⑦ 運用

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：（ケース名）の運用の状況をまとめたダッシュボードを作って、出力の場所を報告して。人手レビューと遅れて届くラベルの判断は人が行うので、あなたは決めないこと。

| 目的 | コマンド | 印 | 注意 |
|---|---|---|---|
| ドリフト検知の基準を作る | `uv run factory drift init --case <case> --reference <parquet> --split dev` | ○ | M7 の記録：anomaly_demo で dev の標本から基準を作成（終了 0） |
| ドリフトを検査する | `uv run factory drift check --case <case>` | △ | 配備された release の online の記録が要る。未実行 |
| 遅れて届いたラベルを入れる | `uv run factory feedback submit --file <json>` | △ | 未実行。予測の記録と認証が要る |
| 人手レビューを依頼する | `uv run factory review request --case <case> --kind random_audit --ids <ids.txt> --reason label_shortage` | △ | 未実行。`--kind` は `uncertainty`・`high_risk`・`random_audit` のいずれか |
| 観測・事故の処理（運用ループ） | `uv run factory ops run --case <case> --stream <name> --observations <observations.jsonl>` | △ | 未実行 |
| ダッシュボード | `uv run factory dashboard build` | ○ | M7 の記録：`.factory/reports/dashboard/` に HTML と CSV・JSON を作成（終了 0） |
| 1 件の推論を、リリース・候補・実行・データまでたどる | `uv run factory dashboard trace <prediction_id>` | △ | 未実行 |

（印は § 1 の見方のとおり。この表の ○ は M7 の実機確認の記録によるもので、fixture の project での実行です。）

ドリフトは診断の起点であり、それだけで再学習や昇格はしません。

### ⑧ 停止

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：工場の動作をすべて止めて、停止の記録（kill switch）が立ったことを報告して。解除は、原因を確かめてから人が決めるので、あなたは解除しないこと。

| 目的 | 操作 | 後始末 |
|---|---|---|
| `make demo` / `factory serve` を止める | そのターミナルで Ctrl-C | なし |
| 工場全体を止める（緊急停止） | `make stop`（`uv run factory stop --reason "<理由>"`） | 所有するプロセスだけを止め、状態は残る。**kill switch が残る**ので、再開前に人が `uv run factory resume --reason "<理由>"`（operator token が要る）。常駐の Temporal server と worker は止まらない。止めるには `uv run factory temporal worker --stop` と `uv run factory temporal stop`（実機の記録で確認） |
| クラッシュ・再起動のあと | `uv run factory reconcile` | 中断した job・予約・成果物を台帳に合わせて整理する |

停止中（kill switch）は、次の step を始めません。終了コードは、ケースの手順（`report case`）が 77、探索・実験の loop（`tune`・`experiment`）が 75 です。解除は原因を確認してから、人が `uv run factory resume --reason "..."`（operator token が要る）で行います。

## 6. 削除（共通）

**削除は人が、自分の端末で行います。** Claude Code には依頼しません（`.factory/**` の編集は拒否され、削除の操作権限も agent にはありません）。削除の前に、必ず次を確認してください。

1. **サービスを止める**（`make stop`、または Ctrl-C）。`ps` で `factory` のプロセスが残っていないこと。
2. **何を消すのかを見る。** `du -sh .factory/*` で、消す場所のサイズを確認してから消す。
3. **消してよいもの・消してはいけないものを分ける**（下の表）。

### 6.1 削除の段階

軽い順です。**段階 2 以降は取り消せません**（再取得・再学習で戻せるのは派生物だけで、記録は戻りません）。
削除の段階を、軽い順に示します。段階 2 以降は取り消せません。戻せるのは、再取得や再学習で作り直せる派生物だけです。下の表の「戻せるか」の欄が正本です。

```mermaid
flowchart TB
    S0["前に：サービスを止め、消す場所のサイズを確かめる"]
    S1["段階 1：実験の作業領域（台帳と MLflow の記録は残る）"]
    S2["段階 2：期限切れの記録（tombstone が残り、戻せない）"]
    S3["段階 3：ケースの学習結果（作り直せる。固定した候補は残る）"]
    S4["段階 4：取得データとモデル（make fetch で取り直せる）"]
    S5["段階 5：.factory 全体（戻らない。証拠も消える）"]
    S6["段階 6：.venv（make setup で作り直せる）"]
    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6
```


| 段階 | 消すもの | 方法 | 戻せるか | 確認状況 |
|---|---|---|---|---|
| 1. 実験の作業領域 | 終わった実験ループの workspace（古い DVC の cache を含むことがある） | `uv run factory experiment clean [--request <id>]` | 出力・ログ・台帳・MLflow の記録は残る | ○（M7 の記録 C28） |
| 2. 期限切れの記録 | 30 日を過ぎた推論・feedback の記録、7 日を過ぎた入力 payload | `uv run --frozen python -m mlops_factory.lifecycle ttl`（件数を表示）→ `... lifecycle audit`（残存の監査。あれば終了 1） | 戻せない（tombstone が残る） | ○（`audit` のみ。M7 の記録 C38：残存なし・終了 0） |
| 3. ケースの学習結果 | `.factory/work/<case>/`（学習・予測の作業ディレクトリ） | `rm -rf .factory/work/<case>` | `pipeline run` で再生成。固定した候補は自己完結の bundle として `.factory/objects` にあり、`serve` はそれを検査して読む（`nlp_demo`・`vision_demo` は埋込みモデル・backbone も bundle に含む） | △ |
| 4. ケースの取得データ・モデル | `.factory/data/raw/<asset>`、`.factory/data/derived/`、`.factory/models/<model>`（ケースごとに各手順書へ） | `rm -rf` | `make fetch CASE=<case>` で再取得（固定した SHA-256 で検査される設計）。`fetch --offline` で結果を確認 | △ |
| 5. すべての実行時の状態 | `.factory/` 全体（台帳・MLflow・候補・証拠・監査記録を含む） | `rm -rf .factory` | **戻らない。** permit・評価・承認の証拠も消える。検証用環境を捨てるときだけ | △ |
| 6. 環境 | `.venv`（依存） | `rm -rf .venv`、再構築は `make setup` | 再構築できる（ネットワーク） | △ |

### 6.2 消してはいけないもの

次は、候補・評価・承認の**証拠**です。削除する手段は提供されておらず、消すとあとから検証できなくなります。ケースを片付けるだけなら残してください。

| 場所 | 中身 |
|---|---|
| `.factory/control.sqlite` | 台帳（予算・承認・イベント・監査の連鎖） |
| `.factory/objects/sha256/` | 固定した候補と評価報告（内容で識別） |
| `.factory/evidence/`、`.factory/lineage/`、`.factory/reports/` | 証拠・由来・報告 |
| `.factory/mlflow/` | 実験とモデル登録の記録 |
| `.factory/operator/` | 受入データ（holdout）と鍵。agent には見せない |
| `tasks/evidence/`、`docs/` | プロジェクトの完了証拠と文書（開発者向け） |

### 6.3 削除後の確認

```bash
uv run factory fetch --case <case> --offline   # 取得データを消した場合：残りの検査（消したものは未取得と出る）
uv run --frozen python -m mlops_factory.lifecycle audit   # 期限切れの記録が残っていないか
make doctor PROFILE=lite                         # 環境の診断
```

### 6.4 その他の残り

- **Claude Code の会話記録**は、プロジェクトの外（ホームディレクトリ以下の、Claude Code の保存先）にあります。この手順書は生データを会話に出さない前提ですが、消したい場合はそこから、自分で削除します。
- Time Machine など `.factory/` の**外のコピー**や、SSD のブロックの上書きには、削除は届きません。
- 削除した予測や label で作った学習済みモデル・評価は、削除ではなく**失効**として記録されます（モデル自体は消えない）。詳細は [retention](../../runbooks/retention.md)。

## 7. 困ったとき

| 症状 | 原因・対処 |
|---|---|
| `make demo` が `waiting_human` で止まる（終了 75） | permit が無い。仕様。`factory serve` で試すか、人が 5 章の⑤を行う |
| `release deploy` が `the first release is served by the supervisor` で拒否される（終了 64） | 最初の配備は `make demo`（⑥）で行う。permit を出してから `make demo` を実行する |
| `factory serve` が終了 75 で止まる | port が使用中（`refused to start: port ... is already in use`）。`--port` を変える。終了 75 は `waiting_human` と同じ値 |
| `make stop` の後も Temporal が動いている | 常駐の server と worker は `make stop` で止まらない。`uv run factory temporal worker --stop` と `uv run factory temporal stop` で止める |
| 「停止中」で次が進まない（終了 77。ケースの手順。探索・実験の loop は 75） | kill switch。原因を確認して `uv run factory resume --reason "..."` |
| ポート使用中で起動しない | 他プロセスを止めずに失敗する。`lsof -nP -iTCP:8101 -sTCP:LISTEN` で持ち主を確認。`--port` / `--router-port` で変更 |
| `acceptance` が `inconclusive` | 閾値が未決（`threshold_pending`）、標本が少ない（`slice_too_small`）など。理由コードを読む。閾値を変えて通さない |
| `acceptance` が `candidate_code_changed` で拒否される | 候補を固定した後にコードが変わった。M5 の候補はこの状態になる。再固定（新しい候補）か、固定したコードの復元かを人が決める（[受入評価の手順](../../runbooks/acceptance-walkthrough.md)） |
| `acceptance` が拒否する（上限） | 試行回数の上限（1 候補 1 回、1 要求 2 候補、同じ holdout 累計 10）に達している |
| `experiment run` が `case_not_supported`（終了 64）で拒否される | `anomaly_demo`・`forecast_demo` 以外。対象外は仕様 |
| `fetch` が失敗する | ネットワークと許可リスト。`--offline` で取得済みの検査だけを行える |
| クラッシュ後に状態が不明 | `uv run factory reconcile`。手順は [control-ledger](../../runbooks/control-ledger.md) |
| 検査が落ちた（開発者向け） | 失敗は再現ケースにする。[failure-regression](../../../dev/runbooks/failure-regression.md) |

## 8. この手順書の限界

- 確認した環境は 1 台の Apple M5 Max（`lite`）です。Intel Mac、`standard`・`extended`、MPS は未確認です。
- 配備（⑤⑥）と削除（⑨）は、実行していない記述（△）を含みます。**初めて実行するときは、1 ケースだけで、結果を確認しながら進めてください。**
- 6 ケースの受入評価は、M5 の記録ではすべて閾値が未決で `inconclusive` でした（M5 の記録）。permit は 1 件も出ていません。（開発者向け：[ADR-0065](../../../dev/adr/0065-m5-results.md)）
- このリポジトリの環境では、M5 で各ケース少なくとも 2 候補（基準と比較候補）の受入評価を行っています。同じ holdout の累計 10 候補の上限のうち、その分は使用済みです。新しい環境では 0 から数えます。M5 の候補は、M7 でのコードの変更により、今の受入評価では拒否されます（③ を参照）。
- 学習の所要時間は、実データでは記録していません。fixture（合成データ）での実測では、初回の `pipeline run` が約 13 秒、cache hit の再実行が約 2.5〜4 秒でした（○）。初回は各ケース分かかります。
