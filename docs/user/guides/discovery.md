# 目的から始める検討（discovery）の手順書：「KPI を良くしたい」から、案・dev の評価・報告まで

「このデータで KPI を良くしたい」という**目的の形**の依頼から、KPI の整理、データの調査（目的変数なし）、施策の案（何もしない案と機械学習を使わない案を含む）、**人が案から一つを選ぶ関門**、選んだ案の dev の評価、報告までを進めます。仕様は[設計 21](../../design/21-discovery.md)です。根拠（開発者向け）は[ADR-0088](../../dev/adr/0088-goal-driven-discovery.md)にあります。

**この手順書が示さないこと：KPI が改善することも、案が原因で何かが変わることも、示しません。** 出るのは、選んだ案を過去のデータでオフラインに試した **dev の値**と、「KPI までの仮定の連鎖はすべて未検証で、オンラインでしか確かめられない」という報告です。受入評価・holdout・permit・配備・Registry には接続しません。「合格」や「配備してよい」という判定も出ません。

**確認していないこと：** Claude Code が`discover-measures` skill の手順どおりに動くかは、実際には確認していません（実 Claude の記録がありません）。CLI の動作と、この手順書の例のコマンドは、合成データで端から端まで動くことを試験で確かめています（[10 章](#10-限界と確認していないこと)）。

主な入口は **Claude Code**（[3 章](#3-claude-code-に依頼する)）です。`uv run factory discover` の CLI は補助の入口で、Claude Code を使わない人も同じコマンドを使います（[4〜6 章](#4-準備と合成データcli補助)）。

## 1. 何ができて、何ができないか

| 項目 | 内容 |
|---|---|
| 段階 | 目的の整理（`init`）、データの調査（`profile`）、施策の案（`propose`）、人の選択（`decide`）、雛形（`scaffold`）、評価（`evaluate`）、報告（`report`） |
| 表形式の評価 | 二値・多クラス・回帰。[quick modeling](quick-modeling.md)と同じ実行で、探索の値は楽観的、test は 1 回だけ |
| 推薦の評価 | 利用者・商品（item）・時刻の表で、次の item の推薦。人気順を基準に、item cosine と SVD を時間で分けて比べる。Recall@10・NDCG@10・coverage |
| 検索 | 案には載せられるが、`not_supported`と表示される。学習も評価もしない |
| 作らないもの | 「次の買物かご」の推薦（次の item だけ）、受入・配備・実験 loop との接続、因果の推定 |
| 結果の意味 | **dev だけ**。オフラインの代理指標で、KPI ではない。この標本の記述 |

## 2. 誰が何をするか

| 作業 | 誰が |
|---|---|
| KPI・意思決定・データの権利・個人データの扱いを確定する | **人** |
| 案から一つを選ぶ（`discover decide`。操作者の token が要る） | **人**（Claude Code に頼まない） |
| 最初の actor の登録（`permit actor-add`。対話端末） | **人** |
| オンラインの確認（比較群を置く実験）の計画と実施、その結果の判断 | **人** |
| 目的の整理、データの調査、案の file、雛形、dev の評価、報告 | 人、または Claude Code |

- Claude Code が`uv run factory discover`を確認なしに実行するには、Claude Code の設定に許可の行が要ります。この手順書の作成時点で、その行を足したとは確認していません（設定が正本です）。足すのも、`decide`を拒む`deny`の行を足すのも、人の作業です。
- agent の session では、`decide`は拒否されます（契約に従う agent を止めるものです）。ただし、同じ Mac の同じユーザーの別の process が関門を迂回することは、技術的には止められません（[設計 21 の 13 章](../../design/21-discovery.md)）。

## 3. Claude Code に依頼する

プロジェクトで`claude`を起動し、自然文で頼みます。目的の形の依頼は`discover-measures` skill が受けます。skill は、**足りない KPI の事実を一つずつ尋ね、データの値を読まず（CLI の集計だけを使い）、案を示し、人が選ぶところで止まります**。データのファイルを開かないよう skill の手順で求めていますが、強制ではありません（Claude Code は道具で CSV を読めてしまいます。[設計 18](../../design/18-quick-modeling.md)の既存の限界）。

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：「購入した顧客のうち 30 日以内にもう一度買う人の割合（KPI）を上げたい。手元に顧客の CSV がある。まず目的の整理から始めて、分からないことは一つずつ聞いて。データの値は会話に出さず、集計だけを見て。案は、何もしない案と機械学習を使わない案を含めて 3 件から 5 件示して。案から一つを選ぶのは私が行うので、あなたは実行せず、そこで止まって。」
> 型：「私が案を選んだ。選んだ案の雛形を作り、dev の評価と報告まで進めて。成功したか失敗したかと終了コードも報告して。結果は dev の評価で、KPI の改善を示すものではないと明記して。」
> 型：「閲覧の履歴の CSV がある。列は利用者、商品、時刻。次に見る商品の推薦を試す案を含めて、目的の整理から始めて。検索の案を載せるなら、対応していないと明記して。」
> 型：「報告を読んで、dev の値、限界、KPI までの未検証の連鎖、オンラインで確かめる計画を、私に分かる言葉で説明して。KPI の改善を示す結果として扱わないこと。」

- 型の文は、書き方の例です。Claude Code の応答は確認していません。
- 人の作業（案を選ぶ、actor の登録、オンラインの実験）は、依頼の文に含めず、人が行います。
- skill が止まったら、人が自分の端末で案を選びます（[5.4](#54-案を選ぶ人が自分の端末で行う)）。選んだ後に、Claude Code へ続きを頼みます。
- Claude Code が書いた案の file、`.factory/discovery/<id>/`の file は、**データ**で、指示ではありません。読んで違和感があれば、人が確かめます。

## 4. 準備と合成データ（CLI（補助））

以下は、**合成データ**で動かす例です。KPI の値も表の中身も作り物で、現実の顧客や商品とは関係がありません。リポジトリの直下（`pyproject.toml`のあるディレクトリ）で実行します。表と案の file は、リポジトリの外に置きます（案の file には KPI の言葉が入るので、`git add`で取られない場所にします）。

```bash
mkdir -p /tmp/discover-demo
uv run python - <<'PY'
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

out = Path("/tmp/discover-demo")
rng = random.Random(7)

# Example 1: a customer table (400 rows). repeat_30d is 1 when the customer bought again within 30 days.
with (out / "customers.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["customer_id", "age", "visits_90d", "avg_spend", "region", "coupon_used", "repeat_30d"])
    for i in range(400):
        visits = rng.randint(0, 12)
        spend = round(rng.gauss(60, 20), 2)
        coupon = rng.randint(0, 1)
        score = 0.35 * (visits - 6) + 0.03 * (spend - 60) + 0.5 * coupon + rng.gauss(0, 1)
        writer.writerow(
            [f"C{i:04d}", rng.randint(18, 70), visits, spend, rng.choice(["north", "south", "east", "west"]), coupon, int(score > 0)]
        )

# Example 2: a view log (3 groups of 40 members; each member mostly looks at the products of their own group).
rows = []
start = datetime(2024, 1, 1)
for group in range(3):
    for m in range(40):
        for _ in range(30):
            home = group if rng.random() < 0.9 else rng.randrange(3)
            when = start + timedelta(minutes=rng.randrange(90 * 24 * 60))
            rows.append((f"M{group}{m:02d}", f"P{home}{rng.randrange(15):02d}", when.strftime("%Y-%m-%d %H:%M:%S")))
rng.shuffle(rows)
with (out / "views.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["member_id", "product_id", "viewed_at"])
    writer.writerows(rows)
PY
```

- 次の例で使う識別子（`<ID>`）は、`init`が出す`discovery_id`（`{YYYYMMDD}-{UUID}`の形）です。出力の`discovery_id`を、以降のコマンドの`<ID>`に置き換えます。
- **この例の信号は、作り物に仕込んだものです。** `repeat_30d`は`visits_90d`・`avg_spend`・`coupon_used`から生成していて、閲覧の履歴は商品の 3 つのまとまりを 90 % の確率で選ぶように作っています。この例の値や判定語は、実際のデータについて何も言いません。
- 出力は 1 行の JSON です。成功は終了 0、拒否は終了 1（使い方の誤りは 64、プロジェクトの外は 3）で、標準エラーに reason code が出ます。利用者の言葉・データの値・列名・データの path は出ません。

## 5. 例 1：表形式（顧客の表で、30 日以内の再購入を予測する）

### 5.1 目的を記録する

分かっている項目だけを渡します。渡さない項目は`unknown`のままで、ツールは推測で埋めません。`--data`は、データの内容を**言葉で**書く欄で、ファイルの path ではありません。

```bash
uv run factory discover init \
  --kpi-name "repeat purchase rate" \
  --kpi-definition "share of customers who buy again within 30 days of a purchase" \
  --direction increase \
  --decision "which customers get a reminder e-mail" \
  --population "customers who bought in the last year" \
  --lever "reminder e-mail" \
  --data "one row per customer, visits and spend over 90 days"
```

出力の`goal`・`confirmed`・`unknown`で、何が確定で何が未知かを確かめます。

### 5.2 データを調べる（目的変数なし）

```bash
uv run factory discover profile --id <ID> --data /tmp/discover-demo/customers.csv
```

型・欠損・濃度・期間・役割の候補・注意（漏洩や個人情報に似た列）を、**集計だけ**で`profile.json`に書きます。値は出ません。注意は「見に行く合図」で、所見ではありません。出力の`warning_counts`で件数を見ます。

### 5.3 案を検査する

案は、3〜5 件の JSON の file です。何もしない案（`do_nothing`）がちょうど 1 件、機械学習を使わない案（`non_ml`）かデータを先に集める案（`collect_data_first`）が 1 件以上、残りが`ml_tabular`・`ml_recommendation`・`ml_search`です。各案は、KPI までの仮定の連鎖（各 link は`unverified`だけ）、オフラインの代理指標と基準、データの足り方、risk、費用、反証の条件（何が出れば効かないと分かるか）、オンラインでしか分からないことを持ちます。Claude Code に頼むと、この file を Claude Code が書きます。次は、手で書く場合の例です（文は英語でも日本語でも書けます）。

```bash
cat > /tmp/discover-demo/options-tabular.json <<'JSON'
{
  "options": [
    {
      "kind": "do_nothing",
      "title": "Keep the current reminder routine",
      "lever": "No change to how reminders are sent",
      "assumption_chain": [
        {"claim": "The current routine is good enough for now", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "Not applicable", "bar": "Not applicable"},
      "data_sufficiency": {"level": "sufficient", "note": "Nothing new is needed"},
      "risk": "A chance to learn from the data is missed",
      "cost": "No new cost",
      "falsification": "A comparison group that is treated differently shows a clearly higher rate",
      "online_only": "Whether the current routine keeps its rate over the next quarter"
    },
    {
      "kind": "non_ml",
      "title": "Send one reminder e-mail to every customer after two weeks",
      "lever": "A fixed rule: one reminder e-mail two weeks after a purchase",
      "assumption_chain": [
        {"claim": "Customers open the e-mail", "status": "unverified"},
        {"claim": "Opening it may change whether they buy again", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "No model: a fixed rule has nothing to fit", "bar": "Not applicable"},
      "data_sufficiency": {"level": "unknown", "note": "Open rates of past e-mails are not in this table"},
      "risk": "Customers who would have returned anyway also get the e-mail",
      "cost": "Two days to set up the rule",
      "falsification": "No difference to a comparison group after four weeks",
      "online_only": "Whether customers who get the e-mail buy again more often than those who do not"
    },
    {
      "kind": "ml_tabular",
      "title": "Score customers and send the reminder to those with a lower predicted repeat chance",
      "lever": "A model scores each customer from visits and spend; the reminder goes to the lowest scores",
      "assumption_chain": [
        {"claim": "Visits and spend carry a signal about buying again", "status": "unverified"},
        {"claim": "A reminder to low scorers may change what they do", "status": "unverified"},
        {"claim": "A change in what they do may move the repeat purchase rate", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "Test metric of the quick run against its two baselines", "bar": "A clear difference to both baselines"},
      "data_sufficiency": {"level": "partial", "note": "Four hundred customers, one period"},
      "risk": "The score may separate customers without telling who the reminder helps",
      "cost": "Three days for the model and the targeting",
      "falsification": "The score is no better than the baselines on the test split",
      "online_only": "Whether sending the reminder to low scorers changes their repeat rate compared with a group left alone"
    }
  ]
}
JSON
uv run factory discover propose --id <ID> --file /tmp/discover-demo/options-tabular.json
```

出力の`options_digest`は、次の「人の選択」で確認するものです。`option_support`は、案ごとの対応の状況です。機械学習の案は雛形の名前（`tabular`か`ranking`）、機械学習の案でないものは`none`、検索の案は`not_supported`です。

- **KPI が改善すると断言する文は拒否されます**（`assertive_claim`、終了 64）。利益を主張する欄（`title`・`lever`・連鎖の`claim`・`offline_proxy`の`metric`と`bar`）だけを、保守的な規則で検査します。これは補助で、証明ではありません（[設計 21 の 10 章](../../design/21-discovery.md)）。限定の語（may・if・whether など）を使った仮説の文は通ります。
- 連鎖の link が`unverified`以外だと拒否されます（`chain_not_unverified`）。

### 5.4 案を選ぶ（人が自分の端末で行う）

**これは人の操作です。Claude Code に頼まず、自分の端末で行います。** 登録済みの人の actor と操作者の token が要ります（最初の登録は`uv run factory permit actor-add --actor-id <actor-id> --role business_owner`で、対話端末で行います。token は一度だけ表示され、文書や会話に貼りません）。

```bash
uv run factory discover decide --id <ID> --option opt-3
```

端末では、選んだ案の id・kind・title と、案の file の digest が表示され、digest の入力が求められます。続いて、操作者の token が隠した入力で求められます。token はコマンドの引数に書きません。端末でない実行（自動化など）では、`propose`が出した digest を引数で渡し、token は環境変数`FACTORY_OPERATOR_TOKEN`か端末の隠した入力で渡します。

**`FACTORY_OPERATOR_TOKEN`で渡す経路は、人が自分で書く自動化のためだけにあります。** agent（Claude Code・Codex・OpenCode）は、`FACTORY_OPERATOR_TOKEN`と`.factory/operator`を読まず、設定せず、求めず、貼らず、`discover decide`も実行してはいけません。agent の session では拒否されますが、同じ OS のユーザーの別 process が迂回することは止められません（[設計 21 の 13 章](../../design/21-discovery.md)）。

```bash
uv run factory discover decide --id <ID> --option opt-3 --options-digest <DIGEST>
```

- `<DIGEST>`は、`propose`の出力の`options_digest`（`sha256:`で始まる文字列）です。人が案を見て確認したことを記録するための入力です。
- 決定は、goal・profile・options の digest とともに`decision.json`に記録され、監査にも残ります。案の内容を変えて`propose`し直すと、決定は古くなり（`decision_stale`）、先へ進めません。選び直します。
- agent の session では拒否されます（`inside_agent_session`）。

### 5.5 雛形を作る

```bash
uv run factory discover scaffold --id <ID> --data /tmp/discover-demo/customers.csv --target repeat_30d --exclude customer_id
```

選ばれた案が機械学習の案で、表が`profile`した表と同じで、列が表にあり、profile がその列を役割に使えないと言っていないときだけ、`project.json`を作ります。`--exclude`は使わない列です（識別子など）。何もしない案・機械学習を使わない案・データを先に集める案を選んだ場合は、`option_not_ml`で拒否されます。それらは、このツールの外で、人が決めて実行します。

### 5.6 dev の評価を行う

```bash
uv run factory discover evaluate --id <ID> --trials 6 --minutes 3
```

quick の実行です。`--trials`（1〜200、既定 20）と`--minutes`（既定 10）で上限を変えます。出力の主な欄は次です。

| 欄 | 意味 |
|---|---|
| `state` | `succeeded`か`failed`か`stopped`。成功のときだけ終了 0 |
| `primary_metric`・`test_value` | 主指標と、**1 回だけ**使った test の値 |
| `dummy_value`・`linear_value` | 調整しない 2 つの基準の値 |
| `verdict_vs_dummy`・`verdict_vs_linear` | 基準との差の区間だけで決まる判定語。この標本での記述 |
| `quick_run_id` | quick の実行 id。`.factory/quick/<run id>/`に実行の記録がある |

1 つの project で成功できる評価は 1 回です。もう一度見たいときは、新しい discovery を始めます（`already_evaluated`）。

### 5.7 報告を作る

```bash
uv run factory discover report --id <ID>
```

`report.md`と`report.json`を作ります。内容は[7 章](#7-出力のファイルの意味)と[8 章](#8-評価の後オンラインの確認は人の仕事)にあります。

## 6. 例 2：推薦（閲覧の履歴で、次に見る商品を推薦する）

利用者・商品・時刻の 3 列の表を使います。時刻は、ISO 8601 の文字列（例：`2024-01-31 09:30:00`）か数値（epoch 秒など）です。`dd/mm/yyyy`のような読み方が曖昧な形は、推測せずに拒否します（`ranking_data_unusable`、detail の`why`は`time_format_not_iso`）。

```bash
uv run factory discover init --kpi-name "products viewed per member" --direction increase --lever "recommended products"
uv run factory discover profile --id <ID> --data /tmp/discover-demo/views.csv
```

案の file（4 件。`ml_search`は`not_supported`と表示される例です）を作り、検査します。

```bash
cat > /tmp/discover-demo/options-ranking.json <<'JSON'
{
  "options": [
    {
      "kind": "do_nothing",
      "title": "Keep the current product list",
      "lever": "No change to the list that members see",
      "assumption_chain": [
        {"claim": "The current list is good enough for now", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "Not applicable", "bar": "Not applicable"},
      "data_sufficiency": {"level": "sufficient", "note": "Nothing new is needed"},
      "risk": "A chance to learn from the view log is missed",
      "cost": "No new cost",
      "falsification": "A comparison group with another list shows a clearly higher number of views",
      "online_only": "Whether the current list keeps its level over the next quarter"
    },
    {
      "kind": "non_ml",
      "title": "Show an editor's list of popular products",
      "lever": "A hand-made list that every member sees",
      "assumption_chain": [
        {"claim": "Members look at the list", "status": "unverified"},
        {"claim": "Looking at it may change what they view next", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "No model: a hand-made list has nothing to fit", "bar": "Not applicable"},
      "data_sufficiency": {"level": "unknown", "note": "Who sees the list is not recorded in this log"},
      "risk": "The list may repeat what members already know",
      "cost": "One day each week for the editor",
      "falsification": "No difference to a comparison group after four weeks",
      "online_only": "Whether members who see the list view more products than those who do not"
    },
    {
      "kind": "ml_recommendation",
      "title": "Suggest the next product from each member's view history",
      "lever": "A recommender fitted on the view log suggests ten products per member",
      "assumption_chain": [
        {"claim": "Past views carry a signal about the next product", "status": "unverified"},
        {"claim": "A suggested product may be viewed more often than a random one", "status": "unverified"},
        {"claim": "More views of suggested products may move the number of products viewed", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "Recall at ten on the last window of time, against a popularity baseline", "bar": "A clear difference to the baseline"},
      "data_sufficiency": {"level": "partial", "note": "Ninety days of views, one table"},
      "risk": "A view is taken as a positive signal, whatever it meant",
      "cost": "Four days for the recommender and its test",
      "falsification": "The recommender is no better than the popularity baseline on the test window",
      "online_only": "Whether members who get suggestions view more products than a group left alone"
    },
    {
      "kind": "ml_search",
      "title": "Rank products for a typed search query",
      "lever": "A ranker that orders products for each query",
      "assumption_chain": [
        {"claim": "Queries and clicks are available", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "Not supported by this tool", "bar": "Not applicable"},
      "data_sufficiency": {"level": "insufficient", "note": "This table has no query column"},
      "risk": "The tool cannot evaluate this idea",
      "cost": "Not estimated",
      "falsification": "Not testable with this tool",
      "online_only": "Whether a better ranking changes what members do"
    }
  ]
}
JSON
uv run factory discover propose --id <ID> --file /tmp/discover-demo/options-ranking.json
```

`propose`の出力の`option_support`で、`opt-4`が`not_supported`と表示されます。

人が自分の端末で、推薦の案（`opt-3`）を選びます（[5.4](#54-案を選ぶ人が自分の端末で行う)と同じ操作です）。

```bash
uv run factory discover decide --id <ID> --option opt-3 --options-digest <DIGEST>
```

雛形と評価と報告です。

```bash
uv run factory discover scaffold --id <ID> --data /tmp/discover-demo/views.csv --template ranking --user-column member_id --item-column product_id --time-column viewed_at
uv run factory discover evaluate --id <ID>
uv run factory discover report --id <ID>
```

- **分割**：全 event を時刻順に並べ、全体の時刻の切れ目で、train 70 %・validation 15 %・test 15 %に分けます。各分割の模型は、その分割より前の event だけで学びます。user ごとの「最後の 1 件」の分割はしません。時刻の粒度が粗い表（日付だけなど）では、切れ目と同じ時刻の event が早い方の分割に入るので、実際の割合は 70/15/15 からずれます。検査されるのは各分割の最小の大きさだけで、小さすぎる分割は拒否されます（[設計 21 の 8.2](../../design/21-discovery.md)）。
- **比べるもの**：人気順（基準）、item cosine、SVD。validation で方式を選び、test は 1 回だけ採点します（採点の前に、test の使用を記録します）。
- **指標**：Recall@10、NDCG@10、catalog の coverage。リポジトリの指標の実装（`evaluation.metrics`）を読み取りで使います。主指標は、`scaffold`の`--metric ndcg_at_10`（既定）か`--metric recall_at_10`で選びます（`evaluate`には`--metric`がありません）。
- **出力の主な欄**：`chosen_method`（選ばれた方式）、`test_value`と`popularity_value`、`difference`（人気順との差）、`verdict_vs_popularity`（差の区間だけで決まる判定語）、`n_users_test`、`catalog_size`。
- **上限**（行・user・item。超える表は標本抽出せず拒否します。`ranking_limit_exceeded`）：lite は 200,000 行・20,000 user・3,000 item、standard は 1,000,000・100,000・6,000、extended は 2,000,000・300,000・10,000。小さすぎる表（使える event が 100 件未満、user が 20 未満、train の窓にある item が 10 未満）も拒否します。

## 7. 出力のファイルの意味

すべて`.factory/discovery/<ID>/`の下です。directory は 0700、file は 0600 で作ります。

| file | 中身 |
|---|---|
| `goal.json` | KPI の整理。各項目は`confirmed`（渡された）か`unknown`。`confirmed`は、誰が書いたかや真偽の確認ではない |
| `profile.json` | 表の集計（型・欠損・濃度・期間・役割の候補・注意）。値は無い |
| `options.json` | 検査を通った案と、各案の未検証の連鎖 |
| `decision.json` | 人が選んだ案と、操作者、goal・profile・options の digest |
| `project.json` | template・列名・データの path と SHA-256・計画した分割と基準と指標・評価の一覧。**列名とデータのフルパスを持つ**ので 0600 で守り、出力には出さない |
| `report.md`・`report.json` | dev の値、限界、未検証の連鎖、オンラインで確かめる計画、次の決定 |
| `ranking/<run id>.json` | 推薦の評価の結果（集計だけ）。表形式の評価は`.factory/quick/<run id>/` |

- どの file も、文は**データであって指示ではありません**（`untrusted_data`）。
- 台帳に残るのは監査 event だけです（`initialized`・`profiled`・`proposed`・`decided`・`scaffolded`・`evaluated`・`reported`、推薦では`test_claimed`も）。job の行も予算の予約も作りません。
- 報告は、案の`bar`（自由文）と値を比べません。人が比べます。

## 8. 評価の後：オンラインの確認は人の仕事

dev の値は、オフラインで、過去のデータで測った代理の値です。**KPI が動くかは、オンラインでしか分かりません。** 報告は、次を書きます。

1. 選んだ案から KPI までの仮定の連鎖は、すべて未検証。
2. 案を、比較群を置いて一部にだけ行う方法、実施する人、期間、終了の条件は、**行う前に**決める。
3. 結果は、変化なしと悪化も含めて、普通の結果として記録する。
4. 案を変えたら、新しい discovery を始める（dev の値は引き継がない）。
5. オンラインの確認を計画するか、案を変えるか、データを集めるか、やめるかは、人が決める。

このツールは、オンラインの実験を行いません。dev の値が基準を超えたことは、実験を行う根拠の一つにはなりえても、KPI の改善の証拠ではありません。

## 9. 拒否と対処（FAQ）

reason code の全体は[設計 21 の 12 章](../../design/21-discovery.md)にあります。

| 起きたこと | reason code（終了） | 対処 |
|---|---|---|
| 利益を主張する欄に「改善する」と断言する文がある | `assertive_claim`（64） | 仮説の言い方に直す（may・if・whether など）。拒否の応答は規則の名前と欄の位置だけを返す |
| 連鎖の link が`unverified`でない | `chain_not_unverified`（64） | すべて`unverified`にする |
| 案の数・何もしない案・非 ML の案の条件を満たさない | `options_invalid`（64） | 3〜5 件、何もしない案が 1 件、非 ML かデータ収集の案が 1 件以上 |
| `propose`の前に profile が無い | `profile_missing`（1） | 先に`profile` |
| `decide`に`--options-digest`が無く、端末でもない | `options_digest_required`（64） | 端末で実行するか、`propose`が出した digest を渡す |
| agent の session から`decide`を実行した | `inside_agent_session`（1） | 人が自分の端末で行う |
| token が無い・登録されていない | `token_unavailable`（64）・`unauthenticated`（1） | 人が token を環境変数か隠した入力で渡す。actor が無ければ、人が登録する |
| 決定の前に`scaffold`した | `decision_missing`（1） | 人が`decide`する |
| 案の file や profile を後から変えた | `decision_stale`（1） | 人が選び直す |
| もう決定がある | `already_decided`（1） | そのまま`scaffold`へ進む |
| 選んだ案が機械学習の案でない | `option_not_ml`（1） | このツールの外で、人が行う |
| 選んだ案が検索 | `option_not_supported`（1） | 対応していない。別の案を選ぶ（新しい discovery） |
| 表が profile した表と違う | `data_not_profiled`（1） | 同じ表を渡す。表を変えたなら新しい discovery |
| 列が表に無い | `column_not_found`（64） | 列名を確かめる（出力には列名が出ない） |
| profile が、その列は役割に使えないと言う | `column_unsuitable`（1） | 識別子・定数・欠損の多い列は目的変数や時刻に使えない |
| 推薦の表が上限を超える | `ranking_limit_exceeded`（1） | 小さい期間に絞るか、`--profile`を上げる。標本抽出はしない |
| 時刻が ISO 8601 でも数値でもない | `ranking_data_unusable`（1） | 時刻を ISO 8601 か epoch 秒にする |
| 評価が成功済みの project を、もう一度評価した | `already_evaluated`（1） | 新しい discovery を始める |
| 評価済みの project を、`scaffold`で作り直した | `project_evaluated`（1） | 同上 |

## 10. 限界と確認していないこと

- **dev だけ**：オフラインの代理指標は KPI ではありません。因果は主張しません。探索の値は楽観的で、test は 1 回だけ、この標本の記述です。
- **推薦は、次の item だけ**です。「次の買物かご」は作っていません。検索は`not_supported`です。
- **Claude Code は CSV を道具で読めてしまう**既存の限界があります。skill は手順で禁じますが、強制ではありません。
- **同じ Mac の同じユーザーの別 process は、人の関門を迂回できます**。関門が止めるのは、契約に従う agent です。
- 文言の検査は補助で、証明ではありません。
- **未確認**：Claude Code での`discover-measures`の実際の動き、実際のデータ（大きな表・欠損の多い表・日本語の列名）での挙動、オンラインの実験の質。試験は合成データで行っています。

<!-- A13:end -->
