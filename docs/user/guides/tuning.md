# パラメータ探索の手順書（Optuna。anomaly_demo と forecast_demo）

改善要求に対して、パラメータの値を範囲の中から探す手順です。探索には Optuna を使います。**探索の結果は候補ではありません。** 探索で選んだ値は、dev の評価では楽観的になります。効果の判断は、人が閾値を決めた後の受入評価でだけ行います。

確認状況は[末尾](#7-確認状況)にあります（◎ テストまたは記録が実行、○ 手作業の記録（M7）で確認、△ 記述のみ）。

## 1. 何ができて、何ができないか

| 項目 | 内容 |
|---|---|
| 対象のケース | **`anomaly_demo` と `forecast_demo` だけ**。他のケースに実行すると、`case_not_supported`（終了 64）で拒否されます（◎ 試験で確認）（開発者向け：`tests/integration/test_n02_tuning_loop.py`） |
| 探す範囲 | 各ケースの実験の契約（`contracts/cases/<case>/`）で許された範囲だけ。人が決める値（アラート率の上限、損失の仮定、`ham_fpr_cap` など）、禁止された列、目的変数、ラベル、ID は探せません |
| 目的の値 | dev の検証分割での主指標（評価器が再計算した値）。**受入データ（holdout）は使いません** |
| 試行の上限 | 1 つの改善要求あたり、profile ごとの上限：`lite` 3、`standard` 8、`extended` 12。上限は探索のために変えません |
| 停止 | 改善が 3 回止まったとき、上限に達したとき、取消（kill switch）のとき。停止は既存の controller が決めます。kill switch で止まったときの終了コードは 75 です |
| 同時実行 | 学習は一度に 1 件。各試行は 1 つの pipeline（Temporal の workflow）として実行され、その中で workspace ごとの dev server を起動して止めます |

## 2. 実行

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「設備の異常検知の探索を、決定的な提案者で、試行の上限を小さくして回して。終わったら、成功したかと、現職を維持したか採用があったかを報告して。」

```bash
uv run factory tune run anomaly_demo --request req-anomaly-tune-1
uv run factory tune run forecast_demo --request req-forecast-tune-1 --profile lite --trials-per-range 3
```

主なオプション（`--help` で全部確認できます）：

| オプション | 既定 | 意味 |
|---|---|---|
| `--request <id>` | 必須 | 改善要求の識別子。同じ id で再実行すると、続きから再開します |
| `--profile` | `lite` | `lite` / `standard` / `extended`。試行の上限を決めます |
| `--model` | 契約の比較モデル | 探索の対象にするモデル |
| `--proposer` | `deterministic` | `deterministic`（Claude を使わない。費用は無い）または `claude`（Claude CLI の仮説を使う。費用がかかる） |
| `--hypotheses <json>` | なし | 決定的な提案者に渡す、範囲の仮説のリスト（JSON） |
| `--max-trials <n>` | なし | 改善要求の試行の上限を下げる（上げることはできません） |
| `--trials-per-range` | 3 | 1 つの範囲から引く点の数。その後、提案者に次を尋ねる |

`--proposer claude` は、Claude CLI（既定 `claude`）を呼びます。費用は見積もりで、請求額ではありません。通常の検査（`make check`）では実行されません。

**探索を途中で止めても、同じ `--request` で続きから再開できます**（台帳から続きを行う）。

動作の確認だけなら `--max-trials 1 --trials-per-range 1` で短く回せます（fixture で exit 0、約 29 秒）。ただし、この設定では記録上、完了した試行が 0 件だったため、**再現の検査（`--reproduce`）は必ず終了 2 になりました**。再現の検査が要るときは、試行を増やしてください（3 章）。

確認：◎ 対象外のケース（`tune run fraud_demo`）が終了 64 で拒否される（`test_n02_tuning_loop.py`）。○ fixture project で `factory tune run anomaly_demo` を実行（exit 0。記録 C23・C24）。△ `factory tune run forecast_demo` を CLI で実行した記録は無い。△ `--proposer claude` の実行（M7 では Claude を呼んでいない）。

## 3. 状態と記録を見る

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「その探索の状態と試行の記録を読んで、試行の数、停止の理由、dev の値に『楽観的』と表示されたかを報告して。探索の値を成果として単独で書かないこと。」

```bash
uv run factory tune status --request req-anomaly-tune-1      # 最新の loop と study の DB の検査
uv run factory tune records --request req-anomaly-tune-1     # 型のある試行の記録（台帳から。study は作業用）
uv run factory tune report --request req-anomaly-tune-1      # 報告（JSON）：回数、採用の連鎖、dev の値、停止の理由、seed と digest、再現の方法
```

`tune report` の出力で見るもの：

- **試行の数と、受入（holdout）を使った回数は別々に出ます。** 探索は holdout を使いません。
- **dev の値は「探索で選んだ値であり楽観的」と表示されます。** 多くの試行から最良を選ぶと、dev の値は実際より良く見えます。dev の値を成果として単独で報告しないでください。
- 停止の理由（改善の停滞、上限、取消）。

### 再現の検査

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「探索の再現の検査をして、結果とその意味（一致・不一致・再現できない）を報告して。不一致や再現できないを成功と書かないこと。」

```bash
uv run factory tune report --request req-anomaly-tune-1 --reproduce
```

記録された点を、新しい study で再び問い合わせて、系列が一致するかを見ます（学習は再実行しません。記録された dev の値を使います）。

| 終了コード | 意味 |
|---|---|
| 0 | 一致した |
| 1 | 不一致（記録と違う） |
| 2 | 再現できない（記録から系列を再現できなかった。例：別の seed で実行した、完了した試行が無い） |

**不一致や「再現できない」を、成功として扱わないでください。**

**再現の検査が成り立つ条件**（M7 の実機記録より）：

- **dev の値を受け取って完了した試行が、少なくとも 1 件**あること。完了した試行が 0 件なら、再現する対象が無く、終了 2 になります（○：`not_reproducible`、`no trial was told a value: there is nothing to reproduce from`）。`--max-trials 1` で実行した記録では、完了した試行が 0 件だったため、必ず終了 2 になりました（○。C26）。
- 試行がすべて `failed`（例：`evidence_insufficient`）でも、値が無いので終了 2 になります（○：fixture で 3 試行とも failed）。
- 終了 0（一致）の経路は、関数の呼出しによるテスト（N03・Q05）で確かめました。同じ seed は一致（終了 0）、別の seed は `not_reproducible`（終了 2）でした。**実機の記録では、CLI で終了 0 を出す経路は確かめていません。** 利用者の CLI で、実データの試行に対して一致を確かめた記録もありません（△）。

確認：◎ 同じ seed で一致（終了 0）、別の seed で `not_reproducible`（終了 2）、記録の改竄で不一致（終了 1）を、試験（19 件）と Q05 の実測で確認。◎ `tune status` と `tune records` は試験が CLI の app で実行（loop の要約と study の検査、型付きの試行の記録）。（開発者向け：`tests/integration/test_n03_tuning_evidence.py`、`tests/integration/test_n02_tuning_loop.py`）

## 4. 探索の結果を使うときの注意

- **探索の loop は、最大 1 つの候補を固定して終わります**（終了 0＝固定した、または改善が無く現職を維持した。改善が無いときは何も固定しません。受入評価は実行しません）。固定した候補は、まだ評価されていません。受入評価（`factory acceptance`）は、1 候補 1 回、1 要求 2 候補、同じ holdout の累計 10 候補までの規則に従います。
- 探索の結果で受入の合否を変えようとしないでください。閾値は人が決めます。
- 探索の対象は、契約で許された範囲の中だけです。範囲を広げるには契約の新しい版と独立した検査が要ります（人の決定）。

## 5. 限界

- 対象は `anomaly_demo` と `forecast_demo` だけです。他のケースの探索は実装していません。
- 並列の試行は実装していません（並列での再現は主張しません）。
- lite の試行上限（3）では、探索の効果は限られます。上限を上げるかは人が決めます。
- 探索で選んだ dev の値は楽観的です。受入評価の結果が出るまで、効果は判断できません。
- dev の陽性が契約の最小件数（50）に届かないと、試行は `evidence_insufficient` で失敗します。M7 の fixture は dev の陽性が 11 件で、3 試行とも失敗しました（○）。実データでの挙動は確認していません（△）。
- 再現は、同じ機械・同じ環境での一致です。別の機械や別のライブラリの版では確かめていません。

## 6. 中断・再開・取消

- 中断（Ctrl-C）しても、台帳に記録された試行は残ります。同じ `--request` で `tune run` を実行すると続きから再開します。
- 緊急停止（`uv run factory stop --reason "<理由>"`）は、探索の子プロセスを止め、状態を残します。このとき終了コードは 75 です。再開は、人が `uv run factory resume --reason "<理由>"`（操作者 token が要ります）を実行した後に、同じ `--request` で `tune run` を実行します。
- 止めた試行の状態は台帳に記録されます（`tune records` で確認）。学習は自動では再試行しません（[Temporal の運用手順](../runbooks/temporal.md)）。

## 7. 確認状況

印の意味：◎ 実行、○ 記録、△ 記述（定義は README の「確認状況の印」）。

| 手順 | 印 | 根拠 |
|---|---|---|
| `tune run anomaly_demo`（決定的な提案者） | ○ | fixture project で実行（exit 0。約 29 秒と約 51 秒。記録 C23・C24）。実データでは未確認（△） |
| `tune run forecast_demo`（決定的な提案者） | △ | CLI で実行した記録は無い。同じ実験 loop を `test_n02_tuning_loop.py` が実行（M7 の evidence N02 pass） |
| `tune run fraud_demo` などの拒否（終了 64） | ○ | fixture で実行し、`case_not_supported` で終了 64（記録 C27）。`test_n02_tuning_loop.py` も同じ拒否を確認（◎） |
| `tune report --reproduce`（一致・不一致・再現できない） | ◎ | `test_n03_tuning_evidence.py`、Q05 の実測（関数の呼出しで終了 0・1・2 を確認。CLI の終了 0 の実機記録は無い） |
| `tune report --reproduce`（完了した試行が 0 件。`--max-trials 1`） → 終了 2 | ○ | fixture で実行（記録 C26）。必ず終了 2 になる |
| `tune report`（JSON の報告） | ○ | fixture で実行（記録 C25）。「探索で選んだ値であり楽観的」と表示されることを確認 |
| `tune status`・`tune records` | ◎ | `test_n02_tuning_loop.py`（CLI の app を実行） |
| `tune run` の再開（同じ `--request`） | △ | 記述のみ（台帳からの続き）。M7 の記録では確認していない |
| `tune run --proposer claude` | △ | 記述のみ（M7 では Claude を呼んでいない。費用がかかる） |
