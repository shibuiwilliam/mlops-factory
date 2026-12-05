# 受入評価の手順（人が行う）

固定した候補を、人が決めた閾値と損失の仮定で評価し、結果を読んで判断を記録するまでの手順です。**受入評価は人が実行します。** Claude Code は実行しません。

> [!IMPORTANT]
> 受入評価に合格しても、**配備の許可ではありません。** 配備には、人が評価報告を読んだうえで permit を出す必要があります。性能が上がらない・`inconclusive` の場合は、permit を出さず、現状維持が正常な結果です。

## 1. 始める前に確認すること

- **閾値を人が決めている。** 評価の契約（`contracts/cases/<case>/evaluation.yaml`）の閾値が決まっていないと、判定は `inconclusive`（`threshold_pending`）になります。閾値を決めるのは人です。結果を見てから閾値を動かさないでください。
- **損失の仮定を人が決めている。** 業務の契約（`contracts/cases/<case>/business.yaml` の `loss_assumptions`）が unknown のままだと、契約では配備の承認（`approve_release`）を止める項目として扱われます。
- **候補は今のコードで固定されている。** 候補は、固定したときのコードの状態で評価されます。固定したあとにコードを変えると、評価は `candidate_code_changed` で拒否されます（§2）。
- **holdout が今の評価器に固定されている。** M17 で評価器の版を上げました（版 2）。前の版（版 1）の評価器に固定された holdout では、受入評価は `evaluator_changed` で拒否されます（詳細に、固定し直し（re-pin）が要ると書かれます）。M5 で受入評価をした環境では、その holdout は版 1 に固定されています。次の受入評価の前に、人が holdout を今の評価器に固定し直します（§3）。
- **試行の回数に余裕がある。** 下の上限（§4）を確認してください。

## 2. M5 の候補について

M5 で固定した候補は、M5 のときのコードに固定されています。M7 で、そのコードを変えました。そのため、M5 の候補をそのまま受入評価すると、`candidate_code_changed` で拒否される見込みです（△：コードの記述による。M7 では受入評価を実行していません）。

人が次のどちらかを選びます。

- **再固定**：今のコードで、新しい候補を固定して評価する。新しい候補として扱うため、各ケースの holdout の枠は約 8 件残ります（M5 で各ケース 2 件を使用済み。上限は 10）。
- **復元**：M5 のときのコードに戻して、既存の候補で評価する。

どちらにするかは人の判断です。評価の基準を、候補が通るように変えてはいけません。再固定を選んだときも、holdout が版 1 の評価器に固定されていれば、先に holdout の固定し直しが要ります（§3）。

## 3. 手順

**最初に：holdout の評価器の固定し直し（人が行う）。** 受入評価が `evaluator_changed` で拒否され、詳細に re-pin が要ると書かれているときは、その holdout が前の版の評価器に固定されています。固定し直すのは、承認 policy で評価器の変更（`change_evaluator`）を許された人（evaluation_owner）です。Claude Code（agent の役割）には許されていません。人は先に独立の再計算で今の評価器の指標を確かめ、それから固定し直します。固定し直しの `factory` のコマンドはありません（開発者向け：`src/mlops_factory/evaluation/acceptance.py` の `repin_evaluator`、独立の再計算は `src/mlops_factory/evaluation/recheck.py`）。固定し直す前の評価器と評価報告は、書き換えられずに残ります。M17 では固定し直しを行っていません。固定し直すかどうかは人の決定です。

### 3.1 候補を固定する

基準（今のモデル）と比較したい候補の**両方**を固定します。

```bash
uv run factory candidate freeze --case <case> --model <model> --request-id req-<case>-1 --reservation-id res-<case>-1
```

出力の `candidate`（`sha256:...`）を控えます。同じ内容なら同じ digest になります（△：実機では再固定を確かめていません。仕組みの検査はリポジトリのテストにあります）。詳しくは [ケース別の手順書](../guides/cases/README.md) の②を参照してください。

### 3.2 受入評価を行う（人が実行する）

```bash
# 基準を（baseline なしで）
uv run factory acceptance --case <case> --candidate <基準のdigest> --request-id req-<case>-1
# 比較候補を、基準を指定して
uv run factory acceptance --case <case> --candidate <候補のdigest> --request-id req-<case>-1 --baseline <基準のdigest>
```

- 人の操作者 token（role は `model_operator` か `evaluation_owner`）が要ります。実行すると入力を求めます（`FACTORY_OPERATOR_TOKEN` でも渡せます。引数には書きません）。記録には認証した人の id が残ります。`--actor` は省けます（付ける場合は認証した id と一致させます）。`make acceptance` も同じように認証します。agent のセッションの中では拒否します。
- 出力は JSON で、`verdict`（`pass`・`fail`・`inconclusive`）、理由コード（`reason_codes`）、集計指標だけを含みます。行やラベルは出ません。
- 完全な報告は `.factory/reports/evaluation/reports/` に保存されます。

（○：M5 の記録で、6 ケースの受入評価を実行しました。すべて `inconclusive` でした。M7 では受入評価を実行していません。）（開発者向け：[M5 の結果](../../dev/adr/0065-m5-results.md)）

### 3.3 結果を読む

| verdict | 意味 | 次にすること |
|---|---|---|
| `pass` | 定めた基準を満たした | 評価報告と Model Card を読む（§3.4）。配備の許可ではない |
| `fail` | 基準を満たさなかった | 現状維持。理由コードを読む |
| `inconclusive` | 判定に必要な根拠が足りない（閾値が未決、標本が少ない など） | 現状維持が正常な結果。理由を直す場合も、閾値を変えて通してはいけない |

### 3.4 評価報告と Model Card を読む

```bash
uv run factory report cards --case <case> --candidate <候補のdigest> --out <自分の出力先>
```

`--out` は必ず指定してください。既定の出力先は開発の記録の場所です。Model Card の「採否と現状」の欄を読み、評価報告の指標・信頼区間・判定理由と合わせて判断します。

### 3.5 permit は人が出す

合格しても、配備には人が permit を出す必要があります。手順は [運用の手順書](operations.md#人の承認)、operator token の扱いは [ケース別の手順書](../guides/cases/README.md) の 4.5 を参照してください。

## 4. 回数の上限

| 範囲 | 上限 |
|---|---|
| 1 つの候補 | 受入評価は 1 回 |
| 1 つの改善要求 | 2 候補まで |
| 同じ holdout | 累計 10 候補まで |

上限に達すると、それ以上は評価できません。結果が思わしくないからといって、何度も回さないでください。

## 5. 受入データ

受入データ（holdout）は、評価器だけが読みます。Claude Code にも、画面にも表示されません。評価の結果として出るのは、集計された指標と判定だけです。

## もっと詳しく

- 受入評価の設計判断：[ADR-0064](../../dev/adr/0064-final-acceptance-tooling.md)（開発者向け）
- M5 の結果：[ADR-0065](../../dev/adr/0065-m5-results.md)（開発者向け）
- M7 の結果と、M5 の候補の扱い：[M7 の結果](../../dev/report/m7-results.md)（開発者向け）
- 評価器の版 2 と、holdout の固定し直し：[M17 の結果](../../dev/report/m17-results.md)（開発者向け）
