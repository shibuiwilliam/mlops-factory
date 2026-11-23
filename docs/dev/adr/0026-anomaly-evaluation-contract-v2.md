# ADR-0026: 異常検知の評価契約v2とアラート率上限（人の決定の記録）

- 状態：決定（2026-11-15、evaluation_owner・business_ownerとしてlocal-operatorが決定。エージェントは草案と選択肢を示しただけで、値を自己承認していない）
- 対象：`contracts/cases/anomaly/evaluation.yaml`（v1→v2）、`contracts/cases/anomaly/autonomy.yaml`（`human_decisions`）、`pipelines/anomaly/params.yaml`（`train.alert_rate_cap_status`）
- 前提：[ADR-0021](0021-anomaly-adapter.md)（U01）、[ADR-0022](0022-evaluation-gates.md)（G01）、[06-evaluation](../../design/06-evaluation.md)

## 背景

評価契約v1（C02）の`absolute_floor`・`min_improvement`・`non_inferiority_margin`とsliceの非劣性幅は`unknown`（owner：evaluation_owner、resolution_task：G01）だった。設計は「閾値の数値は初回baselineの**dev**測定後、受入集合を開く前に固定する」を求める。U01の実データのdev予測（robust距離baseline）から、G01の`factory eval propose-thresholds --case anomaly --model baseline`で草案を作った（`.factory/reports/evaluation/anomaly/threshold-proposal-v1.json`、sha256:9af4adc04cde1821cfef00412c6860b12991057bb14573d34dbfaa5a450c78ec。集計値のみ）。

| dev（受入集合は未使用） | 値 |
|---|---|
| baseline AP | 0.160（95% CI 0.098–0.239、paired bootstrap 2000回、n=2000） |
| 故障率（無作為なscorerのAPの目安） | 3.4%（故障68件） |
| 草案の規則による値 | floor 0.027、改善幅・非劣性幅 0.037（bootstrap SE 1個分） |
| 設備種別sliceの故障件数 | L 46・M 17・H 5（最小件数50未満のため草案はmarginなし） |

草案のfloor 0.027は無作為水準（約0.034）より低いことを、選択肢を示す際に明示した。

## 決定（人が選択、2026-11-15T00:08:27Z）

1. `absolute_floor: 0.05`：初回baselineは受入APの95% CI下限が0.05以上で合格。devの故障率の約1.5倍で、ほぼ無作為なscorerを拒否する。
2. `min_improvement: 0.037`、`non_inferiority_margin: 0.037`：更新候補は、同じ行のpaired bootstrapの差のCI下限が+0.037を超えたら改善、差のCI上限が−0.037を下回ったら悪化、それ以外はinconclusive。
3. 設備種別slice（type_l・type_m・type_h）は`required: false`（報告のみ）でmarginを持たない。推定値は報告するが判定を止めない。十分な件数の独立データを得たら新しい版で再検討する。
   - 実装：`SliceSpec.non_inferiority_margin`を、報告のみのsliceに限り省略可（`None`）とした（必須のsliceで省略すると検証エラー）。最初は報告のみのsliceにも`unknown`を残したが、操作ポリシーの`blocked_operations`がそれを`approve_release`の阻止として数え、人の決定（判定に使わない）と矛盾したため、marginなしに改めた（`tests/unit/test_policy.py::test_every_case_has_six_valid_contracts`で検出）。
4. アラート率上限5%（business_owner）を承認。`autonomy.yaml`の`human_decisions`に`alert-rate-cap`として記録し、`params.yaml`の状態を`approved_by_business_owner_2026-11-15`にした。損失の仮定（`missed_failure_cost`）は未決定のままで、これは費用最適ではなくレビュー能力の上限である。
5. `ci.max_width`は設定しない（v1と同じく幅の上限なし。CIが広ければ、下限・上限が閾値をまたいで自然にinconclusiveになる）。

v1は`contracts/cases/anomaly/history/evaluation.v1.yaml`に保存した（digest sha256:3a6d28db49fa14650c39311fc15b3c530a47917961f5e6b9d571e6a8864161a6。草案が参照する契約と一致）。v2のdigestはsha256:c107b6bf4f1d589a1b888c9baf275cea538bfca356bf75b4369daf7f5427a3f2。決定の時点で受入評価は一度も実行しておらず、遡及的に書き換えた証拠はない。

## 検討した代替

- floor 0.027（草案の規則）：無作為に近いscorerでもCI下限次第で通り得る。0.098（devのCI下限）：現行baselineと同程度のモデルが同規模のholdoutで約半分しか通らない。人は0.05を選んだ。
- sliceの最小件数を15に下げて必須にする：type_hは依然として不足し、更新がすべてinconclusiveになる。

## 限界と後続

- devの2000行・故障68件からの値であり、受入集合での検出力を保証しない。不足なら`inconclusive`となる。
- anomalyの評価契約v2には`unknown`が残っておらず、評価・配備許可を阻止しない（`blocked_operations`が空）。
- 損失の仮定・データ権利・候補ごとの配備許可は未決定（`autonomy.yaml`）。

## 検証

- `tests/integration/test_quality_gate.py::test_decided_anomaly_contract_v2_makes_decisions`：v2で初回・更新・悪化を判定し、報告のみのsliceと`threshold_pending`で止まらない。
- `tests/integration/test_quality_gate.py::test_pending_thresholds_make_the_gate_inconclusive`：未決定の5ケースは引き続きinconclusive。閾値が未決定の前提の検査は保存したv1を使う。
- `tests/integration/test_anomaly.py::test_threshold_respects_alert_rate_on_dev_and_is_frozen`：承認状態が候補の`inference_config`へ固定される。
