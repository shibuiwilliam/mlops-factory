# ADR-0069: パラメータ探索にOptunaを使う

- 状態：実装済み（一部）（2026-11-22）。N01–N03はdone。**T07（全件回帰）は2026-11-23に通過した（終了コード0、1036秒）。状態の正本は`tasks/T07.yaml`、結果は`tasks/evidence/T07.json`**。探索の対象はanomalyとforecastだけ（ADR-0069 9）
- 関連：[ADR-0067](0067-m7-plan.md)、[ADR-0068](0068-temporal-orchestration.md)、ADR-0051（実験loop）、[06-evaluation](../../design/06-evaluation.md)
- 仕様：[15-orchestration-and-tuning](../../design/15-orchestration-and-tuning.md)

## 背景

実験loopでは、Claudeが仮説（変更するparamsと期待）を提案し、`loops/experiment/scope.py`の`TUNABLES`の範囲内だけが変更できる。値の選び方は、仮説1件につき1点で、点の探索戦略を持たない。依頼は、パラメータ探索にOptunaを使うこと。

制約は次のとおり。(1)評価基準・予算上限・人が所有する値は、探索のために動かせない。(2)受入データ（holdout）は探索に使えない。(3)profileの試行上限は、lite 3・standard 8・extended 12。(4)同一holdoutの累計10候補という受入の上限がある。

## 決定

1. **役割を分ける。** Claudeは「何を・どの範囲で・何を期待して探すか」（仮説）を提案する。範囲の内側の点はOptunaが選ぶ。反証条件（対応のあるdelta CIの上限が予測した最小効果より小さい）は変えない。
2. **探索空間は`TUNABLES`から作る。** `TUNABLES`の範囲より外・人が所有する値・禁止列・目的変数・ラベル・IDは、探索空間に入れられない（N01-S1）。範囲を広げるには契約の新しい版（C03、experiment契約v2）が要る。
3. **目的関数はdevだけ。** 学習データ内の検証分割で、評価器が再計算した主指標を使う。受入データのpath・digestに触れる試みは拒否する（N01-S2）。
4. **trial = 既存の「試行」。** Optunaのtrial 1回は、学習1件（pipeline workflow 1回）で、profileの試行上限を消費する。上限は**変えない**（lite 3は探索として小さい。上げるかは人の決定。ADR-0067）。
5. **ask/tellで1 trialずつ進める。** studyのstorageは専用のSQLite（`.factory/tuning/<case>.db`）。studyは作業用で、台帳の正本ではない。結果（trialの値・params・状態）は型付きJSONで台帳と実験記録へ書く。pickleを使わない（N01-S4）。
6. **再現。** samplerとseedを契約で固定する。**逐次実行**のときだけ、同じseed・空間・入力でtrial系列が一致することを検査する（N01-S3）。並列実行ではseedの再現を主張しない（並列度を記録する）。trialの実行は、学習が同時1件のため逐次になる。
7. **trialは候補ではない。** 探索の後に、最良のtrialから**候補を1件固定**する。受入は1候補1回・1要求2候補。探索はholdoutを消費せず、報告にtrial数とholdoutの使用回数を別々に載せる（N03-S3）。
8. **過学習の限界を表示する。** 多数のtrialから最良を選ぶと、devの値は楽観的になる（選択による偏り）。Model Cardとコンソールに「探索で選んだ値であり楽観的」と常に書き、dev値を成果として単独で報告しない（N03-S1）。受入評価の結果（人が閾値を決めた後）でだけ効果を判断する。
9. **Claude不使用の経路でも使う。** deterministicな探索（Claudeなし）でもOptunaを使い、Claudeの仮説経路と比較できる。Claudeが仮説を提案する対象は、これまでどおりanomalyとforecast（`devcompare.SUPPORTED`）で、広げない。**（2026-11-22時点：他の4ケース（fraud・recommendation・vision・nlp）への決定的な探索は未実装。`factory tune run`は`case_not_supported`で終了64。決定的な経路もanomalyとforecastだけ。）**
10. **pruner。** 反復して中間値を出すモデル（vision）だけでprunerを使う。HGB・XGBoost・LightGBMは1点の値でprunerを使わない。**（2026-11-22時点：未実装。prunerは使っていない。）**

## 却下した案

| 案 | 却下の理由 |
|---|---|
| Optunaにtrial数の制御も任せる | 停止（改善停滞3回・profile上限・取消）は既存のcontrollerが決める。LLM・探索器の判断待ちにしない（08-harness-loops） |
| Claudeが提案した点を無視してOptunaだけで探索 | 仮説の記録・反証の仕組み（ADR-0051）が失われる。仮説は範囲と期待として残す |
| profileの試行上限をOptunaのために上げる | 予算上限を探索の効果のために変えることになる。人の決定とし、既定は不変 |
| studyを台帳の正本にする | 監査の正本は台帳（保護path）。studyのDBは再生成・破損の可能性がある作業領域 |
| 並列trial | 学習は同時1件（02-mac-runtime）。再現も崩れる |

## 影響

- **依存**：`optuna`をcoreに足す（版はZ01で確認）。
- **契約**：experiment契約v2に`tuning`の節（sampler・seed・trial数の参照先）と、fraud・forecastの許可する変更（表形式モデルのparams）を足す（C03）。v1は変えない。
- **評価**：評価器・受入の規則は変えない。
- **コンソール**：studyの画面（Y05）は、holdoutの値を表示しない。

## 未確認（Z01・N01で確かめる）

使うOptunaの版、SQLite storageでの逐次ask/tellの挙動、`TPESampler`のseed再現の条件、storageの保存形式にpickleが含まれないこと。**設計時点で測定していない。**

## 限界

探索の効果は、liteのtrial 3回では限られる。探索で選んだdev値は楽観的で、受入評価（`inconclusive`が続く間は未確認）の結果ではない。

## 結果（2026-11-22）

### task の状態

| task | 状態 | 主な出所 |
|---|---|---|
| N01（探索空間・study・目的関数） | done | `tasks/evidence/N01.json`（S1〜S4 pass） |
| N02（実験loopへのOptuna統合） | done | `tasks/evidence/N02.json` |
| N03（探索の証拠・再現・過学習の限界） | done | `tasks/evidence/N03.json` |

### 実装した範囲

- 探索空間は各ケースの`TUNABLES`（`loops/experiment/scope.py`）の内側だけ。人が所有する値・禁止列・目的変数・ラベル・IDは入らない（N01-S1）。
- study：専用のSQLite（`.factory/tuning/`）。sampler（TPE）とseedを固定。ask/tellで1 trialずつ。目的関数は学習データ内の検証分割の主指標で、受入データに触れない（N01-S2）。
- 結果は型付きJSONで台帳へ書く（pickleは使わない）。
- `factory tune run｜status｜records｜report`。`tune report --reproduce`は、一致で0・不一致で1・再現できないで2。
- 探索の報告には、dev値を「探索で選んだ値であり楽観的」と書く（N03-S1）。
- **対象はanomalyとforecastだけ。** `factory tune run fraud`などは`case_not_supported`で終了64（N02のintegration test、`tests/integration/test_n02_tuning_loop.py`で確認）。

### 測定した値

| 項目 | 値 | 出所 |
|---|---|---|
| Optuna | 5.1.0（MIT）。SQLite RDBStorage・TPESampler | [m7-spike](../report/m7-spike.md) S2-01、S2-31 |
| 逐次の再現 | 別process2回で15 trialの系列（番号・パラメータ・目的値）が完全一致（seed 11） | S2-31 |
| storageの中身 | 13 table、BLOB列なし、pickleのheaderは0件 | S2-32 |
| 探索の再現（Q05、実探索loop） | 同じseed：一致、exit 0。seed 999：`not_reproducible`、exit 2 | [m7-measurements](../report/m7-measurements.md) 3 |
| N03のtest | 19件通過（記録改竄の不一致を含む） | `tests/integration/test_n03_tuning_evidence.py` |

### 計画との違い・限界

- Claudeの仮説経路と決定的経路は、どちらもanomalyとforecastだけ。他の4ケースには、決定的な探索も入れていない（`case_not_supported`）。
- prunerは使っていない（ADR-0069 10のvisionが対象外のため）。
- 並列trialは実装していない（測定もしていない。並列の再現は主張しない）。
- profileの試行上限（lite 3・standard 8・extended 12）は変えていない。上げるかは人が決める。liteでは探索の効果は限られる。
- 探索で選んだdev値は楽観的で、受入評価の結果ではない。受入の結果（人が閾値を決めた後）でだけ効果を判断する。M7は新しい受入評価を実行していない。
- 既知の所見：N02のcrash point 3件は、同一processの模擬では検査されていた。process killでの検査はQ05で補った（[m7-measurements](../report/m7-measurements.md) F5）。stage cacheの印（`owner_dead`）の解除は実験loopのcontrollerだけが行う。
- 停止条件（改善停滞3回・上限・取消）は既存のcontrollerが決める。

## 履歴

- 2026-11-20：提案。
- 2026-11-22：結果を記録（K05）。N01–N03はdone、当時T07は未実施（2026-11-23に通過）。
