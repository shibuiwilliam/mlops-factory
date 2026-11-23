# 検証報告

> 設計（実装の事実）と実測を分ける。証拠が無い節は「未実施」と書く。生成物であり手で編集しない。

- machine：`arm64`
- platform：`macOS-27.0.1-arm64-arm-64bit`
- python：`3.12.9`

## 1. 設計：実装の事実

### 1.1 要求の充足状況（coverage）

行がverifiedになるのは、taskがdoneで、`tasks/evidence/<ID>.json`が有効で、証拠のsource digestが現在のsourceと一致し、人の判断待ちが無いときだけである。

現在のsource snapshot：`sha256:393b3ca114ebc2599b88a89b40927d36384cd07262068e2bd25e1425fcf971b4`

集計：verified 26、partial 0、not_done 5、human_pending 1、out_of_scope 5

| 要求 | 状態 | 主実装 | 理由（verifiedでない行） |
|---|---|---|---|
| ハーネスエンジニアリング | **verified** | H01–H05、C01–C02、W01–W04 | verified by regression T06 (the evidence of H01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of H02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of H03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of H04 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of H05 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of C01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of C02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of W01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of W02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of W03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of W04 is not on the current code; T06 passed on it) |
| ループエンジニアリング | **verified** | H04、L01–L03 | verified by regression T06 (the evidence of H04 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of L01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of L02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of L03 is not on the current code; T06 passed on it) |
| EDA | **verified** | D03、U01–U06 | verified by regression T06 (the evidence of D03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U04 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U05 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U06 is not on the current code; T06 passed on it) |
| MLパイプライン開発 | **verified** | P01、U01–U06 | verified by regression T06 (the evidence of P01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U04 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U05 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U06 is not on the current code; T06 passed on it) |
| 学習 | **verified** | W02–W03、U01–U06 | verified by regression T06 (the evidence of W02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of W03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U04 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U05 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U06 is not on the current code; T06 passed on it) |
| 評価 | **verified** | G01–G02、S06 | verified by regression T06 (the evidence of G01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of G02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of S06 is not on the current code; T06 passed on it) |
| 実験記録・管理 | **verified** | R01、L01 | verified by regression T06 (the evidence of R01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of L01 is not on the current code; T06 passed on it) |
| モデルレジストリ | **verified** | R01–R02、G03 | verified by regression T06 (the evidence of R01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of R02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of G03 is not on the current code; T06 passed on it) |
| リネージ | **verified** | D02、R02、F01、O01 | verified by regression T06 (the evidence of D02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of R02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of F01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of O01 is not on the current code; T06 passed on it) |
| オンライン推論の実装・起動 | **verified** | S01、S04、U01–U06 | verified by regression T06 (the evidence of S01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of S04 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U04 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U05 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U06 is not on the current code; T06 passed on it) |
| バッチ推論の実装・起動 | **verified** | S03、U01–U06 | verified by regression T06 (the evidence of S03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U04 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U05 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of U06 is not on the current code; T06 passed on it) |
| 推論記録 | **verified** | S02、O01 | verified by regression T06 (the evidence of S02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of O01 is not on the current code; T06 passed on it) |
| A/Bテスト | **verified** | S06、S09 | verified by regression T06 (the evidence of S06 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of S09 is not on the current code; T06 passed on it) |
| Blue-Green Deployment | **verified** | S05、S08 | verified by regression T06 (the evidence of S05 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of S08 is not on the current code; T06 passed on it) |
| フィードバックループ | **verified** | F01、L02 | verified by regression T06 (the evidence of F01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of L02 is not on the current code; T06 passed on it) |
| 説明可能性（追加） | **verified** | E01–E04 | verified by regression T06 (the evidence of E01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of E02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of E03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of E04 is not on the current code; T06 passed on it) |
| テストの実行時間（追加） | **verified** | H07、T02–T04 | verified by regression T06 (the evidence of H07 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of T02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of T03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of T04 is not on the current code; T06 passed on it) |
| ドリフト検知（追加） | **verified** | O02–O03、L02、O01 | verified by regression T06 (the evidence of O02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of O03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of L02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of O01 is not on the current code; T06 passed on it) |
| Human-in-the-loop | **human_pending** | G03、F02 | verified by regression T06 (the evidence of G03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of F02 is not on the current code; T06 passed on it)<br>human decision pending: a person must perform and record the review and approval (runbooks/human-review.md) |
| セキュリティ・責任限界 | **verified** | C02、H02、Q02、R02 | verified by regression T06 (the evidence of C02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of H02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of Q02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of R02 is not on the current code; T06 passed on it) |
| 異常検知 | **verified** | U01 | verified by regression T06 (the evidence of U01 is not on the current code; T06 passed on it) |
| 不正検知 | **verified** | U02 | verified by regression T06 (the evidence of U02 is not on the current code; T06 passed on it) |
| 時系列データ予測 | **verified** | U03 | verified by regression T06 (the evidence of U03 is not on the current code; T06 passed on it) |
| レコメンデーション | **verified** | U04 | verified by regression T06 (the evidence of U04 is not on the current code; T06 passed on it) |
| 画像認識 | **verified** | U05 | verified by regression T06 (the evidence of U05 is not on the current code; T06 passed on it) |
| 自然言語処理 | **verified** | U06 | verified by regression T06 (the evidence of U06 is not on the current code; T06 passed on it) |
| MacBookでの実践 | **verified** | B01–B02、S04、Q03–Q04 | verified by regression T06 (the evidence of B01 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of B02 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of S04 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of Q03 is not on the current code; T06 passed on it)<br>verified by regression T06 (the evidence of Q04 is not on the current code; T06 passed on it) |
| Temporalによるパイプラインの定義・実行（M7） | **not_done** | J01–J05、V04、Q05 | J01 is todo<br>J02 is todo<br>J03 is todo<br>J04 is todo<br>J05 is todo<br>V04 is todo<br>Q05 is todo |
| Optunaによるパラメータ探索（M7） | **not_done** | N01–N03 | N01 is todo<br>N02 is todo<br>N03 is todo |
| 表形式モデル（XGBoost・LightGBM、M7） | **not_done** | M01–M03 | M01 is todo<br>M02 is todo<br>M03 is todo |
| モデル別の推論backendと非同期推論（M7） | **not_done** | C03、V01–V04 | C03 is todo<br>V01 is todo<br>V02 is todo<br>V03 is todo<br>V04 is todo |
| 管理コンソール（M7） | **not_done** | H09、Y01–Y07 | H09 is todo<br>Y01 is todo<br>Y02 is todo<br>Y03 is todo<br>Y04 is todo<br>Y05 is todo<br>Y06 is todo<br>Y07 is todo |
| 法令・規制への準拠 | **out_of_scope** | — | 限界として明記：法令・規制への準拠は保証しない。 |
| 本番の金融不正への有効性 | **out_of_scope** | — | 限界として明記：本番の金融不正に対する有効性は保証しない。 |
| 実利用者のCTR向上 | **out_of_scope** | — | 限界として明記：実利用者のCTRなど事業指標の向上は保証しない。 |
| 因果効果 | **out_of_scope** | — | 限界として明記：因果効果は保証しない。説明・A/B・ローカル再生の成功を因果や実業務での有効性へ読み替えない。 |
| 高可用性（HA） | **out_of_scope** | — | 限界として明記：単一のMacで動かした。可用性の冗長化（HA）はなく、停止・電源断・disk故障からの無停止は保証しない。 |

**この報告は全要求の完了を示さない**：verified以外の行が6件ある（理由は表のとおり）。

### 1.2 Model Card・Data Card

| case | 採否の結論 | Model Card | Data Card |
|---|---|---|---|
| anomaly | `inconclusive_keep_current` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/anomaly/model-card.md` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/anomaly/data-card.md` |
| fraud | `inconclusive_keep_current` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/fraud/model-card.md` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/fraud/data-card.md` |
| forecast | `inconclusive_keep_current` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/forecast/model-card.md` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/forecast/data-card.md` |
| recommendation | `inconclusive_keep_current` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/recommendation/model-card.md` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/recommendation/data-card.md` |
| vision | `inconclusive_keep_current` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/vision/model-card.md` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/vision/data-card.md` |
| nlp | `inconclusive_keep_current` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/nlp/model-card.md` | `/Users/shibuiyusuke/tmp/mlops-factory/docs/dev/report/cards/nlp/data-card.md` |

## 2. 実測

### 2.1 caseごとの縦断（setup → doctor → fetch → check → demo → acceptance）

#### anomaly

状態：**waiting_human**（demo: no release permit for anomaly yet）

| step | 状態 | 試行 | exit | 秒 | RSS MiB | 出力のdigest |
|---|---|---|---|---|---|---|
| setup | done | 1 | 0 | 0.455 | 49.2 | `sha256:925778e7a6752f4304a1365a841bda94ef7d8f14588bb9f42ab4bfaf5db85181` |
| doctor | done | 1 | 0 | 0.728 | 212.5 | `sha256:191ae63627ef4ff52d8c38f23a78bc6131c92350571b21db93335ef2100f4830` |
| fetch | done | 1 | 0 | 0.51 | 118.5 | `sha256:4ac0d6dfd47a3bbf2ee403fb10f953c85983f8c5de3d86f3ec812602504bfae0` |
| check | done | 1 | 0 | 9.574 | 371.2 | `sha256:c617d5cd68c72a229aef3329bba09efd2646cefd7a590be7b42ad7f82891f8eb` |
| demo | waiting_human | 1 | -2 | 9.0 | 258.7 | `sha256:8d8000a427c4053bccaa88aa37bc3c40c46e820bdb4e2b0954974d79c0c323aa` |
| acceptance | pending | 0 | — | — | — | — |

#### fraud

状態：**waiting_human**（demo: no release permit for fraud yet; no passing acceptance report for fraud yet: run the pipeline, `factory candidate freeze` and `factory acceptance` first）

| step | 状態 | 試行 | exit | 秒 | RSS MiB | 出力のdigest |
|---|---|---|---|---|---|---|
| setup | done | 1 | 0 | 0.404 | 49.2 | `sha256:fd3eb1a22c61f64e647aeb9a748fa12c482d84dc219f2104fed171672eeffa85` |
| doctor | done | 1 | 0 | 0.809 | 211.9 | `sha256:384db3f599341bd80756728e5ce7b1b9c0c2f20ebc85e8bcccccf9cf769cd3cc` |
| fetch | done | 1 | 0 | 0.45 | 118.8 | `sha256:5455e550622ddaa46d2d389b6ceac7858bb189a1a5c416e4c9871a23fd611b68` |
| check | done | 1 | 0 | 9.187 | 374.7 | `sha256:06c9eac13158f035d3a6d89afbb26f6a1a7143bb5748cea2547e557f10c137f4` |
| demo | waiting_human | 1 | -2 | 4.992 | 258.4 | `sha256:f92a7a7c9c79ff4a2df98a87c14b6d304e6571844885383d8592202739e06631` |
| acceptance | pending | 0 | — | — | — | — |

#### forecast

状態：**waiting_human**（demo: no release permit for forecast yet; no passing acceptance report for forecast yet: run the pipeline, `factory candidate freeze` and `factory acceptance` first）

| step | 状態 | 試行 | exit | 秒 | RSS MiB | 出力のdigest |
|---|---|---|---|---|---|---|
| setup | done | 1 | 0 | 0.411 | 49.1 | `sha256:403fdc44cfed448c771e28d6bb5a844cc2338fea2fa6aebc89309b534d6a930d` |
| doctor | done | 1 | 0 | 0.793 | 212.1 | `sha256:658738fd96d0f3a8467c80b9646cdb65e0bd27c88b85e7c585bd445c3a673bdb` |
| fetch | done | 1 | 0 | 0.459 | 118.8 | `sha256:01e274a221f5a6b08122d55078ec87a666df7e9e8ce69fa8714c4a8486a93bc9` |
| check | done | 1 | 0 | 9.217 | 374.5 | `sha256:06c9eac13158f035d3a6d89afbb26f6a1a7143bb5748cea2547e557f10c137f4` |
| demo | waiting_human | 1 | -2 | 4.972 | 258.2 | `sha256:21d9b5379fe29cbb7323b13ff8fc788540093892e4947752066048ef53112cb7` |
| acceptance | pending | 0 | — | — | — | — |

#### recommendation

状態：**waiting_human**（demo: no release permit for recommendation yet; no passing acceptance report for recommendation yet: run the pipeline, `factory candidate freeze` and `factory acceptance` first）

| step | 状態 | 試行 | exit | 秒 | RSS MiB | 出力のdigest |
|---|---|---|---|---|---|---|
| setup | done | 1 | 0 | 0.449 | 49.2 | `sha256:3ac981694c2bd746edd12d7000cf1a2e521e601bf86195bdcd80a8ad96e1e514` |
| doctor | done | 1 | 0 | 0.796 | 212.2 | `sha256:b2cc0f4c85426382be64c36c4eefe2fa62ba12085414885d1208295f54032f48` |
| fetch | done | 1 | 0 | 0.463 | 118.8 | `sha256:0477043e735a7f8d2d0919f0618c384b0a2acdae69871ee7682222c6ad5a8cf4` |
| check | done | 1 | 0 | 9.27 | 374.6 | `sha256:06c9eac13158f035d3a6d89afbb26f6a1a7143bb5748cea2547e557f10c137f4` |
| demo | waiting_human | 1 | -2 | 4.941 | 258.8 | `sha256:286c8efdd94c649b6c1e62af7563a19c00d6d8fe0b618e20163459fe05ec8a60` |
| acceptance | pending | 0 | — | — | — | — |

#### vision

状態：**waiting_human**（demo: no release permit for vision yet; no passing acceptance report for vision yet: run the pipeline, `factory candidate freeze` and `factory acceptance` first）

| step | 状態 | 試行 | exit | 秒 | RSS MiB | 出力のdigest |
|---|---|---|---|---|---|---|
| setup | done | 1 | 0 | 0.406 | 49.2 | `sha256:7551e9e949d96bd995bb4e712d9b5befa2e30b23f3cae59ef52ddea35d594112` |
| doctor | done | 1 | 0 | 0.791 | 212.2 | `sha256:658738fd96d0f3a8467c80b9646cdb65e0bd27c88b85e7c585bd445c3a673bdb` |
| fetch | done | 1 | 0 | 0.474 | 118.7 | `sha256:3bd82c28e8ced69df518f1f0fd6e992b3bbcd34a1fc36d1dbed1413f379e0304` |
| check | done | 1 | 0 | 9.259 | 375.2 | `sha256:c83e617bbdd7393ed1f2ac0cde2b574a4f898362037d763b79e8f85042d0db48` |
| demo | waiting_human | 1 | -2 | 4.942 | 258.6 | `sha256:0522128bd769ee569b3da7335654f34f8161217f428135888b076b6d1c7d1f85` |
| acceptance | pending | 0 | — | — | — | — |

#### nlp

状態：**waiting_human**（demo: no release permit for nlp yet; no passing acceptance report for nlp yet: run the pipeline, `factory candidate freeze` and `factory acceptance` first）

| step | 状態 | 試行 | exit | 秒 | RSS MiB | 出力のdigest |
|---|---|---|---|---|---|---|
| setup | done | 1 | 0 | 0.422 | 49.2 | `sha256:7551e9e949d96bd995bb4e712d9b5befa2e30b23f3cae59ef52ddea35d594112` |
| doctor | done | 1 | 0 | 0.816 | 212.2 | `sha256:f6cefb605b73228e2317ed5f6503aef2bbc312bd770fb33457b72a97f9d5606e` |
| fetch | done | 1 | 0 | 0.507 | 118.9 | `sha256:60ae98e226bc86b90ba49a6ab07cdd8a4e1eab6bed99d7d5fccea22afbe898d6` |
| check | done | 1 | 0 | 9.238 | 375.1 | `sha256:06c9eac13158f035d3a6d89afbb26f6a1a7143bb5748cea2547e557f10c137f4` |
| demo | waiting_human | 1 | -2 | 5.132 | 258.4 | `sha256:eda05004de1ab04e43a56aa5136a7894c52c6ceca86a87ae2638306c343af7f7` |
| acceptance | pending | 0 | — | — | — | — |

### 負荷・資源・再現性の実測（Q03）

**未実施**：証拠がない。この節の内容は未確認である。

### 故障試験（crashと整合性）（Q01）

**未実施**：証拠がない。この節の内容は未確認である。

### 隔離・セキュリティ検査（Q02）

**未実施**：証拠がない。この節の内容は未確認である。

### 2.5 実Claudeの費用

**未実施**：実Claudeのloopの費用記録がない。

## 3. 未達・未実施・人の判断待ち

- **human_pending** Human-in-the-loop：verified by regression T06 (the evidence of G03 is not on the current code; T06 passed on it)；verified by regression T06 (the evidence of F02 is not on the current code; T06 passed on it)；human decision pending: a person must perform and record the review and approval (runbooks/human-review.md)
- **not_done** Temporalによるパイプラインの定義・実行（M7）：J01 is todo；J02 is todo；J03 is todo；J04 is todo；J05 is todo；V04 is todo；Q05 is todo
- **not_done** Optunaによるパラメータ探索（M7）：N01 is todo；N02 is todo；N03 is todo
- **not_done** 表形式モデル（XGBoost・LightGBM、M7）：M01 is todo；M02 is todo；M03 is todo
- **not_done** モデル別の推論backendと非同期推論（M7）：C03 is todo；V01 is todo；V02 is todo；V03 is todo；V04 is todo
- **not_done** 管理コンソール（M7）：H09 is todo；Y01 is todo；Y02 is todo；Y03 is todo；Y04 is todo；Y05 is todo；Y06 is todo；Y07 is todo

## 4. 限界（この検証から保証しないこと）

- 未確認の環境：検証した機種・OS・profile以外（他のMac機種、Intel Mac、extended profile）で動くことは確認していない。
- A/Bテストの応答は合成である。割付・SRM・解析の機構は確かめたが、実利用者の反応や効果は測っていない。
- 不正検知の取引は独自に合成したデータである。実取引の分布・不正の手口・ラベルの遅れとは一致しない。
- 受入のholdoutは公開benchmarkに由来し、そのrowは既に公開されている。未知の将来分布での性能を示さない。
- nativeの隔離は同一UIDの論理分離にとどまる。悪意ある候補やagentに対する強い境界ではない（強い隔離は別のisolated profileで検査する）。
- 単一のMacで動かした。可用性の冗長化（HA）はなく、停止・電源断・disk故障からの無停止は保証しない。
- 法令・規制への準拠は保証しない。
- 本番の金融不正に対する有効性は保証しない。
- 実利用者のCTRなど事業指標の向上は保証しない。
- 因果効果は保証しない。説明・A/B・ローカル再生の成功を因果や実業務での有効性へ読み替えない。
