# 契約・証拠・リネージ

> CLAUDE.md §6 から分割（2026-11-14）。目的・制約の正本の一部であり、要約はCLAUDE.mdにある。

6種類の契約をPydanticとJSON Schemaで検証する：業務（目的・損失・禁止用途）、データ（列・ラベル・時間・権利）、実験（仮説・探索範囲・予算）、評価（指標・分割・改善幅・スライス）、配備（SLO・互換性・復旧）、自律性（主体・操作・停止・送信先）。不明値は`unknown`と所有者・解決タスクを持たせ、依存する操作だけを停止する。

主要成果物を次のように分離する。

| 成果物 | 必須内容・不変条件 |
|---|---|
| `DataManifest` | source/license、ファイルdigest、schema、row ID、split、変換、時刻の意味、除外行と理由 |
| `TrialSpec` / `RunRecord` | 反証可能な仮説、baseline、変更、seed、予算予約、入力参照、device、実費、失敗分類 |
| `CandidateManifest` | source snapshot、uv.lock、DVC lock、データ/分割/変換/モデル/入出力schemaのdigest、run ID、環境、推論設定 |
| `EvaluationReport` | 対象candidate、評価契約/評価器/データのdigest、比較先、指標・CI・スライス・件数、pass/fail/inconclusive |
| `ReleasePermit` | candidateと評価証拠、配備対象、期待する現行release、承認主体、期限、取消状態 |
| `ReleaseManifest` | モデル数値version、候補束、前処理、設定、Blue/Greenのslot、route世代、復旧先 |
| `PredictionEvent` | prediction/request ID、task、モデル/candidate/release、route世代、割付、入力参照、出力、latency、status、event time |
| `FeedbackEvent` | prediction ID、ラベル、出典、observed/recorded time、reviewer、版、訂正先、成熟状態 |

候補を先に固定し、評価報告は候補digestを参照し、配備許可は両方を参照する。循環するdigestを作らない。canonical JSON、ファイル列挙規則、SHA-256の計算対象を固定する。変更は新しい版として追加する。行の削除や期限切れによる再現不能も台帳に残す。

OpenLineageのJob/Run/Datasetに、契約・候補・評価・releaseの参照を拡張facetとして結び付ける。MLflowのモデル由来だけで全リネージが揃うとは扱わない。`prediction → release → candidate → run → split → raw data`と、`feedback → review → 新しいsnapshot → 次のrun`を両方向に辿れることを検査する。[OpenLineage object model](https://openlineage.io/docs/spec/object-model/)

**M7で加えた契約の版（実装済み、C03）**：`CandidateManifest`に新しい版`candidate.v2`を追加した（推論backendの記録`inference_backend`、pipelineの由来＝workflow id・stage cache key・code digest。`dvc_lock`は持たない）。experiment契約v2、`pipeline.spec.v1`、`trial.v2`も版として追加した。v1の文書・schema・digestは変えず、M5で固定した候補はv1のまま検証できる。由来を持つ`candidate.v2`はfraud_demoとforecast_demoのbooster候補だけで、他は`candidate.v1`のまま（[m7-results](../dev/report/m7-results.md) 4章）。

**M17で加えた版（V08・V09で実装、`tasks/V08.yaml`・`tasks/V09.yaml`）**：

- `CandidateManifest`の新しい版`factory.candidate/v3`：caseの開いたID（形と予約語）、device、実行先（`local`、imageの内容のdigestを持つ`container`、名前の形のendpoint idを持つ`remote`）、pluginの参照（id・種類・配布物のdigest）。v1・v2は変えない。v3を読むのは全ての版を読む`parse_candidate_any`（`contracts/registry.py`）だけで、受入・固定・配備の読み手はv1とv2を読み、v3は明示して拒む。v3の候補を作る製品の経路もまだ無い。
- stage cacheの鍵の版3（`factory.stage-cache.key/v3`）：環境の事実にOSとarchを入れ、containerの実行ではimageの内容のdigestを持つ実行先のdigestも入れる。手元のmacOS・container・別のimageの記録は互いに一致しない。今までの全ての記録は外れ（`key_changed`）、固定した候補のprovenanceの照合（`uv.lock`のdigest）は以後一致しない（受け入れ済み）。
- 固定したfileの変更の記録：byteを固定する検査（I10・I11・P05・P07・P08）は、保護path`contracts/pins/accepted-changes.yaml`にtaskと人の決定とともに記録した正確なsha256と一致する変更だけを受け入れる。表は`tests/unit/test_accepted_pins.py`が検査し、古くなった項目は失敗にする。`uv.lock`はこの表に無く、I10が受け入れたdigestの履歴を持つ（[ADR-0084](../dev/adr/0084-m17-versioned-changes.md)、[m17-results](../dev/report/m17-results.md)）。
