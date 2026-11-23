# ADR-0063: 性能・資源・再現性を測る道具（M5のQ03）

- 状態：採用（2026-11-19、Q03の道具。**実測はまだ行っていない**。主セッションが静かな機械で行い、`docs/dev/report/`に記録する）
- 実装：`src/mlops_factory/bench/`（`load`・`inputs`・`phases`・`slo`・`repro`・`report`・`measure`・`machine`・`stats`・`cli`・`testkit`）
- 検査：`tests/integration/test_bench.py`（受入シナリオQ03-S1〜S4）
- 関連：ADR-0059（M5の計画）、ADR-0029（ローカル実行）、ADR-0030（Blue-Green）、ADR-0003（lock）、`docs/design/02-mac-runtime.md`、`docs/design/06-evaluation.md`

## 背景

M5のQ03は「初期SLOを満たすか」「profileの資源上限に収まるか」「同じCPU・lock・snapshotで再学習して同じ結論になるか」を、会話ではなく記録された事実として示す。testの小さなfixtureは機構を確かめるだけで、性能の証拠にならない。実測は別に行うので、ここでは測る道具と、結果を見た後に基準を動かせない仕組みを作る。

## 決定

### 1. 負荷（`bench load`）：開ループ、予定時刻からの遅延

- 要求`i`は`開始 + i / rate`に予定する。送信用threadが全て使用中でも予定は進み、**遅延は予定時刻から測る**（coordinated omissionを避ける。遅れたサーバが、遅らせた要求を隠せない）。
- warm-upの要求は件数だけ数え、全ての結果から外す。各要求は`予定 + timeout`が期限で、キューで期限を過ぎた要求は送らずtimeoutとする。timeoutは成功にせず、遅延は「諦めた時刻」で入る（下限なので`latency_censored`を記録する）。
- 結果の5xx率は（5xx・他の非2xx・timeout・接続失敗）/ 件数。4xxは別に数え、入力が拒否されたので「正常入力」の測定ではないとして誤差率の判定をinconclusiveにする。
- 対象は`127.0.0.1`/`localhost`のhttpだけ（それ以外は`BenchRefused`）。要求は候補のdev分割から信頼側のbuilder（`explain.specs`）で作る。受入holdoutは読まない。報告に残るのは件数と本文の大きさだけで、レコードは残らない。
- 既定の率と時間は配備契約の`slo.load_rps`・`slo.load_seconds`（tabular 5 req/s、vision・NLP 1 req/s、各120秒）。percentileは最近傍順位（S05のshadow検査と同じ）で、n<20ではp95が最大値であることを`p95_is_max`で示す。補間・外れ値の除外はしない。
- 機種（model、CPU、論理・物理・性能コア、RAM、OS、Python）と、測定の前後の1分間load averageによる「静か」の判定を、全ての報告に付ける。「静か」は記録であって判定の条件ではない（静かでなくても、未達は未達のまま、達成は達成のまま）。

### 2. 局面を別々に測る（`bench phases`）

| 局面 | 定義（どこからどこまで） |
|---|---|
| cold load | workerの`Popen`から、候補名を返す最初の`/readyz` 200まで。`/livez`までの時間を別に記録 |
| warm predict | readyの後、1要求ずつ（閉ループ）。先頭のwarm-upは除外。負荷の結果ではなく1要求のサービス時間 |
| batch | S03のbatch jobを別processとして実行（`Popen`から終了まで）。新しいrow idで毎回新しいjob keyにし、完了済みjobの再利用を避ける。完了したjobだけrows/secを出す |
| rollback | release controller自身の記録（`release_operations`の`recovery_s`）。routerの確認がないものは時間を持たない（ここで推定しない） |
| RSS | 明示した処理群（runtime manifestで所有を確認したsupervisor・MLflow・review・worker・router・slot）と子孫の常駐メモリ合計。pidと開始時刻で照合し、再利用されたpidは数えない。合計のpeak（process別peakの和ではない）。測定側の自分は数えない |
| 保存量 | `.factory`の通常ファイルの見かけの大きさ（symlinkは辿らない）。直下のdirectory別、profileの上限との比較つき |

### 3. SLO：契約から読み、緩めない（`bench judge`）

- 判定は`contracts/cases/<case>/deployment.yaml`の`slo`から読み、契約のdigestと値を報告に書く。境界はS05と同じで、上限を超えると未達、等しければ未達ではない。
- 未達は、負荷が契約より軽くても未達のまま。合格（`met`）には契約の負荷（率と時間）と十分な件数（p95はn≥20、誤差率はn≥1/上限）が要る。足りなければ`inconclusive`、測っていなければ`not_measured`。
- 初期SLOは`bench/slo.py`の`INITIAL_SLO`に**コードの定数**として置いた（tabular p95 300 ms、vision・NLP p95 2000 ms、誤差率0.01、rollback 30秒、負荷は5または1 req/s×120秒）。これより緩い契約（上限が大きい、負荷が軽い）は`SloLoosened`で拒否する。厳しい契約は許す。定数の変更は設計変更（ADR）であって測定のoptionではない。
- 報告は名指しした契約版でしか再判定しない（`rejudge`）。別版のdigestは`SloContractMismatch`、報告内の`slo`値が契約と違う、または記録された判定が結果から導けないものは`ReportInconsistent`。報告はcanonical JSONのSHA-256で保存し、読むたびに再計算するので、保存後の書換えも拒否する。新しいSLOには新しい測定と新しい報告が要る。
- 限界：契約はagentにとって保護されたpathだが、人は版を足せる。そのとき報告は旧版で判定されたまま残り、新版では測り直す。

### 4. 再現の確認（`bench calibrate` → `bench reproduce`）

- 参照：元のprojectの学習記録（`.factory/work/<case>/model/<model>/train.json`）。凍結した候補を指定すると、そのlock・契約digest・trial keyも比べる。
- 実行は`.factory/bench/`以下の新しいcopyで行う。copyするのは`pyproject.toml`・`uv.lock`・`src/`・`contracts/`・`assets/`・当該caseの`pipelines/`・`.factory/data`・`.factory/models`で、`.factory/work`・MLflow・台帳・object storeは持ち込まない。executorは`dvc`（`factory pipeline run`と同じ。`dvc repro`）または`inprocess`（同じstage関数をこのprocessで）。キャッシュされた・省かれた工程は実行したことにしない。
- **holdoutはcopyしない。** `stage_validate`は分割manifestの全ファイル（受入ファイルを含む）のdigestを確かめる。そのためcopyにはholdoutファイルへの**symlink**だけを置き（内容の複製を作らない）、工程の終了直後（`keep`でも）に外す。`.factory/data`に含まれる`assignment`のcopyもlinkに置き換える。
- **事前の校正（`calibrate`）**：参照と同じseedでの再学習を`repeats`回、契約の他のseedで1回ずつ行う。許容差＝max(1e-9, 2×（参照と同seed再実行のmax−min））。CPUでの同じ入力は0 spread（誤差はfloat雑音まで）になり、分散があればそれが許容差になる。他seedの値からmean・標準偏差・平均の95% t区間・新しい1回分の95%予測区間を出す（PyTorchの非決定性は、seedを増やした分散で評価する）。校正の報告に、機種とdeviceを付ける。
- **比較（`reproduce`）**は4部に分け、別々の判定にする。(1) 由来：code digest・入力・seed・params・前処理・lock・device・契約digest・実行されたcodeとcopyの`src`の一致。(2) 実行：5工程が全て実行され（cached・省略なし）、記録が新しく（MLflow runの再利用なし、開始時刻が再現の開始より後）、trial keyが一致。(3) 指標：許容差内なら`reproduced`、許容差外でもseed間の予測区間内なら`within_seed_variation`、外なら`not_reproduced`。校正が別機種・別deviceなら、またはmetricに許容差がなければ`inconclusive`。artifactのbyte一致は報告するが要求しない。(4) 結論：statusの一致、primary metricでのmodel順位、baselineに勝つかどうかが同じか。
- 総合は4部が全て満たすときだけ`reproduced`。由来か実行が違えば`not_a_reproduction`（別の条件の指標は再現の根拠にしない）。自分自身（参照記録・校正の実行）との比較、校正より前の再現、別の参照記録に対する校正は拒否する。
- MPSは別条件の測定として扱う。`device`が違うので、CPUで校正した許容差は使えず`inconclusive`になる。

### 5. 報告とCLI

- 報告（`factory.bench.report/v1`）は`.factory/reports/bench/<sha256>.json`に1回だけ書く（同名で内容が違えば拒否）。Markdown化は`bench render`（`docs/dev/report/`へは主セッションが書く）。
- `factory bench load|phases|calibrate|reproduce|judge|show|render`（`bench/cli.py`の`bench_app`。主セッションが`bench`として登録する）。終了コード：0 完了、1 測定できなかった、3 project境界、4 未達または再現でない、64 拒否（loopback以外、不可能な指定、別版の契約、矛盾した報告）。

## 検査の方針と限界

- `tests/integration/test_bench.py`は、本物の`serving.app`を、record単位で遅延・失敗を指定できる偽のPredictor（`bench.testkit`）で動かし、期待値をbenchと独立に決める。assertの対象：5xxの件数（予定の要求番号から事前に分かる）、warm-upの除外、予定時刻からの遅延（1 clientでは追い付けない負荷でqueueingが見える）、timeout・接続失敗が成功にならないこと、RSSの合計とpidの再利用、保存量、controllerの記録、契約から読むSLOの境界値、緩めた契約の拒否、校正の許容差の式、4部の判定、holdoutのlinkの除去。小さな合成fixtureの学習済みprojectでは、実workerのcold load・warm predict・S03のbatch・devの行からの負荷、`inprocess` executorでの校正と再現も通した。ミューテーション（予定時刻の起点、境界の比較、緩和の拒否、warm-up除外、総合判定、許容差の係数、holdoutのcopy・link除去）で、それぞれ失敗することを確認した。
- `dvc` executorは、同じ合成projectで手元の1回の実行を確認した（testには入れていない。1回約15秒）。
- testの数値は機構の確認で、性能の証拠ではない。120秒の負荷・6ケースの再学習・profileの実測は行っていない。Intel・extended・MPSは未検証のまま。
- 「静か」はload averageの記録に留まり、他processの排他は主セッションの運用（他の作業を止める）に依る。
- `native`では測定processも同一UIDで動く。測定は論理分離の外にあることを前提にする。

## 実測の手順（主セッション）

1. 他の作業を止め、`make setup`済みのprojectでruntimeを起動して、6ケースのreleaseを用意する。
2. caseごとに`factory bench load --case <c>`（既定でrouterへ、契約の率・時間）、`factory bench phases --case <c> --candidate <digest>`。
3. `factory bench calibrate --case <c>`の後に`factory bench reproduce --case <c> --model <id> --calibration <digest> --candidate <digest>`。
4. `factory bench render`で`docs/dev/report/`へ。未達は未達として、未検証の機種を明記する。
