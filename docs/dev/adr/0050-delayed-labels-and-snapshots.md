# ADR-0050: 遅延ラベルの受付・訂正ledger・label watermarkと成熟cohort・feedback snapshot

- 状態：採用（2026-11-16、F01。2026-11-16に主セッションがF01のverify（終了0）とdoneを行った。証拠は[tasks/evidence/F01.json](../../../tasks/evidence/F01.json)）。同日のレビュー指摘11件と再レビューの指摘を反映した（末尾「レビュー修正」「再レビュー修正」）。
- 実装：`src/mlops_factory/feedback/`
  - `rules.py`：ケースごとのラベル規則（遅延、形と範囲、入力の保持期間）、`CoveragePolicy`
  - `predictions.py`：feedbackが指せる推論（オンラインのevent、公開済みbatchの行）
  - `ledger.py`：追記専用のfeedback ledger（突合、冪等な再送、訂正、隔離、拒否、入力行の結び付け、coverageの人の決定）。時計を注入できる
  - `cohorts.py`：label watermark、モデルごとのcohort、成熟、候補ごとの品質
  - `snapshot.py`：成熟cohortからの不変snapshotとリネージ、次のtrialの入力
  - `replay.py`・`sources.py`：仮想時計によるラベル開示の再生（train・devの行だけ、simulated）
  - `intake.py`：運用APIとCLIの認証つき受付。`cli.py`：`factory feedback ...`（`feedback_app`）
  - `testkit.py`：検査用のproject複製、replay、モデルなしの推論記録（`Recorder`）
  - `src/mlops_factory/control/migrations/0010_feedback.sql`
  - `src/mlops_factory/approval/app.py`：`POST /feedback`（`create_app(desk, *, feedback=None)`）と、深い入れ子のJSONを400にする修正
- 検査：`tests/integration/test_feedback.py`（F01-S1・S3・S4・S5（6ケース）・S6と、レビュー修正の回帰9件）、`tests/scenarios/test_x14_label_corrections.py`（F01-S2、X14のF01部分）
- 前提：ADR-0025（推論記録）、ADR-0047（鍵付きdigest）、ADR-0028（batch）、ADR-0011（分割と時点）、ADR-0016（候補とリネージ）、ADR-0027（運用API・token）、ADR-0048（M4の規則）、docs/design/09-feedback-human.md
- 変更していないもの：共有契約（`FeedbackEvent`・`PredictionEvent`・`DataManifest`・`TrialInputs`）、`contracts/**`、`cli/main.py`、`tests/scenarios/catalog.yaml`。新しい文書型はlineage storeに置かない（`LAZY_MODELS`の登録は不要）
- 主セッションへの依頼：`cli/main.py`への2行（import、`add_typer`）、`catalog.yaml`のX14への検査の追加

## 背景

09-feedback-humanは次を求める。

- 推論・配備・ラベルのevent time（観測時刻）とrecorded time（到着時刻）を分ける。
- ラベルの未到着は陰性ではない。成熟watermarkとcoverageを満たしたcohortだけで品質を評価する。
- モデルの予測をそのまま正解ラベルにしない。訂正履歴を残す。

M3までの推論記録（S02）は、予測ごとのPredictionEventを台帳に持つ。ただし、入力は鍵付きdigest（S07）だけで、本文を持たない。batch推論（S03）はPredictionEventを作らず、公開した`output.parquet`が記録である。契約の`FeedbackEvent`（`factory.feedback/v1`）は、`label: Scalar`、`version`、`corrects`、`source`、`observed_at`、`recorded_at`、`maturity`を持つが、未観測の理由を持たない。データ契約の`label.delay`は文章である。

## 決定

### 推論との突合（`predictions.py`、`ledger.py`）

- feedbackは推論IDで推論を指す。IDは正準形だけを受ける。
  - オンライン：`pa-<32 hex>.<index>`（S02のrecordごとのevent）。indexは先頭に0を付けない（`.0`、`.12`。`.00`は別名なので未知のIDとして扱う）。
  - batch：`<job key>:<row id>`（`bj-<64 hex>:<row id>`）。完了したjobの公開物を`batch.run.verify_published`で照合してから、その行の出力を読む。
- 推論の状態と扱い（上から判定）：

| 状態 | 扱い |
|---|---|
| 記録がない（正準形でないID、範囲外のindex、未知のjob・行を含む） | 404 `unknown_prediction`で拒否 |
| 実行中（予約が`reserved`、batchが実行中・再開可能な失敗） | 409 `prediction_pending`で拒否（後で再送） |
| 記録を検証できない（公開物が改変されたbatch） | 409 `prediction_unverifiable`で拒否 |
| 失敗・拒否（eventの`error`・`rejected`、batchの失敗行・許容率超過） | 隔離 `prediction_error`・`prediction_rejected` |
| 期限切れ（予約が`expired`。eventのない放棄された試行も含む） | 隔離 `prediction_expired` |
| 取り消し（batchの`cancelled`） | 隔離 `prediction_cancelled` |
| `ok` | 版として記録 |

- 入力の保持期間（データ契約の`retention_days`、全ケース30日）は、入力の利用だけを制限し、ラベルの受付を止めない。保持期間（推論時刻から）を過ぎて着いた版も記録し、`input_expired`の印を付ける。ラベル列のどれかの版がこの印を持つ推論（保持期間の後に鎖がそろった推論を含む）はsnapshotに入らない（品質には使う）。訂正や撤回が保持期間で失われ、誤りと分かったラベルが使われ続けることはない。
- 隔離は`feedback_quarantine`に理由とともに残し、品質にもsnapshotにも使わない。拒否は`feedback_refusals`にcodeと識別子だけを残す（ラベル・本文を持つ列がない）。認証されなかった要求の拒否には、clientが選んだ識別子を残さず、bodyのdigestだけを残す。
- その他の拒否：ラベルの形・範囲が違う（422 `invalid_label`、理由は期待する形だけで値を出さない）、観測が到着より後（422 `observed_in_future`）、観測が推論より前（422 `observed_before_prediction`）、review・humanの出典をreviewer・data_owner以外が出す（403 `source_not_allowed`）。

### 冪等と訂正（追記専用の版）

- `feedback_id`が冪等keyである。内容digest（正規化したラベル、未観測の理由、出典、観測時刻、版、`corrects`、提出者）が同じなら、保存した結果を返す（200、`replayed`）。同じidで内容が違えば409 `feedback_id_reused`。
- 訂正は新しい行である。各版は自分の`feedback_id`を持ち、`corrects`が直前の版のidを指す（版1は`corrects`なし）。1つの推論の版は1本の鎖である。
  - `(prediction_id, version)`が一意で、各`feedback_id`は高々1回だけ訂正される（`corrects`が一意）。
  - 版kを入れるとき：同じ推論の版kがあれば409（版1は`already_labelled`、他は`correction_conflict`）。保存済みの版k+1が別のidを訂正していれば409 `correction_conflict`（その版kは鎖に入れないので、使われない記録を201で受けない）。訂正先が別の推論のラベルである、版番号が合わない、保存済みの版k-1が訂正先と違う、のどれかなら409 `correction_mismatch`。
  - 先に着いた訂正が名指す`feedback_id`は、その訂正の推論のために予約される。別の推論がそのidを版として使う、または同じidを訂正しようとすると409 `feedback_id_reserved`（idを変えれば受け付ける）。そのため、受け付けた訂正の鎖は、元の版が着けば必ずそろう。
  - どの表もUPDATE・DELETEと、既存のkeyに当たるINSERT（`INSERT OR REPLACE`を含む）をtriggerで拒否する。`recursive_triggers`が無効なので、REPLACEは既存行を削除triggerなしで消せるためである。元のラベルは書き換わらない。
- 逆順到着：訂正が元の版より先に着いてもよい。記録はするが、版1..nがそろうまで、その推論のラベル列は`incomplete`で使わない。現在の版は到着順でなく版番号で決まる。
- 未観測：`label`の代わりに理由（`never_arrives`・`not_observable`・`source_unavailable`・`withdrawn`の閉じた集合）を出す。`FeedbackEvent.label`は`null`で、理由はledgerの列に残す。後から観測できたラベルや撤回は、その版の訂正として出す。
- 出典・観測時刻・到着時刻・提出者（actorとrole）・経路（api/cli/replay/library）・成熟（到着が推論時刻+遅延以後なら`mature`）・`input_expired`を版ごとに残す。review・humanの版は`reviewer`・`reviewer_role`を持つ。

### ケースのラベル規則（`rules.py`）

| case | 契約の`label.delay` | 遅延 | 根拠 |
|---|---|---|---|
| fraud | 既定7日後に開示。一部は未到着、訂正も注入 | 7日 | 契約 |
| forecast | [t,t+1h)の需要はt+1hに確定する（再生上の仮定） | 区間の開始から1時間 | 契約 |
| recommendation | 購入時点で確定（履歴再生） | 0（購入したbasketがラベル） | 契約 |
| anomaly | 再生時に仮想時計で遅延開示（F01） | 1日 | F01の再生上の仮定 |
| vision | 再生時に遅延開示（F01） | 2時間 | F01の再生上の仮定 |
| nlp | 再生時に遅延開示（F01） | 6時間 | F01の再生上の仮定 |

- 規則は契約の文章に結び付ける。文章が変わった、または`unknown`なら`RuleUnavailable`とし、そのケースのcohortは`unknown`のまま成熟しない（古い遅延を黙って使わない）。
- 再生の遅延（anomaly・vision・nlp）は実測でも利用者の仮定でもない固定値である。
- ラベルの形と範囲：anomaly・fraudは0/1、forecastは0..100,000の整数、visionは0..9、nlpは`spam`/`ham`、recommendationは1..1,000個の商品code（各32文字まで）の配列。forecastの上限は契約にもデータにも範囲がないので、F01の範囲検査（公開データの1時間の最大値の約2桁上、int64の範囲内）として置いた。需要についての主張ではない。
- `FeedbackEvent.label`はscalarなので、basketはsortした重複なしのcodeのcanonical JSON文字列で保存し、読むときに配列へ戻す。

### label watermarkと成熟cohort（`cohorts.py`）

- cohortは、1ケースの`ok`な推論のうち、同じモデル（release・candidate）が、推論時刻（eventの`event_at`、batchはjobの終了時刻）の1日幅の窓（UTC）に出したもの。A/B、Blue-Green、rollbackで2つのモデルの推論が同じ窓にあっても、別のcohortである。
- 時点`T`で見るとき、`T`までに記録された推論とラベルの版だけを数える（時点の再現）。`T`はledgerの時計（既定は実時計、再生では仮想時計）より後にできない（`AsOfInFuture`、snapshotは`SnapshotError`、CLIは64）。後の時点を許すと、期日前のcohortが期日到来に見える。
  - label watermark = `T − 遅延`。
  - cohortは、窓の終わりがwatermark以前（`end + 遅延 <= T`）なら期日到来（due）。
  - 各推論は`labelled`（鎖がそろい、現在の版にラベルがある）、`unobserved`、`incomplete`、`missing`のどれか。`labelled`だけを数える。missingとunobservedは陰性にしない。
  - coverage = labelled / 推論数。期日到来でcoverage >= `min_coverage`かつlabelled >= `min_labels`なら`mature`、そうでなければ`insufficient_coverage`。期日前は`immature`。規則がなければ`unknown`。
- 最小coverageは人が決める値である。
  - data_ownerかevaluation_ownerが、tokenで認証して`FeedbackIntake.decide_coverage`（CLI `decide-coverage`）で記録する（表`feedback_coverage_decisions`、追記専用）。素の`Actor`を受ける公開の経路はない。kill switchが有効な間は記録しない。拒否は呼出しの経路（cli/library）とともに拒否の表に残る。ケースの最新の決定が承認された値である。
  - 呼出し側は`CoveragePolicy`を渡す（CLIは`--min-coverage`を省くと記録された決定を使い、決定がなければ1で終わる）。viewとsnapshotは、その値が記録された決定と同じか（`policy_provenance.approved`）と、決定者・時刻を出力する。
  - 検査と再生の値は合成の固定値で、利用者の仮定ではない。
- 品質（`quality`）は、1つの候補の成熟cohortのlabelled推論だけで、評価契約の主指標（`evaluation.metrics.compute`）を計算する。候補を指定せず、viewに2つ以上の候補があれば`inconclusive`とし、平均しない（候補ごとは`qualities`）。成熟cohortがない、または指標が定義できないときも`inconclusive`（値なし）。使わなかったcohortとラベルの件数、replay由来（simulated）かを返す。

### snapshot（`snapshot.py`）

- `build_snapshot(ledger, case, as_of, policy, *, splits=("train", "dev"))`は、時点`as_of`の成熟cohortのlabelled推論のうち、入力が`splits`の行に結び付き、現在の版が保持期間内に着いたものだけを1行ずつ書く。
  - 結び付け（`bind_input`、表`feedback_inputs`）：推論の`input_ref`が名指す鍵で、その行から作った要求recordの鍵付きdigestを計算し、eventのdigestと一致したときだけ記録する（ADR-0047の鍵の持ち手としての突合）。splitは`train`・`dev`に限る。
  - 列：`row_id`、`split`、`split_manifest`、`label`、`prediction_id`、`feedback_id`、`feedback_version`、`label_source`、`observed_at`、`recorded_at`、`prediction_at`、`cohort_start`。入力そのものは複製しない。
  - ラベルをケースの型で書けなければ`SnapshotError`（範囲検査の後の防御）。
- file：`.factory/data/feedback/<case>/<sha256>.parquet`。一度だけ書き（hard link）、読取り専用にする。同じledgerの状態・`as_of`・policyなら同じbytes・同じdigestになる。
- 文書：`DataManifest`（kind `labels_original`、review・humanの版を使えば`labels_review`）をlineage storeに置く。
  - `created_at`は`as_of`。`split_counts`とnotesが行の出所（splitとsplit manifest）を示す。notesは、devの行が分割の選択用の行で、同じ分割のtrialの学習データでないことと、coverageの値の出所（承認・未承認）も示す。
  - `transforms`は`feedback-snapshot/1.1.0`（packageのsource digestと、時点・規則・policy・承認・split・cohortのparams digest）。
  - `exclusions`：未成熟cohort、coverage不足のcohort、成熟cohortのmissing・unobserved・incomplete、結び付けのない推論、`splits`の外の行（`split_<name>`）、保持期間後に着いた版を含むラベル列（`input_expired`）の件数。
  - `parents`：元のsplit manifestと、使った各ラベルの現在の版の`FeedbackEvent`のdigest。使った鎖のすべての版と、ラベルを付けた`PredictionEvent`もlineage storeに置く。
  - これで既存のgraph（`lineage.graph`）がfeedback →（`derived_from`）snapshot、feedback →（`corrects`）元の版、feedback →（`labels`）推論 → candidate → rawを辿れる。
- ledgerの`feedback_snapshots`は、snapshotごとに承認の有無とpolicyの出所を持つ。
- 次のrun：`next_trial_inputs(paths, base, snapshot, *, simulated=False)`は、検証したsnapshotを`TrialInputs.data_manifest`にする（`uses_data`）。`feedback_to_next_runs`がfeedback → snapshot → trial → runを返す。次の場合は`SnapshotError`で拒否する。
  - snapshotの行が、`base`の分割の選択用（dev）の行と重なる（同じsplit manifestのdev行、またはその分割のdev fileの行IDと一致する行）。再生のdev行のsnapshotは機構の検査であり、同じ分割のtrialの学習データではない。
  - 記録された人の決定でないcoverageで作ったsnapshotで、呼出し側がrunをsimulatedと明示していない。
- `load_snapshot`は、feedback-snapshotのtransformを持ち、ledgerの`feedback_snapshots`に記録され、fileのdigestが一致するものだけを受け付ける。1 byteの変更や、feedback snapshotでない文書は`SnapshotError`。
- ラベルはledgerからだけ取る。推論の出力をラベルとして書くことはない。

### 仮想時計の再生（`replay.py`、`sources.py`）

- 行は各ケースのagent側builder（`cases/<case>`）で、D02のsplit fileから要求を作る。既定はdevの行で、時間軸のないanomaly・vision・nlpはtrainの行も選べる（`split="train"`）。`.factory/operator/`（受入のholdout）を開かない。
- 推論時刻：fraudは取引時刻、forecastは起点`t`、recommendationは購入時刻。時間軸のないanomaly・vision・nlpは、固定の起点から1時間ごと（再生上の仮定）。
- 開示：fraudは生成器のラベルevent（版1は7日後、注入された誤った版1は7日後に版2で訂正、未到着は開示しない）。他は推論時刻+規則の遅延。
- `ReplayDriver`は時刻順に、推論（実際のserving app＋S02の記録。記録の時計は仮想時計なので、eventの`event_at`は再生時刻）、行の結び付け、ラベルの追加（`replay-driver`、role service、経路`replay`）を行う。`advance(until)`で途中の時刻に止められ、時刻前のラベルは台帳にない。到着の遅れ（`arrival_lag`）で、遅着・逆順を注入できる。再生のledgerは仮想時計を時計にする。
- 再生の結果はsimulatedである。snapshotのnotesと品質の`simulated`に表示する。

### 運用APIとCLI

- `POST /feedback`（`approval/app.py`、`:8200`）：JSONと`Authorization: Bearer`だけを受ける（formは415）。
  1. tokenで1人のactorを特定する（なければ401。拒否の記録にclientの識別子を残さない）。
  2. roleが`append_feedback`の方針（service・reviewer・data_owner）になければ403。推論の存在を明かさないよう、照会の前に拒否する。
  3. bodyを`FeedbackSubmission`として検査する（422。未知のfieldは数だけを示し、名前も値も返さない）。
  4. 推論があれば、`policy.decide`でケースのautonomy契約・契約のunknown・kill switchを再検査する（deny 403、inconclusive 409）。推論の記録を検証できなければ409 `prediction_unverifiable`。
  5. ledgerへ追加する（201 記録、202 隔離、200 再送）。制御台帳が使えなければ（lock、読めない）503 `store_unavailable`。
  - 応答は識別子・結果・理由だけで、ラベルを返さない。Host・Origin・`Sec-Fetch-Site`の検査と`no-store`などのheaderは既存のmiddlewareのまま（拒否の応答にも付く）。
  - JSONの入れ子が解析器の上限を超えると400 `invalid_json`（以前は認証の前に500）。これは同じ`_read_body`を使うG03のrouteも守る。
  - 受付は最初の`POST /feedback`で、deskのproject・token・policy・時計から開き、appの終了で閉じる。開けなければ（台帳・policy・契約）503 `store_unavailable`（`no-store`つき）。既存のpageとAPIは変えていない。
- CLI（`feedback/cli.py`の`feedback_app`）：`submit --file`（tokenは`FACTORY_OPERATOR_TOKEN`か伏せた入力）、`decide-coverage`、`cohorts`、`snapshot`。出力は識別子・件数・digest・policyの出所のJSON。終了コード：0、1（拒否、snapshotなし、coverageの決定なし）、3（project境界）、64（使い方、未来の`--as-of`）。

### migration 0010

`feedback_events`（`input_expired`列を含む）、`feedback_quarantine`、`feedback_refusals`、`feedback_inputs`、`feedback_coverage_decisions`、`feedback_snapshots`（`approved`・`policy_json`を含む）。どれもUPDATE・DELETEと、既存のkeyに当たるINSERTをtriggerで拒否する。0010はまだどの実際の台帳にも適用されていないので、レビュー修正で書き換えた。

## 代替案

- **全版で同じ`feedback_id`を使う**：`corrects`が冗長になり、冪等の判定（同じid・別内容）と訂正が区別できない。版ごとのidと`corrects`にした（lineageのgraphはどちらにも対応する）。
- **到着の新しいものを現在のラベルにする**：遅れて着いた元の版が訂正を上書きする。版番号の鎖で決めた。
- **鎖の欠けた訂正もそのまま使う**：どのラベルを訂正したかを確かめられない。そろうまで`incomplete`にした。
- **先に着いた訂正を別表で保留する**：保留と記録の2つの状態を持ち、保留の解消（別の推論への訂正の破棄など）が増える。記録して鎖の規則で使用を決め、使われ得ない版は受付時に拒否した。
- **保持期間後のラベルを隔離する**（最初の版）：誤りと分かったラベルが現在の版のまま品質とsnapshotに残る（レビュー指摘1）。受け付けて`input_expired`の印を付けた。
- **未知の推論も隔離して残す**：何にも結び付かない値が増え、推論IDの推測にも使われる。拒否して、拒否の記録に識別子だけを残した。
- **最小coverageの既定値・呼出し側の値をそのまま信じる**：人が決める値を実装や呼出し側が決めることになる。人の決定を記録し、使った値がそれと同じかを出力とsnapshotに残した。
- **cohortを新しい文書型にしてsnapshotのparentsにする**：新しいschemaの登録（`LAZY_MODELS`）が要り、登録前はlineage storeの読込みが失敗する。既存の`FeedbackEvent`のdigestをparentsにした。
- **予測値で未到着を埋める・陰性として数える**：自己ラベルと偏りになる。未到着は件数として示すだけにした。
- **再生をHTTPなしでstoreとpredictorを直接呼ぶ**：推論記録の経路（予約・記録・event）を二重に実装することになる。Starletteのin-process client（socketなし）で実際のappを通した。

## 限界

- **再生以外の推論はsnapshotに入らない**：オンラインの推論は鍵付きdigestだけを持ち、入力を保存しない（S02・S07。入力payloadの7日保存は未実装）。再生以外のラベルは品質には使えるが、入力行に結び付けられないので再学習のsnapshotには入らない。
- **再生のsnapshotは学習データではない**：dev行の再生snapshotは、同じ分割のtrialには使えない（選択用の行）。train行の再生snapshotは分割自身のラベルの再掲で、機構の検査である。
- **未観測の理由は契約の外**：`FeedbackEvent`に理由の欄がないので、lineage storeの版には残らず、ledgerの列だけにある。契約の新しい版（例：`unobserved_reason`）は主セッションの判断である。
- **basketのラベル**：`FeedbackEvent.label`がscalarなので、canonical JSONの文字列で保存する。
- **予約されたid**：先に着いた訂正が名指すidは、その推論の元の版が着くまで予約されたままになる。元の版が着かなければその推論の鎖は`incomplete`のまま使われず、他の経路が同じidを使うと409になる（別のidで送り直す）。
- **batch**：行IDがIdentifierの形でなければ推論IDで指せない。推論時刻はjobの終了時刻なので、それより前に観測されたラベル（過去の取引をまとめて採点した場合など）は`observed_before_prediction`で拒否される。cohortへの列挙は完了jobの公開物を毎回読み直す。
- **時点の再現**：`as_of`は記録時刻で絞り、ledgerの時計より後を拒む。実時計が台帳の最新の記録より戻った書き手は、過去の時点の見え方を後から変え得る。作ったsnapshot自体は不変である。
- **承認の強さ**：人の決定は追記専用の表にあり、記録の公開の経路（`FeedbackIntake.decide_coverage`、CLI）はdata_owner・evaluation_ownerのtokenを要求する。tokenの表とledgerは同じUIDのfileなので、同じUIDの主体（agentを含む）はSQLiteへ直接書くか内部の関数を呼べば決定を書き足せる。これはnative profileの論理分離の限界である（10-security）。
- **保持期間の削除**：triggerがDELETEを拒否するので、30日の保持期間による削除（Q02）は、監査付きの手順とmigrationが別に必要である。
- **snapshotの消費**：次のtrialの入力にするところまでで、ケースのpipelineがsnapshotの行で学習する部分はない（実験loop L01の範囲）。検査の次のtrialとrunの文書は、リネージの確認のために検査が書いたものである。
- **1推論1本の鎖**：別の出典の独立なラベル（元のラベルとreview）を並べて持たない。reviewは現在の版の訂正として出す。選択reviewの偏り（監査標本と選択標本の区別）はF02で扱う。
- **品質**：主指標の値と件数だけで、閾値・信頼区間・判定は計算しない。小さなcohortでは指標が定義できず`inconclusive`になる。
- **規則**：cohortの窓は1日で固定。時間軸のないケースの再生時刻と遅延は仮定。forecastの上限は範囲検査であり、データの性質の主張ではない。時刻は契約の再生上の仮定（名目時刻をUTC）に従う。
- **隔離の内容**：隔離した提出（ラベルを含む）はledgerに残る。表示・exportはしない。
- **API**：受付はapprovalのappのdeskが持つtoken表（起動時に読む）を使う。後から登録したactorは再起動まで使えない（permitと同じ）。認証されない要求も拒否の行（digestだけ）を1つ書く。loopbackとnative profileの限界は10-securityのとおり。
- **合成データ**：fixtureの数値は構造の検査で、性能の証拠ではない。再生のラベルはsimulatedである。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_feedback.py tests/scenarios/test_x14_label_corrections.py`（21件。負荷平均約20のとき39.9秒。他の4つのtest実行と重なった1回は201秒）。

- F01-S1（anomaly）：実際のserving appで仮想時計の推論を作る。
  - 4件のラベルを推論の逆順で着け、すべてlabelledになる。同じ内容の再送は同じ結果（digest・到着時刻）、別の内容は409で、保存した行は変わらない。2つ目の版1は409。
  - 未知の推論（5形式）は404、実行中の予約は409で何も残らない。拒否・推論失敗・期限切れの予約・取り消したbatchの行は理由つきで隔離され、再送は同じ隔離を返す。完了したbatchの行は記録される。
  - 保持期間（30日）を過ぎて着いたラベルは記録され`input_expired`が付き、過ぎる前のものは付かない。訂正が先に着くと`incomplete`で、元の版が着くと訂正が現在の版になる。
  - 観測時刻の前後、ラベルの形（失敗文に値が出ない）、出典とroleを拒否する。拒否の表にラベルの列がない。
- F01-S2（X14、fraud）：生成器の訂正を含む再生で、1件の版1を訂正より後に着ける。
  - 訂正は版2で版1を名指し、保存したeventのdigestは追加時の値と一致する。出典・観測時刻・到着時刻（遅れを含む）を版ごとに持つ。版1は真値と違い、版2は真値と一致する（件数で比較）。
  - 時点で見ると、訂正の到着前は版1、後は版2。逆順の行は訂正の到着から元の版の到着まで`incomplete`。
  - 訂正の前後のsnapshotは別のdigestで、前のfileは変わらず版1のラベルを持つ。reviewerの版3で出典の違う履歴になる。別の推論への訂正と二重の訂正は409。
  - 未観測の理由を記録でき、cohortで`unobserved`（品質に入らない）、後の観測は訂正として記録される。
  - 保持期間の後でも、reviewerの訂正（版3）と撤回（`withdrawn`）が記録される。訂正が現在の版になり、撤回した推論は`unobserved`で品質に入らない。どちらの推論もsnapshotに入らず、`input_expired`の除外が数えられる。
  - UPDATE・DELETE・二重の版1をDBが拒否する。
- F01-S3（fraud）：1日分のラベルを20日遅らせる。
  - 期日前はすべて`immature`で、品質は値なし、snapshotは拒否。
  - 途中の時点で、cohortごとの状態（成熟・未成熟・coverage不足）が、検査の側で行・7日規則・policyから計算した期待と一致する。未成熟cohortにラベルがあっても使わない。
  - 成熟cohortの未到着の推論は`missing`で、品質の件数にもsnapshotにも入らない。品質の値は、検査の側でsklearnの`average_precision_score`から計算した値と一致する（片方のclassしかなければ値なし）。
  - 遅れたラベルが着くと、そのcohortの状態が変わる。
- F01-S4（anomaly）：reviewerの訂正を含む成熟cohortのsnapshotが、content-addressed・読取り専用・lineage storeの文書と一致し、同じ時点の再作成は同じdigestになる。
  - ラベルは検査の側の期待（開示の真値と訂正）と一致し、モデルの出力とは違う行がある。開示されなかった行はない。
  - snapshotはdevの行とそのsplit manifestを示し、同じ分割の次のtrialの入力としては拒否される（simulatedでも）。仮想時計より後の時点のsnapshotも拒否される。
  - 時計を進めた後のsnapshotは別のdigestで、前のものは変わらず検証を通る。1 byteの変更とfeedback snapshotでない文書は拒否される。
  - trainの行の再生のsnapshot（`splits=("train",)`）は、未承認のcoverageでは拒否され、simulatedなら受け付けられる。data_ownerの決定を記録した後のsnapshotは承認され（別のdigest）、次のtrialの入力になる。graphでfeedback → snapshot → trial → runのpathがあり、訂正は元の版を、版は推論を指す。snapshotからraw（`ai4i2020`）へ辿れる（欠けるのはS02の単一releaseのrelease文書と、template外のrunだけ）。
- F01-S5（6ケース）：受入のholdout（`operator/acceptance`）をprojectの外へ移してから再生する。
  - 規則の遅延と根拠が上の表どおり。時計を中央の開示の直前で止めると、その時刻より前の開示だけが台帳にある。
  - 全ラベルの到着時刻が、検査の側でsplit fileから計算した時刻（fraudは取引+7日・+14日、forecastは`ts`+1時間、recommendationは購入時刻、他は推論時刻+遅延）と一致する。推論の`event_at`は行の時刻である。
  - ラベルは真値と一致する（fraudの訂正前の版1は真値と違う）。結び付けはすべてdevの行。
- F01-S6：`POST /feedback`。
  - tokenなし・未知・Basicは401、agent・model_operator・business_owner・factory_adminは403（未知の推論でも403）。cross-origin・cross-siteは403、Hostの違いは400、formは415。これらで何も記録されない。
  - serviceの記録は201でラベルを返さず、再送は200、別内容は409。serviceのhumanラベルは403、reviewerの訂正は201でreviewerが残る。data_ownerも記録でき、未知の推論は404。
  - SMS風のmarkerを値・field名・feedback id・推論ID・ラベル・配列・壊れたJSONとして送ると422・400で、応答にmarkerがない。kill switchで403。
  - 全応答・台帳の全表・logにmarkerもtokenもなく、応答のJSONに`label`がない。
- 既存の動作：`tests/integration/test_approval.py`と`tests/integration/test_explain_display.py`が通る（14件、G03・E03）。
- mutation確認（一時的に実装を壊して戻した）。どれも対応する検査が失敗した（レビュー修正の後に再実行した）。

| 壊した箇所 | 失敗した検査 |
|---|---|
| cohortの期日の判定を外す | S3 |
| missingをlabelledとして数える | S3 |
| 現在の版を到着順で決める | S1 |
| snapshotのラベルをモデルの出力にする | S4 |
| 再生の遅延を外す | S5 |
| APIのroleの事前検査を外す | S6 |
| 冪等の再送を外す | S1 |
| 期限切れの予約の隔離を外す | S1 |
| 観測が推論より前の拒否を外す | S1 |
| 欠けた鎖を使う | X14 |

## レビュー修正（2026-11-16）

独立reviewの再現（`scratchpad/probe/harness.py`）で見つかった11件を直した。各件に回帰検査を加え、修正を戻すと（下の「戻した箇所」）その検査が失敗することを確かめた。回帰検査の多くは、リポジトリの契約だけを持つ空のprojectに、合成の出力を実際の`PredictionStore`で仮想時計の推論として記録して使う（`testkit.Recorder`、モデルなし）。

| # | 指摘 | 修正 | 回帰検査 | 戻した箇所 |
|---|---|---|---|---|
| 1 | HIGH：保持期間後の訂正・撤回が`input_expired`で隔離され、誤りと分かったラベルが現在の版のまま品質とsnapshotに残る | 受け付けて`input_expired`の印を付け、snapshotから除く | X14（保持期間後の訂正と撤回） | 保持期間後を隔離する |
| 2 | HIGH：nowより後の`as_of`で、期日前のcohortが期日到来に見える | ledgerの時計（注入可能）より後を拒否。再生は仮想時計を使い、S4は時計を進める | `test_review_views_after_now_are_refused`、S4 | 時点の検査を外す |
| 3 | HIGH：`INSERT OR REPLACE`が追記専用のtriggerを迂回する（ラベルの書換え、行の結び付け直し） | 全表に、既存のkeyに当たるINSERTを拒否するBEFORE INSERT trigger | `test_review_append_only_tables_refuse_replace`（6表） | triggerを外す |
| 4 | HIGH：先に着いた版2の後の別の版1が201で受け付けられ、推論が永久に使えなくなる。別の推論の版2が未来のidを名指すと、そのidを他の推論が使えない | 保存済みの版k+1・k-1と合わない版を拒否（後半は再レビューで、名指されたidをその推論のために予約する形に改めた） | `test_review_forks_and_foreign_corrections_never_block_a_prediction` | 以前の鎖の検査に戻す |
| 5 | HIGH：検証できない推論とSQLiteの誤りが`POST /feedback`で500。深い入れ子のJSONが認証の前に500 | 409 `prediction_unverifiable`、503 `store_unavailable`（拒否の行と`no-store`つき）、400 `invalid_json`（G03のrouteも） | `test_review_api_refuses_instead_of_failing` | それぞれの捕捉を外す（3通り） |
| 6 | MEDIUM：snapshotの行が全部devで、次のtrialが同じ分割の選択用の行で学習し得る | 行にsplit manifestを持たせ、notesに出所を書き、重なるsnapshotを`next_trial_inputs`で拒否。train行の再生と`splits`を追加 | S4 | 重なりの検査を外す |
| 7 | MEDIUM：cohortと品質が1ケースの複数の候補・releaseを混ぜる | cohortを(窓, release, candidate)で分け、品質を候補ごとにする（`qualities`） | `test_review_cohorts_and_quality_are_per_model` | 窓だけで分ける |
| 8 | MEDIUM：countラベルに範囲がなく、10**20がsnapshotで溢れる | forecastを0..100,000に制限し、snapshotの変換の失敗を`SnapshotError`に | `test_review_count_labels_are_bounded` | 範囲検査を外す |
| 9 | LOW：認証されない要求がclientの選んだ識別子を拒否の表に書く | 識別子を残さず、bodyのdigestだけを残す | `test_review_unauthenticated_refusals_keep_no_client_identifiers` | 識別子を記録する |
| 10 | LOW：`pa-<hex>.00`（`.0`の別名）が失敗した推論として隔離される | 正準形だけを推論IDとし、`ok`の要求にeventがなければ未知とする | `test_review_non_canonical_prediction_ids_are_unknown` | 以前の正規表現と既定の`error`に戻す |
| 11 | LOW：人の決定であるはずの`--min-coverage`を誰でも任意に渡せる | 決定を記録（data_owner・evaluation_owner）し、出所をview・snapshotに残す。未承認のsnapshotは、simulatedと明示しない限り次のtrialの入力にならない | `test_review_coverage_policy_records_its_provenance`、S4 | 常に承認とする |

公開関数の変更（O03などの利用者向け）：

- 位置引数の互換を保った追加：`FeedbackLedger.open(paths, *, clock=None)`、`build_snapshot(..., *, splits=...)`、`next_trial_inputs(..., *, simulated=False)`、`quality(view, ledger, *, candidate=None)`、`replay_source(..., *, split="dev")`、`Cohort.release_id`・`Cohort.candidate`、`CohortView.policy_provenance`、`Quality.candidate`・`Quality.release_ids`、`AppendResult.input_expired`、新しい`qualities`・`AsOfInFuture`・`FeedbackLedger.decide_coverage`（再レビューで`FeedbackIntake.decide_coverage`へ移した）・`coverage_decision`・`provenance`・`snapshot_approved`・`snapshot_policy`。
- 振舞いの変更：`cohorts`と`build_snapshot`はledgerの時計より後の`as_of`を拒否する（仮想時計の再生では`FeedbackLedger.open(..., clock=clock.now)`）。1つの窓に2つの候補があれば2つのcohortになり、`quality`は候補を指定しないと`inconclusive`。保持期間後のラベルは隔離されず記録される。`next_trial_inputs`は未承認のcoverageを拒否する（`simulated=True`で許す）。

## 再レビュー修正（2026-11-16）

再レビュー（`scratchpad/probe/harness2.py`）で残った指摘を直した。各件の修正を戻すと、対応する回帰検査が失敗することを確かめた。

| 指摘 | 修正 | 回帰検査 | 戻した箇所 |
|---|---|---|---|
| #4の残り：P3の版2（`x1`を訂正）を受けた後、P4が`x1`を自分の版1として使えた（201）。その後P3はどの版1も409になり、永久にラベルが付かない | 先に着いた訂正が名指すidを、その推論のために予約する。別の推論の版（版1でも訂正でも）としては409 `feedback_id_reserved`。`corrects`の一意性を全体に戻した | `test_review_forks_and_foreign_corrections_never_block_a_prediction`（以前の`incomplete`の期待を変更） | 予約の検査を外す |
| 新1：保持期間内の版2の後、保持期間後に元の版1が着くと、鎖がそろった時点の現在の版（版2）は印を持たず、snapshotに入った | ラベル列のどれかの版が`input_expired`なら、その推論をsnapshotから除く（`Member.input_expired`） | `test_review_chain_completed_after_retention_stays_out_of_snapshots` | 現在の版の印だけを見る |
| 新2：`FeedbackLedger.decide_coverage`が任意の`Actor`を信じ、`Actor("claude", Role.data_owner)`の0.001が承認され、`next_trial_inputs`を`simulated`なしで通った | 公開の`FeedbackLedger.decide_coverage`を削り、tokenを`approval.tokens`で解決する`FeedbackIntake.decide_coverage`だけにした（roleの検査、ledger側でも再検査） | `test_review_coverage_policy_records_its_provenance` | roleの検査を外す |
| 小：`decide_coverage`がkill switchを見ない | 有効な間は403 | 同上 | kill switchの検査を外す |
| 小：CLIからの拒否が`library`の経路で記録された | 呼出しの経路（CLIは`cli`）で記録 | 同上 | 経路を`library`に固定する |
| 小：`feedback_intake()`の遅延の起動が失敗すると`/feedback`が500 | 503 `store_unavailable`（`no-store`） | `test_review_api_refuses_instead_of_failing` | 捕捉を外す |

公開関数の変更（再レビュー）：`FeedbackLedger.decide_coverage`を削除し、`FeedbackIntake.decide_coverage(token, case, policy, *, reason, channel="cli")`に置き換えた。`Member.input_expired`と拒否のcode `feedback_id_reserved`を追加した。他の公開関数の引数は変えていない。
