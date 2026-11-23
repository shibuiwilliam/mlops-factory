# ADR-0055: 運用・診断ループ（event再生・診断rule・改善案件・cooldown・重複抑止）

- 状態：採用（2026-11-16、L02。2026-11-17に主セッションがL02のverify（終了0）とdoneを行った。証拠は[tasks/evidence/L02.json](../../../tasks/evidence/L02.json)）
- 実装：`src/mlops_factory/loops/operations/`
  - `model.py`（観測：`drift_check`・`label_check`・`service_check`、上限`OpsLimits`、改善案件`factory.ops.improvement_case/v1`）
  - `store.py`（台帳のevent、fold、CAS、lease）
  - `rules.py`（信号とincident、O03の診断ruleにlabel不足のruleを足した列、診断→行動）
  - `sources.py`（DriftReport・F01のcohort・release記録とroute記録の読取り）
  - `effects.py`（運用policyによる許可、レビュー依頼、改善要求、再生用projectの印）
  - `loop.py`（`OperationsLoop`、`resolve`、`summary`）
  - `replay.py`（O03の`ScenarioRun`から観測を作る）、`offline.py`（Evidentlyのオフラインreport）、`cli.py`（`ops_app`）
- O02の変更（ADR-0020の「統合時に必要な変更」4.）：`monitoring/drift/alerts.py`・`config.py`・`baseline.py`・`cli.py`・`signals.py`
- 検査：`tests/integration/test_operations_loop.py`（L02-S1・S2・S4・S5、O02の変更の回帰検査、作用の途中の解決・再生の分離・流れる上限の回帰検査、6件）、`tests/scenarios/test_x13_ops_diagnosis.py`（L02-S3、X13。anomaly・nlpの2件）
- 前提：[08-harness-loops](../../design/08-harness-loops.md)、[09-feedback-human](../../design/09-feedback-human.md)、[12-drift-detection](../../design/12-drift-detection.md)、ADR-0019（O02）、ADR-0020（O03）、ADR-0030・0052（rollback）、ADR-0048、ADR-0050（F01）、ADR-0051（L01）、ADR-0054（F02）
- 共有ファイル（`cli/main.py`、`contracts/**`、`interfaces/**`、`tests/scenarios/catalog.yaml`、`tasks/**`）は変更していない。O03（`monitoring/scenarios/**`）も変更していない。migration `0015`は作っていない

## 背景

運用loopは「再生event・drift・成熟ラベル → 診断 → 修復/レビュー/再学習提案」を行い、原因不明・ラベル不足・権限外操作・改善案件の発行で人へ戻す（08-harness-loops、state-machines）。O02は信号と抑止、O03はケース別の再生と決定的な診断ruleを用意した。L02はそれらを1つの再開可能なloopにし、診断を行動（隔離・待機・レビュー依頼・改善案件・事前許可のrollback・人への差戻し）へつなぐ。driftだけでは再学習・昇格しない。

O03のレビューで、O02に3つの変更が残っていた（ADR-0020）：成熟後の再検査が抑止台帳で重複になる、再生用の合成値の設定がliveで使えてしまう、概念の基準の行の出所が記録されない。L02の範囲で直した。

## 決定

### 状態は台帳のevent（新しいtableなし）

- entity `ops_loop`、id `opsloop-<case>-<stream>`。L01・H04と同じく、W01の`events`（追記専用・hash chain）のfoldが状態である。追記は最後に見たseqを照合するCAS。
- event：`created`、`pinned`（基準とmonitoring設定）、`observed`（観測ごとの信号の判定・診断・行動）、`effect_started`（外への呼出しの直前）、`effect`（外への作用の結果）、`improvement_case`（W01の要求と同じtransaction）、`escalated`、`refused_observation`、`resolved`（人）、`offline_report`、`resumed`。
- 観測のidは観測文書のdigest。処理済み・拒否済みの観測は飛ばすので、再生と再起動で同じ判定を2度しない。観測は時刻・種類・idの順に処理する。loopの時計は処理した最後の`at`で戻らない（遅れた観測はその時計で判定し`late`と記録）。
- 1つのloopを動かすprocessは1つ（`leases`の`ops_loop:<loop id>`、pidと開始時刻）。死んだ持ち主のleaseは引き継ぎ、`resumed`を記録する。台帳のhash chainが壊れていれば何も書かずに`refused`。
- streamは観測の時系列（再生、または設定の再校正の後の新しい系列。固定した基準・設定と違う報告は同じstreamでは拒否されるため）。信号の判定（確認・cooldown・重複）はstreamごとだが、外へ渡す行動とその上限はcaseごとで、同じ出所（liveか再生か）のすべてのstreamを読む（下の「caseごとの上限」）。再生（`simulated`）のloopはliveのloopを保留せず、上限にも数えない（逆も同じ）。
- 再生のloopは、O03の`mark_replay_project`の印がある使い捨ての複製のprojectでだけ動く（印がなければ開始で拒否）。liveのprojectの台帳に再生の判定を混ぜない。

### 観測と信号

- 再生のloopは`service_check`を`simulated_stream`で拒否する（route記録はliveの記録で、再生はreleaseを判定しない。rollbackはliveのloopだけ）。
- live（`simulated=False`）のloopは、壁時計＋5分より後の`at`の観測を`future`で拒否し、ラベル状態を宣言した`drift_check`（`replay_rule`）を`declared_labels`で拒否する（liveのラベル状態はF01からだけ）。未来の時刻のcohortを成熟と読まないため。再生は`simulated=True`のstreamで仮想時刻に行う。

- `drift_check`：保存されたDriftReport（digestを照合）と、その窓のラベル状態。ラベル状態は再生のruleが宣言したもの（`replay_rule`、frameの再生）か、loopがF01のcohortから計算したもの（`f01_cohorts`：窓の時間範囲とmodelの予測について、check時刻のwatermark・成熟・被覆。被覆の方針は記録された人の決定か、出所を明示した値）。
- `label_check`：あるmodelの予測の時間範囲について、F01のcohortを見る。期日の来たcohortの被覆不足はlabel不足で、ラベルの無い（`missing`）予測がレビューの候補。
- `service_check`：現行releaseを置いた最後の完了操作について、S05のswitch outcome（route記録と推論記録、`at`まで）を見る。操作を指定できるのはその操作だけで、それより前の操作（同じreleaseを後でdeployし直した前の回など）は`evidence`で拒否する（古い失敗を混ぜて健全なreleaseをrollbackしない）。
- 信号は別のincident（case、releaseまたはcandidate、信号）で、系統も分ける：品質、drift（入力・予測・ラベル事前分布）、性能（concept）、サービス（運用・route）、ラベル。
- 判定はO02の抑止規則（`alerts.decide_action`）を台帳のeventの上で使う：確認2窓（複数検査）、cooldown 24時間、重複（窓。ラベル信号は窓とcohort）、`min_window_rows`未満の窓は確認に数えない（`below_minimum`）。品質障害の窓（隔離した窓）のdrift信号は、壊れていないfieldのdriftでも確認に数えない（`quarantined_window`）。
- 基準期間：最初のdrift checkで基準profileとmonitoring設定のdigestを固定し（`pinned`）、別の基準・設定の報告は`refused_observation`。季節列のある設定では、季節基準でない比較（X21の全体比較）は記録だけで診断しない。simulatedな報告はsimulatedなloopだけが受け取り、逆も拒否する。
- 性能の劣化（成熟ラベルでのconcept drift）は、自分の窓の連続か、窓の内側で同じmodelのdrift incidentが確認（raise）済みであることで確認されたとする（`corroborated`。fraudのように日ごとの窓でdriftを確認し、まとめた窓で成熟ラベルを判定する場合）。cooldownはこの確認にも掛かる。

### 診断と行動

- 診断はO03の`RULES`に、`drift-awaiting-labels`の前へL02の`label-shortage`（driftがあり、ラベルで確かめるケースで、期日の来たラベルの被覆が足りない）を足した列。報告のconceptがdriftなのにloopの見るラベルが成熟していなければ、O03の`degradation-without-mature-labels`（証拠の不整合）で人へ戻す。
- 行動は閉じた集合：`none`・`quarantine`・`wait_for_labels`・`request_review`・`improvement_case`・`rollback`・`escalate`。学習・freeze・昇格・deployはない。

| rule | 行動 | 条件 |
|---|---|---|
| quality-failure | quarantine（窓ごと1回） | なし |
| degradation-on-mature-labels | improvement_case | conceptのincidentが確認済み、案件の上限内 |
| degradation-without-mature-labels | escalate | conceptが確認済み |
| operational-failure | escalate | 運用が確認済み |
| label-shortage | request_review（random_audit、`label_shortage`） | なし（ラベルincidentに1回） |
| drift-awaiting-labels | wait_for_labels | なし |
| drift-for-review | escalate | driftのincidentが確認済み |
| nothing-flagged | none | — |
| unclassified | escalate | なし |

- 確認されていなければ`held`（理由はincidentの判定：`pending_confirmation`・`suppressed_cooldown`・`suppressed_duplicate`）。以前に確認され、その後行動していないincidentが今の窓でもflagなら、その確認で行動する（ラベル待ちの間に確認されたdriftなど）。
- 人へ渡した行動（escalate・review・改善案件・rollback）でincidentは`open`になり、人が`resolve`するまで同じincidentには行動しない（`open_incident`）。同じ系統・同じmodelの別のincidentがopenの間も保留する（入力と予測に現れた1つのdriftを2度渡さない）。同じcaseの別のstreamでそのincident（または同じ系統・modelのincident）がopenなら、そのstreamでも保留する（`open_incident_elsewhere:<loop>`。サービスではpolicyに問う前に保留）。
- `label_check`で期日の来たcohortの被覆が足りないのに、レビューできる予測（ラベルが届いていない`missing`）がない（届かないと宣言された、または訂正の途中）ときは、黙らずに人へ戻す（escalate）。
- **caseごとの上限**（`OpsLimits`、このtaskの固定値で人の決定ではない）：caseの同じ出所のすべてのstreamの改善案件について、未完了（要求が`Stopped`・`Operating`・`Restored`でない）1件、未完了か直近720時間（`case_window_hours`）に発行したもの3件（流れる窓で、一生の上限ではない）、最後の案件から168時間（このstreamの時計。別streamの案件がこの時計より後なら保留する側に倒す）。同じincidentと同じ証拠（conceptの決定key＝窓とcohort）の案件は、どのstreamからも2件目を出さない（`already_issued`）。要求idはcase・incident・証拠から決まり、streamに依らない。

### 外への作用

- **loopの身元と許可**：loopはG03のactor登録（`.factory/operator/tokens/actors.json`。approval・labeling・feedbackのappと同じ登録）にある自分のactor `ops-loop`（role `agent`）のtokenで、運用policy（C02の`policy.decide`）に問う。tokenはloopの設定（CLIは`FACTORY_OPS_TOKEN`）から来て、loopが作ることはなく、記録もしない。tokenがない・登録と合わなければ認証で`deny`。role `agent`にしたのは、policyがgrantを検査するのはagentだけだからで（serviceとして登録すると契約で縛れない）、rollbackはautonomy契約の`pre_authorized`か未失効の常設grantがあるときだけ許される。kill switch、現行release、既知の安全なrelease（復旧先のpermitが取り消されていない）も渡す。この検査が示すのは「`ops-loop`のtokenを持つprocessが問い、その時点の運用policyとautonomy契約がagentのrollbackを許した」ことで、人がそのrollbackを承認したことではない（事前許可）。`native`ではtoken fileは同じUIDの論理分離に留まる。loopが問う操作は`rollback`だけで、`deny`・`inconclusive`は記録して人へ戻す。
- **レビュー**：`interfaces.labeling`の`open_review_queue(paths, clock=…)`と`ReviewQueue.request`だけ（kind `random_audit`、reason `label_shortage`、incident id、冪等key）。queueはloopの時計（再生では仮想時刻）で開く。件数とrequest idだけを受け取る。`ReviewQueueUnavailable`・`ReviewRequestRefused`はそのまま記録し、成功にはせず人へ戻す。
- **改善案件**：W01の`requests`に`Contracted`の要求（L01の`experiment run CASE --request ID`が受け付ける状態）を作り、`ImprovementCase`文書（`starts_training: false`、`requires_human: true`、`effect: proposal_only`、根拠のreport・窓・cohortのdigest、ラベル状態と成熟ラベル数、報告の指標の差と閾値、確認したreport、L01の起動command）を同じtransactionで記録する。学習は起動しない。
- **rollback**：既知の障害（controllerがdeployしたreleaseが切替後のswitch outcomeで`rollback`、それが現行で、置き換えたreleaseが記録にある）だけ。許可されたら、release controllerの`rollback`を見たroute世代で呼ぶ。rollbackで戻ったreleaseの失敗、最初のreleaseの失敗などは事前許可の手がなく、原因不明として人へ戻す。既に現行でない失敗は`already_restored`。
- 外への作用は「`observed`（pending）→ 確かめ直し →`effect_started`（durable）→ 外への呼出し → 結果のevent」の順。改善案件はW01の要求とeventが1 transactionなので`effect_started`はない。crash点：`ops_after_observed`、`ops_effect_started`、`ops_after_effect`。
- 確かめ直し（呼出しの直前、毎回）：incidentがまだopenか（人が`resolve`していれば`cancelled`）、rollbackは運用policyに問い直す（拒否なら`refused`で人へ戻す）、改善案件はcaseごとの上限を見直す（超えていれば`held`で人へ戻す）。
- 呼出しの間に人が`resolve`しても（別のprocessでも）、始まった作用は取り消されない。結果は、loopを読み直して追記する（CASの失敗で結果を失わない）。
- 始まったが結果のない作用（crash、結果の追記の失敗）は、再起動で相手の記録から照合し、取り消しとは見なさない。rollbackはrelease controllerの操作記録（`effect_started`の時刻以後の、同じ復旧先へのrollback）：完了なら`done`、終わったが失敗なら`failed`、実行中なら待つ、記録がなければ呼出しは届いておらず、incidentがopenならpolicyに問い直して今行い、人が閉じていれば`not_done`。レビューは同じ冪等keyと同じ内容で送り直す：queueが持っていれば`replayed`で何も増えず、なければ今行う（人の解決より前に始まっていた作用なので、取り消さずに済ませる）。
- **人の解決**（`resolve`）：人はG03のtokenで認証し（`by`・roleは呼び手の申告ではなくtokenから）、agent・serviceのrole、loopのactor名（`ops-loop`、`dev-loop`ほか）、Claudeのsessionの中（`CLAUDECODE=1`、`FACTORY_CLAUDE_CHILD=1`。開発loopと同じ規則）は拒否する。そのincidentのpendingの作用のうち、まだ始まっていないものだけを`resolved`と同じappendで`cancelled`にする。始まった作用は`started_effects`として記録し、その結果はloopが記録する。loopが同時に追記していれば、読み直して判断し直す。
- 再生（simulated）のloopは、O03の`mark_replay_project`の印があるprojectでだけ外へ作用する。印がなければ`replay_project_required`で保留する。

### Evidentlyのオフラインreport

- `offline.offline_report`は、loopが処理したdrift checkの報告について、O02の`render_html`（設定の数値・カテゴリ入力だけ、判定の正本はDriftReportという帯）で頁を作る。simulatedなloopでは「SIMULATED replay」の帯を足す。頁は報告のstore（再生ならreplay workspace）にcontent-addressedで1回だけ書き、`offline_report`を記録する。参照frameはtrain/devの行（CLIはO02の`check_reference_file`を通す）。

### O02の変更（ADR-0020の提案3件）

- 抑止台帳（`alerts.py`）：決定keyを窓（ラベル信号は窓とラベルcohortのdigest）にした。成熟後の再検査は重複にならず、同じ窓・同じcohortは重複。1つの窓に複数の判定があれば最新を確認の連続に使う。旧形式の台帳（決定keyなし）は、schemaを当てる前に検出して拒否し、移行しない。純関数`streak`・`decide_action`を公開した（運用loopが使う）。
- `MonitoringConfig.replay`（`ReplayMarker`：`simulated: true`、`provenance: replay`、作成者、合成値の一覧）。`None`のときは文書から省く（liveの設定のdigestは変わらない）。`is_simulated`は印か、O03のnotes接頭辞`SIMULATED-REPLAY-VALUES`（O03は変更しないので、こちらが今のO03の設定の印）。`store_config`・`load_config`は再生store（`.factory/replays/`の下）以外で拒否し、`store_config`は親の印を落とす版を拒否する。`check_provenance`はsimulatedでない窓への使用を拒否し、`signals.check_inputs`（すべての`check`）、`factory drift check`、運用loopが呼ぶ。O02の`calibrate`はsignal関数を直接使い、`check`を通らない（校正窓はsimulatedでないdev窓なので、ここで拒否されることはない）。
- `ConceptReference.source`（`ConceptSource`：split、行数、行idのdigest、split assignmentで照合済みか、ラベルの状態の説明）。`None`のときは文書から省く。`concept_source`が行を照合して作り（acceptanceは拒否）、`build_baseline`はprofileと別のout-of-sampleの`concept_cohort`を受け取れる（profileの行での概念と同時には拒否）。

### CLI（`loops/operations/cli.py`、`ops_app`）

- `factory ops run --case C --stream S --observations FILE.jsonl [--simulated] [--ports B,G] [--router-url URL]`（loopのtokenは`FACTORY_OPS_TOKEN`）、`status`、`resolve --incident D --reason TEXT`（人のtokenは`FACTORY_OPERATOR_TOKEN`、なければterminalで入力）、`report --report D --reference FILE --current FILE`。`python -m mlops_factory.loops.operations.cli`でも動く。
- 出力はJSON 1つ（id・digest・件数・理由code）。終了コード：0 完了、1 実行できない、3 project境界の外、64 拒否（hash chain、人でない`resolve`）、75 他のprocessがloopを動かしている。重いimportは関数の中。

## 代替案

- **抑止をO02の`alerts.sqlite`に任せる**：判定と運用loopのeventが別のfileになり、間でcrashするとraiseが失われる。台帳のeventに置き、規則だけを共有した。
- **loopの状態の新しいtable（migration 0015）**：H04・L01と同じevent-sourcedで足りた。
- **改善案件に自分の2窓の連続を必須にする**：fraudのように成熟ラベルを日をまとめた1窓で判定する場合に案件が出ない。driftが自分の窓で確認されたことも確認とした。
- **サービス障害にも2窓の確認を要求する**：事前許可の復旧が遅れる。switch outcomeの`min_requests`（5）と契約の`max_error_rate`を最小の証拠とし、同じ操作には1回だけ。
- **loopをrole `service`で許可する**：policyはserviceのgrantを見ない（grantの検査はagentだけ）ので、autonomy契約で事前許可を外しても止まらない。agentとして問い、`pre_authorized`か常設grantを要求した。
- **incidentごとに渡す**：1つのdriftが入力と予測の2つのincidentになり、人へ2度渡った（X13のanomalyで実際に起きた）。系統とmodelがopenの間は保留にした。
- **O03の設定に構造化の印を付ける**：O03はdoneのtaskで変更しない（主セッションの判断）。notes接頭辞を印として扱う。
- **上限・重複をstreamごとにする**（最初の版）：再校正の後は新しいstreamが要るので、同じ報告を別streamで処理すると同じincidentの2件目の要求が出た（レビュー指摘1）。caseごとにした。信号の判定（確認・cooldown）はstreamの時計に依るのでstreamごとのまま。
- **loopが自分でtokenを作って認証する**（最初の版）：作ったtokenを自分で照合するので、誰が問うたかについて何も示さない（レビュー指摘3）。登録されたactorのtokenにした。
- **始まった作用を`resolve`で取り消す・`resolve`がloopを待つか拒否する**：取り消すと、実際に行われたrollbackが「人が取り消した」と記録された（再レビュー指摘1）。待つ・拒否すると、rollback（最長でcontrollerの待ち時間）の間、人の解決ができない。始まった作用は取り消さず、解決の記録に始まった作用として残し、結果はloopが相手の記録から照合する形にした。
- **再生と live を同じ上限・保留で扱う**（再レビューの前）：liveのprojectで動いた再生のincidentが、liveのescalate・レビュー・事前許可のrollbackを保留させた（再レビュー指摘2）。出所ごとに分け、再生は複製のprojectでだけ動かす。
- **案件の合計を一生の上限にする**（再レビューの前）：3件が閉じた後、そのcaseは永久に`case_limit`になった（再レビュー指摘3）。未完了と直近720時間の流れる窓にした。
- **`resolve`で申告のroleを信じる**（最初の版）：`--by ops-loop --role model_operator`でloop自身がincidentを閉じられた（レビュー指摘2）。G03のtokenと開発loopの非人間の規則にした。

## 限界

- 合成fixtureと再生での動作の確認であり、実運用での頻度・効果・復旧時間を示さない（simulated）。S4の故障は注入したもので、release worldのrouteとworkerは実物だがtest用の一時projectである。
- 上限・cooldown（`OpsLimits`、O02の既定のcooldown 24時間と確認2窓）はこのtaskの固定値で、人の決定ではない。
- loopの身元はG03の登録のtokenで、`native`では同じUIDの論理分離に留まる（tokenを読めるprocessはloopとして問える）。事前許可のrollbackは人の承認を示さない。
- `resolve`はG03のtokenで人を認証するが、tokenの持ち主が本当にその人かは登録の運用に依る（approval等のappと同じ水準）。
- `label_check`・`drift_check`のF01のラベル状態の合成はO03の`_cohort_state`と少し違う（成熟がなく被覆不足があれば`insufficient_coverage`）。fraudの再生では両者が一致することを検査した。
- 被覆の方針（`CoverageSpec`）はF01の記録された人の決定がなければ呼び手が渡し、出所（`replay_value`・`test_value`）を記録する。決定がなく渡されもしなければ`unknown`。
- `service_check`の`at`はroute記録と同じ実時刻でなければならない（`switch_outcome(until=at)`）。liveのloopは未来の時刻を拒否する。
- レビューの照合は、interfaceに照会がないため同じkeyでの再送で行う。始まった後でqueueに届かなかった依頼は、人が解決した後でも再起動で送られる（取り消しにはしない）。
- rollbackの照合は、`effect_started`の時刻（実時刻、1秒の余裕）以後の同じ復旧先へのrollbackを探す。その間に別の人・guardが同じ復旧先へrollbackしていれば、それをこの作用の結果と読む。
- 信号の判定（確認・cooldown・重複）はstreamごとで、caseごとなのは外へ渡す行動と上限だけである。別streamの案件の発行時刻がこのstreamの時計より後なら、案件のcooldownは保留する側に倒れ、仮想時刻の離れた再生同士では長く保留になり得る。
- 改善案件の後、L01がその要求を走らせるかは人が決める。L01が受け付ける条件（idの形、case、状態）は検査したが、L01自体は動かしていない（学習を起動しない）。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_operations_loop.py tests/scenarios/test_x13_ops_diagnosis.py`（8件）。

| scenario | test | 確かめること |
|---|---|---|
| L02-S1 | `test_seasonal_demand_is_watched_not_retrained` | forecastの複製（再生用の印）。季節の窓は季節基準でflagなし（`nothing-flagged`、raiseなし）、全体比較は予測driftでも`recorded_only`で診断しない。段差は2窓ともconcept drift・成熟ラベル。窓1は`pending_confirmation`で保留、窓2で改善案件1件：`requests`に`Contracted`（L01の受付条件）、根拠report・確認report・cohort digest・成熟ラベル数・差が閾値（−margin）より悪い・`starts_training: false`・発行時刻＝確認したcheck。incidentは性能系統でopen。隔離・レビュー・rollback・escalateなし。学習・評価・release・route・snapshotの表とreplay以外のfileは不変、`requests`だけ1行増える。Evidentlyの頁はreplay workspaceの下で、SIMULATEDの帯と報告digestを持つ。liveのdrift pathは存在しない |
| L02-S2 | `test_fraud_pattern_change_waits_for_mature_labels` | fraud-gen/1.1.0をserving appとF01で再生。loopがF01のcohortから計算したラベル状態がO03の状態と一致（day-37・38は`immature`、成熟cohortは`mature`で件数も一致）。日ごとの窓は`wait_for_labels`（入力driftは2窓目で確認されるが待つだけ）。成熟cohortでconceptが`corroborated`（day-38の窓）でraiseし、改善案件1件（確認reportはday-38、drift信号は報告と一致）。成熟前に案件・レビュー・escalateなし。再処理で何も増えない。取引量の増加（別stream）は待機2回の後、劣化なしで`escalate`1回、案件なし。被覆を満たせない方針で、期日の来たday-38の窓を再検査すると`label-shortage`→random_auditのレビュー1件（候補はその窓でラベルの届かない予測、queueの時計は再生の時刻） |
| L02-S3（X13） | `test_schema_break_is_quarantined_and_drift_is_diagnosed_without_a_storm[anomaly, nlp]` | anomaly（6窓のtorque単位誤りと6窓＋成熟後の再検査の校正ずれ）、nlp（日本語、新しい語彙＋成熟後の再検査、文長）。品質障害の窓はすべて`quality_failure`で壊れたfieldは入力driftにならず、窓ごとにquarantine（品質incidentは2窓目でraise）。隔離した窓のdrift信号は確認に数えず（`quarantined_window`。nlpでは日本語の窓で文長などがflagになる）。driftは品質ok・`drift-for-review`で、1窓目は保留、2窓目でescalate 1回、以後は保留。成熟後の再検査では入力の判定が重複、conceptは新しい判定（O02の変更、O03の抑止台帳でも同じ）。案件・レビュー・rollbackなし、表とfileは不変、再処理で何も増えない |
| L02-S4 | `test_label_shortage_goes_to_review_and_known_failures_roll_back` | release world（router、Blue/Greenのworker、推論・route記録）、liveのloopは実時刻。liveのloopは未来の時刻と宣言のラベル状態を拒否する。Greenがdeploy後に失敗（5xx）＝既知の障害。loopのtokenなしでは認証で`deny`しescalate、別streamは同じ障害を`open_incident_elsewhere`で保留しpolicyにも問わない。`resolve`はtokenなし・偽のtoken・agent・service・`ops-loop`自身のtoken・`CLAUDECODE=1`を拒否し、人（`operator`、model_operator）のtokenで記録される（`by`・roleはtoken由来）。rollbackを決めた直後のcrash（`ops_after_observed`）の後に契約から事前許可を外すと、再起動でpolicyに問い直して`refused`、rollbackしない。pendingの間に人が`resolve`するとpendingは`cancelled`で、再起動しても何もしない。再生のstreamは`service_check`を`simulated_stream`で拒否する。元の契約とloopのtokenでは`pre-authorized`でcontrollerのrollbackがBlueへ戻す。その直後（結果の記録の前）にprocessが死に、人が`resolve`しても始まったrollbackは取り消されず（`started_effects`）、再起動でcontrollerの操作記録から`done`と照合される（記録`release-rollback`、routeの世代が一致、loopはdeployしない、再処理で増えない）。戻ったBlueの失敗は事前許可の手がなくescalate。Greenをdeployし直して健全にした後、前の（失敗した）deployを名指すcheckは`evidence`で拒否し、rollbackしない。label不足は3日後の仮想時刻の再生（simulatedのstream）：queueが使えなければ`unavailable`で成功にせず人へ戻し、その間は別streamも保留。F02の実のqueue（interface経由）で`done`、enqueued＋skipped＝27。代役queueに1件（random_audit・label_shortage・27件・同じ冪等key・loopの時計）。届かないと宣言されたラベルだけが欠ける被覆不足は、レビューせず人へ戻す |
| L02-S5 | `test_cooldown_and_dedup_survive_replay_and_restart` | CLIの別processを`ops_after_observed`で落とす（exit 137、要求なし）。再起動のprocessが`resumed`を記録し案件1件、さらにCLIとin-processで再実行しても新しい観測0・要求1行。同じreportの後の再検査は全信号`suppressed_duplicate`。同じ報告を別のstreamで処理しても（再校正の後に相当）、incidentがopenの間も人が`resolve`した後も`already_issued`で要求は増えない。段差の続く4窓：12時間後は`suppressed_cooldown`、agentのtokenの`resolve`は拒否、人の`resolve`の後は`open_case_limit`、要求を`Stopped`にした後は`case_cooldown`、168時間後に2件目（要求は`Stopped`と`Contracted`の2行） |
| 再レビュー | `test_effects_in_flight_replay_separation_and_rolling_case_bound` | 素のproject（worldなし）。rollbackの呼出しの中で人が`resolve`しても、始まったrollbackは取り消されず`done`で記録され（解決は`started_effects`に記録、`cancelled_effects`は空）、再実行で2度呼ばない。`effect_started`の直後のcrash：人が閉じた後の再起動はcontrollerに記録がないので`not_done`（取り消しではない）、openのままなら再起動でrollbackする。レビューは結果の記録の前のcrashの後、人が閉じても、再起動で同じkeyで照合し`replayed`（queueの依頼は1件のまま）。再生のloopは印のないprojectで拒否され、再生のopenのincidentと案件はliveのloopを保留せず上限にも数えない。閉じた3件の案件は、窓（720時間）の内では`case_limit`、窓を過ぎれば上限にならない |
| O02の変更 | `test_o02_followups_replay_marker_cohort_keys_and_concept_source` | O03の設定（notes接頭辞）と`ReplayMarker`の版はliveで保存・読込み・liveの窓の`check`を拒否され、replay storeでは保存・読込みでき、印を落とす子版は拒否、後の版は印を継ぐ。印なしの文書に`replay`はない。同じ窓の未成熟と成熟のcohortでは、窓の信号は重複・ラベル信号は新しい判定・同じcohortは全部重複、台帳に両方のcohort digest。旧形式の台帳は拒否。`concept_source`はdevの行を照合し（acceptance・誤ったsplitは拒否）、`build_baseline`の`concept_cohort`は`split: train`のprofileにdevの出所を記録する |

### 実行記録（2026-11-17）

| 回 | 内容 | 結果 |
|---|---|---|
| 1 | S1単独 | 1 failed：改善案件の`margin`に報告の閾値（負の値）を入れて検証に落ちた。`threshold`（報告の向きのまま）に変えた |
| 2 | S1 | 1 failed：testの時刻の文字列比較（形式の違い）。datetimeで比べるよう直した。次に 1 passed |
| 3 | S2・S4・S5（`-n 3`） | S4・S5 passed、S2 failed（drift信号に`label_prior`も入る。報告と一致することを検査するよう直した）。次に S2 passed |
| 4 | X13（`-n 2`） | nlp passed、anomaly failed：入力と予測の2つのincidentで2回escalate。系統とmodelで保留するよう直した。次に 2 passed |
| 5 | O02の回帰検査 | 1 failed：旧形式の台帳の検出が、schema（index）を当てた後だったため`OperationalError`。検出を先にした。次に 1 passed |
| 6 | S2にlabel不足の経路を追加 | 1 failed：成熟cohortの報告はconceptがdriftなので`degradation-without-mature-labels`（正しい判定）。期日の来たday-38の再検査に変えた。次に 1 passed |
| 7 | 全7件、`-n 4` | exit 0、7 passed、wall 28秒 |
| 8 | mutation 13件（下表） | 13件とも対応する検査が失敗。実行前後でsourceのSHA-256は同じ |
| 9 | S4にF02の実queueを追加（effectにincidentを記録） | 1 passed |
| 10 | 最終：全7件、`-n 4`（負荷平均8前後） | exit 0、7 passed、pytest 29.5秒、wall 30秒 |
| 11 | O02・O03の再検証：`tests/integration/test_drift.py`、`tests/unit/test_drift_stats.py`、`tests/scenarios/test_drift_usecases.py`、`-n 4` | exit 0、35 passed、pytest 35.0秒、wall 36秒（`signals.py`の変更の後にも別途35 passed） |
| 12 | レビュー指摘1〜8の修正後、S4（書き直し） | 1 failed：別streamで保留するべきサービスの判定が、保留の前にpolicyへ問うていた。サービスの経路では保留をpolicyの前にした。次に 1 passed |
| 13 | S5・X13・S4（`_record`の別streamの保留の検査を追加） | すべてpassed |
| 14 | レビュー修正のmutation R1〜R10（下表） | 10件とも対応する検査が失敗。実行前後でsourceのSHA-256は同じ |
| 15 | 最終：全7件、`-n 4`（負荷平均10〜13） | exit 0、7 passed、pytest 39.4秒、wall 40秒 |
| 16 | O02・O03の再検証（同じ3 file、`-n 4`） | exit 0、35 passed、pytest 41.0秒、wall 42秒 |
| 17 | 再レビュー指摘1〜3の修正後、素のprojectの回帰検査 | 1 passed（1.8秒） |
| 18 | 全8件、`-n 4`（負荷平均13前後） | exit 0、8 passed、wall 48秒 |
| 19 | 再レビュー修正のmutation N1〜N8（下表） | 8件とも対応する検査が失敗。N4は最初の書換えが構文誤り（`except`が残った）で無効だったので、正しい書換えでやり直し 1 failed。実行前後でsourceのSHA-256は同じ |
| 20 | 最終：全8件、`-n 4`（負荷平均14〜16） | exit 0、8 passed、pytest 39.5秒、wall 40秒 |
| 21 | O02・O03の再検証（同じ3 file、`-n 4`） | exit 0、35 passed、pytest 36.7秒、wall 37秒 |

`uv run --frozen ruff check`・`ruff format --check`（L02のsourceとtest、O02の5 file）はエラーなし。`uv run --frozen mypy src/mlops_factory/loops/operations src/mlops_factory/monitoring`は39 fileで問題なし、2つのtest fileも問題なし。

### mutation（一時的に実装を壊して戻した）

| # | 壊した箇所 | 失敗した検査 |
|---|---|---|
| M1 | ラベル信号の決定keyを窓だけにする | O02の回帰検査、X13 |
| M2 | conceptの`corroborated`を外す | S2 |
| M3 | 未完了の案件の上限を外す | S5 |
| M4 | openのincidentで保留しない | X13 |
| M5 | rollbackを常に許可する | S4 |
| M6 | 全体比較も診断する | S1 |
| M7 | liveの設定directoryで再生の設定を受け付ける | O02の回帰検査 |
| M8 | `check`で`check_provenance`を呼ばない | O02の回帰検査 |
| M9 | 処理済みの観測を処理し直す | S5、X13 |
| M10 | 既知の障害もescalateしrollbackしない | S4 |
| M11 | queueが使えないレビューを`done`にする | S4 |
| M12 | 被覆不足を`immature`と読む | S4、S2 |
| M13 | ラベル待ちを改善案件にする | S2 |

再現script：scratchpadの`l02-impl/mutate.py`（実行の後、全sourceを元のbytesへ戻しSHA-256を照合する）。M1〜M13はレビュー修正の前の版で実行した。M3の対象（loopごとの未完了の案件の上限）はcaseごとの上限に置き換わったので、修正後の版ではR1が同じ役をする。

### レビュー指摘の修正（2026-11-17）

| # | 指摘 | 修正 | 回帰検査 |
|---|---|---|---|
| 1 | 案件の上限・重複・要求idがstreamごとで、別streamで同じincidentの2件目の要求が出る | caseのすべてのstreamの案件で上限を見る。同じincidentと証拠は`already_issued`。要求idとレビューの冪等keyはcase・incident・証拠から決める。別streamでopenのincidentは保留 | S5（別stream2回）、S4（別streamの保留） |
| 2 | `resolve`が申告のroleだけを見る（loop自身が閉じられる） | G03のtokenで人を認証。agent・service、loopのactor名、Claudeのsessionの中を拒否 | S4、S5 |
| 3 | 再起動でpendingの作用をpolicyに問い直さない。`resolve`がpendingを無視。loopが自分でtokenを作る | 作用の直前にincidentの状態とpolicyを確かめ直す。`resolve`がpendingを取り消す。loopは登録された`ops-loop`のtokenで問う（示すことを明記） | S4 |
| 4 | liveのloopが未来の時刻を受け付ける | 壁時計＋5分より後は`future`で拒否。S4のlabel不足は仮想時刻の再生（simulatedのstream）にした | S4 |
| 5 | レビューできる予測のない被覆不足を黙って`none`にする | 人へ戻す（escalate） | S4 |
| 6 | liveのloopが宣言のラベル状態を使う | `declared_labels`で拒否 | S4 |
| 7 | 隔離した窓のdriftが確認に数わる | 数えない（`quarantined_window`）。未対応のraiseにも使わない | X13（nlp） |
| 8 | 古いdeployを名指すと健全なreleaseをrollbackし得る | 現行releaseを置いた最後の操作だけを判定し、ほかは`evidence`で拒否 | S4 |

| # | 元に戻した修正 | 失敗した検査 |
|---|---|---|
| R1 | 上限をこのstreamの案件だけで見る（要求の存在も見ない） | S5 |
| R2 | `resolve`で申告の人を信じる | S4、S5 |
| R3a | rollbackの直前にpolicyへ問い直さない | S4 |
| R3b | `resolve`がpendingを取り消さず、作用の前にincidentを確かめない | S4 |
| R4 | liveのloopが未来の時刻を受け付ける | S4 |
| R5 | レビューできる予測のない被覆不足を`none`にする | S4 |
| R6 | liveのloopが宣言のラベル状態を受け付ける | S4 |
| R7 | 隔離した窓のdriftを確認に数える | X13（nlp。anomalyの単位誤りの窓にはdriftのflagがなく通る） |
| R8 | 指定された古い操作を判定する | S4 |
| R9 | サービスの経路で別streamの保留をしない | S4 |
| R10 | drift・ラベルの経路で別streamの保留をしない | S4 |

再現script：scratchpadの`l02-impl/mutate_review.py`。

### 再レビュー指摘の修正（2026-11-17）

| # | 指摘 | 修正 | 回帰検査 |
|---|---|---|---|
| 1 | 作用の途中の`resolve`が取り消しを記録し、実際に行われたrollbackが「取り消し」と残る | 呼出しの前に`effect_started`をdurableに書く。`resolve`は始まった作用を取り消さず`started_effects`に記録。結果はloopを読み直して追記。再起動では相手の記録から照合（controllerの操作記録、queueへの同じkeyの再送） | 再レビューの回帰検査、S4 |
| 2 | 再生のstreamがliveのstreamを保留させる | 上限と保留は同じ出所のstreamの間だけ。再生のloopは複製のprojectでだけ動き、`service_check`を拒否 | 再レビューの回帰検査、S4 |
| 3 | `max_cases`が一生の上限 | 未完了か直近720時間の発行に数える流れる窓。`OpsLimits`の説明を直した | 再レビューの回帰検査 |

| # | 元に戻した修正 | 失敗した検査 |
|---|---|---|
| N1 | `resolve`が始まった作用も取り消す | 再レビューの回帰検査、S4 |
| N2 | rollbackの呼出しの前に`effect_started`を書かない | 再レビューの回帰検査 |
| N3 | 再起動で始まった作用を新しい作用として扱う | 再レビューの回帰検査、S4 |
| N4 | 結果の追記を読み直して再試行しない | 再レビューの回帰検査 |
| N5 | 再生がliveを保留・上限に数える | 再レビューの回帰検査 |
| N6 | 再生のloopがどのprojectでも動く | 再レビューの回帰検査 |
| N7 | 再生のstreamがreleaseを判定する | S4 |
| N8 | 案件の上限を一生の上限にする | 再レビューの回帰検査 |

再現script：scratchpadの`l02-impl/mutate3.py`。

## 統合時に必要な変更（主セッション）

1. `cli/main.py`：`from mlops_factory.loops.operations.cli import ops_app` と `app.add_typer(ops_app, name="ops")`。
2. `tests/scenarios/catalog.yaml`のX13：`remaining: L02`を外し、`tests:`に`tests/scenarios/test_x13_ops_diagnosis.py`を加える（既存の2件は残す）。
3. 任意：`ImprovementCase`（`mlops_factory.loops.operations.model:ImprovementCase`、`factory.ops.improvement_case/v1`）を`contracts/registry.py`の`LAZY_MODELS`に登録する。
4. O02・O03の再検証（`signals.py`・`alerts.py`・`config.py`・`baseline.py`・`cli.py`を変えた）。上の実行記録21では35 passed。
5. 運用（人の作業）：projectでloopにrollbackを許すには、人がG03の`factory permit actor-add`でactor `ops-loop`（role `agent`）を登録し、そのtokenを`FACTORY_OPS_TOKEN`としてloopに渡す。登録しなければloopは既知の障害もrollbackせず人へ戻す。
