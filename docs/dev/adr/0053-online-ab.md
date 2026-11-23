# ADR-0053: オンラインのA/B（実験文書・割付の記録・fallback・exposureとoutcomeの受付）

- 状態：採用（2026-11-16、S09。2026-11-17にレビュー指摘1〜5と再レビューの指摘1・5・6を反映（下記「レビュー指摘への対応」）。2026-11-17に主セッションがS09のverify（終了0）とdoneを行った。証拠は[tasks/evidence/S09.json](../../../tasks/evidence/S09.json)）
- 実装：
  - `src/mlops_factory/abtest/online.py`（新規）：
    - 実験文書`factory.runtime.experiment/v1`（`ExperimentDoc`、`publish_experiment`）
    - binding（`binding`・`open_binding`・`active_binding`）、`activate`・`deactivate`、`permit_admitted_experiment`・`permit_revoked`
    - `subject_of`
    - `Claim`（routerからworkerへの割付ヘッダ）、`check_claim`（workerの検査）
    - `RouterExperiments`（routerの実験の状態、収束、割付、kill switch、exposure／outcomeの受付）
  - `src/mlops_factory/abtest/store.py`：`start_in`・`stop_in`・`record_predictions_in`・`now_in`（呼出し側のtransactionの中で動く版。公開APIの挙動は変えない）
  - `src/mlops_factory/abtest/cli.py`：`factory abtest online-start|online-stop|online-status`
  - `src/mlops_factory/control/migrations/0013_ab_online.sql`（新規）：`ab_online_runs`・`ab_online_stops`
  - `src/mlops_factory/serving/records.py`：予約ごとの割付、割付の検査、完了と同じtransactionでのS06予測行
  - `src/mlops_factory/serving/app.py`：割付ヘッダの解釈、全応答への`X-Factory-Candidate`・`X-Factory-Release`
  - `src/mlops_factory/runtime/router.py`：
    - 実験の適用、応答ごとの身元の検査、fallback、再経路づけ
    - `POST /v1/{case}/exposures`・`POST /v1/{case}/outcomes`
    - `/routez`の`experiment`・`answers_refused`
  - `src/mlops_factory/release/controller.py`：
    - `start_experiment`（shadowの検査つき）・`stop_experiment`
    - 実験中のdeploy・rollbackの拒否
    - guardのrollbackによる緊急停止
- 検査：`tests/integration/test_abtest_online.py`（S09-S1〜S5の12件と、レビュー・再レビューの指摘の回帰検査8件。計20件）
- 関連：ADR-0048（Blue-GreenとA/Bの状態を分ける）、ADR-0049（S06）、ADR-0052（S08）、ADR-0025、ADR-0029、ADR-0030、ADR-0047
- 主セッションへの依頼（共有file）：
  - `contracts/registry.py`の`LAZY_MODELS`の`"factory.runtime.experiment/v1": "mlops_factory.abtest.online:ExperimentDoc"`（登録済み）。
    - schemaは、レビュー対応（`stop_kind`の`revoked`・`inconsistent`）の後に、主セッションが書き出し直した。再レビュー対応では`ExperimentDoc`を変えていない。
  - `cli/main.py`は変えない（新しいcommandは、すでに`factory abtest`として載っている`abtest/cli.py`に置いた）。

## 背景

ADR-0048は、A/Bを2つに分けた。

- S06：計画・割付・解析を、オフラインで検証する。
- S09：オンラインの割付。routeの文書（1つのrelease、Blue-Green）を変えずに、A/Bを別の文書に置く。

S08のレビューは、routerが応答ごとに、答えたworkerを確かめることも求めた（ADR-0052の限界）。

## 決定

### 状態の置き場所

- routeの文書は、従来どおり1つのrelease（対照の腕）を指す。release記録が正本である。
- A/Bの正本は、制御DBのbinding（migration 0013）である。caseが実験中かどうかは、bindingが決める。
  - `ab_online_runs`：計画のdigestごとに次を持つ。
    - 腕ごとのrelease・candidate・起動時のworker（upstream）
    - 処置の候補のpermit（idとdigest）
    - 開始時のrouteの世代、計画の固定終了時点
  - 1つのpermitは、1つの実験だけを許す（種類「実験」の使用）。
    - `start_failed`で終わり、そのplanで割付が1件も無い（traffic を出していない）bindingは、使用に数えない。
    - 判定は、開始のtransactionの中で行う（`permit_admitted_experiment`）。caseのrelease操作で直列になる。
  - `ab_online_stops`：終わり方と理由。
    - 種類は`stopped`（人）・`emergency`（事前許可の緊急停止・guard）・`revoked`（permitの取消し）・`inconsistent`（routerが適用できない）・`ended`（固定終了時点の後）・`start_failed`。
    - `ended`以外では、S06のrunを固定終了時点の前に`stopped`にする。解析は`inconclusive`になる。
  - S06の`ab_runs`の開始・停止と、同じtransactionで書く（`ABStore.start_in`・`stop_in`）。
  - 追記のみ（UPDATE・DELETE・REPLACEは、triggerで拒否）。
  - caseごとに、停止していないbindingは1つまで（書込みのtransactionで確かめる）。
- 実験文書`.factory/runtime/experiments/<case>.json`は、bindingのrouter向けの写しである。
  - 世代のcompare-and-swapで置き換える（routeと同じ）。
  - routerは、fileが変わると読み直す。fileが消えれば、文書は無いものとする。
  - 読めたときだけ、fileの印（inode・時刻・大きさ）を覚える。読めなければ、次の要求で読み直す。
  - このcaseの正しい文書なら、低い世代でも新しいfileでも受け取る（文書を消した後の開始は、世代0から書く）。適用するかどうかは、世代ではなくbindingとの一致で決める。
- 予約（`prediction_requests`）には、割り付けた計画のdigestを残す（`ab_plan_digest`。migration 0013が列を加える）。割付の契約（`Assignment`）は実験idしか持たないので、版の違いを計画のdigestで区別する。
- 書く順序：開始は「文書→binding」、停止は「binding→文書」。
  - どちらの間でcrashしても、routerが適用しない状態（bindingの無い文書、または閉じたbinding）が残るだけである。
  - 開始で、文書の後のtransactionが失敗すると、文書を`stopped`（`start_failed`）で出し直す。

### router

- 要求ごとに、caseの動いているbindingを制御DBから読む（正本）。次をすべて満たすときだけ、実験を適用する。
  - 実験文書が`active`で、同じ計画と、同じ腕（名前・役割・release・candidate）を名指す。
  - bindingの対照のreleaseとcandidateが、routeのものである。
  - digestで読んだ計画が、bindingの実験・case・candidateと一致する。
  - bindingのpermitが取り消されていない。
- 腕はreleaseとcandidateで識別し、portでは識別しない。
  - 対照のworkerは、routeのworkerである。
  - 処置のworkerは、S08のslot記録（その候補のprocessつきの記録）である。無ければ起動時のupstreamを使う。ただし、routeがそのportを使っていれば、処置のworkerは無いとする。
- 文書の不一致でbindingを止める前に、fileを直接読み直す（`read_now`）。止めることは元に戻せないので、cacheした文書や失敗した読込みでは決めない。
  - 読込みの誤り（例：EMFILE）は、その要求を503 `experiment_unavailable`にする。何も止めない。
  - 読み直しても一致しない（無い、壊れている、別の計画や腕を名指す）ときだけ、次のとおり止める。
- 動いているbindingを適用できなければ、その場で安全な状態に収束させる。
  - bindingを`inconsistent`（または`revoked`）で止め、理由を記録する。
  - 要求は、実験外としてrouteで答える。それを理由に、要求を拒否しない。
  - 止めるのは、そのbindingの計画だけである（`deactivate(plan_digest=...)`）。新しい計画は止めない。
  - 止める記録を書けなければ、503 `experiment_unavailable`（次の要求でやり直す）。
- subjectは計画の単位から取る（`subject_of`）。
  - `customer`：`customer_id`。前後の空白を除く。null・空・文字列でないものは不明。
  - `input_digest`：鍵付きのrecord digest（ADR-0047。eventの`input_ref.digest`と同じ）。routerはworkerと同じ鍵を読む。
  - `origin_day`：`origin`のUTCの日。
  - 1つの要求のrecordは、subjectが1つでなければならない（422 `mixed_subjects`）。
- 割付は、S06の`ABStore.assign`で、答えの**前に**記録する。計画のdigestを渡し、要求ごとに計算し直さない。
  - subject不明は計画どおりに扱う。
    - `refuse`：422 `unknown_subject`。idなしで数える。
    - `control_excluded`：対照で答え、実験外とする。
  - runが終わっていれば、実験外として答える。割付を記録できなければ、503 `experiment_unavailable`。
- 割付は`X-Factory-AB-*`ヘッダ（`Claim`）でworkerへ送る。clientの同名ヘッダは転送しない（許可リストのヘッダだけを転送する）。
- 処置が答えられないときは、対照が答える。割付は書き換えず、理由を付けてfallbackとして記録する（ITT）。
  - 試して分かる場合：接続できない（`treatment_unreachable`）、`not_ready`（`treatment_not_ready`）、処置のworkerと確かめられない（`treatment_unidentified`）。
  - 試さずに分かる場合：処置のworkerが無い（`treatment_unreachable`）、kill switch（`kill_switch`）。
  - timeout・`overloaded`・`record_unavailable`では、fallbackしない。処置がすでに予約している可能性と、負荷の偏りのためである。
- 未完了のkey（再送）：
  - 処置に予約したkeyは、処置のworkerでだけ再開する。処置のworkerが無いとき、またはkill switchの間は、503 `reserved_release_unavailable`。処置の新しい予測は作らない。
  - 対照に予約したkeyは、対照で再開する（処置のsubjectなら`fallback_resumed`）。
  - 動いている計画の外で予約したkey（開始の前、別の計画・版の下）は、計画のdigestで見分け、実験の外で、予約したreleaseに再開する。割付は記録しない。保存した割付は書き換えない。
- workerが`assignment_required`・`assignment_stale`の409を返したら（予約はしていない）、その時点の状態でもう一度だけ経路を決める。routerの読込みとworkerの読込みの間に、実験が始まった・止まった場合のためである。
- 応答ごとの身元の検査（S08のレビュー）：
  - workerの全応答に、`X-Factory-Candidate`と、記録storeがあれば`X-Factory-Release`を付ける。
  - routerは、送り先のrelease・candidateと照合する。違う・無い応答は渡さない（503 `upstream_mismatch`／`upstream_unidentified`。処置ならfallbackする）。
  - 実験の有無にかかわらず、すべての応答に当てる。数は`/routez`の`answers_refused`に出す。
- exposureとoutcomeは、routerの`POST /v1/{case}/exposures`・`/v1/{case}/outcomes`で受け付ける。
  - loopbackで、Hostを検査し、`application/json`を必須とする。approval/app.pyは使わない（F02と同じbatchのため）。
  - 予測id（`X-Prediction-ID`）から、S06の予測行で計画とsubjectを引く。実験の予測でないidは、404 `unknown_prediction`。
  - exposure：`ABStore.record_exposures`。時刻はrouterの今。同一の再送は200。内容の違う重複は409 `duplicate_exposure`（保存しない）。
  - outcome：`ABStore.record_outcomes`。観測時刻はrouterの今。
    - 同じidで、同じsubject・値・発生時刻なら再送（200、保存しない）。
    - 違う内容は、S06どおり重複として保存する（解析は`invalid`）。そのうえで409 `duplicate_outcome`を返す。
  - 予測の生成とは別の記録である。受付は予測を作らない。

### worker

- 割付ヘッダが壊れていれば、予約の前に400 `invalid_assignment`。
- 予約のtransactionの中で、制御DBと照合する（`check_claim`）。
  - 割付の計画が、caseの動いているbindingでなければ、409 `assignment_stale`。止まった計画の割付、古い計画の割付、止めた瞬間に送られていた要求が、これに当たる。
  - 次のどれかが違えば、409 `assignment_mismatch`。
    - 自分のreleaseが、割付の腕を受け持つ。fallbackは、処置のsubjectに対照が答える場合で、理由がrouterの符号（5つ）のどれかのときだけ。
    - subjectを自分でrecordから計算し直し、一致する。
    - 確率が計画の値で、腕が計画のhashの腕であり、記録された割付の腕である。
- caseの実験が動いている間、割付のない新しい要求は409 `assignment_required`。routerを通らない予測を作らない。
- 予約とeventに、割付（experiment_id・subject・腕・確率）を残す。
  - 予約し直し（再送）は、保存した割付を使い、書き換えない。
  - 割付つきの再送は、同じ割付でなければ409 `assignment_mismatch`。
  - 割付つきの再送は、予約した計画のdigestも同じでなければならない。
  - 割付なしの再送は、保存した割付のまま再開する。ただし、動いている計画（digest）で予約したkeyは割付を要する（409 `assignment_required`）。
- 完了と同じtransactionで、S06の予測行（答えた腕、fallbackの理由）を書く。
  - runが終わっていれば、行は書かない（eventには割付が残る）。
  - それ以外で拒否されたら、予測を返さない（503）。

### 開始・停止とreleaseの排他（`ReleaseController`）

- `start_experiment(plan, permit, shadow_records=...)`は、caseのrelease操作（kind `reconcile`、detail `by: abtest`）を持って行う。deploy・rollback・supervisorの起動と、交互に進まない。
- 開始の条件。どれかが欠ければ`ReleaseRefused`で、何も起動しない。
  - 計画が登録済み・online・未決の値なし・期間内・未開始である。
  - 対照の腕が、routeの名指す現在のreleaseである。処置は別の候補である。
  - kill switchが無く、開いた実験が無い。
  - 対照のworkerがreadyである。
  - permitが、deployにも実験にもまだ使われていない。
  - G03の`check_permit`が、処置の候補のpermitを許す。
- 生きたrelease操作があれば、`ReleaseBusy`。
- permit（判断）：
  - 1つのpermitは、1つの実験だけを許す。その使用はbindingに記録する。
  - 開始がbindingを書いた後に失敗しても、割付が1件も無ければ（trafficを出していなければ）、permitは使われていない。割付が1件でもあれば、使われている。
  - deployの使用（`permit_uses`）とは別に数える。そのため、同じpermitで処置を1回deployできる。A/Bは処置を一部のtrafficに出すだけで、permitが許すdeployより狭い。
  - 動いている実験のpermitが取り消されると、routerが`revoked`で実験を止める（1秒以内に読み直す）。
- 処置のworkerは、deployと同じく空いたslotに起動する（既定は`ProcessLauncher`）。slot記録があるので、supervisorが採用し、`make stop`が止める。
  - 保持中のreleaseがそのportにあれば、deployと同じく退役させる。
  - readyと互換性（deployと同じschemaの検査）を確かめる。
  - **deployと同じshadowの検査**（`checks.shadow`、契約のpolicy）で、shadowの標本を両方のPredictorに通す。通らなければ、live trafficに出す前に`aborted`になる。
  - 失敗したら`aborted`で終える。処置のworkerを止め、実験は始まらない（文書は、出していれば`start_failed`）。
- `activate`が文書を出し、その後でS06のrunの開始とbindingを1つのtransactionで書く。routerの確認（文書の世代と、動いているbindingの計画）を記録する。
- 実験が開いている間は、deploy・rollbackを拒否する。
  - 操作の前と、操作を始めた直後にもう一度確かめる。競合は`aborted`で終わり、何も動かない。
  - 例外はguardのrollbackである（`rollback(stop_experiment=True)`。事前に許可された緊急の戻り道）。先に実験を`emergency`で止め、処置のworkerも止める。
- `stop_experiment(reason, emergency=False)`：
  - S06のrunとbindingを、1つのtransactionで終える。
  - 文書を`stopped`にし、処置のworkerをdrainしてから止める。
  - routeには触れない。
  - 固定終了時点の後なら、`ended`として閉じる。
- CLI：`factory abtest online-start --shadow-input PARQUET ...`・`online-stop [--emergency]`・`online-status`。

## レビュー指摘への対応（2026-11-17）

1. **binding が開いているのにrouterが文書を適用しないと、caseの全要求が409**（MEDIUM-HIGH）。
   - 腕をreleaseとcandidateで識別し、upstreamは実行時にrouteとslot記録から決める（上記「router」）。deployの後の再起動で、対照のworkerがBlueに移っても実験は適用される。処置のsubjectは、fallbackで対照が答える。
   - 適用できない動いているbindingは、routerが`inconsistent`で止めて収束させる。要求は拒否しない。
   - 開始は文書を先に出す。transactionの失敗では文書を`start_failed`で出し直し、bindingは残らない。
   - 回帰検査：`test_review_router_converges_instead_of_refusing`と、S09-S2の`[anomaly-supervisor-restart]`（実際のsupervisorの再起動で対照のportが動く）。
2. **workerが古い・偽の割付を受けた**（MEDIUM）。
   - 割付の計画が、caseの動いているbindingであることを求める（`assignment_stale`）。
   - fallbackの理由を、routerの符号に限る。腕を、計画のhashとも照合する。
   - loopbackのportは、同じUIDだけでなく、どのlocal processからも届く。限界の記述を直した。
   - 回帰検査：`test_review_worker_refuses_stale_and_forged_claims`。
3. **kill switchが、処置に予約したkeyの再送を覆わない**（LOW-MEDIUM）。kill switchの間は503 `reserved_release_unavailable`で、処置の新しい予測を作らない。回帰検査：`test_review_kill_switch_covers_resumed_treatment_keys`。
4. **permitとshadow**。
   - 開始時にdeployと同じshadowの検査を行う。
   - 1つのpermitは1つの実験だけを許す（一意index）。
   - permitの取消しで、routerが実験を`revoked`で止める。
   - 回帰検査：`test_review_permit_is_single_use_shadowed_and_revocation_stops`。
5. **開始直前の未完了keyが再開できない／文書とbindingの照合が無い**（LOW）。
   - 実験の外で予約したkeyは、実験の外で再開する。
   - routerは、文書をbindingと照合する。別の開始済みrunを名指す文書では、そのrunに割付を書かず、bindingを`inconsistent`で止める。
   - 回帰検査：`test_review_keys_reserved_before_a_start_finish_outside_it`と、項目1の検査の(B)。
- 追加：`online-start`・`online-stop`・`online-status`のCLIを、S09-S1[anomaly]（実際のrouter processとworker process）で使って検査した。

### 再レビューの指摘への対応（2026-11-17）

1. **一時的な不具合で、動いている実験が恒久に止まる**（MEDIUM）。
   - 原因は2つあった。
     - (a) fileの印を、読む前に覚えていた。読込みが一度失敗すると、fileが変わるまで読み直さず、不一致として実験を止めた。
     - (b) 世代の増えない文書を無視していた。文書を消した後の開始は世代0から書くので、新しい実験が最初の要求で止まった。
   - 対応：
     - 読めたときだけ印を覚える。世代にかかわらず、このcaseの正しい文書を受け取る。
     - 止める前にfileを直接読み直し、読込みの誤りは503（止めない）とした。
   - 回帰検査：`test_review_document_glitches_never_stop_an_experiment`。
5. **実験の同一性を、計画のdigestでなく実験idで見ていた**（LOW）。
   - 版1で予約したkeyが、同じ実験idの版2の中で再開していた。腕と確率が同じなら再開し、違えば409のままだった。
   - 予約に計画のdigestを残し、routerとworkerは計画のdigestで比べる。
   - 回帰検査：`test_review_resumed_keys_follow_the_plan_digest`。
6. **失敗した開始がpermitを使い切る**（LOW）。
   - 割付の無い`start_failed`のbindingは、permitの使用に数えない（上記「状態の置き場所」）。一意indexは、transaction内の判定に替えた。
   - 回帰検査：`test_review_a_failed_start_uses_the_permit_only_after_traffic`（trafficを出した失敗は数えることも確かめる）。

## 代替案

- **routeの文書に重みを持たせる**：ADR-0048のとおり、Blue-GreenとA/Bの状態が混ざる。
- **routerがS06の予測行を書く**：workerの記録とrouterの記録が別のtransactionになり、片方だけ残る。workerの完了と同じtransactionにした。
- **割付を答えの後に記録する**：処置の障害で割付が欠け、SRMになる。答えの前に記録する。
- **fallbackで割付を対照に書き換える**：答えた腕で数えると、処置が止まった間にSRMが出る。S09-S3の再生では、p ≈ 1e-18〜1e-21だった。ITTを保つ。
- **腕をportで識別する**（最初の実装）：deployとruntimeの再起動で対照のportが変わると、文書がrouteと合わなくなり、caseの全要求が409になった（レビュー指摘1）。
- **適用できない状態で503を返し続ける**：bindingが開いたまま、deploy・rollbackも止まる。安全な状態（routeで答え、実験を記録つきで止める）へ収束させる。
- **permitを、deployの使用（`permit_uses`）として使用済みにする**：勝った処置のdeployに、新しいpermitが要る。実験の使用は別に数え、1つのpermitで1つの実験とした。
- **permitの一意indexを残す**：trafficを出す前に失敗した開始でも、permitを使い切る（再レビュー指摘6）。transactionの中の判定にした。
- **文書の世代を単調に保つ**（最初の実装）：文書を消した後の開始を不一致と見て、止めてしまう（再レビュー指摘1）。適用の正本はbindingなので、世代では決めない。
- **exposure・outcomeを運用API（`:8200`）に置く**：F02と同じbatchで`approval/app.py`を変えることになる。routerに置き、loopback・Host・`application/json`の検査を共有した。

## 限界

- worker・routerのportはloopbackで、認証が無い。
  - 同じUIDに限らず、**どのlocal process（どのuser）からも**要求を送れる。
  - 身元のヘッダも割付のヘッダも、そうしたprocessは偽れる。
  - workerの検査（動いている計画、記録された割付、計画のhash、自分のrelease、routerの符号のfallback理由）が、割付を正しく保つ範囲である。正しい符号を名乗る偽のfallbackは、見分けられない（fallbackのguardrailの数を増やしうる）。
  - exposure・outcomeの入口も同じである。
- routerの読込みとworkerの読込みの間に実験が始まる・止まる競合は、409 `assignment_required`／`assignment_stale`の後の1回の再経路づけで吸収する。2回続けて変わる場合は、clientが同じkeyで再送する。
- routerが、record digestの鍵を読む（`input_digest`の単位のため）。
- 1つの要求は、1つのsubjectに限る（`input_digest`では、同じrecordだけ）。
- 応答ヘッダで、割付の腕をclientに返す。
- outcomeの重複の判定（同じsubject・値・発生時刻）と書込みは、router process内のlockで直列にする。複数のrouter processからの同時の再送は想定しない（caseごとにrouterは1つ）。
- `make stop`は実験を止めない（slot workerは止まる）。
  - 再起動後は、処置のworkerが無いので、処置のsubjectはfallbackで対照が答える。fallbackのguardrailで`inconclusive`になる。
  - 実験は`online-stop`で閉じる。
- 実験中に人が行うrollbackは拒否する。
  - 先に`online-stop`（緊急なら`--emergency`）を使う。
  - `factory release rollback`には、実験を止めるoptionが無い（`release/cli.py`はS09の範囲外）。
- permitの取消しは、routerが要求を受けたときに読む（1秒のcache）。要求が無ければ、取り消された実験も、次の要求までは止まらない。
- routerがbindingを止める（`inconsistent`・`revoked`）のは、要求の処理の中である。
- 文書のfileが壊れている（JSONや契約として正しくない）場合、読み直しても同じなので、`inconsistent`で止める。読込みの誤り（OSError）だけを一時的なものとして503にする。
- permitの「1つの実験」の判定は、caseのrelease操作で直列になる開始の中で行う。同じpermitを別のcaseの開始に使うことは、permitのtarget（case）で`check_permit`が拒否する。
- S06の予測行の時刻は、workerの完了時刻である。runが終わった後に完了した予測は、S06の記録に入らない。
- 仮想の時計（S09-S3と回帰検査）はin-processでだけ使える。process版のrouterとworkerは、システム時計で動く。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_abtest_online.py`：20 passed、終了コード0。

- 30.7秒（2026-11-17、再レビュー対応の後、手元、load average 約8〜11）。共有fixtureの作成と、2回のsupervisorの起動を含む。
- 最長は`[anomaly-supervisor-restart]`で25.7秒、次が`[anomaly]`で13.7秒。

| scenario | test | 検査 |
|---|---|---|
| S09-S1 | `test_assignment_matches_the_recorded_model_for_every_case[anomaly]` | 次を順に確かめる（下記） |
| S09-S1 | `…[fraud|forecast|recommendation|vision|nlp]` | U07の学習済みproject（`shared_trained`、学習し直さない）のcopyで、2候補をin-processのworker（実際の口）と実際のrouter appで動かし、`activate`で始める。各24 subject |
| S09-S2 | `test_assignment_is_stable_across_router_restarts[anomaly-supervisor-restart]` | 次を順に確かめる（下記） |
| S09-S2 | `…[recommendation]`・`…[fraud]` | in-processのrouterの再起動と文書の出し直しで、腕が変わらない。recommendationの匿名の要求（`control_excluded`）は、対照で答え、eventは実験idと腕だけ（subject・確率なし）、S06の予測行は無い、`served_control`が1。fraudの空の顧客（`refuse`）は422で、予約も予測も無く、`refused`が1 |
| S09-S3 | `test_failed_treatment_falls_back_and_is_visible` | 下記 |
| S09-S4 | `test_experiment_needs_a_permit_and_blocks_releases_while_active` | 下記 |
| S09-S5 | `test_exposure_and_outcome_are_recorded_apart_from_predictions` | 下記 |
| 指摘1・5 | `test_review_router_converges_instead_of_refusing` | 下記 |
| 指摘2 | `test_review_worker_refuses_stale_and_forged_claims` | 下記 |
| 指摘3 | `test_review_kill_switch_covers_resumed_treatment_keys` | 下記 |
| 指摘4 | `test_review_permit_is_single_use_shadowed_and_revocation_stops` | 下記 |
| 指摘5 | `test_review_keys_reserved_before_a_start_finish_outside_it` | 下記 |
| 再レビュー1 | `test_review_document_glitches_never_stop_an_experiment` | 下記 |
| 再レビュー5 | `test_review_resumed_keys_follow_the_plan_digest` | 下記 |
| 再レビュー6 | `test_review_a_failed_start_uses_the_permit_only_after_traffic` | 下記 |

- S09-S1[anomaly]：実際のrouter processと、`ProcessLauncher`の2つのworker processを使う。
  - `factory abtest online-start`（shadowの入力、実際のpermit。permitの期限はシステム時計で判断するので、worldの時計を今にした）で始め、routerの確認とshadowの合格を確かめる。
  - 24 subjectを確かめる（S09-S1の確かめ方）。
  - 直接workerへ送った要求：割付なしは409 `assignment_required`。別の腕を名指す要求は、両方のworkerで409 `assignment_mismatch`で、何も予約しない。
  - `online-stop`で処置のworkerが止まり、`online-status`は開いた実験が無いことを示す。
  - `stop_runtime`（`make stop`）で、両方のworkerが止まる。
- S09-S1の確かめ方：各予測のevent（制御DB）について、次を確かめる。
  - experiment id・腕・subject・確率が、計画のhash（S06の`assign`）でテストが計算した腕と、テストがrecordから計算したsubjectであること。
  - release・candidate・model（名前・版・束のdigest）が、その腕のcandidate manifestから計算した値と一致すること。
  - `input_digest`では、`input_ref.digest`がsubjectであること。
  - routerの応答ヘッダとbodyのcandidateが、その腕を名指すこと。
  - S06の予測行が、すべてfallbackなしで割付の腕であること。`ab_assignments`がテストの計算と一致すること。
  - 両方の腕が要求を受けたこと。2026-11-16の実行の腕ごとの件数（control/treatment）は、anomaly 9/15、fraud 14/10、forecast 11/13、recommendation 11/13、vision 9/15、nlp 6/18。`input_digest`の単位では鍵がcopyごとに作られるので、回ごとに変わる。
- S09-S2[anomaly-supervisor-restart]：
  - supervisor processがAを配る。`ProcessLauncher`でBをGreenにdeployし、Cを処置とする実験を始める（CはBlue）。
  - 16 subjectの後、`make stop`と新しいsupervisorでBがBlueに移る（routeのportが変わる）。
  - 新しいrouter processでも、全要求が200である。各subjectの腕は変わらず、`ab_assignments`の行と時刻も変わらない。
  - 対照のsubjectはBが答え、処置のsubjectはBが`treatment_unreachable`のfallbackで答える。
  - 実験は止まらない（収束の停止なし）。
- S09-S3：計画を過去に置き、router・worker・ABStoreに同じ仮想の時計を渡した（S06の方式）。
  - 実験の前に、別のreleaseを名指すrouteへの答えは、503 `upstream_mismatch`で渡されない。
  - 60 subject（全予測にexposure）の後に処置のworkerを止めた。60＋新しい60 subjectのすべてを対照が答え、処置のsubjectは`treatment_unreachable`のfallbackになった。割付はeventでも`ab_assignments`でも変わらない。fallbackの予測にはexposureを送らない（欠損）。
  - 処置のworkerを戻してkill switchを立てると、処置のsubjectも対照が答える（`kill_switch`）。外すと処置が答える。
  - 別の候補のworkerを処置の口に置くと、対照が答える（`treatment_unidentified`）。`/routez`の数が一致する。
  - S06の予測行の(割付、答えた腕、理由)の数は、テストが数えたfallbackと一致する。
  - 窓の後の時刻のS06の解析は、次を示す。
    - 理由に`guardrail_exceeded.fallback_rate`と`unexplained_exposure_loss`がある。verdictは`invalid`で、推定は無い。
    - 処置の`fallback_predictions`・`exposure_missing`が、fallbackの数と一致する。
    - 腕ごとの割付数が、hashの数と一致する。
    - SRMは検定され、出ない（記録した割付で数えるため）。
    - 答えた腕で数えると、SRMのp < 0.001になる。
- S09-S4：approval templateのcopyで、in-processのworker（`ThreadLauncher`）と実際のrouter app（`RouterThread`）を使う。
  - まずA→Bをdeployし、Aを保持する。
  - 次のものは`ReleaseRefused`で、worker・文書・run・bindingのどれも作らない：未登録の計画、未決の計画、対照が現在のreleaseでない計画、別の候補のpermit、取り消したpermit。
  - 生きたrelease操作があれば`ReleaseBusy`。
  - 処置のwarm-upが失敗すると`aborted`で、runも文書も無く、slotは空く。
  - 正しい開始では、次を確かめる。
    - routerが確認する。保持中のAは退役し、処置はその口で動く。
    - bindingにpermitが残る。permitは、deployの使用にはならない。
    - 両方の腕が答える。
  - 実験中は、deployと人のrollbackが`ReleaseRefused`で、操作の行は増えず、routeは変わらない。
  - 対照のworkerを落とすと、deploy Bのguardが緊急停止する。
    - 実験を`emergency`で止める。文書は`stopped`。
    - その後、rollbackは`completed`。解析は`inconclusive`で`stopped_early`。
    - routeはAで、要求は実験外として答えられる。
- S09-S5：
  - exposure：表示・同一の再送・内容違い・同じ予測への2つ目・理由つきの非表示・未知と実験前の予測id・不正な形・壊れたJSON・text/plain・別caseを確かめた。
  - outcome：記録・同一の再送（行は1つ）・未知の予測・未来の発生時刻・数でない値・内容違いの重複を確かめた。
  - 受付は予測を作らない。S06の解析は、予測10・表示1・説明つき非表示1・未到来8を別々に数え、`duplicate_outcomes`で`invalid`になる。
  - 計画どおりの停止でworkerが止まり、`online-status`が`stopped`を示す。
- 指摘1・5（`test_review_router_converges_instead_of_refusing`）：
  - (A) 両方のworkerを止め、対照のreleaseを処置の元のportに起動し直す（route gen1）。12 subjectが全て200で、処置のsubjectは`treatment_unreachable`のfallback。何も止めない。
  - (B) 文書を、別の開始済みrunを名指すものに書き換える。要求は実験外で200、bindingは`inconsistent`で止まる（S06のrunは`stopped`）。別のrunに割付は書かれない。
  - (C) 文書の公開が失敗すると、bindingもrunも残らない。transactionが失敗すると、文書は`stopped`/`start_failed`で、bindingは残らない。その後の要求は実験外で200。
- 指摘2：
  - routerの符号でないfallback理由の割付を、対照へ直接送ると409 `assignment_mismatch`。fallbackの行は増えない。
  - 計画P1を止めてP2を始めた後、P1の割付は409 `assignment_stale`、割付なしは409 `assignment_required`。予約は増えず、P2の行も無い。routerを通るとP2の割付で答える。
- 指摘3：処置で失敗した（422）keyを、kill switchの間に再送すると503 `reserved_release_unavailable`。予約の試行は1のままである。switchを外すと、処置で再開する（試行2）。
- 指摘4：
  - shadowの失敗（処置のshadow Predictorの1回の失敗）で`aborted`になる。文書もbindingも無く、処置のworkerは止まる。
  - 正しい開始のshadowは合格する。
  - 同じpermitで2つ目の実験は`ReleaseRefused`（「already admitted」）。新しいpermitでは始まる。
  - そのpermitを取り消すと、次の要求は実験外で答えられる。bindingは`revoked`、文書は`stopped`/`revoked`、解析は`inconclusive`/`stopped_early`。
- 指摘5：開始の直前に失敗した（500）keyを開始後に再送すると、Aが実験外で答える（eventに実験idなし）。割付もS06の予測行も書かれない。
- 再レビュー1：
  - 開始の直後に文書の読込みが2回失敗する（routerの読込みと、止める前の読み直し）。要求は503 `experiment_unavailable`で、次の要求は実験の中で200。
  - 新しい世代の読込みが1回失敗しても、cacheした文書がbindingと一致するので200。
  - 計画どおり止め、文書のfileを消し、新しい実験を始める（文書は世代0）。要求は新しい実験で200。
  - 止まったのは計画どおりの1件だけである。
- 再レビュー5：
  - 版1の対照のsubjectのkeyが失敗した（500）後、版1を止め、同じ実験id・同じsaltの版2を始める（同じ腕）。
  - 再送は、対照が実験の外で200を返す。eventの割付は版1のまま書き換わらず、版2の予測行は無い。予約の計画digestは版1である。
- 再レビュー6：
  - 開始の後半（routerの確認）で失敗すると`aborted`で、bindingは`start_failed`。
  - 割付が無いので、同じpermitで次の実験を始められる。
  - 確認の前に1件の要求が割り付けられた失敗では、同じpermitの次の開始が「already admitted」で拒否される。
- **修正前のコードで、回帰検査が失敗することの確認**（最初のレビュー）：
  - 修正前のsource（scratchの複製）を`PYTHONPATH`のoverlayで読み込み、新しいテストを流した。
  - レビューの5件は、すべて失敗した。
    - 指摘1：12件とも409 `assignment_required`。
    - 指摘2：偽の割付が200。
    - 指摘3：kill switchの間の再送が処置で422。
    - 指摘4・5：`start_experiment`の新しい引数で、TypeError。
  - そこでoverlayの旧controllerに引数を無視させて、指摘4・5を流し直した。
    - 指摘4：shadowが行われず`completed`。
    - 指摘5：409 `assignment_mismatch`。
  - S09-S2の`[anomaly-supervisor-restart]`はrouter processを`python -I`で起動するので、overlayでは旧コードを流せない。同じ症状（指摘1の(A)）をin-processで確かめた。
- **再レビュー前のコードで、再レビューの回帰検査が失敗することの確認**：
  - 再レビュー対応だけを元に戻したcopy（scratchのscriptで、文書のcache・止める前の読み直し・permitの判定・予約の計画digestとmigrationを戻したもの）を、`PYTHONPATH`のoverlayで流した。
  - 新しい3件はすべて失敗した。
    - 再レビュー1：最初の読込みの失敗で実験が止まり、要求が実験の外で200。
    - 再レビュー5：再送が版2の中で再開した（応答に版2の実験のヘッダ）。
    - 再レビュー6：同じpermitの次の開始が「already admitted」で拒否された。
  - 最初のレビューの回帰検査5件は、そのcopyで通った（copyが最初のレビュー対応の状態であることの確認）。
- 検査を壊して効くことの確認（scratchのscript。1つずつ壊して流し、戻した）を、最初のレビュー対応の後のコードで再実行した（再レビュー対応の後には、再実行していない）。次の6つのどれを壊しても、対応するテストが失敗した。
  - routerの身元の検査（S3）
  - workerの腕の検査（S1[anomaly]。S06の予測行の検査も503で止めた）
  - 実験中のdeployの拒否（S4）
  - fallbackでの割付の書換え（S3。workerが409で拒否した）
  - kill switch（S3）
  - `assignment_required`（S1[anomaly]）
- 既存の検査（2026-11-17、再レビュー対応の後、`-n 4`、96.3秒）：179 passed、失敗なし（schemaは主セッションが書き出し直した後）。
- 既存の検査（2026-11-17、最初のレビュー対応の後、`-n 4`、131.8秒）：178 passed、1 failed。
  - 対象：`tests/integration/test_serving.py`・`test_prediction_records.py`・`test_release.py`・`test_runtime_releases.py`・`test_explain_online.py`・`tests/scenarios/test_x07_x08_prediction_retry.py`・`test_x10_blue_green.py`・`tests/integration/test_abtest.py`・`tests/scenarios/test_x11_ab_integrity.py`・`tests/property/test_abtest_properties.py`・`tests/integration/test_runtime.py`・`tests/security/test_record_digests.py`・`tests/integration/test_ledger.py`・`tests/unit/test_contracts.py`
  - 失敗は`tests/unit/test_contracts.py::test_committed_json_schemas_match_code`。登録済みの`runtime.experiment.v1.schema.json`が、`stop_kind`の2つの値の追加で古くなった。主セッションがschemaを書き出し直して解消した（共有file）。
- `uv run --frozen ruff check`・`ruff format`（変更したfile）、`uv run --frozen mypy src/mlops_factory/abtest src/mlops_factory/runtime src/mlops_factory/serving src/mlops_factory/release`（33 files）：問題なし。
- いずれも実装役の手元での実行であり、`make verify`による証拠ではない。
