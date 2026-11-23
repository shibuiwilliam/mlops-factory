# ADR-0027: 人の配備許可（ReleasePermit）の発行・取消・照合と承認監査

- 状態：採用（2026-11-15、G03）
- 実装：`src/mlops_factory/approval/{permits,review,audit,tokens,app,cli,testkit}.py`、`src/mlops_factory/control/migrations/0006_release_permits.sql`
- 検査：`tests/integration/test_approval.py`（G03-S1〜S3、S5〜S8）、`tests/scenarios/test_x18_permits.py`（G03-S4、X18）
- 共有interface：`src/mlops_factory/interfaces/evaluation.py`の評価報告store（`save_report`・`load_report`・`report_path`。変更していない）。G02とpipelinedで並行開発したため、G02のmoduleはimportせず、テストでは`EvaluationReport`を自作して`save_report`で保存した（ADR-0014）
- 前提：契約と`ReleasePermit`/`Approver`（C01、ADR-0004）、操作ポリシー`decide`（C02、ADR-0005）、制御台帳とhash chain（W01、ADR-0009）、候補束の検証とModel Card（R02、ADR-0016）、anomalyの評価契約v2（ADR-0026）

## 背景

設計（docs/design/09-feedback-human.md）は、人がローカル画面でcandidate・評価・既知の弱点・復旧先を確認し、対象digestと期限に拘束した配備許可を出すこと、期限切れ・候補差替え・契約差替え・期待する現行版の不一致を拒否すること、エージェントの自己承認を拒否すること、承認済みの操作を毎回質問し直さないことを求める。docs/design/10-security.mdは管理APIに認証・Origin検査・CSRF対策を求め、append-only監査が同一ユーザーに対するWORM保証ではないことを明記している。実際のroute切替はS05が担当し、G03は許可の発行・取消・照合（S05が切替前に呼ぶ検査関数）までを担う。

## 決定

### 許可の内容と発行（`PermitDesk.issue`）

- permitは`ReleasePermit`（`factory.permit/v1`）で、候補digest、評価報告digest、target（case・`local`）、期待する現行release（初回は`null`）、承認者（`Approver`：actor idとrole）、発行時刻、期限を持つ。permit自身のdigestは持たず、台帳の行とlineage文書store（`DocStore`）にcanonical JSONとdigestで保存する（S05の`ReleaseManifest.permit`が参照できる）。
- 発行要求は`PermitRequest`：冪等key、候補、評価報告、target、期待する現行release、人が確認した**review digest**、任意の期限時間。tokenは要求に含めない。
- 発行時に次をすべて再検査し、一つでも欠ければ拒否する（`PermitRefused`、HTTP 422）。理由は列挙して返し、監査に残す。
  1. 認証：tokenから登録actorを特定する（hashの定数時間比較）。不明・欠落は`Unauthenticated`（401）。
  2. 人のrole：`Approver`がagent/serviceを型で拒否し、さらに`decide(approve_release)`がpolicyのrole（model_operator・business_owner）以外を拒否する。agent tokenの拒否理由には両方の層の理由が並ぶ（`Forbidden`、403）。
  3. 包括設定（下記）があること、targetの環境が許可され、期限が設定の上限以内であること。
  4. 現在の現行releaseが要求の期待値と一致すること。
  5. review packetを証拠から作り直し（`review.build_review`）、問題がないこと：報告が`load_report`で読め（digest再検査）、`verdict == "pass"`で、`report.candidate`が要求の候補と一致する。`verify_candidate`が束を再hashして通る。候補のcaseがtargetと一致する。case契約6種に`approve_release`を止める`unknown`がない（`blocked_operations`）。候補が参照するbusiness/data/experiment契約と、報告が参照する評価契約が現行版と同じ（契約差替えの拒否）。Model Cardを証拠から生成できる。
  6. 作り直したpacketのdigestが要求のreview digestと一致し、かつそのdigestが`review_presented`として監査に記録済みであること（見せていない・見せた後に何かが変わった証拠では発行しない）。
  7. `decide(approve_release)`が`allow`であること（停止中、unknown、`evaluation_report_pass`でない場合を独立に拒否する）。
- 書込みは1 transaction：監査entry（`permit_issued`、subject＝permit digest、候補・報告・review・Model Card digest・期待release・期限）を追記し、そのhashを持つpermit行を挿入する。

### review packet（`review.py`）

- 表示するもの：候補digest・model id・数値registry version、評価のverdict・報告digest・評価契約・baseline・隔離方式、主指標とsliceの値・CI・件数（集計値のみ）、既知の弱点（passでないslice）、評価器の理由、復旧先（現行release。初回はなく、配備契約の`fallback`を示す）、発行を止める問題、Model Card（R02の`render_model_card`で評価報告込みで生成）。行・ラベル・予測・生入力は読まない。
- digestは`{target, candidate, evaluation_report, verdict, Model Card本文のdigest, rollback_target, case契約6種のdigest}`のcanonical JSON。画面・CLIで示すたびに`review_presented`として監査に記録する。

### 照合（`check_permit`、S05が呼ぶ）

`check_permit(paths, permit_id, *, candidate, target, current_release, now, evaluation_report=None) -> PermitCheck`。理由を全部集めてから判定し、許可・拒否のどちらも`deploy_check`として監査に残す（要求された候補、承認された候補、報告、target、現行release、期待release、理由）。拒否するもの：

| 状況 | 理由の例 |
|---|---|
| 未知のpermit | `unknown permit` |
| permit行の改変（digest不一致、列とJSONの不一致、発行entryがない・entryと不一致） | `the issue record in the approval audit does not match this permit` |
| 取消済み（取消行**または**取消entryのどちらかがある） | `permit … was revoked` |
| 発行前・期限切れ（`now >= expires_at`） | `not valid before` / `expired at` |
| 候補・報告・targetの差替え | `differs from the approved candidate` 等 |
| 現行releaseが期待値と違う（旧baselineへの流用、並行release） | `the current release is …, but the permit was approved against …` |
| 報告が読めない・passでない・承認候補のものでない | `the approved evaluation report no longer loads` |
| 評価契約の差替え | `the evaluation contract changed after the evaluation` |
| 承認後のmodel差替え（束の再hash失敗） | `the approved candidate failed verification` |
| kill switch | `kill switch active` |

`now`はtimezone付きでなければ例外。許可時はpermit文書をlineage storeへ再保存する（発行直後の書込みが落ちていても補修される）。`revoked_permit_ids(paths)`は`PolicyContext.revoked_permits`用。

### 取消（`PermitDesk.revoke`）

operatorだけ（`Approver`と`decide(revoke_permit)`、理由必須）。取消は`permit_revocations`への追記と`permit_revoked`監査entryを同じtransactionで行う。両方ともUPDATE/DELETEをtriggerで拒否し、判定はどちらか一方でも残っていれば取消済みとするので、triggerを外して取消行を消しても復活しない。再度の取消は既存の取消を返す。

### 安全な再送

冪等keyはpermit行に一意制約で持ち、要求digest＝`{request, actor_id}`のdigestを保存する。同じkey・同じ内容・同じactorは既存permitを返す（取消済み・期限切れでもそのまま返し、再活性化しない）。同じkeyで内容かactorが違えば`IdempotencyConflict`（409）。前提検査はtransactionの外で行い、書込みtransactionの中でkeyを再確認するので、同時の再送でもpermitは1件。

### 包括設定（standing settings）

- caseごとに一度、人が`StandingSettings`（既定の期限時間、期限の上限、許可する環境）を決める。台帳`approval_settings`に版として追記し（UPDATE/DELETE禁止）、決定者、時刻、決定時のautonomy契約digestを記録する。
- 設定できるのはautonomy契約の`human_decisions`の`release-permits`の`owner_role`（全ケースでmodel_operator）だけ。agent・service・他roleは拒否し、拒否も監査する。期限の上限は168時間（permitは候補ごとの短期の判断）。
- 未設定のcaseで発行すると`SettingsRequired`で一度だけ尋ねる。設定後は発行のたびに尋ねない。同じ値の再設定は版を増やさず何も記録しない。値の変更は新しい版と`settings_changed`監査entry（前版digest）になる。

### 監査（`audit.py`）

- `approval_audit`は`prev_hash || canonical(body)`のSHA-256で連鎖し（W01と同じ方式）、triggerでUPDATE/DELETEを拒否する。kind：`review_presented`、`permit_issued`、`issue_replayed`、`issue_refused`、`permit_revoked`、`revoke_replayed`、`revoke_refused`、`settings_changed`、`settings_refused`、`deploy_check`。
- permit・取消・設定の行は同じtransactionで書いた監査entryのhashを持つ。`verify()`は連鎖の切断、entry内容とhashの不一致に加え、行が指す監査entryの欠落を検出するので、取消などを隠すための末尾の切り詰めも見つかる。
- 監査にtoken・token hash・生データを書かない。理由文は600字に切る。

### actorとtoken（`tokens.py`）

actorごとに1つのtokenを発行し、`.factory/operator/tokens/actors.json`（policyのsecret path、mode 0600）にSHA-256とroleだけを保存する。tokenは作成時に一度だけ表示する。agent・service・人のtokenは別で、認証は`decide`が再度行う（登録roleと違うroleの主張はdeny）。

### 画面とAPI（`app.py`）

- `GET /`（評価報告とpermitの一覧）、`GET /review?report=`（review packet。表示を監査）、`GET /api/review`（同じ内容のJSON）、`GET /permits/{id}`、`GET /settings/{case}`はtoken不要で、集計値と証拠digestだけを返す。
- `POST /permits`、`POST /permits/{id}/revoke`、`POST /settings/{case}`は`Authorization: Bearer`（JSON）または画面のformの`token`欄が必要。欠落・不明は401（`WWW-Authenticate: Bearer`）、agent/serviceと許されないroleは403、競合は409、前提不足は422。応答・HTML・logにtokenを出さず、検証エラーは入力値を含めない。
- Hostは127.0.0.1/localhostだけ（DNS rebinding）。状態を変える要求は、`Origin`が自分以外、または`Sec-Fetch-Site`がcross-site/same-siteなら403。cookieを使わずtokenは毎回入力するので、ブラウザが自動で付ける権限はない（CSRF）。CSP（`default-src 'none'`、`form-action 'self'`）、`no-store`、`nosniff`、`X-Frame-Options: DENY`。`/docs`・`/openapi.json`なし、FastAPIのtelemetry無効、bodyは64 KiBまで。`serve()`は127.0.0.1以外を拒否する。

### CLI（`cli.py`、`cli/main.py`への統合は主セッション）

`factory permit actor-add|settings|show|issue|revoke|get|verify|serve`。tokenは引数にせず`FACTORY_OPERATOR_TOKEN`か端末の非表示入力から読む。`actor-add`は対話端末でだけ動き、tokenを一度表示する。`issue`の既定の冪等keyはreview digestから作るので、同じ確認の再送は同じpermitを返す。現行releaseの提供元はS05まで`no_release_recorded`（常に`None`）で、S05が置き換える。誤った値は`check_permit`での拒否にしかならない。

## 検討した代替案

- **W01の`events`表に監査を混ぜる**：同じ連鎖になるが、permit・取消・設定の行から監査entryを指す拘束と、`approve_release`まわりの検索が煩雑になる。承認専用の表と連鎖にし、行がentry hashを持つ形にした（同じDB・同じtransaction）。
- **permit行に取消列を持ちUPDATEする**：取消を上書き可能な状態にすると、triggerの例外条件が複雑になり、取消の取り消しを防ぎにくい。permit行は完全に不変とし、取消は追記だけの別表＋監査entryの二重記録にした。
- **review digestなしでpermitを発行する**：「確認した」を証拠にできず、確認後に候補・評価・現行releaseが変わっても気づけない。packetのdigestを人が確認した値として要求に含め、発行時に作り直して比較する。
- **GET画面にもtokenを要求する**：ブラウザの通常の遷移ではBearer headerを付けられず、cookieを使うとCSRF対策が必要になる。画面は集計値と証拠digestだけの読取りとし、変更操作だけtokenを要求した。
- **包括設定をautonomy契約のYAMLに書く**：契約は保護pathで、変更には新版と独立検査が要る（CLAUDE.md §2）。運用上の既定値は台帳に版として置き、決定時の契約digestを結んだ。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_approval.py tests/scenarios/test_x18_permits.py -n 4`（一時toy project、生成データ）。

- S1 `test_permit_binds_digests_target_release_and_expiry`：packetに候補・pass・Model Card（候補と報告のdigest入り）・復旧先なし＋fallback・弱いslice。permitが候補・報告・target・期待release・承認者・既定期限に一致し、lineage storeに保存され、監査entryがdigestを結ぶ。照合は束ねた値で通る。現行releaseのある2件目は期待releaseが必要で、上限超の期限・確認後の変化・未提示のdigestを拒否する。
- S2 `test_agent_cannot_approve_itself`：registryはhashとroleだけ（token本文なし、0600）。agent/service tokenはApproverとpolicyの両方の理由で403、欠落・名前・改変tokenは401、agentのtokenでoperatorを名乗るとpolicyがdeny。agentは設定も取消もできない。operatorなら同じ要求で発行できる。監査にtoken・hashがない。
- S3 `test_permit_requires_passing_evaluation_and_no_blocking_unknowns`：fail・inconclusive、他候補の報告、未保存・改変された報告、1byte改変した束、評価契約をv1に差し替えた場合をすべて拒否し監査する。改変前に戻すと発行できる。実際のanomaly契約（損失仮定が`unknown`）の候補はpassでも`business.loss_assumptions[0].value`で拒否される。
- S4（X18）`test_expired_revoked_or_swapped_permits_are_refused`：期限切れ・発行前・候補/報告/target差替え・旧baseline（初回permitを現行release後に使う）・並行release・束の改変・報告の改変/削除・評価契約の差替え・kill switch・未知permit・取消・取消行の削除（trigger回避）・permit行の書換え・台帳への直接挿入を拒否する。各拒否は理由と要求/承認の候補digestを持つ`deploy_check`として記録される。取消済みpermitは`decide(deploy)`でもdenyになる。
- S5 `test_permit_resend_returns_existing_result`：同じ要求の再送（時間経過・既定値変更後・別プロセス・4並行・HTTP 201→200）は同じpermit。同じkeyの内容違い・別actorは409で、permitは増えない。
- S6 `test_standing_settings_are_not_asked_again`：未設定時だけ`SettingsRequired`。agent・service・business_owner・token無しは設定できない。operatorの設定は版1、同じ値の再設定は記録なし、別プロセスでも保持され、変更は版2と監査entry。
- S7 `test_audit_trail_is_append_only_and_tamper_evident`：監査・permit・取消のUPDATE/DELETEはDBが拒否する。trigger回避でのentry改変、途中の削除、取消を隠す末尾の切り詰め、連鎖外の偽entryを`verify()`が検出し、改変された発行entryではpermitの照合も拒否される。
- S8 `test_review_page_shows_evidence_and_requires_operator_token`：画面に候補・報告・verdict・指標値とCI・slice・弱点・復旧先・fallback・Model Card・review digestがあり、受入行のrow idがない。設定・発行・取消はtoken無し401、agent 403、operator（JSONと画面のform）で成功。cross-origin・cross-site・外部Host・text/plainを拒否し、どの応答にもtokenが含まれない。`serve`は0.0.0.0を拒否する。

## 限界

- `native` profileでは同一OSユーザーがDBとtoken registryに触れられる。triggerを外して監査全体を一貫して書き直す改変、行に結ばれていない末尾entry（拒否や照合の記録）の切り詰めは検出できない。WORM保管でも署名でもない（docs/design/10-security.md）。
- token registryはファイルmodeとsecret pathのhookによる論理分離にとどまる。`actor-add`の対話端末の要求は誤用の歯止めであり、同一ユーザーのエージェントが擬似端末を使えば回避できる。最初のactor登録を誰が行うか（bootstrap）は人の運用手順に依存する。
- GET画面は認証しない。表示されるのは集計値・digest・Model Cardだけだが、loopbackにアクセスできる同一ユーザーのプロセスは読める。
- 「人が見た」の証拠は、review digestの提示記録とoperator tokenによるそのdigestの確認であり、人が実際に内容を読んだことの証明ではない。
- permitは期限内なら複数回の照合に通る。同じ候補の再配備は、配備後に現行releaseが変わるので通常は`expected_current_release`で拒否されるが、rollbackで同じreleaseに戻った場合は期限内の同じpermitが再び通り得る。permitの使用済み記録（1回限り）はS05のrelease記録と合わせて決める。
- 評価報告は共有interfaceの報告storeから読み、lineage store（`DocStore`）には入れない（G02の責務）。permitだけをlineage storeに置くので、G02が報告をlineage storeへ入れるまでは、lineageの参照が報告で途切れ得る。
- 現行releaseの提供元はS05まで仮（`None`）。S05が実装を渡す必要がある。

## 統合時の追加（2026-11-15）

G02（受入評価器・intake、ADR-0024）の完了後に、次を追加した。

- **背景**：`save_report`は公開関数なので、報告storeにファイルがあるだけでは、そのreportがintakeを通った証拠にならない。また、評価器や評価契約が変わった後、あるいは候補の束が壊れた後は、古い証拠は無効になる。
- **発行**：review packetの問題に、G02の`evidence_problems(paths, report_digest)`の結果を`acceptance evidence is not current: <G02の理由コード>: …`として加えた。空でなければ発行を拒否し、理由は拒否応答と`issue_refused`の監査に残る。対象は次のとおり。
  - `not_from_intake`：intakeを通らずに書かれたreport
  - `request_tainted`・`evaluator_changed`・`evaluator_bundle`：評価器の変更
  - `contract_changed`：評価契約の変更
  - `candidate_changed`・`baseline_changed`：束の破損
  - `report_unavailable`：reportが読めない
- **照合**：`check_permit`も`evidence_problems`を再検査する。permit自体が有効（期限内・未取消・同じ候補・同じ現行release）でも、証拠が古ければdeployを拒否し、`deploy_check`の監査に理由を残す。（当初加えた`evaluator_root`引数は、下記「G02のレビュー修正への追従」で削除した。）
- **テストの世界**：`approval/testkit.py`を、R02のtoy projectから、U01のanomaly project（合成fixture、構造検査専用）に置き換えた。
  - templateの作成は1回で、xdistの全workerがfile lockの下で共有する。各テストはコピーで動く。
  - 評価契約はfixtureのholdoutに合わせた版（floor 0.001、最小件数 5/5）を、一時コピーの中でだけ設定する。
  - 候補は次の3種類で、いずれも`freeze_candidate`で固定する。
    - 実際のanomaly business契約（損失仮定が`unknown`）の下の1件
    - 損失仮定を一時コピーで決めた後の3件
    - 未評価の予備1件
  - passのreportは`run_acceptance`で作る。テスト内の`save_report`は、intakeを通らないreportの例としてだけ使う。
- **CLI**：`--tracking-uri`の既定を、動いているfactoryのMLflowサーバ、なければそのSQLite（`open_tracking`）に変えた。オフラインでもModel Cardを作れる。
- **追加した検証**：
  - `tests/integration/test_approval.py::test_permit_refuses_unadmitted_or_stale_evaluation_evidence`：次を拒否し、監査に残ることを確かめる。
    - (a) `save_report`で直接書いたpassのreport（`not_from_intake`）
    - (b) 同じrequestの評価中に評価器を変えた後のdeploy（`evaluator_changed`・`request_tainted`）と、別候補の発行（`evaluator_changed`）。実行方法は下記の追従で変えた

    評価器を戻しても、汚染されたrequestの証拠は戻らない。
  - `tests/integration/test_approval.py::test_permit_cli_never_prints_tokens`：`factory permit settings|show|issue|revoke|get|verify|actor-add`を`FACTORY_OPERATOR_TOKEN`で実行し、stdout・stderrにtokenとそのhashが出ないこと、agent・serviceの拒否、再送で同じpermitが返ること、非対話端末では`actor-add`がtokenを出さず64で終わることを確かめる。
  - 既存のS1〜S8も、intakeの証拠で通ることを確かめる。S3では、intakeで作ったfail・inconclusiveのreportと、契約変更後の古いpassを拒否する。実際のanomaly business契約の候補は、証拠が現行でも、損失仮定の`unknown`だけで拒否される。
- **限界**：`evidence_problems`の判定規則（例：評価器を戻した後に、汚染されていないrequestの証拠が再び有効になること）はG02が所有する。G03はその結果に従うだけである。

### G02のレビュー修正への追従（2026-11-15）

G02は次のように変わった。
- 既定でない`evaluator_root`（と非公開になった`_loader`）で作ったreportは、`evidence_problems`が常に拒否する（`non_default_evaluator`・`non_default_loader`）。`evidence_problems`自体を既定でない`evaluator_root`で呼んだ場合も同じである。
- 評価器のdigestはholdoutごとにpinされる。
- 候補のコードはsource snapshotと照合される（`candidate_code_changed`）。

これを受けて、G03を次のように変えた。

- **test hookの削除**：`PermitDesk`・`PermitStore`・`check_permit`・`build_review`から`evaluator_root`を削除した。非公開のhookとしても残していない。証拠は常に実行中のpackageの評価器で、既定の`evidence_problems(paths, report)`として検査する。
  - そのため、既定でない評価器sourceで検査した証拠で、許可を発行することもdeployを通すこともない。
  - 既定でない評価器sourceで作ったreportは、G02が`non_default_evaluator`を返すので、発行を拒否する。
- **(b)の書き換え**：G02のX19と同じ方式にした。
  - 一時projectのコピーにpackage全体を`src/mlops_factory`として置き、そのコピーを`PYTHONPATH`の先頭にしたsubprocessで、次を実行する。
    - `factory permit issue`
    - `factory acceptance`
    - S05と同じ呼び方の`check_permit`（`python -c`）
  - 評価器を変えるには、コピーの`evaluation/gate.py`を編集する。
  - templateの候補とreportは、実行中のpackage（内容は同一）で作ったものなので、コピーでも評価器digest・holdoutのpin・候補コードが一致する。
    - 最初のpermitはテストのプロセス内で発行する。
    - そのpermitの照合が、コピーを実行するsubprocessでも通ることを先に確かめる。
  - 同じrequestで評価器を変えた評価を試みると、`factory acceptance`は`evaluator_changed`で拒否する。その後、発行済みpermitの照合は証拠の理由だけ（`evaluator_changed`・`request_tainted`）で拒否され、別候補の`permit issue`も`evaluator_changed`で拒否される。
  - 評価器を戻しても`request_tainted`で拒否が続く。
  - 照合はsubprocessの`mlops_factory`がコピーであることを確かめてから判定する。
  - 契約変更で古くする方法は使わなかった。評価器の変更という事象そのものを、実際に動くコードで再現できるからである。
- **追加の確認**：同じテストの(a')で、intakeが既定でない評価器（同一内容のコピー）で作ったreportを`non_default_evaluator`で拒否する。あわせて、permitのAPIに`evaluator_root`引数がないことを確かめる。
- **testkit**：未評価の予備候補を2件にした。1件は(b)の評価器変更の試行に、1件は(a')のhook付き評価に使う。
- **検証**：`tests/integration/test_approval.py`（10件、上記のnode idを含む）、`tests/scenarios/test_x18_permits.py`、`tests/integration/test_acceptance.py`。
- **限界**：(b)はsubprocessを5回起動する（照合3回、`factory acceptance`、`factory permit issue`）。負荷の高いMacでは数分かかるため、このテストだけtimeoutを900秒にした。評価器を変えた後のreview digestはテストのプロセスで提示する（証拠とdigestは同じ）。拒否するのはsubprocessの`permit issue`である。subprocessにはpytestのnetwork guardが入らない。ネットワークを使わないことは、`open_tracking`がサーバの状態fileのないprojectでSQLiteを選ぶことに依存している。
