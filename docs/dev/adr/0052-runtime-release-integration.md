# ADR-0052: supervisorとrelease controllerのつなぎ（slot記録・採用・照合・停止）

- 状態：採用（2026-11-16、S08。同日のレビュー指摘1〜4と再レビューの指摘A〜Cと軽微1件を反映（下記「レビュー指摘への対応」）。2026-11-16に主セッションがS08のverify（終了0）とdoneを行った。証拠は[tasks/evidence/S08.json](../../../tasks/evidence/S08.json)）
- 実装：`src/mlops_factory/runtime/{manifest,supervisor}.py`、`src/mlops_factory/release/{slots,controller,testkit}.py`。migration 0011は作らない（状態はslot記録のfileとruntime manifestに置く）
- 検査：`tests/integration/test_runtime_releases.py`（S08-S1〜S4、変えた挙動の回帰検査1件、レビュー・再レビューの指摘の回帰検査7件）。S04・S05の検証集合（`tests/integration/test_runtime.py`、`tests/integration/test_release.py`、`tests/scenarios/test_x10_blue_green.py`）も再実行した（下記「検証」）
- 関連：ADR-0029（ローカルruntime）、ADR-0030（Blue-Green release）、ADR-0048（M4の分割。S09はこの上に作る）、引継ぎ2026-11-15「S04とS05のつなぎ」

## 背景

S05のrelease controllerは、supervisor（`make demo`）が起動したworkerを知らなかった。ADR-0030の「限界と未解決」と引継ぎ2026-11-15が挙げた問題は次のとおり。

1. supervisorのworker（Blue `:8101`）にはslot fileが無い。controllerはそれを所有と判定できず、止めない。起動中のsupervisorの下で3回目のreleaseを配ると、Blueのportが空かず`SlotBusy`で`aborted`になる。
2. supervisorは自分のworkerの終了を全体の失敗として扱う。controllerがBlueを退役させると、supervisorはrouter・保持中のworkerまで止めてしまう。
3. Greenはruntime manifestに載らない。supervisorなしで起動したGreenには、止める入口（`make stop`）がない。
4. supervisorは、記録と別のreleaseを名指すrouteがあると起動に失敗する（照合をS05に任せていた）。
5. controllerがGreenをspawnした直後、slot fileを書く前に落ちると、Greenはどの記録にも載らない（runのtokenのsweepでしか見つからない）。

## 決定

### slot記録（`runtime/manifest.py`）

- caseのserving workerは、すべてslotとする。supervisorが起動するworkerも、controllerが起動するBlue/Greenも同じである。
  - 記録は`.factory/runtime/slots/<case>-<port>.json`（`factory.runtime.slot/v1`、`SlotRecord`）。case、port、候補、tokenの環境変数名とtoken、起動した者（`supervisor`／`release-controller`）、process（pid・開始時刻。intentの間は無い）、停止要求の時刻を持つ。
  - 起動した側が書き、止めた側が消す。書込み・条件付きの更新・削除は`slots.lock`の下で行う。更新と削除は、同じtokenの記録に限る（同じportに入った別のslotの記録を消さない）。
  - 起動する側は、spawnの前に記録を**claim**する（`claim_slot`、`slots.lock`の下のcompare-and-set）。そのportに記録が無いか、記録のworkerが居ない（`gone`、再利用pidの`not_owned`）ときだけ書く。workerが動いている・spawn中の可能性がある（`starting`）・他projectのもの（`foreign`）なら`SlotHeld`（controllerでは`SlotBusy`）で、記録は変えない。supervisorのworkerも、controllerのworkerも、この規則で記録する。
  - 記録の`token_env`は`FACTORY_RUNTIME_TOKEN`だけ、`token`は32桁の16進だけを受け付ける。fileの名前（`<case>-<port>.json`）と中のcase・portが一致しない記録、記録したprocessのrole・port・token・候補が記録と違う記録は、記録として読まない。
- controllerのslotは、そのslot固有のtokenを持つ（S05ではsupervisorのrunのtokenだった）。
  - spawnの**前に**intent（token・候補・port。pidなし）を書き、spawnの直後にpidと開始時刻で完成させる。
  - 間で落ちたintentのworkerは、「そのtokenを環境に持つ、このprojectのsession leader」として見つけ直す（`slot_process`）。
  - intentは、まだspawn中の可能性がある。作られて30秒未満のものは、古いとみなさない（`starting`）。
- 停止（`stop_slot`）は、まず記録に`stop_requested_at`を書き、次に合図し、終わったら記録を消す。supervisorはこの印で、「controllerが退役させた」と「自分で落ちた」を区別する。
- slotの所有は、S04の判定（pid・開始時刻・token・project）に加えて、そのprocessが**記録の候補とportのserving worker**であること（command lineが`python [-I] -m mlops_factory.serving.worker … --candidate <候補> --port <port>`）を求める（`slot_process`、`slot_entry_owned`）。intentのworkerも、tokenを持つsession leaderのうちこの条件を満たすものだけである。他project（copyされた記録）のprocess、再利用されたpid、workerでないprocess（学習job、review、router、MLflow）には合図せず、採用も退役もしない。その記録も消さない。
- 停止の待ちは、親がまだreapしていないzombieを「終了」とみなす（`wait_ended`。`terminate`と`kill_token_holders`の両方）。controllerのprocessが親であるworkerを、supervisorや`make stop`が止めるとき、親のreapを待たずに済む。
- 旧形式（S05の`ProcessEntry`だけのslot file）も読める。

### supervisor（`runtime/supervisor.py`）

- 自分のworkerもslotとして記録する。tokenはrunのtokenのままで、S04のmanifestの形（roleごとの`processes`）は変えない。
  - controllerは、そのworkerを他のslotと同じく見つけて退役させられる（drain、routeの保持項目から外す、停止）。
  - 操作の記録には`slot_started_by: supervisor`が残る。
- runtime manifestに`slots`（このrunが所有する、caseの動いているslot worker）と`green_port`を加えた。
  - `poll_s`ごとにslot記録から採用し直し、終わったslotを外す。
  - spawn直後に落ちたcontrollerのintentは、tokenで見つけて記録を完成させ、採用する。
  - routeと記録が一致していれば、manifestの`release`をその時点のrelease・世代に更新する。
- 自分のworkerの終了は、二つに分ける。
  - 記録が無い・別のslotに置き換えられた・`stop_requested_at`がある：退役（`end: stopped`）。
  - それ以外：`gone`として記録する。
  - どちらでも、その場では全体を止めない。
  - routeのportが、routeの候補の所有slot workerで答えられているかを、`poll_s`ごとに確かめる（slotの候補まで比べる）。一度採用したslotは、記録が同じでprocessが同じ（pidと開始時刻）間は、環境やcommand lineを読み直さずに保つ（動いているprocessの環境とcommand lineは変わらない。読取りの一時的な失敗でslotを落とさない）。
  - そのportで**別のprocessがlistenしている**（workerが居なくなり、他のprocessがportを取った）ことを**2回続けて**見たときは、失敗として全体を止める（exit 1。最初にrouterを止めるので、caseのtrafficがそのprocessへ送られなくなる。そのprocessには触れない）。このrunが知っているworker（同じpidと開始時刻で、そのportをlistenしている）は「別のprocess」としない。
  - 何もlistenしていなければ、`--slot-grace-s`（既定30秒。anomalyのdeployment契約の初期rollback SLO）を超えて居ないときに、S04と同じく失敗として全体を止める（exit 1）。それまでの間に、guardや人がrollbackできる。routerはその間`upstream_unavailable`（503）を返す。
- 起動時（lockを取った後なので、前回のsupervisorは居ない）：
  - 前回のrunが残したslot workerは採用し、二重に起動しない。前回のworkerで記録の無いもの（manifestに記録した後、slot記録の前に落ちた場合）は、記録を書き直して採用する。
  - それ以外の前回の所有processは、前回のruntimeのprocessと確かめられたものだけを止める：review・routerは前回のrunのtokenとmodule（`mlops_factory.runtime.review`／`router`）、MLflowは`server.json`が名指すもの、未記録のprocessは前回のtokenを持ちruntimeのmoduleを動かすもの。止めるのは、拒否の検査をすべて通った後だけである。確かめられない所有processが残っていれば、S04と同じく`make stop`を案内して73で拒否し、何にも触れない（S04では、前回の残存はすべて拒否していた）。どのcaseのslot workerも、sweepから除く。
  - 他project（copy）のslot記録で、そのworkerがまだ動くものがあれば、manifestと同じく73で拒否し、何にも触れない。
  - routeが記録と別のreleaseを名指すとき、または所有者の居ない操作が残っているときは、`ReleaseController.reconcile()`に渡す（`ProcessLauncher`、routerなし、registryなし）。
    - 生きた所有者の操作があり、routeも記録と違うときは、その操作が終わるのを待つ（`ready_timeout_s`まで）。
    - 3回のreconcileで収束しなければ、起動を失敗にする。
  - 記録済みreleaseを配る間（slotの採用・workerの起動・routeの公開・routerの起動）、supervisorはcaseのrelease操作（kind `reconcile`、detail `by: supervisor`）を持つ。
    - その間、他のprocessのdeploy・reconcileは`ReleaseBusy`で拒否され、何も変えない。rollbackは拒否されずに待つ（下記「release controller」）。
    - 操作を持つのは、配る選択ができたときだけである（先に選び、持った後で記録が変わっていれば選び直す）。待機（`waiting_human`）の確認では持たないので、何もしない操作の行は台帳に増えない。
    - 生きた操作があれば、その所有者が生きている限り待ってから始める（期限で起動を失敗にしない。遅いdeployのGreenを止めないため。停止要求とkill switchは待ちを終える）。所有者の居ない操作は`reconcile`に渡す。
    - 待ちの間はleaseを更新し、状態（`running`／`waiting_human`）を出す前に操作を終える（`completed`／`aborted`）。記録の無い初回release（permitから）は、controllerがどの操作も拒否するので持たない。
  - 記録済みreleaseの候補を答える採用済みslotがあれば、それを使い、workerを起動しない。
    - routeが名指すslotを優先し、warm-up中なら待つ。
    - 無ければ、従来どおりBlueに起動する。Blueが別releaseの採用済みslotに使われ、Greenが空いていれば、Greenに起動する。
- 停止の順序：router → 自分のworker → **caseのすべてのslot worker**（採用したものと、最後の更新の後に起動されたもの）→ review → MLflow。結果はJSONの`slots`に出す。`stopped`はroleごとのまま。
  - runが失敗で止まるとき（停止要求ではない）は、他のprocessの生きたrelease操作が使っているportのslot workerを止めず、その操作に任せる（`left_running`。`make stop`は止める）。
- `stop_runtime`（`make stop`）は、supervisorを止めた後に、すべてのcaseのslot記録と、manifestの`slots`を止める。supervisorが居なくても、manifestが無くても、controllerが起動したworkerを止める。結果は`StopReport.slots`に出す。
- `--green-port`（既定8102）と`--slot-grace-s`を加えた。

### release controller（`release/slots.py`、`release/controller.py`）

- `ProcessLauncher.start`：slot固有のtokenで、intentのclaim → spawn → 完成の順に書く。間にcrash point `slot_after_spawn`を置いた。claimできなければ`SlotBusy`で、何も起動しない。起動したworkerは`started`に残し、持ち主（supervisorの中のreconcile）が`reap()`でexit statusを回収する。
- `ProcessLauncher.find`：記録のprocessを所有と確かめられれば返す。intentはtokenで見つけて完成させる。supervisorのworkerの記録もここで見つかる。そのため、`_free_port`・`_converge`・`_rollback`は変更なしに、supervisorの下のworkerを退役・採用できる。
- `_free_port`の退役の記録に`slot_started_by`を加えた。
- rollbackは、supervisorが持つ操作（kind `reconcile`、`by: supervisor`）を拒否せずに待つ（`ControllerConfig.supervisor_wait_s`、既定900秒。supervisorはleaseを更新するので、supervisorが死ねばleaseの後に引き取られる）。他の生きた操作（deploy・rollback・他者のreconcile）にはS05のとおり即座に`ReleaseBusy`で、交互に進めない。
- `guard`は、rollbackが`ReleaseBusy`で拒否されたら、rollbackが走るか、releaseが現行でなくなるか、`max(window_s, supervisor_wait_s)`が過ぎるまでやり直す（最後まで拒否されたら`ReleaseBusy`）。事前に許可された復旧の道（rollback）は、遅れても失われない。

### 照合の責任

- runの間に記録と違うrouteが生じても（切替直後のcontrollerのcrashなど）、supervisorは照合しない。
  - 次のrelease command（deploy・rollback・reconcile。どれも最初にreconcileする）が収束させる。
  - supervisorが照合するのは、起動時（従来は失敗していた所）だけである。
  - これでretryの責任をcontrollerと重複させない（CLAUDE.md、ADR-0009）。

## レビュー指摘への対応（2026-11-16）

1. **slot記録の上書き**（MEDIUM-HIGH）：supervisorの起動と`factory release deploy`／rollback（guard）が並ぶと、両方が同じBlueを選び、`port_in_use`をwarm-up中に通って、後から書いた記録が勝っていた。supervisorの健全なBlueが記録を失い猶予の後に失敗するか、controllerのworkerが記録もmanifestも無くrouteを答え、`make stop`で止まらなかった。
   - 記録はclaim（compare-and-set）でだけ書く（上記「slot記録」）。
   - supervisorは記録済みreleaseを配る間、caseのrelease操作を持ち、生きた操作を先に待つ（上記「supervisor」）。これで、slotとrouteを両者が同時に変えることはない。
2. **偽の記録が任意のprocessを狙える**（MEDIUM）：記録の`token_env`・`token`が自由で、`slot_process`はその組を環境に持つprocessを所有としていた。`FACTORY_JOB_TOKEN`と学習jobのtokenのintentで、`make stop`がjobにSIGTERMを送り、同じ記録が採用・退役の対象にもなった。
   - `token_env`・`token`の形を固定し、fileの名前と中身を照合し、slotの所有にはserving worker（候補・port）のcommand lineを求める（上記）。
   - 前回のrunの残存の引取りにも同じ考えを当てた（moduleとtokenで確かめたものだけ止める）。
3. **猶予の間に、routeのportを取ったprocessがtrafficを受ける**（MEDIUM/LOW）：
   - routeのportがrouteの候補の所有workerで答えられていないとき、そのportに他のprocessがlistenしていれば、猶予を待たずに失敗し、routerから止める（上記）。
   - slotの「生きている」は、portだけでなく候補でも比べる。
   - 残る窓は限界に書く。routerの応答ごとの候補の検査はS09で行う（`runtime/router.py`はS08の範囲外）。
4. **supervisorの中のreconcileが起動したworkerのPopenを捨てていた**（LOW）：他のprocessが退役させると、zombieが残った。
   - supervisorは`ProcessLauncher`を1つ持ち続け、`poll_s`ごとに`reap()`する。
   - 停止の時は、そのPopenを渡して止め、回収する。

### 再レビューの指摘への対応（2026-11-16）

A. **supervisorの操作の間にguardのrollbackが失われる**（MEDIUM）：supervisorは起動時と、待機中にpermitの指紋が変わるたびに操作を持っていた（deployの完了直後、guardが動く時）。guardのrollbackは`ReleaseBusy`で一度だけ失敗し、悪いreleaseが現行のまま残った。
   - rollbackはsupervisorの操作を待つ。guardは拒否されたrollbackをやり直す（上記「release controller」）。
   - supervisorは配るときだけ操作を持つ（上記）。
B. **遅い生きた操作を待つと、その操作のworkerを止める**（LOW-MEDIUM）：待ちが`ready_timeout_s`を過ぎると起動が失敗し、停止がcaseのすべてのslot（deployのGreenを含む）を止めていた。
   - 生きた操作は、所有者が生きている限り期限なしで待つ（`_release_lock`、`_converge_release`）。
   - 失敗による停止では、生きた操作のportのslotを止めない（上記）。
C. **所有の確認が一度失敗すると、runtime全体が止まる**（LOW）：環境の読取りが一度失敗すると、routeの動いているworkerがslotから落ち、portが使用中なので、その場で失敗していた。
   - 採用済みのslotは、同じprocessである限り保つ。
   - 別のprocessは2回続けて見たときだけ失敗とし、このrunが知っているworkerのlistenは除く（上記）。
- 軽微：待機中の確認のたびに、`aborted`の操作の行が台帳に増えていた。配るときだけ持つので、増えない。

## 代替案

- **controllerがsupervisorにworkerの退役を依頼する（fileなどのIPC）**：遅延と新しい失敗点が増える。記録の印（`stop_requested_at`）で足りる。
- **supervisorのworkerも初めからcontrollerのslotとして起動し、`processes`から外す**：S04の検査とmanifestの形が変わる。
- **slotにrunのtokenを持たせ続ける**：runのtokenはreview・routerも持つので、intentのworkerを一意に見つけられない。supervisorの再起動でtokenが変わり、採用の根拠にもならない。
- **起動時に前回のreview・routerも採用する**：子でないprocessの監視と、readyの順序の検査が複雑になる。どちらも状態を持たないので、止めて起動し直す（数秒の中断）。
- **routeのworkerが落ちたら即座に失敗する（S04のまま）**：guardのrollbackの前に、routerと保持中のworkerを止めてしまう。
- **supervisorが走行中も、記録と違うrouteを照合する**：controllerとretryの責任が重複する。
- **slotのportの競争を`port_in_use`だけで防ぐ**（指摘1の前）：bindはwarm-upの後なので、両者が同時に通る。記録のclaimと操作のlockにした。
- **supervisorは生きた操作のportを避けるだけにする**：避けた後にdeployが始まると同じ競争が起きる。操作のlock（S05の「caseに有効な操作は1つ」）にそろえた。
- **impostorの検出を`/readyz`の候補で行う**：`/readyz`の答えは誰でも偽れる。記録と所有（pid・開始時刻・token・project・command line）で判定し、portに他のprocessが居ることだけを見る。
- **supervisorがrollbackに譲る（操作を中断する）**（再レビューA）：supervisorが起動中のworkerとrollbackのslotの選択が競合し、中断の後始末が複雑になる。rollbackが待つ方式にし、guardにもやり直しを持たせた（二重の備え）。
- **待ちに期限を残し、期限で失敗する**（再レビューB）：deployは`wait_ready`だけで300秒、それにshadow・drain・確認が加わる。正当に長いdeployでsupervisorが落ち、そのGreenまで止める。所有者の生存（lease）で待ちを区切る。

## 限界

- supervisorの再起動では、review・routerを止めて起動し直す。その間（数秒）routerは答えない。slot workerは止まらない。
- 前回のrunがspawnしたMLflowは、再起動の時に止めて起動し直す（借用しない。`make stop`で止まらないserverを残さないため）。この経路はtestしていない（testは`--no-mlflow`）。
- routeのworkerが落ちてから失敗するまで、最大`--slot-grace-s`（既定30秒）かかる。guardを動かしていなければ、その間routerは`upstream_unavailable`を返す。
- `make stop`の瞬間にcontrollerがslotをspawnしていると（intentだけで、30秒未満）、そのworkerは止まらず、`starting`と報告される。次の`make stop`か、次のsupervisorの採用で止まる。
- controllerがintentを書いた後、spawnの前に落ちると、processの無いintentが残る。30秒を過ぎると`gone`として扱い、次の`make stop`で消える。同じportへの次の`start`は上書きする。
- slotの所有は同一UIDの論理分離である（`native`）。同じユーザーのprocessは記録を書き換え、tokenを読める（docs/design/10-security.md）。
- routeのworkerが居なくなってから、別のprocessがそのportを取り、supervisorが次に確かめる（`poll_s`、既定2秒）までの間は、routerはそのprocessの答えをこのreleaseの名で返しうる。routerが応答ごとに候補を確かめる検査はS09で加える。
- supervisorが記録済みreleaseを配る間（worker・routerのready待ちを含む、数秒〜各`ready_timeout_s`）、deployは`ReleaseBusy`になる。rollback（guardを含む）はその間待つので、復旧の時間（`recovery_s`）にはその待ちが入る。
- 生きた操作を待つ間、supervisorは起動を進めない。所有者が生きたまま進まない操作（leaseを更新し続ける異常）は、停止要求まで待たせる。
- 採用済みのslotを同じprocessの間保つので、そのprocessが自分で環境を書き換える（同一UIDの悪意）場合は見分けない。別のprocessの検出は2回の確認のため、最大2×`poll_s`遅れる。
- 失敗による停止で残したslot（`left_running`）は、その操作が終えるか、`make stop`が止める。この経路はtestしていない。
- 記録のclaimとcommand lineの検査は、同一UIDのprocessどうしの取り違えを防ぐ。同じユーザーが意図して偽ったprocess（同じcommand lineと環境）は区別できない（`native`）。
- `factory demo`（`cli/main.py`、共有file）には`--green-port`がない。既定の8102を使う。
- A/B（S09）は扱わない。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_runtime_releases.py`

- 各testは、G03のapproval template（合成fixtureのanomaly project、G02 intakeを通った3候補）のcopyで動く。損失仮定とfixture用評価契約は、一時copyの中だけで決める。permitは、そのcopyでmodel operatorのtoken（メモリ上だけ）が実際の`PermitDesk`で出す。
- 最初のreleaseはworldの時計で記録し、supervisorの**process**（review・worker・router）がそれを配る。Greenは`ProcessLauncher`の実際のworker processである。crashするcontrollerは、実際のprocessの`os._exit(137)`である。
- 動いているものは、manifestや記録とは別に確かめる：OSのprocess一覧（commandが`mlops_factory.serving.worker`で、環境のprojectがこのcopy）と、各portの`/readyz`。clientはsupervisorのrouterへHTTPで送る。

| scenario | test | 検査 |
|---|---|---|
| S08-S1 | `test_three_releases_under_a_running_supervisor` | 起動中のsupervisorの下でdeploy→deploy→rollbackがすべて`completed`。2回目のdeployはsupervisorのworkerを退役させ（操作の記録に`slot_started_by: supervisor`）、supervisorは動き続け、manifestの`worker`は`stopped`。各時点でmanifestの`slots`（port・pid・候補）がOSのworker processと一致し、各slotが所有・listen・`/readyz`・記録と一致する。rollbackは新しいprocessを起動しない。routerの応答は各時点のrelease。停止で全slotが`stopped`、processとportと記録が残らない |
| S08-S2 | `test_restarted_supervisor_adopts_slots_and_converges_the_route` | controller processが切替直後に落ちる（routeはC、記録はB）。起動中のsupervisorはCを採用する。supervisorをSIGKILLして起動し直すと、前回のreview・routerを止め、abandonedなdeployをreconcileが引き取り（`rolled_back`、`recovered`）、routeは記録Bへ1世代進む。GreenのBは同じpidのまま採用され、workerは起動されない。Cは止まり記録も消える |
| S08-S3 | `test_stop_ends_every_owned_slot_and_spares_foreign_processes` | `make stop`（kill switch＋`stop_runtime`）で、supervisorのworkerとcontrollerのGreenが止まる。copyされたslot記録が名指す他projectのprocess（`foreign`）、再利用pidの記録（`not_owned`）、無関係なprocessは生きたまま、その記録も残る。supervisorなしでcontrollerが起動したGreenも`stop_runtime`が止める。copyされたslot記録があるprojectでの起動は73で拒否し、`make stop`を案内しない |
| S08-S4 | `test_crash_between_slot_start_and_manifest_is_recovered` | controller processがGreenをspawnした直後（記録はintentのまま）に落ちる。起動中のsupervisorはtokenでworkerを見つけ、記録を完成させてmanifestに載せる。supervisorを起動し直すと、reconcileが操作を`aborted`にしてGreenを止め、Blueは同じpidで採用される（重複も孤児もない）。permitは未使用のまま、同じpermitの再deployで、Greenはちょうど1つになる |
| 回帰（変えた挙動） | `test_route_worker_gone_beyond_the_grace_fails_the_run` | routeのworkerが自分で落ちると、`gone`と記録してrunは続き、`--slot-grace-s`（testは5秒）を超えると失敗（exit 1）して全体を止める。記録とrouteは残る |
| 指摘1 | `test_a_slot_record_is_claimed_never_overwritten` | spawn中（intentだけ）の記録があるportへの`ProcessLauncher.start`は`SlotBusy`で、記録は変わらずworkerも起動しない。spawnした直後（listen前でもよい）のworkerの記録も、2つ目の起動を拒み、portのworkerは1つ。workerが居なくなった記録だけは置き換えられる |
| 指摘1・A・B | `test_supervisor_start_and_release_operations_never_interleave` | deployが生きている（Greenのspawn前で止めてある）間に起動したsupervisor（`--ready-timeout-s 8`）は、その期限を過ぎても（10秒）失敗せずに待ち、workerも記録も作らない。deployが終わると、その記録（B）とdeployのGreenを採用して配る（supervisorの操作はdeployの終了後に始まる）。次のsupervisorが記録済みreleaseを配る操作を持つ間に、そのdeployのguardがGreenの不在を見つけると、rollbackはsupervisorの操作の終了後に`completed`（`router_confirmed`）になり、supervisorは動き続ける |
| 指摘2 | `test_a_forged_slot_record_never_reaches_another_process` | `FACTORY_JOB_TOKEN`と学習jobのtokenのintent、MLflowのtoken env、fileと別のportの記録は記録として読まない。workerでないruntime processを名指すintent・記録は`starting`／`not_owned`。`ProcessLauncher.find`は何も返さず、`stop_runtime`はjobにもそのprocessにも合図しない。記録は消さない |
| 指摘3 | `test_a_process_on_the_routes_port_is_never_served_under_its_release` | routeのworkerが居ない猶予の間、routerはAの名で答えず503 `upstream_unavailable`。別のprocessがそのportを取ると、猶予（120秒）を待たずにrunが失敗し（exit 1）、routerが止まる。そのprocessには触れない |
| 再レビューC | `test_a_failed_ownership_probe_never_stops_the_runtime` | 採用済みのslotは、環境とcommand lineの読取りがすべて失敗する3回の確認の間も保たれ、runは失敗しない。workerが居なくなり別のprocessがportを取ると、1回目は待ち、2回目で失敗する（in-processのsupervisor、偽のworker packageでcommand lineだけworkerのprocess） |
| 軽微 | `test_waiting_human_rechecks_leave_no_release_operation` | 記録済みreleaseのpermitが取り消されて待機するrunは、起動時も、permitが変わった後の確認でも、release操作を作らない |
| 指摘4 | `test_workers_the_supervisor_reconcile_starts_are_reaped` | 記録と違うrouteで、記録のworkerが無いとき、起動時のreconcileがsupervisorの中でworkerをcold startし、supervisorはそれを採用して配る（自分のworkerは起動しない）。他のprocessがそれを退役させると、supervisorが回収し、zombieは残らない |

実測（2026-11-16、このMacBook、`-n 4`）：

- 再レビュー対応後の最終のコードで、このfileの12件は55.2秒で成功した（pytestの報告。wall clockは56秒。他の作業でload averageは16〜19）。同じコードの1回前の実行（load average約21、他の実装役の検査が同時に走っていた）は184.8秒だった。
- 同じ最終のコードで、S04・S05の検証集合（`tests/integration/test_runtime.py` 15件、`tests/integration/test_release.py` 16件、`tests/scenarios/test_x10_blue_green.py` 1件）は32件が72.1秒で成功した（wall clock 73秒）。
- レビュー対応（1回目）の時点では、このfileの10件は39〜47秒だった（load average 11〜14）。その時点で1回、S06が実行中に`0009_ab_experiments.sql`を書き換えたため、templateのDBを開くreviewが`MigrationError`で失敗した（環境の競合。S08の範囲外）。その前のコードで1回、S08-S2のcrashするcontroller processが切替の前に`aborted`で終わった。理由は出力が切れていて記録できず、以後の実行では起きていない。
- いずれも実装役の手元での実行であり、`make verify`による証拠ではない。

testを壊す変更で、検査が効くことも確かめた（どれも元に戻した）。

- supervisorが自分のworkerをslotとして記録しないと、S08-S1は最初の照合で失敗する。
- controllerがsupervisorの記録を見つけられないと、S08-S1は2回目のdeployが`aborted`（S05までの症状）で失敗する。
- `claim_slot`が記録を確かめずに書くと、指摘1の記録のtestが`SlotBusy`を得ずに失敗する。
- supervisorがrelease操作を持たないと、指摘1の並行のtestが「supervisorが待つ」を観測できずに失敗する。
- `token_env`・`token`の形を固定せず、worker（command line）の検査をしないと、指摘2のtestが偽の記録を記録として読み、失敗する。
- routeのportを取った他のprocessを検出しないと、指摘3のtestで、runは30秒以内に失敗しない（猶予120秒を待つ）。
- supervisorが`reap()`しないと、指摘4のtestで、退役したworkerがzombieのまま10秒以内に回収されない。
- 採用済みslotの確認を環境の読取りに戻し、知っているworkerの除外と2回の確認を外すと、再レビューCのtestが最初の読取り失敗で失敗する（3つとも外したとき。1つずつ外した場合は試していない）。
- 待機を操作の中で行うと、軽微の指摘のtestが`aborted`の操作の行を見つけて失敗する。
- rollbackがsupervisorの操作を待たず、guardもやり直さないと、再レビューAのtestがguardの`ReleaseBusy`で失敗する（2つとも外したとき。1つずつ外した場合は試していない）。
- 生きた操作の待ちに`ready_timeout_s`の期限を戻すと、再レビューBのtestでsupervisorが待ちの途中で失敗する。
