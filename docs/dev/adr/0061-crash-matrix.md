# ADR-0061: crash pointと故障表の対応表、recovery evidence、複数部品をまたぐcrash試験（Q01）

- 状態：採用（2026-11-19、Q01。実装はQ01の実装役。`verify`と`done`は主セッションが行う）
- 実装：`src/mlops_factory/harness/crash_matrix.py`（対応表の走査・catalogの検査・実行と証拠・CLI関数`matrix_cmd`）
- 検査：`tests/scenarios/test_q01_crash_matrix.py`（Q01-S1・S2）、`tests/scenarios/test_q01_cross_component.py`（Q01-S3）
- 関連：ADR-0009（制御台帳）、ADR-0059（M5の分割）、[故障注入表](../plan/failure-scenarios.md)、`tests/scenarios/catalog.yaml`、`control/crash.py`

## 背景

- crash pointは`control.crash.crash_point(name)`（`FACTORY_CRASH_AT=<name>`で`os._exit(137)`）で置かれ、W04以降のtaskが各自のtestで使ってきた。「codeの全crash pointに、そこで終了させて再開後を検査するtestがあるか」を横断して確かめる検査は無かった。新しいcrash pointを足してtestを書き忘れても、どのtaskのverifyも落ちない。
- 故障表（X01–X22）とtestの対応は`catalog.yaml`にあるが、記載されたtestが存在するか、skipされていないか、pytestが収集するかは確かめられていなかった。
- M4の部品（release、slot、運用loop、実験loop）にはそれぞれcrash pointとtestがあるが、複数の部品をまたぐ処理の途中で終了した場合に、重複・欠落・二重の会計が無いことは部品ごとのtestの合算では示せない。

## 決定

### 1. crash pointの対応表（静的走査、S1）

- **codeのcrash point**：`src/mlops_factory`を構文木で走査する。`crash_point(<名前>)`の引数が、文字列literal、module定数（別moduleからimportした定数を含む）、または同じmoduleの呼出しが定数を渡す引数（`crash_mid=CRASH_MID_CHUNK`）であるものと、子process側の`FACTORY_CRASH_AT*`環境変数の読取りを文字列と比較するもの（`FACTORY_CRASH_AT_CHILD=after_result`）を数える。docstringとコメントの名前は数えない。解決できない呼出しは`unresolved`として隙間に数え、黙って除外しない。仕組み自身（`control/crash.py`）は点ではない。
- **復旧test**：`tests/**/test_*.py`のうち、点の名前が自分で起動するprocessの`FACTORY_CRASH_AT*`設定に届くtestだけを数える。設定がtest自身にあるか、環境変数を引数から設定するhelper・method・fixtureを経由するか（helper間も追う）、名前がliteral・定数・`parametrize`の値・局所名のいずれかであること。さらに、その後に再開・照合・状態読取りに当たる非自明な呼出しと`assert`が続くこと（test自身が設定する場合は終了させる呼出しと再開の2呼出し）を要する。静的にskipされるもの（`skip`/`skipif`/`xfail`、`pytestmark`、明示専用marker`real_claude`/`network`/`isolated`、本文の`pytest.skip`/`xfail`/`importorskip`）、skipされた`pytest.param`は数えない。pytest自身の`--collect-only`が収集しないtestも数えない。
- **模擬は数えない**：自プロセスで`crash_point`を差し替えるだけのtest（`monkeypatch.setattr(..., "crash_point", ...)`）はprocessを終了させないため`simulated`として一覧に出すだけで、点を覆うものと数えない。
- **限界**：これは静的な読取りであり、assertが復旧後の状態を検査していることまでは証明しない。実際の挙動は実行（下記3）が記録する。`unknown`（codeに無い名前を設定するtest）も隙間として落とす。
- 2つの独立した確認でscannerを裏打ちする：(a) `crash_point(`と`environ.get("FACTORY_CRASH_AT`を本文から検索した全箇所が対応表の地点に含まれる、(b) 合成projectでscannerの規則（docstring・コメント・exit codeだけのtest・skip・模擬・解決不能）を固定する。

2026-11-19の実測：crash pointは27、隙間は0。M4の部品（release・slot・運用loop・実験loop）、batch、serving、acceptance、W04のpointを含む。この回で`release_before_switch`・`release_after_record`・`rollback_after_record`・`ops_effect_started`・`ops_after_effect`を、プロセスを実際に終了させるQ01のscenarioで覆った。

### 2. 故障表とtestの対応（S1）

- catalogの`ids`は故障表の22個と一致しなければならない。`tests`を持つscenarioの各entryは、(1)存在する、(2)静的にskipされていない、(3)pytestが収集する、を満たす。満たさないものは`broken`であり、通ったと報告しない。明示専用marker（`isolated`等）のentryは`explicit_only`として別に示し、`-m`で実行する（ADR-0058、ADR-0059）。
- **X16・X20（Q02が埋める）**：`tests`が空で、所有taskがQ02、かつQ02が`done`でない場合に限り、`pending`（所有taskを名指し）として許容する。通ったものには数えない。Q02がtestをcatalogへ追加した時点から、そのentryは他と同じ厳密な検査（存在・非skip・収集）を受ける。`tests`が空のままQ02が`done`になれば`pending_overdue`として落ちる。つまりこの検査はQ02の前後どちらでも通り、Q02が空のまま完了することは通さない。許容するpendingはX16・X20に限る。

### 3. recovery evidence（S2）

- `run_scenarios`が、選んだscenarioのtestを1つのpytest processで実行し（`-n`でworker数を指定）、このmoduleをpytest pluginとして使って各testの結果・所要時間・`record_property`の値を集める。
- scenarioごとと実行ごとに、canonical JSON（SHA-256の先頭12桁を名前に含む内容アドレスのfile）を`.factory/evidence/Q01/`へ書く：状態、testごとの結果と所要時間、testが記録した復旧時間（名前が`_s`で終わり`recover`/`reconcile`/`rollback`を含む数値のproperty）、再現command。
- 状態の定義：全entryが少なくとも1つのtestに一致し、一致した全testが`passed`の場合だけ`passed`。skipped・xfailed・xpassedは`incomplete`、一致なしは`missing`、失敗は`failed`、`remaining`のtaskがあれば`partial`、testなしは`pending`。
- **保証の言い方**：どの文書にも`delivery`を載せる：`at-least-once`、冪等性keyと照合で一つの論理結果へ収束、単一host、`exactly_once: false`。通ったscenarioはこのlocalの構成の証拠であり、分散システム一般の保証ではない（故障注入表の注記と同じ）。testで、どの文書にも"exactly"を含む文字列が値として現れないことを確かめる。
- 出力はid・件数・所要時間・digestだけで、testの出力・入力・labelを含まない（pytestの出力の末尾は証拠の隣のlogへ置く）。

### 4. 複数部品をまたぐcrash（S3）

M4のG03の承認template（`approval.testkit`、合成fixture）のcopy上で、実際のrouter・worker process・制御台帳を使う。

1. **release controller x G03 permit x router x worker process**：deploy processが切替の直前（`release_before_switch`）で終了し、そのGreen workerは生き残る。controllerのreconcileがabortし、worker processが消え、routeは変わらずpermitは未使用。同じpermitのdeploy processがrelease記録の直後（`release_after_record`）で終了し、reconcileがcompletedにする。routeは1世代進み、permitは1回だけ使われ、Green workerは再起動されず同じprocessが引き継がれる。
2. **運用loop(L02) x release controller(S05) x G03の運用token x routerの記録**：Greenがdeploy後に失敗し、運用loopが事前承認されたrollbackを決める。loopを、決定直後（`ops_after_observed`）、`effect_started`の後（`ops_effect_started`）、release controller内のrollback記録の後（`rollback_after_record`）の順に終了させ、続けてloopを再開しても第2のrollbackを始めない。release controllerがreconcileした後にloopが記録から結果を照合する。別の世界では、controllerがrollbackし終えた後・loopが結果を記録する前（`ops_after_effect`）で終了し、再開が記録から照合して繰り返さない。

再開後の状態は、実装の関数とは別の道具で読む：制御台帳のSQL（`release_operations`・`permit_uses`・`release`/`ops_loop`のevent・`route_requests`・`reservations`・`charges`）、route文書のfile、OSが列挙するprocess、routerの応答。確かめる性質は、重複なし（rollback操作・記録は1、切替ごとに世代は1つ、`effect_started`と結果は1つ、permitは1回、Green workerは1processのまま）、欠落なし（crash前に書かれたroute記録は残り、台帳のhash連鎖が検証できる）、予算の二重会計なし（これらの操作は予算を予約しない。再開の前後で`reservations`・`charges`が同一）、一つの論理結果（復旧後のrouteが記録されたreleaseを指し、再送・replayは何も変えない）。

## 実行の方針

- `verify`では対応表の検査と縮小した実行（X01・X04・X12とCLI関数のX12）だけを行う。2026-11-19の実測（Apple M5 Max）：Q01の2 fileの9 testsが`-n 4`で約24–25秒。
- 全scenarioの実行は検証の道具である：`uv run factory scenarios matrix --run`（主セッションが`factory scenarios matrix`として登録する）が全22 scenarioを実行して証拠を`.factory/evidence/Q01/`へ書く。任意のscenarioは`--scenario X09`、`isolated`のtestは`-m isolated`、証拠の場所は`--evidence-root`。pendingのscenarioは所有taskを付けて`pending`と記録し、通ったと数えない。再現commandは各証拠に載る。

## 代替案

- **実行時にcrash pointの到達を数える（trace）**：全taskのtestを横断して実行する必要があり、verifyで速く確かめられない。静的な走査と、全scenarioを実行する道具に分けた。静的走査の限界は上に明記した。
- **catalogのX16・X20を無条件に除外する**：Q02が空のまま完了しても通ってしまう。所有taskを名指しした`pending`と、`done`後の`pending_overdue`で区別した。
- **crash pointの名前を手書きの一覧にする**：新しい点が一覧から漏れる。codeから導出する。

## 検証

`tests/scenarios/test_q01_crash_matrix.py`と`tests/scenarios/test_q01_cross_component.py`（Q01-S1〜S3）。限界：Q02が追加するcrash pointがあれば、そのtestが揃うまでS1は隙間として落ちる（意図した挙動）。
