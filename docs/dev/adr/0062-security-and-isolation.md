# ADR-0062: セキュリティと隔離profile、保持期限と削除（M5のQ02）

- 状態：実装済み・未検証（2026-11-19、Q02の実装役。`factory verify`と`task done`は主セッションが行う。証拠は`tasks/evidence/Q02.json`ができるまで無い）
- 実装：`src/mlops_factory/isolation/`（image、sandbox、runner、probe、attacks、evaluate、native、inputs、supply）、`src/mlops_factory/lifecycle/`（policy、tombstones、copies、purge、`__main__`）、`src/mlops_factory/control/migrations/0017_lifecycle.sql`
- 検査：`tests/security/test_q02_threat_model.py`、`tests/security/test_q02_inputs_and_supply_chain.py`、`tests/security/test_q02_isolated.py`（`-m isolated`）、`tests/scenarios/test_x16_malicious_candidate.py`（nativeは通常、isolatedは`-m isolated`）、`tests/scenarios/test_x20_retention.py`
- 関連：ADR-0059（M5の計画、Docker Desktopの利用承認）、ADR-0058（`isolated` marker）、ADR-0024・0027・0047、[14-threat-model](../../design/14-threat-model.md)、[isolated-profile](../../user/runbooks/isolated-profile.md)、[retention](../../user/runbooks/retention.md)

## 背景

nativeの権限分離（hook、path規則、読取り専用bit）は同一UIDの論理分離で、悪意ある候補のコードが評価器と同じprocessで動く限り封じ込められない（10-security）。M5のQ02は、候補を隔離して動かす代替と、保持期限の削除を、実際に試して確かめることを求める。「別containerを作るだけ」では達成としない。

## 決定

1. **isolatedは候補の推論だけをDocker Desktop（Linux VM）の使い捨てcontainerで動かす。** 評価器（host、信頼側）が受入holdoutを1回だけ読み、特徴量だけを`/input`へ渡し、container内のrunnerが`resolve_loader`で候補のPredictorを作って推論し、stdoutのstrict JSONだけを返す。labelは予測を保存した後で復号して突合する。実装は`evaluate_isolated`。
2. **起動前の確認を制御にする。** `docker create`した容器を`docker inspect`で要求と照合し（network none、read-only、capability全削除、no-new-privileges、IPC none、PID/メモリ/swap/CPU、tmpfsが`/tmp`のみで`noexec`、mountが読取り専用の2つのみ、非root、環境変数の許可リスト）、違えば起動せず削除する。daemonが黙って緩めた設定で動かさないため。stageしたbundleとコードは検証後に読取り専用で渡し、実行の前後でdigestを比べる。
3. **imageはDockerfileもbuild cacheも使わず、名前とlabelで一覧・削除できるように作る。** base（python:3.12-slim）はdigestで固定し、`uv.lock`のclosureを1つずつ取得して名前・versionを検査し、platform非依存のwheelは`uv.lock`のsha256と照合する。macOS専用のlockにLinux wheelのhashは無いため、それらはversion固定とfirst-useのsha256記録（trust on first use）とし、限界として記録する。
4. **脅威モデルを、制御と存在するtestの表にする**（14-threat-model.md）。表の検査（`test_q02_threat_model`）は、各行のnode idが実在すること、isolatedの拒否を主張する行が容器を起動する検査を引くこと、nativeの`not_guaranteed`行がその試みの成功を確かめる検査を引くこと、検査が表に載らないまま残らないことを調べる。
5. **nativeは「拒否できるもの」と「保証外」を分けて報告する**（`isolation.native.ATTACKS`）。X16のnative検査は10種の試みを実際に行い、host側の観測（受信したlistener、できたfile、capture出力、評価器の拒否）が表と一致することを確かめる。保証外の試みは**成功することを**確かめる（表が事実であることの検査）。
6. **削除はtombstoneを先に書き、派生copyを内容で追跡し、削除した参照と失効を記録する。** tombstoneは台帳（migration 0017）と、台帳の外のhash連鎖log（`.factory/lifecycle/tombstones.jsonl`）に置く。台帳のbackupを復元すると台帳のtombstoneも古くなるため、復元は連鎖を検証したlogを再適用し、残存を監査する。feedbackの3表は従来すべての削除を拒否していたため、0017はtombstoneのある行だけの削除を許す（tombstoneが無ければ従来の拒否のまま）。DVC cacheとMLflow artifactは書き込む側にregistryが無いため、内容（MD5名・SHA-256）で探す。削除したsnapshotで学習した候補と、その完了した評価は失効として記録する（評価報告は書き換えない）。
7. **入力のpath・URL・model参照、CSRF・認証、log秘匿、依存のlockを検査する。** 新規のcheck（`isolation.inputs`、`isolation.supply`）と既存の制御（`pathrules`、`data/fetch`、`tracking`、`approval/app`、`obs/log`）の両方を、敵対的な入力と正の対照で試す。依存は`pyproject.toml`と`uv.lock`のoffline照合（registry・https・sha256・要求を満たすversion・requires-python）。

## 実測（この機械：Apple M5 Max、Docker Desktop 29.9.3）

- offline検査（4 file、`-n 4`）：12 passed、2 skipped（isolated）、1 xfailed、約8秒
- `-m isolated`（`test_q02_isolated.py`と`test_x16`のisolated 2件）：3 passed、約33秒（imageは作成済み。初回のbuildはpipのためnetworkを使い、数分）
- 変異検査：(a) containerを`--network bridge`にして起動前の確認を無効にすると、X16 isolatedの`network_send`と`management_api_without_token`が`succeeded`になりtestが失敗する。(b) 復元でtombstoneの再適用を止めると、X20が残存（DVC cache copy）を見つけて失敗する。

## 結果として残る限界

- 実証したのは、`docker inspect`の設定と、container内のprobeが観測した結果（uid・capability・`NoNewPrivs`・mount・書込み失敗・`ENOSPC`・fork上限・経路の無さ）、hostのlistenerが接続を受けなかったこと。seccompの内容、user namespace、各optionのkernelでの強制は独立に実証していない。VM逃げとhost管理者は信頼する。
- isolatedの評価は`EvaluationReport`ではなく現行証拠にならない。対象はanomalyのみ。
- 数値出力を通した低帯域の通信は止めない（schemaとsizeを守る出力は通る）。
- idempotency記録も同じ期間で消える。labelの無い`feedback_inputs`の束縛と、exportのfile名のsequence範囲は変えない。file削除はblockを上書きしない。Time Machine等の`.factory/`外には到達しない。
- 依存の脆弱性DBは参照しない（network）。
- `obs/log.py`のredactは、factoryのactor token（`fct_...`）を自由文の中では見逃す。検査を`xfail(strict)`で残した。

## 共有ファイルへの要求（Q02の実装役は編集していない）

1. `tests/scenarios/catalog.yaml`：X16（`tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`、`...::test_isolated_profile_refuses_every_attack`）とX20（`tests/scenarios/test_x20_retention.py`）のエントリ。
2. `src/mlops_factory/obs/log.py`：`SECRET_VALUE`に`fct_[A-Za-z0-9_\-]{20,}`を加える（加えると`xfail(strict)`の検査がXPASS(strict)で失敗するので、同時にそのmarkerを外す）。
3. `src/mlops_factory/evaluation/acceptance.py`と`approval/permits.py`：isolatedの評価を正式な受入にする場合の接続、permitが`lifecycle_invalidations`を読むこと（候補・評価の失効を配備許可の前に確認する）。別タスクにする。
4. `src/mlops_factory/cli/main.py`：`factory isolated image status|build|remove`と`factory retention ttl|restore|audit`（今は`python -m mlops_factory.isolation.image`と`python -m mlops_factory.lifecycle`で動く）。
