# M7の依存と実行条件の実測（Z01スパイク）

この文書は、M7（Temporal・Optuna・表形式モデル・推論backend・管理コンソール）の採否を決めるために、2026-11-20にこのMacで実測した記録である（task Z01、[ADR-0067](../adr/0067-m7-plan.md)）。**実測したものだけを`measured`と書く。** 測れなかったものは`not_measured`（理由つき）、試して失敗したものは`failed`（エラーつき）とする。`measured`の行は、値・実行したコマンド・終了コードを持つ。測定していない値と版は書かない。

## 読み方と限界

- 記号：`S`＝作業用の使い捨て領域 `/private/tmp/claude-501/-Users-shibuiyusuke-tmp-mlops-factory/529f7b23-6dc6-4aba-b2f2-b6af8c347c06/scratchpad/Z01-impl`。`PY`＝`$S/envB/bin/python`、`PYD`＝`$S/envD/bin/python`（下記のlockから`uv sync --frozen`で作った使い捨て環境。プロジェクトの`.venv`・`.factory`・`uv.lock`には触れていない）。
- 測定の補助script（Temporalの起動・負荷、決定性、S4のbench、Nodeのprobe等）は`docs/dev/report/m7-spike/`にある（`README.md`に実行手順と必要な環境）。コマンド欄の`$S`は使い捨て領域、`$PY`・`$PYD`は使い捨て環境のpythonで、reportのscript名（例：`$S/s1/drive.py`）は`m7-spike/`の同名のファイルに対応する（`s1`＝`temporal/`、`s2`＝`deps/`、`s4`＝`inference/`と`deps/`の一部、`s3`＝`node/`）。**これらのscriptはリポジトリのテストでは実行しない**。
- 実測の時間は**共有された機械**で取った。測定中のload averageは12〜33（他の作業・仮想マシンが動いていた。行E-10）。ログに残した同じコマンドの複数回の実行（行S4-25）では、batch-1のp50が最大で約1.5倍ばらついた。記録に残していない過去の実行の数値はこのreportでは使わない。時間は**約3倍以上の差だけ**を判断に使う。RSSは時間より安定した。
- RAMは128 GiBの機械である。liteの目標（RAM 8 GiB、Factory RSS合計2 GiB）の機械ではない。RSSはprocess単位の値で、RAMの大きさに依存しない。時間は、liteの機械では遅くなる可能性がある。
- x86_64（Intel Mac）の実機は無い。x86_64は、PyPIのwheel一覧・`uv pip compile`・`uv pip install --dry-run`までを確認し、実行は`not_measured`とする。
- 生のSMS・画像・顧客履歴・評価ラベルは使っていない。S4の入力は乱数の合成データ（学習していない重みのCNN・推薦行列を含む）で、**予測の品質ではなく、速度・メモリ・ライブラリ間の一致だけ**を見る。
- **記録に残していない実行の値は書かない。** 過去に別の経路で得た値（先行の調査）は、ログ付きで測り直せたものだけを`measured`にし、測り直せなかったものは削除した。第三者が独立に再現した範囲は「独立した再現（reviewer）」の節に分けて書く。

## 環境

| 項目 | 状態 | 値 | コマンド | 終了コード | 備考 |
|---|---|---|---|---|---|
| E-01 machine | measured | Apple M5 Max | `sysctl -n machdep.cpu.brand_string` | 0 | |
| E-02 logical CPU | measured | 18 | `sysctl -n hw.ncpu` | 0 | |
| E-03 RAM（bytes） | measured | 137438953472（128 GiB） | `sysctl -n hw.memsize` | 0 | liteの目標機（8 GiB）より大きい |
| E-04 macOS | measured | 27.0.1 | `sw_vers -productVersion` | 0 | |
| E-05 arch | measured | arm64 | `uname -m` | 0 | |
| E-06 uv | measured | uv 0.8.17 (Homebrew 2025-09-10) | `uv --version` | 0 | |
| E-07 Python（使い捨て環境） | measured | Python 3.12.9 | `$PY -V` | 0 | プロジェクトの要求は3.12.* |
| E-08 node（PATHの先頭） | measured | v22.14.0 | `node -v` | 0 | nodebrew。brewにはnode 24.5.0もある（行S3-02） |
| E-09 npm | measured | 11.4.2 | `npm -v` | 0 | |
| E-10 load average（測定の終わり頃） | measured | 12.54 17.50 19.75 | `uptime` | 0 | 測定中は20〜33の時間帯もあった。時間は共有機械の値 |
| E-11 libomp（Homebrew） | measured | libomp 21.1.0 | `brew list --versions libomp` | 0 | この機械には導入済み。行S2-11以降で無いときの挙動を測った |
| E-12 リポジトリのHEAD | measured | 890dc82 | `git -C /Users/shibuiyusuke/tmp/mlops-factory rev-parse --short HEAD` | 0 | 作業ツリーは未コミットの変更を含む。lock・srcは作業ツリーの複製を使った |
| E-13 temporal CLI | measured | temporal version 1.6.1 (Server 1.30.1, UI 2.45.3) | `temporal --version` | 0 | |

## S1 Temporal

Temporal CLIのdev server（`temporal server start-dev`）を、loopbackの空きport（17233・17234）、専用のSQLite DBで測った。Python SDKは`temporalio`を使った。

| 項目 | 状態 | 値 | コマンド | 終了コード | 備考 |
|---|---|---|---|---|---|
| S1-01 取得方法と版 | measured | Homebrewのbottle（homebrew/core）で導入済みのtemporal 1.6.1（Server 1.30.1、UI 2.45.3） | `temporal --version` | 0 | INSTALL_RECEIPTはpoured_from_bottle=true。brewの現行metadataはstable 1.10.1で、導入済みより新しい。このtaskは導入・更新をしていない |
| S1-02 formulaのlicense | measured | MIT | `brew info temporal --json=v2` | 0 | 出力のlicense欄。導入済みのversionは1.6.1 |
| S1-03 LICENSEファイル | measured | The MIT License / Copyright (c) 2024 Temporal Technologies Inc. | `head -3 /opt/homebrew/Cellar/temporal/1.6.1/LICENSE` | 0 | |
| S1-04 GitHub releaseのasset | measured | temporal_cli_1.6.1_darwin_arm64.tar.gz、75330848 bytes、digest sha256:94cf24e616808414c9acf861af58d098270307dfeb2a143f1b7cfd0c0841add2 | `curl -s https://api.github.com/repos/temporalio/cli/releases/tags/v1.6.1` | 0 | 同じreleaseのdarwin_amd64は temporal_cli_1.6.1_darwin_amd64.tar.gz（75212211 bytes、sha256:4f079baa51e8cd24926af892cb9885a4c5eb446024d8719a4115ec1f5a3646d6）。取得先はgithub.com |
| S1-05 取得したtarballのchecksum | measured | sha256 94cf24e616808414c9acf861af58d098270307dfeb2a143f1b7cfd0c0841add2（S1-04のdigestと一致） | `shasum -a 256 $S/dl_temporal/t.tgz` | 0 | `curl -sL -o $S/dl_temporal/t.tgz https://github.com/temporalio/cli/releases/download/v1.6.1/temporal_cli_1.6.1_darwin_arm64.tar.gz`で取得（終了コード0）。scratchに展開しただけで、systemへは入れていない |
| S1-06 取得した実行ファイルとbrewの実行ファイル | measured | upstream 3fa9a60c51b6119b1fa301059ea94fe1f4c57dc4337fb9b428efa74dd8cdde3e（347549170 bytes）、Homebrew d0848a9a3260d30c3fab59276e1b2902f39d5fd15d0d3311df30560c70815fe0（344611394 bytes） | `shasum -a 256 $S/dl_temporal/x2/temporal /opt/homebrew/Cellar/temporal/1.6.1/bin/temporal` | 0 | 2つはバイト一致しない（Homebrewが自前でbuildしている）。台帳に固定するchecksumはtarball（S1-04）で、実行ファイルのchecksumではない。sizeは`stat -f "%z %N"`（終了コード0） |
| S1-07 upstreamの実行ファイルの版 | measured | temporal version 1.6.1 (Server 1.30.1, UI 2.45.3) | `$S/dl_temporal/x2/temporal --version` | 0 | Homebrew版と同じ表示 |
| S1-08 起動時間（readyまで） | measured | 0.17〜0.20 s（ログに残した9回の起動：0.2、0.17、0.17、0.18、0.2、0.19、0.2、0.2、0.19 s）。別の再現実行（`run_temporal.sh`）では1.55 sと1.59 sの起動もあった | `python3 $S/s1/srvctl.py 17233 17234 $S/s1/run3/t.db` | 0 | `temporal server start-dev --ip 127.0.0.1 --port 17233 --ui-port 17234 --db-filename <db>`を起動し、`temporal operator cluster health --address 127.0.0.1:17233`がSERVINGを返すまで約0.1 s間隔でpollした（pollのたびにCLIを起動するので分解能は約0.1〜0.3 s）。起動時間は0.2 s前後から1.6 sまでばらついた。冷えた状態の起動の原因は切り分けていない（過去に見た数秒の値は記録が残っていないので書かない）。script：`m7-spike/temporal/srvctl.py`、`run_temporal.sh` |
| S1-09 loopback限定 | measured | TCP listenは6つ全て127.0.0.1（17233=gRPC、17234=UI、残り4つは内部の動的port）。0.0.0.0・*のlistenは無い | `lsof -nP -a -p $PID -iTCP -sTCP:LISTEN` | 0 | `--ip 127.0.0.1`を指定した場合。`$PID`はserverのpid |
| S1-10 UDPのsocket | measured | 無い（lsofは一致なしで終了コード1） | `lsof -nP -a -p $PID -iUDP` | 1 | 終了コード1は「一致なし」を意味する |
| S1-11 既定port（7233・8233）の状況 | measured | 測定時点で`*:7233`と`*:8233`をDocker（com.docker.backend、pid 7064）がlistenしていた | `lsof -nP -iTCP:7233 -iTCP:8233 -sTCP:LISTEN` | 0 | 既定portは使えない前提で、非既定のport（≥17233）を明示する。衝突時は他のprocessに触れず失敗にする（m7.md） |
| S1-12 idle時のRSS（server） | measured | 118.5、121.4、120.1、121.2、120.9 MiB（5回の起動。ready後3秒）。1 processで子processは無い | `$S/s1/start_trials.sh` | 0 | `ps`のrssをprocess木で合算（`$S/s1/rss.sh`）。UI込み |
| S1-13 `--headless`のidle RSS | measured | 123.2 MiB | `python3 $S/s1/srvctl.py 17233 17234 $S/s1/run5/t.db --headless` | 0 | RSSは`$S/s1/rss.sh $PID`（ready後3秒）。UIを切っても減らない（UIの分はこの測定では見えない） |
| S1-14 小さなworkflow 200件の負荷 | measured | 200件を6.92 sで完了し全件の結果が正しい。workerとclientを同じprocessで動かし、そのRSSは約74 MiB（開始前57.7 MiB） | `T_ADDR=127.0.0.1:17233 $PY $S/s1/drive.py load 200` | 0 | workflowは1つのactivityを呼ぶだけ。Python SDKのworkerは最小構成で、工場のmoduleを読んでいない（S1-24が読んだ場合） |
| S1-15 負荷後のserver RSS | measured | 218.3 MiB | `$S/s1/rss.sh $PID` | 0 | 200件の完了直後（2 s後）。同じ実行の終わり（再起動・kill -9・追加の負荷の後）は171.6 MiB |
| S1-16 永続DBの大きさ | measured | 9375744 bytes | `stat -f %z $S/s1/run3/t.db` | 0 | workflow 200件＋98件（kill -9の試験）＋再起動を含む全工程の後。1 workflowは約11 events（S1-23） |
| S1-17 graceful停止→同じDBで再起動 | measured | 停止前にRUNNINGだったworkflowはRUNNINGのまま、COMPLETEDはCOMPLETEDのまま、200件が一覧に残る | `T_ADDR=127.0.0.1:17233 $PY $S/s1/drive.py check` | 0 | `kill -INT`で停止し、同じ`--db-filename`で再起動した後に実行。再起動のreadyは0.17 s（S1-08の分布のとおり、ばらつく）。script：`m7-spike/temporal/run_temporal.sh` |
| S1-18 再起動後にworkflowを進める | measured | signalでRUNNINGだったworkflowが`released`を返して完了 | `T_ADDR=127.0.0.1:17233 $PY $S/s1/drive.py signal` | 0 | 再起動後のserverに新しいworkerを接続して実行 |
| S1-19 kill -9 | measured | server processが即座に停止し、同じDBで再起動して0.17 sでreadyになった | `kill -9 $PID` | 0 | workflow開始の最中（workerが150件を投入している最中）に実行した。再起動のコマンドはS1-08と同じ |
| S1-20 kill -9の後の状態 | measured | 停止前に開始されたworkflow 98件が全て見え（COMPLETED 80、RUNNING 18）、待機中のworkflow（signal未送信）はRUNNING、既存の200件も保持 | `$PY $S/s1/check2.py` | 0 | `T_ADDR=127.0.0.1:17233`を設定。98件の内訳は実行ごとに変わる |
| S1-21 kill -9後にworkerを再接続 | measured | 4 sのworker実行でRUNNINGが18→4件に減り、20 sのworker実行で98件全てがCOMPLETEDになった。**再現実行（`run_temporal.sh`、142件）では20 s後に141件がCOMPLETEDで1件がRUNNINGのまま**だった | `T_ADDR=127.0.0.1:17233 DRAIN_S=20 $PY $S/s1/drain.py` | 0 | 最後の1〜4件が遅れて完了する（または20 sでは終わらない）原因（task timeout等）は調べていない。回復はするが、直後でも、20 s以内に全件でもない。再現実行は`t_check_after_drain`の出力 |
| S1-22 payload・履歴の大きさ | measured | 1,000,000 bytesのbytesは受理（SDKは524288 bytesの警告上限を超えると警告）、3,000,000 bytesはserverが`Blob data size exceeds limit.`で拒否、5,000,000 bytesはgRPCが4194304で拒否 | `T_ADDR=127.0.0.1:17233 $PY $S/s1/drive.py blob 3000000` | 0 | scriptは例外を捕まえて印字するので終了コード0は「受理」を意味しない。1,000,000と5,000,000も同じscriptで測った（記録の終了コードは全て0）。受理と拒否の境目は1〜3 MB（正確な閾値は測っていない）。大きな入力はpayloadに載せず参照にする |
| S1-23 1 workflowあたりのevent数 | measured | 11 events（activity 1回の最小workflow） | `T_ADDR=127.0.0.1:17233 $PY $S/s1/drive.py load 200` | 0 | `fetch_history`の件数。stageを細かく分けるとeventは増える |
| S1-24 sandboxでの工場module import（passthroughあり） | measured | `mlops_factory.contracts.manifests`と`mlops_factory.pipelines.stage`をimport：初回2.35 s、2回目0.50 s（process内のimport）。Worker生成0.22〜0.23 s、workflowの実行0.03〜0.04 s、process RSS 140 MiB | `T_ADDR=127.0.0.1:17233 PYTHONDONTWRITEBYTECODE=1 $PY $S/s1/drive.py sandbox` | 0 | workflowのmoduleで`with workflow.unsafe.imports_passed_through():`の中でimport。工場のsrcは`uv sync`で入れた作業ツリーの複製（deps込みの環境）。pycacheを書かない条件で測った。初回が遅いのはディスクの冷えのため |
| S1-25 passthroughなしのimport | measured | `mlops_factory.contracts.manifests`だけをsandbox内でimport：workflowの実行は0.06〜0.08 s（passthroughありは0.03 s）、process RSS 78.9 MiB | `T_ADDR=127.0.0.1:17233 PYTHONDONTWRITEBYTECODE=1 $PY $S/s1/drive.py sandbox_nopass` | 0 | 動くが、workflowの実行ごとにsandbox内の再importが走る。`pipelines.stage`は重いのでpassthroughにする（passthroughしたmoduleはworkflowの決定性の保証の外になる） |
| S1-26 temporalio（Python SDK）の版とlicense | measured | temporalio 1.36.1、license MIT | `$S/envC/bin/python $S/s2/lic.py` | 0 | 解決された版。macOSのwheelはarm64・x86_64とも有る（行S2-02） |
| S1-27 server＋workerの合計RSS（liteの2 GiB目標に対して） | measured | server 171.6〜218.3 MiB、worker（工場のmoduleを読んだPython）約140 MiB。合計約0.30〜0.35 GiB（目標2 GiBの15〜17％） | `$S/s1/rss.sh $PID` | 0 | 判断：server＋workerだけでは目標の内側である。ただしこの数字にはAPI（uvicorn）・MLflow・学習stageのsubprocess・consoleは含まれない。全体が目標に収まるかは、このtaskでは判断できない（Q05で全processを測る）。この測定で目標を超えた証拠は無い |
| S1-28 x86_64（Intel）でのTemporal CLIの実行 | not_measured | - | - | - | Intel Macの実機が無い。assetは有る（S1-04のdarwin_amd64）が実行していない |
| S1-29 最新のrelease（v1.10.1）での挙動 | not_measured | - | - | - | GitHubの最新tagはv1.10.1（2026-11-13）だが、測ったのは1.6.1だけ。固定する版でJ01が再測定する |
| S1-30 activity実行中のworker kill -9 | not_measured | - | - | - | 設計上はX24（Q05）の範囲。このspikeはserverのkill -9だけを測った |
| S1-31 長時間（数時間以上）のRSS・DBの増加 | not_measured | - | - | - | 最長でも数分の実行だった。Q05の資源測定の範囲 |

## S2 Optuna・XGBoost・LightGBM・onnxruntime

使い捨て環境は、プロジェクトのlockの複製に候補の依存を足して`uv lock`し、`uv sync --frozen`で作った（行S5-01〜S5-08）。

| 項目 | 状態 | 値 | コマンド | 終了コード | 備考 |
|---|---|---|---|---|---|
| S2-01 解決された版とlicense | measured | temporalio 1.36.1 MIT、optuna 5.1.0 MIT、xgboost 3.4.1 Apache-2.0、lightgbm 4.7.0 MIT、onnxruntime 1.32.0 MIT、skl2onnx 1.20.0 Apache、onnxmltools 1.16.0 Apache-2.0、onnx 1.23.2 Apache-2.0 | `$S/envC/bin/python $S/s2/lic.py` | 0 | インストール済みのmetadataの値（`importlib.metadata`）。optunaのmetadataはlicense classifierがMIT |
| S2-02 PyPIのmacOS wheel（cp312） | measured | xgboost 3.4.1：macosx_12_0_arm64とmacosx_10_15_x86_64。lightgbm 4.7.0：同じ2種。optuna 5.1.0：py3-none-any。temporalio 1.36.1：cp311-abi3のmacosx_11_0_arm64とmacosx_10_12_x86_64。**onnxruntime 1.32.0：macosx_14_0_arm64だけ（x86_64のmacOS wheelは無い）**。skl2onnx 1.20.0・onnxmltools 1.16.0：py3-none-any | `python3 $S/s2/wheels.py` | 0 | PyPIのJSON（`https://pypi.org/pypi/<name>/json`）の最新releaseのファイル名から抽出。onnxruntime 1.32.0のwheelはmacOS 14以上を要求する |
| S2-03 x86_64のresolve（xgboost・lightgbm・optuna・temporalio） | measured | xgboost 3.4.1、lightgbm 4.7.0、optuna 5.1.0、temporalio 1.36.1に解決 | `uv pip compile req2.in --python-version 3.12 --python-platform x86_64-apple-darwin` | 0 | req2.inは4つの名前だけ |
| S2-04 arm64のresolve（同じ4つ） | measured | 同じ版（xgboost 3.4.1、lightgbm 4.7.0、optuna 5.1.0、temporalio 1.36.1） | `uv pip compile req2.in --python-version 3.12 --python-platform aarch64-apple-darwin` | 0 | |
| S2-05 onnxruntimeのx86_64のresolve | measured | onnxruntime 1.23.2に解決（1.24以降にx86_64のmacOS wheelが無いため） | `uv pip compile req_ort.in --python-version 3.12 --python-platform x86_64-apple-darwin` | 0 | req_ort.inは`onnxruntime>=1.20`。1.23.2のwheelはmacosx_13_0のarm64・x86_64（行S5-10） |
| S2-06 libxgboostのlibomp依存 | measured | `@rpath/libomp.dylib`を要求（他は/usr/libの標準library） | `otool -L $S/envB/lib/python3.12/site-packages/xgboost/lib/libxgboost.dylib` | 0 | wheelはlibompを同梱していない |
| S2-07 lib_lightgbmのlibomp依存 | measured | `@rpath/libomp.dylib`を要求 | `otool -L $S/envB/lib/python3.12/site-packages/lightgbm/lib/lib_lightgbm.dylib` | 0 | wheelはlibompを同梱していない |
| S2-08 RPATH | measured | xgboostのRPATHは/opt/homebrew/opt/libomp/lib。lightgbmは同じパスに加えて/opt/local/lib/libompも持つ | `bash -c "otool -l $S/envB/lib/python3.12/site-packages/xgboost/lib/libxgboost.dylib \| grep -A2 LC_RPATH"` | 0 | lightgbmのRPATH 2件は行S2-44で確認した |
| S2-09 onnxruntimeのlibomp依存 | measured | 無い（CoreML・sqlite3等のシステムframeworkだけ） | `otool -L $S/envB/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.1.32.0.dylib` | 0 | |
| S2-10 scikit-learnのlibomp | measured | wheelが自前の`sklearn/.dylibs/libomp.dylib`を同梱している | `find $S/envB/lib/python3.12/site-packages/sklearn/.dylibs -name "libomp*"` | 0 | 同じprocessでlibompが複数になる（torchも自前を同梱。行S2-33） |
| S2-11 Homebrewのlibompが無いとき：xgboost | measured | **import失敗**（`Library not loaded: @rpath/libomp.dylib`） | `sandbox-exec -f $S/s2/deny.sb $PY -c "import xgboost; print(xgboost.__version__)"` | 1 | `deny.sb`は`/opt/homebrew/opt/libomp`と`/opt/homebrew/Cellar/libomp`の読取りだけを拒否するsandbox（何も移動・削除していない）。通常のimportは成功（終了コード0） |
| S2-12 Homebrewのlibompが無いとき：lightgbm | measured | **import失敗**（`Library not loaded: @rpath/libomp.dylib`） | `sandbox-exec -f $S/s2/deny.sb $PY -c "import lightgbm; print(lightgbm.__version__)"` | 1 | 同上。通常のimportは成功 |
| S2-13 同：onnxruntime | measured | import成功（libomp不要） | `sandbox-exec -f $S/s2/deny.sb $PY -c "import onnxruntime; print(onnxruntime.__version__)"` | 0 | |
| S2-14 同：scikit-learn | measured | import成功（同梱のlibompを使う） | `sandbox-exec -f $S/s2/deny.sb $PY -c "import sklearn; print(sklearn.__version__)"` | 0 | |
| S2-15 同：optuna | measured | import成功 | `sandbox-exec -f $S/s2/deny.sb $PY -c "import optuna; print(optuna.__version__)"` | 0 | |
| S2-16 importの時間とRSS：xgboost | measured | 1.44〜1.61 s（3回）、最大RSS 173 MiB | `$PY $S/s2/imp.py xgboost` | 0 | 新しいprocessでimportのみ。`ru_maxrss` |
| S2-17 同：lightgbm | measured | 1.31〜1.50 s（3回）、最大RSS 172 MiB | `$PY $S/s2/imp.py lightgbm` | 0 | |
| S2-18 同：onnxruntime | measured | 0.09〜0.36 s（3回）、最大RSS 47 MiB | `$PY $S/s2/imp.py onnxruntime` | 0 | 最初の1回だけ遅い |
| S2-19 同：optuna | measured | 0.16〜0.24 s（3回）、最大RSS 42〜43 MiB | `$PY $S/s2/imp.py optuna` | 0 | |
| S2-20 同：skl2onnx | measured | 8.00 s（1回、冷えた状態）、最大RSS 216 MiB | `$S/envC/bin/python $S/s2/imp.py skl2onnx` | 0 | sklearnとonnxを引き込む。1回しか測っていないので所要時間のばらつきは不明 |
| S2-21 同：onnxmltools | measured | 0.69 s、最大RSS 47 MiB | `$S/envC/bin/python $S/s2/imp.py onnxmltools` | 0 | |
| S2-22 スレッド制限：xgboost | measured | n_jobsは効く。20万行×30列・150木の学習で、CPU時間÷実時間は n_jobs=1:0.9、2:1.3、4:1.6、-1:2.2。実時間は4.87、3.34、2.75、2.83 s。`OMP_NUM_THREADS=1`だけでも0.9（n_jobs=-1のまま）、=2で1.2 | `$PY $S/s2/threads.py xgb 1` | 0 | 他のnは`threads.py xgb 2`・`4`・`-1`、環境変数は`OMP_NUM_THREADS=1 $PY $S/s2/threads.py xgb -1`（全て終了コード0）。processのthread総数は、n_jobs=1でも21のまま（待機中のpool）で、制限の証拠にならない。CPU÷実時間を使う。共有機械のため比は目安 |
| S2-23 スレッド制限：lightgbm | measured | n_jobsは効く。CPU÷実時間は n_jobs=1:0.9、2:1.2、4:1.5、-1:2.3。**n_jobs=-1のままでは`OMP_NUM_THREADS`が効かない**（=1で2.6、=2で2.3）。実時間は5.05、3.97、3.76、6.56 s | `$PY $S/s2/threads.py lgbm 1` | 0 | 他のnは`threads.py lgbm 2`・`4`・`-1`。**スレッド数は`n_jobs`（`num_threads`）で明示する**。-1は全coreを使い、4や2より遅かった（過剰な並列） |
| S2-24 スレッド制限：scikit-learn HGB | measured | `OMP_NUM_THREADS`で制限できる。CPU÷実時間は 1:0.8、2:1.4 | `OMP_NUM_THREADS=1 $PY $S/s2/threads.py hgb -1` | 0 | =2は同じコマンドで`OMP_NUM_THREADS=2` |
| S2-25 XGBoostのUBJSONの往復 | measured | 保存→読込で`predict_proba`の配列が完全一致（`numpy.array_equal`）。77241 bytes。先頭は`{L`（UBJSON）でpickleの印（0x80）ではない | `$PY $S/s2/roundtrip.py $S/s2/tmp` | 0 | `save_model("m.ubj")`・`load_model`。Boosterの`inplace_predict`の値とも一致 |
| S2-26 XGBoostのJSONの往復 | measured | 完全一致。95003 bytes。先頭は`{"le…`（JSON） | `$PY $S/s2/roundtrip.py $S/s2/tmp` | 0 | 同じscriptの出力 |
| S2-27 LightGBMのtextの往復 | measured | `Booster(model_file=…)`の予測が完全一致（最大差0.0）。90467 bytes。先頭は`tree` / `version` | `$PY $S/s2/roundtrip.py $S/s2/tmp` | 0 | `booster_.save_model("m.txt")` |
| S2-28 pickleのファイルを渡したとき | measured | 両方とも拒否（xgboost：`UnicodeDecodeError`、lightgbm：`LightGBMError: Unknown model format`） | `$PY $S/s2/rejectpickle.py $S/s2/tmp` | 0 | 中身はpickle protocol 4の固定のbytes（`\x80\x04N.`）を書いたファイル（pickleとしては読み込んでいない。scriptもpickleをimportしない）。拒否は構文エラーとして起きる。M01は形式（magic）を自前でも検査する必要がある |
| S2-29 同じseedの学習の再現（1 process内） | measured | seed・params同一で2回学習した予測が完全一致：xgboost n_jobs=1・4、lightgbm n_jobs=1・4（deterministic=True、force_row_wise=True）。n_jobs=1と4の間でも一致 | `$PY $S/s2/roundtrip.py $S/s2/tmp` | 0 | subsample 0.8・colsample 0.8を含む設定。この機種・この版の組合せだけの結果で、機種をまたぐ一致は測っていない（S2-43） |
| S2-30 同じseedの学習の再現（別process） | measured | 2回の別processで予測のdigestが一致：xgboost 580bd26763077192、lightgbm 956ed519022e308c | `$PY $S/s2/roundtrip.py $S/s2/tmp` | 0 | 記録の`s2_roundtrip`と`s2_roundtrip_b`の2回の出力のdigestが一致。digestは予測配列のSHA-256の先頭16桁 |
| S2-31 Optunaの再現（逐次TPE、ask/tell、RDBStorage（sqlite）） | measured | `TPESampler(seed=11, n_startup_trials=5)`で15 trialを2回、別processで実行。**trialの系列（番号・パラメータ・目的値）が完全一致** | `$PY $S/s2/optuna_det.py $S/s2/tmp/o1.db` | 0 | 2回目は`o2.db`で同じscript。目的関数はXGBoostの小さな検証（n_jobs=1）。逐次のみ（並列は測っていない。S2-42） |
| S2-32 Optunaのstorageの中身 | measured | 13 table、BLOB型の列は無い、全値を走査してpickleのheader（0x80 0x02〜0x05）は0件。trial_paramsの値はreal、分布はJSON text、system attributeのvalueはJSON。DBは114688 bytes | `$PY $S/s2/optuna_det.py $S/s2/tmp/o2.db` | 0 | `sqlite3`でtable・列型・全値を走査 |
| S2-33 **torchの後にxgboostを学習** | measured | **processがSIGSEGVで落ちる**（`import torch`と1回の行列積の後の`XGBClassifier.fit`） | `$PYD $S/s4/omp.py torch,xgbfit` | 139 | torch・sklearn・xgboostがそれぞれ別のlibompを持つ。torchを使った後にxgboostを学習する並びで落ちる。torch単独のimport・スレッド数・`KMP_DUPLICATE_LIB_OK`では回避できない（行S2-50〜52）。script：`m7-spike/deps/omp.py` |
| S2-34 **torchの後にlightgbmを学習** | measured | **processが落ちる**（SIGSEGV） | `$PYD $S/s4/omp.py torch,lgbfit` | 139 | S2-33と同じ原因。`helper_check.py torch,lgbfit`でも終了コード139で、出力に`OMP: Error #179 pthread_mutex_init failed`が出た（記録`s2fix_torch_lgbfit`） |
| S2-35 **skopsのimportとtorch** | measured | (a) **素の`import skops.io`はtorchを引き込み**（`torch_loaded=True`）、その後のxgboost学習でSIGSEGV。(b) プロジェクトのhelper`mlops_factory.skops_io.skops_io()`（torchを隠して`skops.io`をimportする）を使うと**torchはsys.modulesに入らず**、xgboost・lightgbmの学習は成功する（行S2-45・46）。(c) ただし**同じprocessでtorchを一度でもimportした後**は、helperを使ってもxgboost・lightgbmの学習は落ちる（行S2-47〜50）。helperはtorchを隠すだけで、torchがimport済みなら何も防がない | `env OMP_NUM_THREADS=2 $PYD $S/s4/helper_check.py plain_skops,xgbfit` | 139 | (a)の素のimportの場合のコマンドと終了コード。torchの無い環境（`$PY $S/s4/bis.py skops,xgb`）は終了コード0。したがって「skopsを読む同じprocessでboosterを使えない」は**誤り**で、素のimportのときだけ当てはまる。vision＋nlp groupが入った環境で、torchを一度もimportしないprocessなら、helper経由のskopsとboosterは同居できる。script：`m7-spike/deps/helper_check.py` |
| S2-36 boosterを先に使うと | measured | xgboostを先にimportして学習し、その後にtorchを使い、helperを使い、再びxgboostを学習しても成功（xgboost fit→torch→helper→xgboost fit） | `env OMP_NUM_THREADS=2 $PYD $S/s4/helper_check.py xgbfit,torch,helper,xgbfit` | 0 | 記録`s2fix_xgbfit_torch_helper_xgbfit`。`lgbfit,torch`・`xgbfit,torch`（学習してからtorch）も成功（記録`s2_omp_lgbfit_torch`・`s2_omp_xgbfit_torch`）。boosterを先に使えばtorchと同じprocessで動いたが、import順・実行順に依存する脆い回避で、契約にしてはならない |
| S2-37 torch無しの環境でsklearn・xgboost・lightgbmを混ぜる | measured | 全て成功 | `$PY $S/s4/mix.py sxl` | 0 | 同梱libompが複数あっても、torchがなければ落ちなかった |
| S2-38 onnxruntimeとtorchを同じprocessに | measured | 両順序（torch→ort、ort→torch、ort→torch→ort）で成功 | `env OMP_NUM_THREADS=2 $PYD $S/s4/ort_torch.py torch,ort` | 0 | `ort,torch`・`ort,torch,ort`も終了コード0。ONNX RuntimeはOpenMPを使わない |
| S2-39 x86_64での実行 | not_measured | - | - | - | Intel Macの実機が無い。wheelの有無とresolveまでをS2-02〜05・S5で確認した |
| S2-40 MPS・GPUでの学習 | not_measured | - | - | - | M7の対象外（CPUで完走する経路だけを測った） |
| S2-41 skl2onnxによるHistGradientBoostingの変換 | failed | - | `env OMP_NUM_THREADS=2 $PYD $S/s4/prep2.py sk` | 0 | 変換が`ValueError: Unable to create node 'TreeEnsembleClassifier' … 'base_values'`で失敗（skl2onnx 1.20.0とonnx 1.23.2の組合せ）。scriptは例外を捕まえるので終了コードは0。`target_opset`を{'': 15, 'ai.onnx.ml': 2〜3}に変えても同じ |
| S2-42 Optunaの並列（n_jobs>1）での再現 | not_measured | - | - | - | 設計は逐次（ADR-0069）。並列は測っていない |
| S2-43 機種をまたぐ学習結果の一致 | not_measured | - | - | - | 機種が1つしか無い。M01は同一機種の同一環境だけを主張する |
| S2-44 lightgbmのRPATH | measured | /opt/homebrew/opt/libomp/lib と /opt/local/lib/libomp | `bash -c "otool -l $S/envB/lib/python3.12/site-packages/lightgbm/lib/lib_lightgbm.dylib \| grep -A2 LC_RPATH"` | 0 | 行S2-08のxgboostと同じ形 |
| S2-45 helper経由のskopsの後にxgboost・lightgbmを学習 | measured | 両方成功。`torch_loaded=False` | `env OMP_NUM_THREADS=2 $PYD $S/s4/helper_check.py helper,xgbfit` | 0 | lightgbmは`helper,lgbfit`（記録`s2fix_helper_lgbfit`、終了コード0）。scriptは`m7-spike/deps/helper_check.py` |
| S2-46 helper→sklearnの学習→xgboost | measured | 成功。`torch_loaded=False` | `env OMP_NUM_THREADS=2 $PYD $S/s4/helper_check.py helper,sklearn_fit,xgbfit` | 0 | sklearn（同梱libomp）とxgboost（Homebrewのlibomp）はtorchが無ければ同居できる |
| S2-47 torchをimportした後にhelperを使い、xgboostを学習 | measured | **SIGSEGV**（helperはtorchがimport済みなら効かない） | `env OMP_NUM_THREADS=2 $PYD $S/s4/helper_check.py torch,helper,xgbfit` | 139 | |
| S2-48 torch→sklearnの学習→xgboost | measured | **SIGSEGV**（sklearnのfitを挟んでも回避できない） | `env OMP_NUM_THREADS=2 $PYD $S/s4/helper_check.py torch,sklearn_fit,xgbfit` | 139 | |
| S2-49 helper→torch→xgboost | measured | **SIGSEGV**（出力に`OMP: Error #179 pthread_mutex_init failed`）。torchを後からimportしても、xgboostを学習する前なら落ちる | `env OMP_NUM_THREADS=2 $PYD $S/s4/helper_check.py helper,torch,xgbfit` | 139 | boosterを先に使った場合（行S2-36）との違いは、boosterの学習がtorchの後にあること |
| S2-50 `import torch`だけ（演算なし）の後にxgboost | measured | **SIGSEGV** | `env OMP_NUM_THREADS=2 $PYD $S/s4/helper_check.py torch_import_only,xgbfit` | 139 | importだけで足りる |
| S2-51 `torch.set_num_threads(1)`の後にxgboost | measured | **SIGSEGV**（スレッド数の指定では回避できない） | `env OMP_NUM_THREADS=2 $PYD $S/s4/helper_check.py torch_threads1,xgbfit` | 139 | |
| S2-52 `KMP_DUPLICATE_LIB_OK=TRUE`でtorchの後にxgboost | measured | **SIGSEGV**（回避にならない） | `env OMP_NUM_THREADS=2 KMP_DUPLICATE_LIB_OK=TRUE $PYD $S/s4/helper_check.py torch,xgbfit` | 139 | 出力に`OMP: Error #179` |
| S2-53 RSS：素の`import skops.io`＋`sklearn.linear_model` | measured | 350 MiB（`torch_loaded=True`） | `$PYD $S/s4/rss_import.py plain` | 0 | torchを引き込むため |
| S2-54 RSS：helper経由の`skops.io`＋`sklearn.linear_model` | measured | 193 MiB（`torch_loaded=False`） | `$PYD $S/s4/rss_import.py helper` | 0 | 素のimportより約157 MiB小さい。reviewerは別の測定で284 MiB対132 MiBだった（行は「独立した再現」の節）。絶対値は環境で違う |

## S3 Node・TypeScript・browser

使い捨てのVite＋React＋TypeScriptのproject（`$S/s3/app`）で測った。devDependencyはvite・vitest・jsdom・@testing-library/react・@vitejs/plugin-react・typescript・@playwright/test・openapi-typescript。lockは`npm install --package-lock-only --ignore-scripts`で作った。

| 項目 | 状態 | 値 | コマンド | 終了コード | 備考 |
|---|---|---|---|---|---|
| S3-01 node・npmの版（PATHの先頭） | measured | node v22.14.0、npm 11.4.2（nodebrew） | `bash -c "which node; node -v; which npm; npm -v; /opt/homebrew/opt/node/bin/node -v; /opt/homebrew/opt/node/bin/npm -v"` | 0 | 同じ出力にbrewのnode 24.5.0・npm 11.5.1も出る（S3-02） |
| S3-02 brewのnode | measured | v24.5.0、npm 11.5.1 | `bash -c "which node; node -v; which npm; npm -v; /opt/homebrew/opt/node/bin/node -v; /opt/homebrew/opt/node/bin/npm -v"` | 0 | S3-01と同じ出力の後半 |
| S3-03 解決された版 | measured | react 19.3.1、vite 8.3.8、vitest 5.1.1、typescript 5.9.3、@playwright/test 1.65.1、openapi-typescript 7.13.0、jsdom 29.1.1、@vitejs/plugin-react 6.3.0、@testing-library/react 16.3.3 | `npm ls --depth=0` | 0 | npmの最新はtypescript 7.0.2だが、peer制約により5.9.3に解決された。vite 8はnode ^20.19 \|\| >=22.12、vitest 5は^22.12 \|\| ^24 を要求する。全てMIT（typescriptとplaywrightはApache-2.0） |
| S3-04 `npm ci --ignore-scripts`（冷えたcache） | measured | 4.3 s（158 package） | `bash -c "time npm ci --ignore-scripts --cache $S/s3/npmcache2"` | 0 | 空のcache dirを指定して取得した。`found 0 vulnerabilities`。lifecycle scriptを実行しなくてもvite 8のnative binding（@rolldown）は動いた |
| S3-05 `npm ci`（cache有り） | measured | 1.1 s | `bash -c "time npm ci --ignore-scripts --cache $S/s3/npmcache2 --prefer-offline"` | 0 | |
| S3-06 node_modulesとcacheの大きさ | measured | node_modules 143536 KiB（約140 MiB、トップ108）、npm cache 35020 KiB | `bash -c "du -sk node_modules; ls node_modules \| wc -l; du -sk $S/s3/npmcache2"` | 0 | |
| S3-07 `tsc --noEmit` | measured | 0.84 s、エラー0 | `bash -c "time npx --no-install tsc --noEmit"` | 0 | |
| S3-08 `vitest run`（jsdom） | measured | 1.25 s、1 file・1 testが成功 | `bash -c "time npx --no-install vitest run"` | 0 | @testing-library/reactでコンポーネントを描画して検査 |
| S3-09 `vite build` | measured | 0.51 s、dist 220 KiB（JS 219.65 kB、gzip 68.66 kB） | `bash -c "time npx --no-install vite build"` | 0 | dist容量は`du -sk dist`（220、終了コード0） |
| S3-10 openapi-typescriptによる生成 | measured | 0.75 s。FastAPIの`app.openapi()`のJSON（`Health`モデル）から`src/api.d.ts`を生成し、その型を使うコンポーネントが`tsc`を通った | `bash -c "time npx --no-install openapi-typescript openapi.json -o src/api.d.ts"` | 0 | openapi.jsonは`$PY $S/s3/gen_openapi.py openapi.json`（終了コード0）で作った |
| S3-11 `npm audit` | measured | found 0 vulnerabilities（0.48 s） | `bash -c "time npm audit"` | 0 | registryへ問い合わせる（ネットワークが要る）。測定日の結果で、将来は変わる |
| S3-12 node 24.5.0でのvitest | measured | 同じprojectで1 file・1 testが成功（1.79 s） | `bash -c "export PATH=/opt/homebrew/opt/node/bin:$PATH; node -v; time npx --no-install vitest run"` | 0 | `tsc`・`vite build`も同じnode 24.5.0で成功（行S3-22） |
| S3-13 vitestがPlaywrightのspecを拾う | measured | `e2e/smoke.spec.ts`を既定のincludeが拾い、`Playwright Test did not expect test() to be called here.`で**vitestが失敗**する。vite設定の`test.exclude`に`e2e/**`を足すと成功 | `npx --no-install vitest run --config vite.noexclude.config.ts` | 1 | Y03でvitestの設定は`e2e/`を除外する必要がある |
| S3-14 Playwright chromiumの取得 | measured | 取得294.1 MiB（Chrome for Testing 191.9 MiB、Chrome Headless Shell 100.8 MiB、FFmpeg 1.4 MiB）、36.4 s | `bash -c "export PLAYWRIGHT_BROWSERS_PATH=$S/s3/pw2; time npx --no-install playwright install chromium"` | 0 | 取得元は`cdn.playwright.dev`（許可domainの候補）。`PLAYWRIGHT_BROWSERS_PATH`を使い捨て領域に向けた。Chrome 159.0.8154.6（chromium v1255） |
| S3-15 browserのdisk | measured | 613700 KiB（約600 MiB）：chromium 399656 KiB、headless shell 211068 KiB、ffmpeg 2972 KiB | `bash -c "du -sk $S/s3/pw2; du -sk $S/s3/pw2/*"` | 0 | liteの`.factory`保存上限（3 GiB）の約20％。browserを`.factory`の外（利用者のcache）に置くかは決定が要る |
| S3-16 headlessでの表示確認 | measured | 成功：ビルドしたページを`vite preview`（127.0.0.1:4173）で開き、`data-testid=status`が`ok`であることをPlaywrightで確認。テスト2.7 s（コマンド全体3.9 s） | `bash -c "export PLAYWRIGHT_BROWSERS_PATH=$S/s3/pw2; time npx --no-install playwright test"` | 0 | `webServer`設定でpreviewを起動する形 |
| S3-17 jsdomだけの代替 | measured | S3-08のvitest＋jsdomは1.25 s・追加の取得0で、コンポーネントの描画と文字列のエスケープの検査ができる | `bash -c "time npx --no-install vitest run"` | 0 | 代替であり同等ではない。実ブラウザ（レイアウト、CSP、実際のfetch・Cookie、キーボード操作）はjsdomでは確認できない |
| S3-18 x86_64でのNode・Playwright | not_measured | - | - | - | Intel Macの実機が無い |
| S3-19 Firefox・WebKit | not_measured | - | - | - | chromiumだけを取得した |
| S3-20 `playwright install --only-shell`・headless shellだけのdisk | not_measured | - | - | - | 全体の取得を測った。shellだけで足りるかは測っていない（`install chromium`はChrome for Testingとshellの両方を入れた） |
| S3-21 eslint・prettier | not_measured | - | - | - | このspikeのprojectに入れていない。`console-check`（tsc・eslint・vitest・build）のうちeslintはY03で測る |
| S3-22 node 24.5.0での`tsc`と`vite build` | measured | 両方成功（dist 219.65 kB） | `bash -c "export PATH=/opt/homebrew/opt/node/bin:$PATH; node -v; npx --no-install tsc --noEmit && npx --no-install vite build"` | 0 | 記録`s3fix_node24_build` |

## S4 推論ライブラリ（モデル族別）

入力は乱数の合成データ（表形式は20000行×30特徴の学習、1000行の評価）。スレッドは全て2：`OMP_NUM_THREADS=2`、XGBoost `nthread=2`、LightGBM `num_threads=2`、ONNX Runtime `intra_op_num_threads=2`（`inter_op=1`）、PyTorch `set_num_threads(2)`。1 (family, backend)あたり新しいprocessで、batch-1の遅延は300回（MiniLMは200回）のp50・p95、大batchは1000行（MiniLMは32文）のスループット、RSSは読込と実行の後。一致は、同じlibraryで保存した従来の予測との最大絶対差（表形式は確率、CNNはlogits、推薦は上位10件のscore）。使った版は行S4-01。

| 項目 | 状態 | 値 | コマンド | 終了コード | 備考 |
|---|---|---|---|---|---|
| S4-01 使った版と設定 | measured | sklearn 1.9.1、xgboost 3.4.1、lightgbm 4.7.0、onnxruntime 1.32.0、skl2onnx 1.20.0、onnxmltools 1.16.0、onnx 1.23.2、torch 2.15.0、skops 0.16.0、sentence-transformers 6.3.0、numpy 2.4.6。スレッド2。providerはCPUのみ | `$PYD -c "import sklearn,xgboost,lightgbm,onnxruntime,skl2onnx,onnxmltools,onnx,torch,skops,sentence_transformers,numpy"` | 0 | 環境は行S5-12のlock（tabular・vision・nlp group）。時間は共有機械の値（E-10）で、約3倍未満の差は判断に使わない |
| S4-02 sklearn LogisticRegression（Pipeline＋StandardScaler）：native（skops、**プロジェクトのhelper経由**） | measured | batch-1 p50 0.074 ms／p95 0.104 ms、大batch 9.34M行/s、RSS 194 MiB、最大差 0.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 SKOPS_IMPORT=helper $PYD $S/s4/bench.py logreg native` | 0 | `mlops_factory.skops_io.skops_io()`で`skops.io`をimport（torchを引き込まない）。素の`import skops.io`の場合の数値は行S4-22（RSS 351 MiB）。以前のreportはこの351 MiBをnativeのRSSとして比較に使っていたが、それはtorch込みの膨らんだ値だった |
| S4-03 同：ONNX Runtime（skl2onnx） | measured | batch-1 p50 0.004 ms／p95 0.004 ms、大batch 30.0M行/s、RSS 58 MiB、最大差 1.8e-07 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench.py logreg onnx` | 0 | ONNXファイル1028 bytes。変換は成功。native（helper経由）との比：batch-1は約18倍、RSSは194→58 MiBで約3.3倍 |
| S4-04 HistGradientBoosting：native（skops、プロジェクトのhelper経由） | measured | batch-1 p50 0.327 ms／p95 0.761 ms、大batch 751k行/s、RSS 197 MiB、最大差 0.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 SKOPS_IMPORT=helper $PYD $S/s4/bench.py hgb native` | 0 | 素のimportの場合は行S4-23 |
| S4-05 HistGradientBoosting：ONNX Runtime | failed | - | `env OMP_NUM_THREADS=2 $PYD $S/s4/prep2.py sk` | 0 | skl2onnxの変換が失敗（行S2-41と同じ）。HGBはnativeを使う。ONNXは測れなかった |
| S4-06 IsolationForest：native（skops、プロジェクトのhelper経由、decision_function） | measured | batch-1 p50 1.544 ms／p95 1.683 ms、大batch 230k行/s、RSS 205 MiB、最大差 0.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 SKOPS_IMPORT=helper $PYD $S/s4/bench.py iforest native` | 0 | 素のimportの場合は行S4-24 |
| S4-07 同：ONNX Runtime（skl2onnx） | measured | batch-1 p50 0.457 ms／p95 0.591 ms、大batch 112k行/s、RSS 75 MiB、最大差 2.2e-07 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench.py iforest onnx` | 0 | ONNXの`scores`出力がdecision_functionと一致。batch-1は速いが、大batchはnativeより遅い。変換には`target_opset={'': 15, 'ai.onnx.ml': 3}`の指定が要った |
| S4-08 XGBoost：native `Booster.predict`（DMatrix） | measured | batch-1 p50 0.071 ms／p95 0.102 ms、大batch 1.89M行/s、RSS 175 MiB、最大差 0.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench.py xgb native` | 0 | UBJSONを`load_model`で読込 |
| S4-09 XGBoost：native `inplace_predict` | measured | batch-1 p50 0.033 ms／p95 0.057 ms、大batch 2.18M行/s、RSS 175 MiB、最大差 0.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench.py xgb native_inplace` | 0 |  |
| S4-10 XGBoost：ONNX Runtime（onnxmltools） | measured | batch-1 p50 0.005 ms／p95 0.006 ms、大batch 991k行/s、RSS 62 MiB、最大差 2.1e-07 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench.py xgb onnx` | 0 | 変換は`onnxmltools.convert_xgboost`（initial typeは`onnxmltools.convert.common.data_types.FloatTensorType`。skl2onnxの型はエラー）。**libompもtorchとの衝突も無い**。大batchはnativeより遅い |
| S4-11 LightGBM：native | measured | batch-1 p50 0.023 ms／p95 0.070 ms、大batch 388k行/s、RSS 189 MiB、最大差 0.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench.py lgbm native` | 0 | `Booster(model_file=…).predict(num_threads=2)` |
| S4-12 LightGBM：ONNX Runtime（onnxmltools） | measured | batch-1 p50 0.006 ms／p95 0.007 ms、大batch 1.00M行/s、RSS 64 MiB、最大差 1.0e-07 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench.py lgbm onnx` | 0 | `onnxmltools.convert_lightgbm`（zipmap=False） |
| S4-13 推薦（行列：1000人×20000品目、64次元、上位10件）：native（numpy） | measured | batch-1 p50 0.174 ms／p95 0.219 ms、1000人のbatch 7.6k人/s、RSS 344 MiB、score最大差 1.5e-05（float64の参照との差）、上位10件のID完全一致率 1.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench_other.py reco native` | 0 | 重みは乱数（推薦の品質ではなく速度の測定）。RSSには1000×20000のscore行列（約80 MB）を含む |
| S4-14 同：ONNX Runtime（MatMul＋TopKを手で組んだgraph） | measured | batch-1 p50 0.038 ms／p95 0.042 ms、1000人のbatch 150k人/s、RSS 159 MiB、score最大差 1.5e-05、上位10件の完全一致率 1.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench_other.py reco onnx` | 0 | graphはonnx.helperで作成（5.1 MB）。numpy版との差は主にbatchの大きさで出る |
| S4-15 小さなCNN（Fashion-MNIST大：1×28×28、conv×2＋fc×2、重みは乱数）：PyTorch CPU | measured | batch-1 p50 0.085 ms／p95 0.147 ms、1000枚のbatch 39.8k枚/s、RSS 344 MiB、最大差 0.0、argmax一致 1.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench_other.py cnn native` | 0 | 重みはsafetensorsで保存・読込。入力は乱数の画像（実画像ではない） |
| S4-16 同：ONNX Runtime | measured | batch-1 p50 0.038 ms／p95 0.045 ms、1000枚のbatch 84.0k枚/s、RSS 146 MiB、最大差 3.8e-07、argmax一致 1.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench_other.py cnn onnx` | 0 | 書出しは`torch.onnx.export(..., dynamo=False)`（従来のexporter。非推奨の警告が出る。onnxscriptは入っていない）。228 KB |
| S4-17 MiniLM（all-MiniLM-L6-v2、ローカルの既存copy）：PyTorch（sentence-transformersのTransformer＋平均pooling＋正規化） | measured | batch-1 p50 2.287 ms／p95 2.896 ms、32文のbatch 895文/s、RSS 589 MiB、最大差 1.3e-07（`SentenceTransformer.encode`との差） | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 HF_HUB_OFFLINE=1 $PYD $S/s4/bench_other.py minilm native` | 0 | モデルは`.factory/models/all-MiniLM-L6-v2`を使い捨て領域へ複製して読んだ（`.factory`は書換えていない）。入力は合成の文（SMSではない）。tokenizerの時間は含まない。 |
| S4-18 同：ONNX Runtime | measured | batch-1 p50 1.520 ms／p95 2.379 ms、32文のbatch 654文/s、RSS 449 MiB、最大差 2.1e-07 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 HF_HUB_OFFLINE=1 $PYD $S/s4/bench_other.py minilm onnx` | 0 | ONNXファイルは90 MB。書出しは従来のexporter（動的軸あり）。**batch-1は速いが32文のbatchは遅く、差は共有機械のばらつきの範囲に近い** |
| S4-19 プロジェクトの実際のPredictor（6ケース）での測定 | not_measured | - | - | - | 合成データでの族別の比較を優先し、`.factory`の成果物に依存するPredictorは測らなかった。V01がPredictor経由で測り直す |
| S4-20 推薦：ALS等の学習済み因子での測定 | not_measured | - | - | - | 学習していない乱数の行列で速度だけを測った |
| S4-21 CoreML・MPS providerでの推論 | not_measured | - | - | - | CPUだけ（M7の対象外） |
| S4-22 LogisticRegression：native（skops、素の`import skops.io`） | measured | batch-1 p50 0.107 ms／p95 0.171 ms、大batch 6.78M行/s、RSS 351 MiB、最大差 0.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 SKOPS_IMPORT=plain $PYD $S/s4/bench.py logreg native` | 0 | RSSの351 MiBはtorchの分（行S2-53）。比較の基準はS4-02 |
| S4-23 HistGradientBoosting：native（skops、素の`import skops.io`） | measured | batch-1 p50 0.233 ms／p95 0.298 ms、大batch 737k行/s、RSS 352 MiB、最大差 0.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 SKOPS_IMPORT=plain $PYD $S/s4/bench.py hgb native` | 0 | |
| S4-24 IsolationForest：native（skops、素の`import skops.io`） | measured | batch-1 p50 1.624 ms／p95 1.851 ms、大batch 222k行/s、RSS 360 MiB、最大差 0.0 | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 SKOPS_IMPORT=plain $PYD $S/s4/bench.py iforest native` | 0 | |
| S4-25 同じコマンドの2回目の実行（ばらつきの記録） | measured | XGBoost inplace：batch-1 p50 0.048 ms／p95 0.061 ms、RSS 175 MiB、最大差 0.0（1回目は p50 0.033 ms）。LightGBM native：p50 0.018 ms（1回目 0.023 ms）。推薦ONNX：p50 0.028 ms（1回目 0.038 ms）。MiniLM native：p50 2.297 ms（1回目 2.287 ms）、ONNX：1.56 ms（1回目 1.52 ms）。HGB native（素のimport）：p50 0.233 ms（S4-04の旧測定0.353 ms） | `env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $PYD $S/s4/bench.py xgb native_inplace` | 0 | 記録`s4r2_*`（2回目の全測定）。p50の差は最大で約1.5倍。2回目はmachineが静かだった。順位が入れ替わる差（約1.5倍以下）は判断に使わない |

## S5 lockの解決

プロジェクトのpyproject.toml・uv.lock・README.md・srcを使い捨て領域（`$S/s5/proj*`）へ複製し、`tabular`というdependency groupに候補を足して`uv lock`した。本体の`uv.lock`は変えていない（行S5-14）。`[tool.uv].environments`は本体のまま（darwin arm64とdarwin x86_64）。

| 項目 | 状態 | 値 | コマンド | 終了コード | 備考 |
|---|---|---|---|---|---|
| S5-01 案A：制約なしで`uv lock`（xgboost>=2.1、lightgbm>=4.5、onnxruntime>=1.20、optuna>=4.0、temporalio>=1.8） | measured | 両environmentsで解決。240→249 package。追加は9件：colorlog 6.12.0、flatbuffers 25.12.19、lightgbm 4.7.0、nexus-rpc 1.5.0、onnxruntime 1.32.0、optuna 5.1.0、temporalio 1.36.1、types-protobuf 7.35.1.20260906、xgboost 3.4.1。既存packageの更新・削除は無い（torch 2.15.0・numpy 2.4.6・scikit-learn 1.9.1は同じ） | `cd $S/s5/proj && uv lock` | 0 | uvの出力に`Updated`・`Removed`は0行。lockのsupported-markersはarm64とx86_64の2つ。元のpackage数240は`python3 $S/s2/lockver.py $S/s5/uv.lock.orig`（終了コード0） |
| S5-02 案Aのx86_64でのinstall可否（dry-run） | measured | **解決不能（install不可）**：onnxruntime 1.32.0にx86_64のmacOS wheelが無い（利用可能：macosx_14_0_arm64・manylinux・win） | `uv pip install --python $S/v_x86chk3 --dry-run --no-deps --python-platform x86_64-apple-darwin -r $S/s5/req_proj.txt` | 1 | `uv lock`は成功するが、lockの内容はx86_64にinstallできない。req_proj.txtは`uv export --frozen --no-hashes --no-emit-project --group tabular`の出力 |
| S5-03 案B：onnxruntimeを`platform_machine == 'arm64'`のmarkerつきにして`uv lock` | measured | 両environmentsで解決（249 package）。onnxruntimeはarm64のみのmarker。`uv lock --check`も成功 | `cd $S/s5/projB && uv lock` | 0 | markerはtorchと同じ扱い（本体の`vision`と同じ書き方）。`uv lock --check`は終了コード0（記録の`s5_lockcheck_B`） |
| S5-04 案Bのx86_64でのinstall可否（dry-run） | measured | 成功（234 packageがinstall対象。onnxruntimeはx86_64では対象外） | `uv pip install --python $S/v_x86chk3 --dry-run --no-deps --python-platform x86_64-apple-darwin -r $S/s5/req_projB.txt` | 0 | |
| S5-05 案Bのarm64でのinstall可否（dry-run） | measured | uvの既定のmacOS targetでは**失敗**（onnxruntimeのwheelがmacosx_14_0。既定のバージョンは未確認）、`MACOSX_DEPLOYMENT_TARGET=14.0`を指定すると成功 | `uv pip install --python $S/v_x86chk3 --dry-run --no-deps --python-platform aarch64-apple-darwin -r $S/s5/req_projB.txt` | 1 | 指定ありの成功は`env MACOSX_DEPLOYMENT_TARGET=14.0`を前置した同じコマンド（終了コード0）。torchの既存lockもmacosx_14_0_arm64のみで、arm64のonnxruntimeは新しい制約を足さない（macOS 14以上） |
| S5-06 案Bのnativeな`uv sync --frozen` | measured | 成功（180 packageをinstall、1.9 s）。torchを含まない`tabular`だけの環境 | `bash -c "cd $S/s5/projB && time UV_PROJECT_ENVIRONMENT=$S/envB2 uv sync --frozen --no-default-groups --group tabular"` | 0 | この機械（arm64）での実install |
| S5-07 案C：skl2onnx・onnxmltoolsも足す（arm64のmarker） | measured | 両environmentsで解決（253 package）。追加13件：案Aの9件と、onnx 1.23.2・ml-dtypes 0.7.0・skl2onnx 1.20.0・onnxmltools 1.16.0 | `cd $S/s5/projC && uv lock` | 0 | skl2onnx・onnxmltoolsはpure Pythonだがonnxを引くため、onnxruntimeと同じくarm64のmarkerにした |
| S5-08 案Cのvision・nlp・reports groupとの同居 | measured | tabular＋vision＋nlp＋reportsで`uv sync --frozen`が成功（226 package、2.3 s）。torch 2.15.0・sentence-transformers 6.3.0・transformers 5.23.0はlockで不変 | `bash -c "cd $S/s5/projC && time UV_PROJECT_ENVIRONMENT=$S/envD2 uv sync --frozen --no-default-groups --group tabular --group vision --group nlp --group reports"` | 0 | 競合なし |
| S5-09 案Cの環境の整合とimport | measured | `uv pip check`が`All installed packages are compatible`。torch・transformers・sentence-transformers・onnxruntime・onnx・xgboost・lightgbm・optuna・temporalio・skl2onnx・onnxmltools・sklearnを同じprocessでimportできる（import順は不問。**学習・読込の順序の衝突は別：S2-33〜35**） | `$S/envD2/bin/python -c "import torch,transformers,sentence_transformers,onnxruntime,onnx,xgboost,lightgbm,optuna,temporalio,skl2onnx,onnxmltools,sklearn"` | 0 | `uv pip check --python $S/envD2/bin/python`は終了コード0（記録の`s5_pip_check`） |
| S5-10 案D：onnxruntimeをmarkerなしで`<1.24`に制限して`uv lock` | measured | 両environmentsで解決。onnxruntimeは1.23.2、wheelはmacosx_13_0のarm64・x86_64の両方 | `cd $S/s5/projD && uv lock` | 0 | x86_64のdry-run install（`uv pip install --dry-run … --python-platform x86_64-apple-darwin -r $S/s5/req_projD.txt`）も成功（終了コード0）。arm64（macOS 14 target）も成功（終了コード0）。ONNX Runtimeを両archで使う場合の選択肢（新しい版は使えない） |
| S5-11 `uv lock`の所要時間 | measured | 案A 851 ms（resolve）、案B 38 ms、案C 378 ms（cacheが温まった状態） | `cd $S/s5/proj && uv lock` | 0 | 冷えたcacheの時間は測っていない |
| S5-12 `[tool.uv].environments`の維持 | measured | 案A・Bのlockの`supported-markers`は、arm64のdarwinとx86_64のdarwinの2つ（C・Dは同じpyprojectの`environments`から作ったが、この項目では印字を確認していない） | `python3 $S/s2/lockver.py $S/s5/proj/uv.lock $S/s5/projB/uv.lock` | 0 | pyprojectの`environments`・`default-groups`は案Aでは変えず、`tabular`を足しただけ（`default-groups`への追加はM01） |
| S5-13 x86_64での実際のinstall・実行 | not_measured | - | - | - | Intel Macの実機が無い。dry-runまで |
| S5-14 本体のuv.lock・pyproject.tomlが不変 | measured | `uv.lock`のsha256が測定の前後と使い捨ての原本で一致：e225800593ea2a0d48247f8bbc8a018d482ef0c74a4f3560b1833d29b550f2f6 | `shasum -a 256 /Users/shibuiyusuke/tmp/mlops-factory/uv.lock` | 0 | **適用日：2026-11-20、この測定の時点の値**。後続のtask（M01等）で本体の`uv.lock`は変わるので、将来の`uv.lock`と比べてはならない。測定前は`shasum -a 256 <本体のuv.lock> $S/s5/uv.lock.orig`で比較し一致（終了コード0）。`git status --short pyproject.toml uv.lock`は`??`（このtaskの前から未追跡）で、変更していない |

## 独立した再現（reviewer）

以下は、このreportの作成者とは別のreviewerが、このreportの主張を読取り専用で再現した結果である（orchestratorから伝えられた内容。reviewerの実行記録はこのreportの`$S/log`には無く、このreportの行のコマンド・終了コードとは別である）。再現できたものと、再現していないものを分けて書く。

**再現できた主張**

- torchをimportした後のxgboost・lightgbmの学習がSIGSEGV（終了コード139）になる（行S2-33、S2-34）。`KMP_DUPLICATE_LIB_OK=TRUE`でも139のまま（行S2-52）。
- onnxruntimeのx86_64のmacOS wheelは1.23.2までで、`platform_machine == 'arm64'`のmarkerをつけるとlockが両environmentsで解決する（行S2-05、S5-03、S5-10）。
- Homebrewのlibompを`sandbox-exec`で見えなくするとxgboost・lightgbmのimportが失敗する（行S2-11、S2-12）。
- xgboost・lightgbmの同じseedの学習で、予測のdigestが一致する（n_jobs=1と4でも一致。行S2-29、S2-30）。
- Optunaの逐次TPE（ask/tell、sqliteのRDBStorage）が、別々の新しいprocess 2回で同じtrial系列になる。reviewerは`TPESampler(seed=0)`で再現した（このreportの測定はseed 11。行S2-31）。
- LightGBMのnativeのbatch-1 p50が0.022 ms（このreportは0.023 ms。行S4-11）。

**reviewerが追加で見つけたこと（このreportの訂正に使った）**

- プロジェクトのhelper `src/mlops_factory/skops_io.py`（`skops_io()`）は、torchを隠して`skops.io`をimportする。素の`import skops.io`の後のboosterの学習は139、helper経由は0（`torch`はsys.modulesに入らない）。ただしtorchをimport済みならhelperを使っても139で、sklearnのfitを挟んでも回避できない。これはこのreportの当初の記述（skopsとboosterは同居できない）を訂正した（行S2-35、S2-45〜48）。
- `import skops.io`＋`sklearn.linear_model`のRSSは、reviewerの環境で素の284 MiB対helper経由132 MiB。このreportの測定は350 MiB対193 MiB（行S2-53、S2-54）。絶対値は環境で違い、素のimportが約150 MiB以上膨らむ点は一致する。

**reviewerが再実行していないもの**

- S1-25（passthroughなしのimport）、S4-16（CNNのONNX Runtime）、`torch.set_num_threads`の主張（このreportは後でログ付きで測り直した。行S2-51）、S1-08の遅い起動（このreportはログに残っていない値を削除した）。
- 上記以外の全ての行は、このreportの作成者の測定だけである。

## 採用の見立て

各行の「根拠」は、上の表のうち**測定済み（measured）の行**の番号である。値は共有機械・単一の機種で得たもので、決定は人が行う。ADR-0067の停止条件への該当は「停止条件」の列に書く。

| 判断 | 推奨 | 根拠 | 停止条件 | 備考 |
|---|---|---|---|---|
| Temporal dev serverをliteで使う | 採用してよい（loopback・非既定port・専用DB）。**server＋workerだけの**合計RSSは約0.30〜0.35 GiBで、liteの2 GiB目標の15〜17％。再起動・kill -9後もworkflowは残った | S1-08、S1-09、S1-12、S1-15、S1-17、S1-19、S1-20、S1-21、S1-27 | 該当なし：loopbackだけで起動・永続・回復でき（S1-09、S1-17、S1-20）、server＋workerのRSSは目標内（S1-27）。**全processの合計は未測定**（Q05が測る）で、「目標内」はserver＋workerの範囲に限る | 既定port（7233・8233）はDockerが使用中（S1-11）。kill -9後の最後の1〜4件の完了は遅れた（S1-21、原因は未調査）。大きなpayloadは参照にする（S1-22） |
| Temporal CLIの取得方法 | 台帳にはGitHub releaseのtarball（版・asset名・sha256・MIT）を固定する。Homebrewの実行ファイルはupstreamとバイトが一致しないため、checksumの対象にしない | S1-02、S1-03、S1-04、S1-05、S1-06、S1-07 | 該当なし | 取得先はgithub.com。最新はv1.10.1だが測ったのは1.6.1（S1-29がnot_measured）。固定する版でJ01が再測定する |
| workflow sandboxでの工場module | 重いmoduleは`imports_passed_through()`の中でimportする | S1-24、S1-25 | 該当なし | 初回importは冷えたディスクで数秒。worker起動時に一度だけ払う |
| Optunaの採用 | 採用してよい。逐次TPE（seed固定・ask/tell・sqlite）は別processで同じtrial系列になり、storageにpickleは無い | S2-01、S2-02、S2-19、S2-31、S2-32 | 該当なし | 並列・機種をまたぐ再現は測っていない（S2-42、S2-43） |
| `tabular` group（xgboost・lightgbm） | 追加してよい。両environmentsで解決し、既存のvision・nlp groupと競合しない。nativeの保存形式は完全に往復する | S2-02、S2-03、S2-04、S2-25、S2-27、S5-01、S5-08、S5-09 | 該当なし：xgboost・lightgbmのwheelは両environmentsで解決した（S2-02、S5-01） | M01・J01・N01・Y03がlockを変更する。`default-groups`への追加はM01 |
| onnxruntimeの宣言のしかた | `platform_machine == 'arm64'`のmarkerをつける（案B）。両archで使うなら`<1.24`に制限する（案D） | S2-02、S2-05、S5-01、S5-02、S5-03、S5-04、S5-10 | **該当（部分）**：markerなしの案Aは`uv lock`が成功してもx86_64にinstallできない（S5-02）。案B・Dで解決する。xgboost・lightgbmの停止条件ではないが、M01・V01が選ぶこと | 案Bはx86_64でONNX Runtimeを使えない（nativeのまま）。案Dは新しい版を使えない |
| libomp（Homebrew）の扱い | xgboost・lightgbmにはHomebrewのlibompが**必須**（無いとimport失敗）。doctorが検出し、導入は人が行う（setupは勝手にbrewしない） | S2-06、S2-07、S2-08、S2-11、S2-12、S2-13、S2-14 | 該当なし（ADR-0067の事項どおり人が導入する） | onnxruntime・scikit-learn・optunaはlibompなしで動く（S2-13〜15） |
| **torchと表形式boosterを同じprocessで使わない**（skopsは条件つき） | xgboost・lightgbmの学習・読込・推論は、**torchを一度もimportしないprocess**で行う。skopsはプロジェクトのhelper（`mlops_factory.skops_io.skops_io()`。torchを隠す）経由でだけimportし、素の`import skops.io`を使わない。torchをimport済みのprocess（vision・nlpのモデルとboosterを同居させるservingなど）でboosterを学習・fitする構成は**推奨しない**。boosterを先に使ってからtorchを使う並びは動いたが、脆いので契約にしない。ONNX Runtimeに変換したboosterはtorchと同居できた | S2-33、S2-34、S2-35、S2-36、S2-37、S2-38、S2-45、S2-46、S2-47、S2-50 | **ADR-0067の4つの停止条件には無い新しい制約**。M01・V01・V02が設計に反映する。反映されないとSIGSEGVになる | **先の版の推奨を狭めた**：「skopsと表形式boosterを同じprocessで使えない」は、素の`import skops.io`のときだけの話で、プロジェクトのhelperを使えば（torchが無ければ）同居できる。変わらないのは「torchとは同居できない」点で、helperはtorchがimport済みなら効かない（S2-47）。学習stageはsubprocess（`pipelines.stage`）で動くのでprocessを分けやすい |
| スレッド数 | xgboost・lightgbmは`n_jobs`（`num_threads`）を明示する。lightgbmは`-1`のままでは`OMP_NUM_THREADS`が効かない。推論側のスレッドも明示する | S2-22、S2-23、S2-24 | 該当なし | CPU÷実時間で効果を確認した。liteのスレッド数の上限をM01が適用する |
| ONNX対nativeの採否：sklearn LogisticRegression | ONNX Runtimeを推奨：batch-1が約18倍速く（0.074 ms対0.004 ms）、RSSは194→58 MiB（プロジェクトのskops helper経由。素の`import skops.io`のnativeは351 MiB）、最大差1.8e-07 | S4-02、S4-03、S4-22 | 該当なし | **この推奨の根拠を直した**：RSS比は、torchを引き込む素のimport（351 MiB）では約6倍に見えたが、helper経由では約3.3倍。遅延の差（約18倍）は変わらない。ONNXを採る理由は主に遅延と、sklearn・skopsの依存を推論のprocessから外せること |
| ONNX対nativeの採否：HistGradientBoosting | nativeのまま（skl2onnxの変換が失敗） | S4-04 | 該当なし | ONNXは測れなかった（S4-05、S2-41がfailed） |
| ONNX対nativeの採否：IsolationForest | batch-1重視ならONNX（約3.4倍速い）、大batchはnativeが速い。用途で決める | S4-06、S4-07 | 該当なし | 大batchの差は約1.7倍で共有機械のばらつきの範囲に近い |
| ONNX対nativeの採否：XGBoost | オンラインのbatch-1はONNXが速い（0.005 ms対0.033 ms）が、nativeの`inplace_predict`も十分速い。libompの要否・torchとの衝突を避けたいならONNX。大batchはnativeが速い | S4-08、S4-09、S4-10、S2-35、S2-38 | 該当なし | 一致は2.1e-07。xgboostの変換はonnxmltools |
| ONNX対nativeの採否：LightGBM | ONNXを推奨：batch-1・大batchともONNXが速く、RSSが189→64 MiB、libompが不要 | S4-11、S4-12 | 該当なし | 一致は1.0e-07 |
| ONNX対nativeの採否：推薦の行列 | ONNX（MatMul＋TopK）を推奨：batch-1が約4.6倍、1000人のbatchが約20倍速い。ただし測定は学習していない乱数の行列 | S4-13、S4-14 | 該当なし | 上位10件のIDは完全一致 |
| ONNX対nativeの採否：小さなCNN | ONNX Runtimeを推奨：batch-1・batchとも速く、RSSが344→146 MiB。ただし従来のexporterは非推奨の警告つき | S4-15、S4-16 | 該当なし | 重みは乱数。exporterの版固定をV03が決める |
| ONNX対nativeの採否：MiniLM | nativeのPyTorchのまま。ONNXはbatch-1が速いがbatch 32は遅く、差は共有機械のばらつきに近い。RSSは589→449 MiB、ONNXファイルは90 MB | S4-17、S4-18 | 該当なし | V01が静かな機械で測り直す。実Predictor経由の測定は未実施（S4-19） |
| Playwright対jsdom | 既定の検査（`console-check`）はvitest＋jsdom、実ブラウザ検査（`console-e2e`）はPlaywrightのchromiumを開発者が任意に取得して実行する。取得は294 MiB、diskは約600 MiB、36秒 | S3-04、S3-08、S3-14、S3-15、S3-16、S3-17 | **該当なし**：browserは取得でき、headlessの表示確認も通った（S3-16）。重いが停止条件（jsdomへの代替）に至るほどではない。ただし約600 MiBはliteの`.factory`上限3 GiBの約20％なので、置き場所は人が決める | vitestは`e2e/`を除外する設定が必須（S3-13）。Firefox・WebKit・x86_64は未測定（S3-18、S3-19） |
| Nodeの版 | PATHの先頭のnode v22.14.0で全て通った。brewのnode 24.5.0でも通った | S3-01、S3-02、S3-03、S3-12 | 該当なし | vite 8・vitest 5はnode 22.12以上を要求する（S3-03）。doctorが版の下限を検査するとよい |
| 停止条件のまとめ | ADR-0067の4つの停止条件のいずれにも**該当しなかった**：Temporalの起動・永続・回復（S1-09、S1-17、S1-20）、RSS目標（server＋workerは約0.30〜0.35 GiBで内側。全processの合計は未測定でQ05が測る。S1-27）、xgboost・lightgbmのwheel（両environmentsで解決。S2-02、S5-01）、Node・browserの取得（取得でき、headless表示も通った。S3-16）。ただし**4つの外に新しい制約が3つ**ある：(a) onnxruntimeはx86_64のmacOS wheelが1.23.2より後に無い（S5-02）。M01・V01がplatform markerか上限を選ぶ。(b) torchの後にboosterを学習するとprocessが落ちる（S2-33、S2-35）。(c) Playwrightのbrowser約600 MiBはliteの`.factory`上限3 GiBの約20％で、置き場所は人の決定が要る（S3-15） | S1-09、S1-17、S1-27、S2-02、S5-01、S5-02、S3-15、S3-16、S2-33、S2-35 | 該当なし（上記の(a)(b)(c)は停止条件ではなく、設計上の制約・人の決定事項） | 未測定・失敗は各表のnot_measured・failedの行に理由つきで残した。測っていないことを測ったとは書いていない |
