# ADR-0057: 製品と工場の可観測性（読取り専用の集計・予測からの相関・静的HTML dashboard・export）

- 状態：採用（2026-11-17、O01。2026-11-17に主セッションがO01のverify（終了0）とdoneを行った。証拠は[tasks/evidence/O01.json](../../../tasks/evidence/O01.json)）
- 実装：`src/mlops_factory/obs/dashboard/`
  - `snapshot.py`（台帳の読取り専用で一貫したcopy）
  - `frames.py`（必要な列だけをDuckDBへ型固定で読み込む。表示しないjoin keyはSHA-256にする）
  - `collect.py`（各節の集計、値の状態、出所、live・simulatedの区別）
  - `trace.py`（1つの予測IDからの相関）
  - `model.py`（値・状態・出所の型と`safe_text`）
  - `render.py`（静的HTML）、`export.py`（JSON・CSV）、`cli.py`（Typerの`dashboard_app`）
- 検査：`tests/integration/test_dashboard.py`（O01-S1〜S5、書込み中の読取りの一貫性・非書込み、レビュー・再レビュー指摘の回帰検査3件、9件）
- 前提：[02-mac-runtime](../../design/02-mac-runtime.md)、[10-security](../../design/10-security.md)、ADR-0009（W03）、0016（R02）、0019・0020（O02・O03）、0025（S02）、0029・0030・0052（S04・S05・S08）、0031・0032（H04・H05）、0047（鍵付きdigest）、0048、0049・0053（S06・S09）、0050（F01）、0051（L01）、0054（F02）、0055（L02）
- 共有ファイル（`cli/main.py`、`contracts/**`、`interfaces/**`、`tests/scenarios/catalog.yaml`、`tasks/**`）は変更していない。`obs/log.py`も変更していない。migrationは作っていない

## 背景

M4までに、推論の記録（S02）、release（S04・S05・S08）、A/B（S06・S09）、遅延ラベル（F01）、人手レビュー（F02）、実験loop（L01）、運用loop（L02）、ドリフト報告（O02・O03）、予算（W03）が、それぞれ台帳（`.factory/control.sqlite`）・export・manifestに証拠を残すようになった。どれも自分の範囲の読取り関数とCLIを持つが、1つの予測から、それを出したrelease・候補・run・学習データ、ラベルの状態、レビュー、A/Bの割付、運用loopのincidentまでを横断して辿る手段はなかった。運用エラーと品質低下、未計測と0、liveと再生（simulated）を同じ画面で取り違えない表示も、まだ無かった。

O01は、これらを読むだけで集計し、ローカルの静的HTMLとJSON・CSVへ出す。台帳は推論の経路（S02の記録は2秒で打ち切る）が書く場所なので、dashboardの読取りがその書込みを待たせないこと、書きかけの行を見ないこと、何も書かないことが前提になる。

## 決定

### 読取り：台帳の一貫したcopy（`snapshot.py`）

- `.factory/control.sqlite`を`file:...?mode=ro`と`PRAGMA query_only`で開き、SQLiteのbackup APIで1回（`pages=-1`）にin-memoryのDBへcopyする。1つのread transactionなので、commit済みのtransactionだけが丸ごと見え、書きかけの行は見えない（予約と完了、eventの組を片方だけ見ることはない）。
- 台帳はWAL（W01）なので、readerはwriterを止めない。copyにかかった時間（`read_ms`）とjournal modeを画面とJSONに出す。集計はすべてcopyの上で行い、元のDBには触れない。copyも`query_only`にする。
- 元のDBに書かない。台帳が無ければ作らない（その場合、台帳に依る値はすべて`unavailable`）。読取り専用の接続は、WALの索引（`-shm`）と空の`-wal`を、無いときにだけ作り得る（SQLiteのWALの手順で、writerも同じfileを作る）。DBの中身・他のfileは変えない。
- 読取りは、copyを含めて`timeout_s`（既定2秒）で終える。SQLiteの待ち時間を残り時間に設定し、copyの進捗callbackが期限を過ぎたら中断する（CPythonの`backup`は、ロックされたsourceを無期限に再試行する）。期限を過ぎたら`ledger_busy`とし、待ち続けない。
- copyはmemoryに置く。170 MiBの台帳（推論event 20万件）で、buildのpeak RSSは台帳の3.3倍増えた。dashboardが使えるのはprofileのFactory RSS目標（lite 2 GiB、standard 6 GiB、extended 10 GiB）の25%とし、係数4（余裕を足した値）で割った大きさ（lite 128 MiB、standard 384 MiB、extended 640 MiB）を超える台帳は読まない（`ledger_too_large`と理由、全値`unavailable`）。CLIの`--profile`で選ぶ。既定は`make setup PROFILE=...`が記録したprofile（`.factory/runtime/profile.json`）で、記録が無ければ`lite`とし、そう出力に書く（`profile_source`）。挿入はDuckDBへ2万行ずつ行い、Pythonのlistに表全体を持たない。
- 上限を超えた台帳は刈り込まない。liteのprojectで台帳が上限を超えると、大きいprofile（`--profile standard`か、そのprofileでの`make setup`）を使うまで、すべての値が`unavailable`になる。目安（再レビューのprobe 6：30個の数値入力と2つのカテゴリ入力の1件ずつの推論、1件あたり約2.8 KB）は、liteで約4.8万件、standardで約14.5万件、extendedで約24.2万件。

### DuckDBの集計（`frames.py`・`collect.py`）

- copyから、表示に要る列だけをDuckDBのtableへ型を固定して読み込む。時刻はepoch秒にする。
- 読み込まないもの：ラベル（`label_json`）、入力・出力・response body・`feature_summary`、A/Bのoutcomeの値、自由記述の理由、token。推論eventは、識別子・status・error code・latency・時刻・割付だけを取り出す。idempotency keyとA/Bのsubject idはSHA-256にして、joinにだけ使う。
- 古い台帳に無いtable（migration前）は、DuckDB側に空で作ってqueryを通し、その値は`unavailable`にする。
- 集計の節が例外で失敗したら、その節に`unavailable`の値（`section failed: <型>`）を1つ置き、CSVにも同じ行を出す（「表示する記録はない」と読ませない）。読めない記録（例：A/B計画のJSONが辞書でない、世代の無いrelease記録、壊れた推論event）は、その記録だけを`unavailable`にし、他を隠さない。
- JSONLのexport（S02）は、DuckDBの`read_json`で`prediction_id`列だけを数え、高水位までのevent数と照合する。合わなければ「集計の問題」に出す。F01のfeedback snapshot（parquet）は`prediction_id`列だけを読む。
- 所有taskの読取り関数を、copyの上でそのまま使う：F01の`cohorts`・`quality`（成熟と主指標）、F02の`estimate`（監査推定）、L02の`store.fold`（incident）。候補・評価報告・DriftReportは、fileのSHA-256がdigestと一致したときだけ読む。

### 値の状態：未知・欠測を0や正常と表示しない（`model.py`）

| 状態 | 意味 |
|---|---|
| `measured` | 出所から計算した値（観測数`n`つき） |
| `not_measured` 未計測 | 出所はあるが、測る対象がない（要求がない、報告がない、jobがない、開始していない計画） |
| `not_arrived` 未到着 | 予測はあるが、ラベル（またはoutcome）が届いていない |
| `immature` 未成熟 | ラベルの期日（F01のcohortの遅延）が来ていない |
| `insufficient` 被覆不足 | 期日は来たが、被覆が方針に足りない |
| `unknown` 不明 | 不明と記録されている（費用が不明のcharge、ラベル規則がない、指標が定義できない、被覆の決定がない） |
| `unavailable` 取得不能 | 出所が無いか読めない（古い台帳に無いtable、無いfile、digestの不一致） |

- 数値は`measured`のときだけ持つ（型で強制する）。件数の0は、観測があるとき（n>0）だけ`measured`の0になる。期日の来たcohortにラベルが1つも届いていなければ、被覆は0.0ではなく`not_arrived`とする。
- 画面では、`measured`以外は状態の名前（未計測など）を出し、数字を出さない。「healthy」「正常」とは表示しない。CSVの値の列は空、JSONの`value`は`null`。

### 出所：各値から元のevent・manifestへ

- 各値は1つ以上の出所（`src-<12 hex>`、内容から決まるid）を持つ：台帳の行（table、条件、seqの範囲、行数）、台帳のevent（seqとhash）、保存されたdocument・file（pathとdigest）、directory。探して無かったものも`present=false`で載せる（「何を見て取得不能と言ったか」）。
- 載せるのは、表示した値と相関が使った出所だけ。HTMLでは値のセルが`data-src`で出所の表の行（`id`）へリンクする。CSVの各行にも出所のidを置く。

### 表示の分離

- 節は系統ごとに分ける：運用（`errors`・`latency`・`records`・`queues`）、品質（`labels`・`quality`・`drift`）、release、A/B、人（`review`・`operations`）、予算。運用エラー（5xx、推論エラー、timeout、拒否）と品質低下（成熟ラベルでの品質、drift）を同じ節に混ぜない。
- 5xx：routerの記録（`route_requests`、status≥500。504も別に数える）。推論エラーとtimeout：workerの試行（`prediction_events`のrecord 0、error code `timeout`）。
- p50・p95：nearest-rank（DuckDBの`quantile_disc`。順位ceil(q·n)の観測値で、補間しない）。`n`を出し、n<20のp95は最大値だと注記する。
- label coverage・成熟：F01のcohort（窓・release・candidate）。被覆の方針は、記録された人の決定、なければ呼び手の値（`--min-coverage`。決定ではないと表示）、どちらもなければ`undecided`（成熟は`unknown`）。
- ケース別品質：候補ごと、成熟cohortだけ、F01の`quality`（契約の主指標）。複数の候補を平均しない。
- drift：O02のDriftReport（`.factory/reports/drift/`と再生workspace）。対象（release・候補）ごとに最新の報告の6信号を出し、`diagnostic_only`と書く。報告が無いケースは`not_measured`。
- quota・予算：W03の`budgets`・`reservations`・`charges`。scope×次元ごとに上限・確定・保留・残り。不明の費用を含む次元は`unknown`。kill switch。
- Claude費用：`llm_usd_estimated`の確定charge（予約1件につき1回）。「推定」のbadgeを付け、請求額ではないと書く。不明のchargeがあれば`unknown`（既知の部分は下限と注記）。
- queue待ち：jobの作成から、`running`への最初の遷移（`events`）まで。`as_of`の時点で待っているjob（planned・reserved、未開始、未終了）の件数と最も古い待ち時間を出し、待っているjobの待ち時間（下限）もqueue待ちに含めて注記する（止まったqueueを`not_measured`にしない）。timeoutは`failure_class=timeout`。レビューは、`as_of`までに作られた項目と判断だけで、待っている項目の経過時間と、最初の判断までの時間。
- `native`の保証範囲：画面の上部に帯で示す（10-securityの文：同一OSユーザーの論理分離で、秘匿・改ざん防止は保証しない。append-onlyとhash chainはアプリケーション上の性質）。releaseごとに評価報告のisolation（`native_logical`）を出す。

### provenance：live・simulated

- 要求（idempotency key）ごとに1つの規則で決め（`key_prov`）、試行・予約・routerの記録・cohortの構成員・レビュー・相関で同じものを使う。simulatedにするのは、記録に残る積極的な印だけ：
  - 再生用project（O03の印）。
  - train・devの行に結び付いた入力（F01の`feedback_inputs`）。
  - F01の再生のkey（`ReplayDriver`が使う`rp-<case>-<20 hex>`）で、そのkeyにrouterの記録が無いもの。再生のdriverはrouterを通らないので、routerを通った要求はこの形のkeyでもliveとする（clientがこの形のkeyで自分の失敗をsimulatedに見せることはできない）。結び付けの前に失敗した再生の試行（結び付けは`ok`の予測にしかできない）は、この印で分かる。
  - `evidence=simulated`のA/B計画の下の要求。
- それ以外の要求はすべて`live`とする。routerの記録が有るかは、liveの数値に付ける注記で、除外の理由にしない：workerの行に`attempts_without_router_record`（routerの記録が無いliveの試行の数）を出し、相関には`route_record`（present／absent）を出す。routerは記録を24時間で刈り込み（1,000件ごと）、競合で落とし（`dropped_records`）、workerは直接呼ばれ得る。fraudのラベルは7日で成熟するので、routerの記録を要件にすると、liveの品質がliveとして表示されなくなる（再レビューで確かめた）。
- `unknown`の出所は使わない（名指せる曖昧な場合が無い）。batchの予測は、再生用projectでなければliveとする。
- ラベルは、再生で開示されたもの（channel `replay`、source `synthetic_truth`）をsimulatedとする。DriftReportは`simulated`と再生workspaceのものをsimulatedとする。
- simulatedの行は別の表（SIMULATEDの見出し、各値にbadge）に置く。liveとsimulatedの予測が同じcohortにあれば`mixed`として、どの品質にも入れない（routerの記録の刈り込みでcohortが`mixed`になることはない）。
- F02のレビューは再生の入力だけを参照できる（ADR-0054）ので、いまのレビューの件数と監査推定はすべてsimulatedと表示される。

### 相関：予測IDから（`trace.py`）

- 予測（S02のevent：case、status、latency、時刻、model、route世代）、予約（状態、試行数、最後のerror code）、routerの応答（status、error code、release、世代）、release（release記録のeventのseqとhash、permit、評価報告とisolation、完了したrelease操作）、候補（R02のmanifest）、run（job、trial、MLflowのrunとmodel版）、学習データ（data・split manifestと、lineage storeに有るか）、入力の結び付け（再生か）、ラベル（F01の鎖：状態・版・source・channel。値は出さない）とそのcohortの成熟、feedback snapshot、レビュー（項目、依頼の種類・理由code・incident）、A/B（計画、evidence、割り付けた腕と答えた腕、fallbackの理由、露出、subjectのoutcomeの件数、オンラインの割付）、運用loopのincident、export file。
- 各linkは状態（`linked`／`none`＝記録が「無い」と言う／`unavailable`＝出所が無い・読めない）と出所を持つ。
- release：予測を出した時点で効いていたものだけを結び、後の記録には結ばない。release IDは候補ごとに固定（`rel-<候補>`）で、workerの記録のroute世代は常に0なので、IDと世代では決められない。順に：(1) 要求がオンライン実験の割付の下にあり（予約の計画digest、またはeventの割付）、その時点で始まっていて止まっていない割付（`ab_online_runs`）でこのreleaseが処置の腕なら、その割付とpermit（`release_permits`）・評価報告（`kind=experiment_arm`）。(2) 予測時刻までにこのreleaseを効かせた最後の切替の記録：予測時刻までに記録された最新の記録。ただし、その記録より後に、release操作がrouteをこのreleaseへ切り替えていれば（`routed`の状態。deployは切替の後に記録し、rollbackは記録の後に切り替える）、その操作の世代の記録（予測時刻より後に書かれていても）。同じrelease IDの前の記録（再deploy・そのreleaseへのrollbackの前の回）を結ばない。結ぶrelease操作は、その記録の世代の操作（最新の完了操作ではない）。(3) 対照の腕の割付。(4) どれも無ければ`unavailable`（過去の仮想時刻の再生、release controllerの外のworker）。
- routerの応答と予約の状態は、辿った試行のものだけを出す。okの応答は試行の予測IDで結ぶ。エラーの応答は予測IDを持たないので、同じkey（joinにだけ使い、表示しない）の失敗した試行のうち、応答より前に記録された最新のものへ結ぶ。どの試行にも結べない応答・2つに等しく結べる応答は数だけ出す。予約の状態は最新の試行のものなので、前の試行には出さず、`superseded_by_attempt`を示す。
- incident：その予測を含むレビュー依頼が名指すincidentと、予測のrelease・候補を対象にし、判定した窓に予測時刻を含むincident。

### プライバシーと注入

- 表示・exportする文字列は、識別子・code・digest・path・このpackageが作った文だけ。識別子の形でない文字列（人やclientが書いた自由記述、空白・記号・markupを含むもの、秘密らしい語）は`text-sha256:<16 hex>`に置き換える（`safe_text`）。
- ラベル・入力・出力・A/Bのsubject・outcomeの値は読み込まない。予測の鍵付きinput digestと、ラベルを含むfeedback eventのdigestも出さない（anomalyではinput digestがA/Bのsubjectと同じ値になる。2値ラベルはevent digestから総当たりできる）。
- HTML：外部資源なし。CSP（`default-src 'none'`、inline styleだけ、script・画像・font・接続・form・baseなし）、`<script>`・`<link>`・`<img>`なし、リンクはpage内のanchorだけ。すべての文字をHTML-escapeする。
- CSV：`=`・`+`・`-`・`@`・tab・CRで始まる文字のcellには`'`を前置する。数値は数値のまま書く。

### CLI（`cli.py`、`dashboard_app`）

- `factory dashboard build [--out DIR] [--trace ID ...] [--as-of T] [--min-coverage X --min-labels N] [--profile P]`：`dashboard.html`・`dashboard.json`・`metrics.csv`を書く（既定は`.factory/reports/dashboard/`。一時名に書いてfsyncし、renameする）。
- `factory dashboard trace ID [--as-of T] [--profile P]`：1つの予測の相関をJSONで出す。見つからなければ終了コード1。読めない記録は、buildを止めずにその予測の相関を`unavailable`にする。
- 終了コード：0 完了、1 作れない、3 project境界の外、64 引数の拒否だけ（時刻でない・未来の`--as-of`、不正な被覆の方針・profile）。`python -m mlops_factory.obs.dashboard.cli`でも動く。重いimportは関数の中。

## 代替案

- **DuckDBのsqlite拡張で台帳を直接読む**：拡張のinstallにnetworkが要り、lockにも無い。copyを作り、要る列だけをDuckDBへ移した。
- **tableごとに台帳を直接読む**：tableの間で別のtransactionになり、予約と完了のeventが食い違う（書込み中の検査で、予約数には処理中のものが含まれる）。1回のbackupでcopyした。
- **長いread transactionのまま集計する**：F01のcohortなどの計算の間ずっとreaderを保持し、WALのcheckpointを止める。copyの間だけにした。
- **欠測を0で埋める**：期日の来たcohortの被覆0.0、未開始の計画の割付0、不明の費用0が、測った値と区別できない。状態を分けた。
- **品質を全cohortで計算する**：再生のラベルがliveの品質に混ざる。provenanceごとにF01のviewを分けて計算した。
- **p95を補間（`quantile_cont`）で出す**：観測されていない値が出る。小さいnでは特に紛らわしい。nearest-rankにし、nを示した。
- **予測ごとの出力や特徴の要約を表示する**：出力と`feature_summary`は入力の値（anomalyのsensor値）を含み得る。件数・状態・識別子だけにした。
- **release IDとroute世代で記録を決める**（レビュー後の最初の版）：release IDは候補ごとに固定で、workerの推論eventのroute世代は常に0なので、deployの後の予測も記録に結べなかった。予測時刻と操作と割付で決めた。
- **routerを通らない要求をliveとする・印の無い要求をすべてliveとする**（最初の版）：結び付けの前に失敗した再生の試行が、liveのreleaseのエラーに数えられた（レビュー指摘2）。F01の再生のkeyを印に足した。
- **routerの記録がある要求だけをliveとし、他を`unknown`にする**（レビュー指摘2の修正の版）：routerは24時間で記録を刈り込むので、7日で成熟するfraudのliveの品質がliveとして出ず、刈り込みの境で切れたcohortが`mixed`になってどの品質からも落ち、routerの記録の無いliveの失敗がliveのエラーから消えた（再レビュー指摘A）。積極的な印だけでsimulatedにし、routerの記録の有無は注記にした。
- **F01の再生のkeyの形だけで再生とする**（同じ版）：clientがこの形のkeyを使うと、routerを通ったliveの失敗がsimulatedに移った（再レビュー指摘B）。routerの記録の無いkeyに限った。
- **画面にJavaScriptを使う（表の並べ替えなど）**：外部・inlineのscriptを許すとCSPを緩めることになる。静的HTMLにした。

## 限界

- copyはmemoryに置く。memoryの係数（3.3）は推論eventの多い1つの合成台帳で測った値で、F01のcohortやF02の推定が大きい台帳でどれだけ使うかは測っていない。上限を超える台帳は読まない（流して読む実装はしていない）。
- `--as-of`は、ラベルの成熟、レビュー（作成と判断）、jobの待ちを切る時刻である。推論の件数とpercentile、A/B・予算・運用loopは、snapshotにあるすべての記録を数える。
- routerの記録は、回復窓（既定24時間）を過ぎると刈り込まれる。古い予測のrouteは`none`になる（その要求はliveのままで、`attempts_without_router_record`と`route_record`に出る）。routerの5xxとrouterのlatencyは、記録が残っている範囲だけである。
- 再生の印は、F01の結び付け・再生のkeyの形（routerの記録が無いとき）・再生用projectに依る。印の無い再生（`labeling.testkit.seed`の失敗した試行など、再生用projectの外）はliveに数えられる。clientがこの形のkeyでworkerを直接呼ぶと（routerを通らない）simulatedに数えられる。予約の時点で再生を記録するF01の変更を求めている（下の「統合時に必要な変更」）。
- release記録の判定は時刻に依る（記録の`recorded_at`、操作の`routed`の時刻、予測の`event_at`。同じ時計）。時計が戻ると、数秒の間の予測が前の記録に結ばれ得る。
- batch推論（S03）のjobと予測は、表示と相関の対象外（batchの予測IDは`unavailable`と答える）。L01の実験loopとH04の開発loopは、W01のjobとW03の予算（Claude費用）を通してだけ表示し、loopごとの状態は出さない。H05のtraceは読まない。
- 識別子の形をした自由記述（例：clientが選ぶexposureの理由code）は、そのまま表示される。
- `native`では、同じUIDのprocessは台帳とfileを書き換えられる。dashboardは書換えを検出しない（hash chainの検査は`factory db verify`）。候補・評価報告・DriftReport・snapshotはdigestを照合し、合わなければ`unavailable`にする。
- 表示の数値は、合成fixtureでの機構の検査の結果で、性能や運用の効果の証拠ではない。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_dashboard.py`（8件）。

共有の世界（anomalyの承認template〔G03〕の複製を、xdistのworker間でFileLockにより1回だけ作り、dashboardは読むだけ）：F01の再生（24件、仮想時計、dev行に結び付け、ラベルの前にF02の`uncertainty`依頼、data ownerのtokenで記録した被覆の決定、feedback snapshot）、Blue（候補a）の記録とroute、S09のオンラインA/B（permit付きで処置b）、routerを通した予測（両方の腕が答えるまで）、露出（表示・非表示）とoutcome、停止、その後に推論エラー2件とtimeout 1件、liveのラベル1件、S02のexport（失敗の前）、L02のliveのlabel check、O02のDriftReport（liveのconcept drift、simulated）、W03のcharge（0.37＋0.25 USD）、待ちが5・12・30・47秒のjob 4件（最後はtimeout）。レビュー指摘の後に足したもの：F01の`ReplayDriver`で答えが500になる再生の試行（結び付けなし）、最初の試行が失敗し同じkeyの再送が答えたkey、実験の後に処置の候補をBlue-Greenでdeployし直したrelease記録（別のpermit）とその後の予測2件。小さい検査は、repositoryの契約だけを持つ空のproject（`feedback.testkit.bare_project`）にS02の`PredictionStore`で記録する。

| scenario | test | 確かめること |
|---|---|---|
| O01-S1 | `test_records_correlate_from_a_prediction_to_its_lineage` | 対照の腕の予測（releaseは`release_record`で記録の世代）。F01の再生keyの形をしたkeyでrouterを通ったliveの失敗はlive（`routed`、`route_record` present）。routerの`X-Factory-Release`のrelease、S04の`history`のpermit・評価報告、台帳のeventのseqとhash、R02の`load_candidate`のmodel・run（job・trial・MLflowのrunと版）・data・split manifest、割付（routerの`X-Factory-AB-Arm`と一致、fallbackなし、露出は表示、outcome 1件、停止は`stopped`）、routerの応答200、ラベル未到着・cohortは未成熟、L02の`labels_incident`が窓で結び付く。処置の腕：露出は非表示（理由code）、releaseは`experiment_arm`で、割付のpermitとdigestが`ab_online_runs`と一致、isolationは`native_logical`、後のdeployのpermitではない。deployの後の予測：そのdeployの記録・permit・世代と`deploy`操作。liveのラベル：版1・original・api。再生の予測：simulated（`replayed_input`）、dev行・`replay-driver`、F02の`item_id_of`の項目（`uncertainty`）、ラベルはreplay、cohortは成熟、snapshotは作ったdigest、releaseは`unavailable`（過去の仮想時刻には記録が無い。後のliveの記録は結ばない）。失敗した再生の試行：simulated（`replay_key`）、結び付けなし。失敗の予測：status `error`、routerの5xx、未export。再送したkey：試行1はrouterの500だけ・`error`・試行2に置き換えられた、試行2は200だけ・予約の状態`ok`。未知のIDは終了コード1。HTMLとJSONにsubject idが出ない |
| O01-S2 | `test_unknown_and_missing_are_never_zero_or_healthy` | migration 0001〜0003だけの台帳：serving・ラベル・品質・A/B・レビューは`unavailable`（出所は`present=false`のtable）、jobは`not_measured`。現行の台帳：期日の来たcohort（fraud、7日）はラベル・被覆とも`not_arrived`、新しいcohortは`immature`、品質は`insufficient`（決定あり）と`immature`、失敗だけのreleaseのlatencyは`not_measured`（エラーは1/1で測る）、driftなし・job・レビュー・loop・未exportは`not_measured`、不明の費用は`unknown`（推定、下限の注記）、未開始の計画の件数は`not_measured`、3時間待っている2件のjobは待ち2件・最古の待ち3時間以上・queue待ちは測定（下限の注記）。どれもJSONの値が`null`、CSVの値が空、画面のセルは状態名で数字を含まない。「healthy」「正常」は出ない。未来の`--as-of`と不正なprofileは64、project外は3 |
| O01-S3 | `test_every_value_links_to_its_source` | 予測・ラベル・レビュー・A/B・loop・driftの記録がある世界を読んでも、fileのSHA-256とmtimeが変わらない（F01・F02の読取り関数はcopyの上）。すべての値（JSON・CSV・HTML）に出所があり、出所のidはすべて一覧にあり、一覧のすべてが使われている。各出所をprojectで解決する：台帳の行（table、実在の列での条件、seqの範囲の両端、行数）、eventのseqとhash、fileとdocumentのSHA-256、`present=false`は無いこと。driftの値はliveとsimulatedの報告のdigest、isolationは記録の評価報告、route世代はその記録のevent、Claude費用は`charges`（0.62、n=2、推定）、queue待ちは`jobs`と`events`（p50=12、p95=47、n=4）、loopは`events`のentity id |
| O01-S4 | `test_errors_quality_native_and_simulated_are_distinguished` | liveの5xx＝5（注入した2＋timeoutの504＋再送したkeyの最初の試行＋再生keyの形のkeyの失敗）、504＝1、推論エラー4・timeout 1、liveの試行＝送った数（routerの記録の無い試行0）、simulatedの試行＝25（失敗した再生1件を含み、エラー1）、予約はliveとsimulatedに分かれ件数はkeyの数。過去の`--as-of`ではその後に作られたレビュー項目を数えない（負の待ち時間なし）。品質系の節に運用の指標が無く、逆も同じ。liveのlatencyはliveの応答だけのnearest-rank、simulatedのp50・p95は再生の24件のnearest-rank。simulatedの品質＝sklearnの`average_precision_score`（再生のラベルと出力から、test内で計算）、liveの品質は`immature`、conceptのdriftは品質系。画面の5xxは運用の節、帯に「論理分離」と`native_logical`、simulatedの値はすべてbadge付き |
| O01-S5 | `test_exports_hold_no_raw_inputs_and_html_is_self_contained` | 台帳に入れた要約対象の入力値・出力値・推薦のラベル（購入履歴）・A/Bのsubject（顧客ID）・client指定のidempotency key・自由記述（exposureの理由、kill switchの理由。SMS風の文と`<script>`）が、HTML・JSON・CSVのどれにも無い。exposureの理由は`text-sha256:`。HTMLにscript・link・img・form・base等が無く、CSPは`default-src 'none'`、属性の参照はpage内のanchorだけ、styleに`url(`・`@import`が無い、生成した注記の`<`は`&lt;`。CSVに式として読まれるcellが無い |
| レビュー回帰 | `test_review_unreadable_records_and_failed_sections_show_as_unavailable` | APIを通らない壊れた記録（JSONが辞書でないA/B計画、世代の無いrelease記録、JSONでない推論event）：計画は`plan unreadable`の`unavailable`、記録の世代・評価は`unavailable`（0にしない）、壊れた予測の相関は`unavailable`でbuildは終了コード0。節の読取りが失敗すると（注入）、その節に`section failed: RuntimeError`の`unavailable`が出て、HTMLは「表示する記録はない」と出さず、CSVも`unavailable`の1行 |
| レビュー回帰 | `test_review_snapshot_is_bounded_in_time_and_memory` | rollback journalの台帳で、開いてからcopyまでの間にwriterが排他lockを取っても、`take(timeout_s=0.5)`は2秒未満で`ledger_busy`を返す。liteの上限より大きい台帳はliteでは読まず（`ledger_too_large`、全値`unavailable`、profileの出所は「lite assumed」）、standardでは読む。`factory setup`と同じ`.factory/runtime/profile.json`（standard）があれば、`--profile`なしで読む |
| 再レビュー回帰 | `test_review_live_without_router_records_and_the_release_switch_in_force` | 10日前のliveのfraudの予測6件（routerの記録は3件だけ残る）と、routerの記録の無い失敗1件：品質はliveで測定（sklearnの`average_precision_score`と一致、n=6）、`mixed`なし、liveの試行7・エラー1・routerの記録の無い試行4、相関は`no_router_record`・route_recordはabsent。同じrelease IDの2回目のdeploy（切替の20秒後に記録）：切替の前の予測は1回目の記録のpermit、切替と記録の間の予測と記録の後の予測は2回目の記録のpermitとその操作 |
| 追加 | `test_snapshot_is_consistent_without_writing_or_blocking_the_ledger` | 一度も読まれていないprojectを読んでも、file（DBを含む、空でないWALは内容で）のSHA-256とmtimeが変わらない。書込みthreadが2件ずつ記録し続ける間の8回のbuildで、event数＝2×試行数＝2×（予約−処理中）。書込みの最大所要は1秒未満（記録の打切り2秒より十分短い）。読取り後も書込みは続いている |

### 実行記録（2026-11-17）

| 回 | 内容 | 結果 |
|---|---|---|
| 1 | S1（世界の構築） | error：最初のラベルより前の予測が2件だけで、レビューの前に予測が揃わない。ラベルの到着を20日遅らせた |
| 2 | S1 | error：anomalyのdev行は120件で、offsetが範囲外。offsetを直した |
| 3 | S1 | failed：エラー応答は予測IDを返さない。testではclientのkeyから台帳の予測IDを引き、traceはrouterの記録をkeyでもjoinするようにした |
| 4 | S1 | failed：anomalyのA/Bのsubjectは鍵付きinput digestで、traceに出していた。traceから外した。次に1 passed |
| 5 | 世界の見直し | 腕の割付は実行ごとに変わる（projectの鍵）。両方の腕が答えるまで送り、対照と処置を別に確かめる。処置の腕のreleaseはrelease記録が無いので`experiment_arm`のlinkを足した。品質を測れるよう再生を24件にした。1 passed |
| 6 | S2 | failed：同じ出所の2行のセルを区別できない。行に`id`を付けた（HTML・JSON・CSV）。次に1 passed |
| 7 | S3 | failed：探したが値に使わなかった出所が一覧に残る。使った出所だけを載せた。次に1 passed |
| 8 | S4 | 1 passed |
| 9 | S5 | failed：testの正規表現が`data-src=`に当たった。testを直して1 passed |
| 10 | 一貫性の検査 | failed：予約数は処理中の予約を含む（不変条件の誤り）。event数＝2×試行数＝2×（予約−処理中）に直した。3回 passed |
| 11 | 全6件、`-n 4` | exit 0、6 passed、16秒 |
| 12 | mutation 22件（下表） | 20件が失敗、M1・M5が通った（下記）。実行前後でsourceのSHA-256は同じ |
| 13 | 検査の強化の後、M1・M5・M5b・M23 | 4件とも失敗。M1はtreeのdigestの検査で失敗することを確かめた |
| 14 | 欠けた台帳・壊れた台帳の確認（scratchpadのprobe） | 台帳が無ければ作らず`ledger_missing`、SQLiteでないfileは`ledger_unreadable`。どちらも全値が`unavailable`。壊れた台帳が例外で落ちていたのを直した |
| 15 | 最初の報告：全6件、`-n 4`（負荷平均5前後） | exit 0、6 passed、pytest 16.9秒、wall 17秒。最長は共有の世界の構築（setup 15.6秒、1回だけ） |
| 16 | レビュー指摘の修正の後、S1（世界の拡張） | failed：deployしたworkerの推論eventのroute世代は常に0で、release IDと世代では記録を決められない（deployの後の予測が`unavailable`になった）。時刻（予測時刻までの記録、route切替の操作）と割付の腕で決めるようにした。次に1 passed（世界の構築は約35秒に伸びた） |
| 17 | レビュー指摘のprobe 1〜4（scratchpadの`o01rev/`） | 1：処置の腕の予測は後のdeployの記録・permitに結ばず`unavailable`、試行1は500だけ・試行2は200だけ、payloadは画面に出ない。2：`take(timeout_s=0.5)`は0.6秒で`ledger_busy`。3：壊れた計画は`plan unreadable`、止まったqueueは待ち3件・最古3時間・queue待ち測定。4：170 MiBの台帳はliteで`ledger_too_large`（standardでは読み、peak RSSは台帳の3.3倍増） |
| 18 | レビュー修正のmutation R1〜R10（下表） | 11件（R2はa・bの2件）とも対応する検査が失敗。実行前後でsourceのSHA-256は同じ |
| 19 | レビュー修正の後：全8件、`-n 4`（負荷平均16〜20、他のtaskの検査と並行） | exit 0、8 passed、pytest 53.8秒、wall 55秒。最長は共有の世界の構築（setup約36秒、1回だけ） |
| 20 | 再レビューのprobe 1b・5・6 | 1b：処置の腕は割付・permit、試行ごとのroute、切替の間の予測は後のdeployの記録、刈り込まれた失敗はlive（`no_router_record`）、routerを通った`rp-`の形のkeyはlive、liveの試行7・エラー3。5：routerの記録を残しても刈り込んでも、liveの品質は0.756で同じ。6：上限は約4.8万・14.5万・24.2万件 |
| 21 | 再レビュー修正のmutation A1・B1・C1・P1（下表） | 4件とも対応する検査が失敗。実行前後でsourceのSHA-256は同じ |
| 22 | 最終：全9件、`-n 4`（負荷平均14〜17、他のtaskの検査と並行） | exit 0、9 passed、pytest 74.5秒、wall 76秒。共有の世界の構築はsetup約25秒（1回だけ） |

M1（dashboardが台帳に書く）が通ったのは、書込みの検査が、同じtestで既に一度buildした後のprojectで行われ、2回目の書込みが無変化だったため。一度も読まれていないprojectで最初に読む前後を比べ、空でないWALも内容で比べるようにした。M5（latencyの中央値を補間）が通ったのは、その回の腕の件数が奇数で、補間した中央値がnearest-rankと一致したため。件数が偶数（24）のsimulatedの組と、待ちが4件のjobでpercentileを確かめるようにした。

### レビュー指摘の修正（2026-11-17）

| # | 指摘 | 修正 | 回帰検査 |
|---|---|---|---|
| 1 | 処置の腕・再生の予測が、後のrelease記録とpermitに結ばれる（記録が無いと後の記録へ、割付は記録が無いときだけ見る、最新の完了操作、割付の時刻を見ない） | 予測時刻に効いていたものだけ：処置の腕の割付（計画digestかeventの割付、開始〜停止・終了の間）→予測時刻までの記録（またはrouteを切り替えた操作の世代の記録）→対照の割付→`unavailable`。操作は記録の世代のもの | S1（実験の後のdeploy、deploy後の予測、再生の予測） |
| 2 | 失敗した再生の試行がliveのエラーに数えられる（結び付けはokの予測だけ）。予約の行がprovenanceで分かれない | 要求keyごとの1つの規則：再生の印（結び付け・F01の再生key・再生project・simulatedの計画）→simulated、routerを通った→live、どちらでもない→unknown（liveに数えない。再レビュー指摘Aで、印の無い要求はすべてliveに置き換えた）。予約もprovenanceで分ける。F01への変更を求める（統合時に必要な変更3） | S1（失敗した再生の試行）、S4（simulatedの試行25・エラー1、unknownなし、予約の件数） |
| 3 | routeのlinkが同じkeyのすべての試行の応答を混ぜ、予約の状態を前の試行に出す | okの応答は試行の予測ID、エラーの応答は応答より前に記録された最新の失敗した試行へ。予約の状態は最新の試行だけ | S1（再送したkey） |
| 4 | copyの間は2秒の上限が効かない（CPythonの`backup`はbusyを無期限に再試行） | 待ち時間を残り時間にし、進捗callbackで期限に中断して`ledger_busy` | `test_review_snapshot_is_bounded_in_time_and_memory` |
| 5 | 上限（2 GiB）がliteのmemory目標を守らない（buildは台帳の3倍以上を使う） | profileのRSS目標の25%÷係数4（測定3.3）。超えたら読まず理由を出す。DuckDBへの挿入を分割 | 同上 |
| 6 | 失敗した節が「表示する記録はない」に見える | その節に`unavailable`（`section failed: <型>`）を置き、CSVにも出す。壊れた計画は計画ごとに`unavailable` | `test_review_unreadable_records_and_failed_sections_show_as_unavailable` |
| 7 | 止まったjobのqueueが見えない | 待っているjobの件数・最古の待ち時間、待ち時間（下限）をqueue待ちに含める | S2 |
| 低 | 過去の`--as-of`で負のレビュー経過時間、後の項目を待ちに数える。route世代の欠けが0、評価・modelの欠けが文字列`None`。build中のValueErrorがすべて64、壊れた相関がbuildを止める | レビューを`as_of`で切る。欠けは`unavailable`。64は引数の拒否だけ（`AsOfInFuture`、profile）、相関は記録ごとに`unavailable` | S4（過去の`as_of`）、`test_review_unreadable_…`、S2（不正なprofile） |
| 低 | 非書込みの検査が、F01・F02の読取り関数を使うprojectで無い | 予測・ラベル・レビュー・A/B・loop・driftのある世界で、読む前後のfileを比べる | S3 |

### 再レビュー指摘の修正（2026-11-17）

| # | 指摘 | 修正 | 回帰検査 |
|---|---|---|---|
| A | routerの記録を要件にすると、刈り込み（24時間）の後のliveの予測が`unknown`へ移り、7日で成熟するfraudのliveの品質がliveとして出ない。境で切れたcohortは`mixed`で落ち、routerの記録の無いliveの失敗がliveのエラーから消える | 積極的な印だけでsimulatedにし、他はすべてlive。routerの記録の有無は注記（`attempts_without_router_record`、`route_record`）。`unknown`の出所をなくした | `test_review_live_without_router_records_and_the_release_switch_in_force` |
| B | clientが`rp-<case>-<20 hex>`の形のkeyを使うと、routerを通った自分の失敗がsimulatedに移る | 再生keyの形は、routerの記録が無いkeyに限る。routerの行も同じkeyの規則でprovenanceを決める | S4・S1（世界にこの形のkeyの失敗を足した） |
| C | 切替とその記録の間に、同じrelease IDの前の記録が「予測時刻までの記録」として選ばれる（再deploy、そのreleaseへのrollback） | 予測時刻までの最後の切替（操作の`routed`）が、その時点の最新の記録より後なら、その操作の世代の記録を選ぶ | 同上 |
| 他 | `--profile`が常にlite | 既定は`make setup`が記録したprofile、無ければliteと出力に書く。liteで上限を超えた台帳は、大きいprofileまで全値`unavailable`（刈り込まない）とADRに書いた | `test_review_snapshot_is_bounded_in_time_and_memory` |

### mutation（一時的に実装を壊して戻した）

| # | 壊した箇所 | 失敗した検査 |
|---|---|---|
| M1 | 読取り接続を`mode=rw`にし、tableを作る | 追加（非書込み） |
| M2 | 古い台帳に無いtableの試行数を0にする | S2 |
| M3 | 期日の来たラベル無しのcohortの被覆を0.0にする | S2 |
| M4 | 再生の予測をliveに数える | S4 |
| M5 | 推論latencyの中央値を補間にする | S4 |
| M5b | 推論latencyのp95を補間にする | S4 |
| M6 | HTML-escapeしない | S5 |
| M7 | 自由記述をdigestにしない | S5 |
| M8 | CSVの式のcellをそのまま書く | S5 |
| M9 | routerの記録を予測IDだけでjoinする | S1 |
| M10 | CSPを外す | S5 |
| M11 | 未開始の計画の件数を0にする | S2 |
| M12 | 不明のClaude費用を既知の和にする | S2 |
| M13 | liveの品質を全cohortで計算する | S4 |
| M14 | DriftReportの出所からdigestを外す | S3 |
| M15 | 処置の腕のreleaseを辿らない | S1 |
| M16 | 未到着のラベル数を0にする | S2 |
| M17 | release記録の出所に別のeventを書く | S3 |
| M18 | routerのエラーを品質の節に置く | S4 |
| M19 | SIMULATEDのbadgeを出さない | S4 |
| M20 | 未計測のセルに0を出す | S2 |
| M21 | incidentの窓が予測時刻を含まないとする | S1 |
| M22 | simulatedのDriftReportをliveにする | S3、S4 |
| M23 | queue待ちの中央値を補間にする | S3 |

再現script：scratchpadの`o01-impl/mutate.py`と`o01-impl/mutate2.py`（各mutationの後に元のbytesへ戻し、SHA-256を照合する）。M1〜M23はレビュー指摘の修正の前の版で実行した。

レビュー修正（古い振る舞いを戻した）：

| # | 戻した振る舞い | 失敗した検査 |
|---|---|---|
| R1 | 予測時刻を見ずに記録を選び、割付は記録が無いときだけ見る | S1 |
| R2a | 再生のkeyの印を使わず、routerを通らない要求をliveにする | S4 |
| R2b | 再生のkeyの印だけを外す | S4 |
| R3 | routerの応答をkeyのすべての試行から集め、予約の状態をどの試行にも出す | S1 |
| R4 | copyに期限をかけない | `test_review_snapshot_is_bounded_in_time_and_memory` |
| R5 | 上限をprofileから決めない（2 GiB） | 同上 |
| R6 | 失敗した節に何も置かない | `test_review_unreadable_records_and_failed_sections_show_as_unavailable` |
| R7 | 待っているjobをqueue待ちに含めない | S2 |
| R8 | `as_of`の後に作られたレビュー項目を数える | S4 |
| R9 | 世代の無いrelease記録を0にする | `test_review_unreadable_records_and_failed_sections_show_as_unavailable` |
| R10 | 読めない相関の記録でbuildを止める | 同上 |

再現script：scratchpadの`o01-impl/mutate3.py`。

再レビュー修正（古い振る舞いを戻した）：

| # | 戻した振る舞い | 失敗した検査 |
|---|---|---|
| A1 | routerの記録がある要求だけをliveにする | `test_review_live_without_router_records_and_the_release_switch_in_force` |
| B1 | routerを通った要求も再生keyの形でsimulatedにする | S4 |
| C1 | 同じreleaseの前の記録を、その後の切替より優先する | `test_review_live_without_router_records_and_the_release_switch_in_force` |
| P1 | `make setup`が記録したprofileを使わない | `test_review_snapshot_is_bounded_in_time_and_memory` |

再現script：scratchpadの`o01-impl/mutate4.py`。

### 最終の実行

- `FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_dashboard.py -n 4`：exit 0、9 passed、74.5秒（2026-11-17、再レビュー修正の後、手元、負荷平均14〜17で他のtaskの検査と並行）。
- `uv run --frozen ruff check`・`ruff format --check`（`obs/dashboard`の9 fileとtest）：問題なし。`uv run --frozen mypy src/mlops_factory/obs/dashboard tests/integration/test_dashboard.py`：10 fileで問題なし。
- mutation：M1〜M23とM5bの24件（レビュー修正の前の版）、R1〜R10の11件（レビュー修正の後の版）、A1・B1・C1・P1の4件（再レビュー修正の後の版）のすべてで、対応する検査が失敗した（M1・M5は検査の強化の後）。

## 統合時に必要な変更（主セッション）

1. `cli/main.py`：`from mlops_factory.obs.dashboard.cli import dashboard_app  # noqa: E402  (heavy imports are deferred inside)` と `app.add_typer(dashboard_app, name="dashboard")`。
2. `tasks/O01.yaml`の`verify_commands`はこのままでよい（`tests/integration/test_dashboard.py`の9件。`-n 4`で、負荷の高い手元で約75秒）。
3. F01（M4のtask。主セッションが当てて再検証する）：再生の要求を予約の時点で記録する。
   - 新しいmigration（番号は主セッションが割り当てる）に、追記専用の表`feedback_replay_requests(idempotency_key TEXT PRIMARY KEY, case_id TEXT NOT NULL, split TEXT NOT NULL CHECK (split IN ('train','dev')), row_id TEXT NOT NULL, split_manifest TEXT NOT NULL, driver TEXT NOT NULL, recorded_at TEXT NOT NULL)`を置く（0010と同じく、UPDATE・DELETE・既存keyへのINSERTをtriggerで拒否）。
   - `FeedbackLedger.mark_replay_request(key, *, case, split, row_id, split_manifest, driver, now)`を足し、`ReplayDriver._predict`で`self.predict(row.record, key)`の前に、別のtransactionで呼ぶ（同じkeyの2回目は同じ内容なら何もしない）。`serve_candidate`を使う他の再生（`labeling.testkit.seed`、`monitoring.scenarios.fraud`）も同じ関数を呼ぶ。
   - O01はこの表を再生の印として読む（その表にあるkeyのすべての試行をsimulatedにする）。keyの形（`rp-…`）は、表の無い古い台帳のための予備として残す。
