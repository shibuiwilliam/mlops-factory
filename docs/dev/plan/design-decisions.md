# 実装時に守る設計判断

> docs/dev/PLAN.md §2 から分割（2026-11-14）。タスクの状態の正本は`tasks/<ID>.yaml`、一覧は[status.md](status.md)。

## 2.1 ストレージと状態の所有者

| 保存対象 | 正本 | 書込み主体 | 回復・整合性 |
|---|---|---|---|
| コード・契約・task定義 | Gitとproject source snapshot | 開発者、範囲を許可したClaude | source digest、変更差分、保護版の照合 |
| 生データ・加工データ | ファイルmanifestとDVC | fetch/pipeline worker | checksum、固定snapshot、再取得条件 |
| ジョブ・予算・承認・route・イベント | `.factory/control.sqlite` | 単一control service | 短いtransaction、WAL、unique制約、outbox |
| 実験・metrics・モデルversion | MLflowの専用DBとartifact store | tracking adapter | 外部IDをFactory jobへ対応付け、照合で欠損回復 |
| 固定候補・評価・release束 | `.factory/objects/sha256/...` | freeze/evaluate/release操作 | 一時書込み→digest検査→原子的rename、上書き禁止 |
| 推論とラベルの分析用複製 | 確定したParquet partitions | event exporter | event IDで除重、export watermarkを保持 |
| 分析・EDA・drift・可視化 | JSON/HTML/PNG | report worker | 元データ参照と版を記録。レポートから状態を更新しない |

SQLiteは制御APIが書込みを集約する。workerは型付きAPIで報告し、MLflow DBを直接編集しない。MLflowが停止してもジョブ事実は制御台帳に保持し、記録完了まで候補を昇格させない。DuckDBは確定Parquetを読み、制御DBの代用品にしない。

DVCは取得・検査・変換・学習・dev予測のDAGを担当する。受入正解とrelease操作をDAGへ混ぜない。ケースごとに`pipelines/<case>/dvc.yaml`を用意し、CLIが対象DAGを選ぶ。mutableな作業出力は1件だけが更新する排他領域とし、実験終了時にDVC lockと成果物を固定候補へ写す。配備はこの作業出力を参照しない。キャッシュhitも新規学習と区別して記録する。

制御器は汎用workflow製品の再実装を目指さない。単一ホスト、学習同時実行1、宣言済みoperationだけを扱い、複数テナント・分散実行・任意DAGへの拡張はスコープ外とする。

## 2.2 インターフェース

CLIの公開入口は`uv run factory ...`とし、Makefileはその薄いwrapperにする。すべての変更操作は`request_id`、`idempotency_key`、構造化入力、schema versionを持つ。`subprocess`へ自由文字列のshellを渡さず、検証済みargvと制限した環境変数を渡す。

| 操作 | 入力 | 出力・失敗条件 |
|---|---|---|
| `inspect` | snapshot、許可されたEDA仕様 | report参照。受入ラベルの参照は拒否 |
| `submit_trial` | 契約digest、source digest、仮説、学習設定 | job ID、予約。予算超過・競合は起動前に拒否 |
| `get_job` / `cancel_job` | job ID、取消理由 | 状態、上限付きログ、成果物参照 |
| `freeze` | 成功run、候補manifest | candidate digest。未記録run、不完全出力は拒否 |
| `evaluate` | candidate、評価契約、baseline | 評価job ID。変更済み候補・予算超過は拒否 |
| `approve_release` | 評価証拠、candidate、対象、現行release、期限 | operator由来のpermit。agentの自己承認は拒否 |
| `deploy` / `rollback` | permit、release束、期待route世代 | release ID、route世代。競合なら再評価・再申請 |
| `submit_batch` | 入力manifest、candidate、推論設定 | batch job ID、最終output manifest |
| `append_feedback` | prediction、label、出典、観測時刻 | feedback ID。未知予測・不正な訂正は拒否 |
| `review` | queue item、reviewer、判断、理由 | 版付きdecision。保留・棄却も保存 |

HTTPは`/v1/predict/{case}`、`/v1/feedback`、`/v1/reviews`、`/v1/jobs`、`/v1/releases`、`/v1/experiments`を入口として設計する。管理操作は運用APIのみで受ける。ケース別payloadは以下の意味を保持し、共通化のために無理に一つのスカラーへ潰さない。

| ケース | 推論入力の意味 | 推論出力の意味 |
|---|---|---|
| anomaly | ID除外後の数値センサ値と設備種別 | anomaly score、閾値、review推奨 |
| fraud | 金額、顧客/端末の仮名ID、予測時点までの履歴参照 | fraud score、要確認フラグ、適用policy |
| forecast | 予測起点、horizon、起点までに利用可能な需要履歴 | target time、予測需要、モデル/特徴量版 |
| recommendation | 顧客の仮名ID、過去basket、候補catalog版、k | item IDとrank/score、fallback理由 |
| vision | サイズ・形式を制限した画像、入力参照 | class、score vector、前処理版 |
| nlp | 長さを制限した英語SMS | spam score、label、tokenizer/encoder版 |

同一の入力参照が指す内容もdigestで固定する。予測イベントにはraw payloadを複製しない。説明用のfeature値は列allowlistと上限を持たせる。

## 2.3 データの時間と分割

時刻はUTCへ正規化し、元のタイムゾーン・未提供という事実をmanifestに残す。`event_at`、`available_at`、`prediction_at`、`label_observed_at`、`recorded_at`を別の意味で扱う。既存公開データの実際の到着遅延は復元できないので、再生の仮定を明記する。仮想時計でラベル遅延やMac停止を再現し、OSの時計を変更しない。

| ケース | 分割と漏洩防止 | フィードバックの作り方 |
|---|---|---|
| anomaly | label比率を保つ固定train/dev/acceptance。train内の正常だけでfit。UID、Product ID、故障種別は特徴から除外 | 故障labelを再生時に遅延開示。humanは別のレビュー判断として記録 |
| fraud | 連続日を60/20/20の時間順に分ける。境界時点で利用できないlabelは履歴特徴へ入れない | 既知の合成truthを原則7日後に開示、未到着/訂正も注入 |
| forecast | 時間順のtrain/dev/acceptance、dev内rolling-origin。予測horizonを跨ぐtarget重複をpurge | 対象時間の需要が確定後にlabel化。ラベル到着仮定を固定 |
| recommendation | train cutoff以前のbasketでfitし、dev/acceptance期間の顧客ごとの最初の次basketを評価。invoiceを分割しない | 実購入は履歴再生。推奨によるclickは別の合成応答器。混同しない |
| vision | 公式trainをtrain/devへ固定分割、公式testはacceptance。完全重複を検査し例外を記録 | 公式labelの遅延開示と、画面上での人の確認を別出典として扱う |
| nlp | 正規化した同文・近重複群を同じ分割へ置く。語彙fitはtrainだけ | 元labelの遅延開示、humanの訂正、判断不能を区別 |

比率・cutoff・groupingの正確な値はD02がdev探索前に固定する。需要予測は等間隔の時間軸へalignし、欠落targetは評価不能としてcoverageへ計上する。未来の値で補間しない。推薦は全件を負例として扱わず、全train catalogに対するTop-Kとし、future-only itemはmissとcatalog外率の両方へ計上する。cold-start顧客も評価母集団に含め、既知顧客と別スライスを出す。

## 2.4 資源と評価の段階

取得は原snapshot全体を検証し、学習だけを事前定義したsubsetで軽量化する。下表は初期の学習規模であり、実測後にB02で確定する。最終受入集合を好都合な小標本へ差し替えない。`smoke`用fixtureと実データの性能評価は明確に分ける。

| ケース | lite | standard / extended |
|---|---|---|
| anomaly | train正常から最大2,000件 | 正常train全件 |
| fraud | 60日、最大30,000取引、顧客100・端末20 | 180日、最大200,000取引、顧客500・端末100 |
| forecast | train終端側の連続最大4,000時間、必要な過去文脈を追加 | 固定cutoffまでの全train |
| recommendation | train以前にhashで選ぶ最大500顧客、全品揃えを保持 | 全train顧客、疎行列を維持 |
| vision | classを保つ2,000件、CNN 1 epoch | 10,000件・3 epochs / 最大50,000件・5 epochs。転移headは最大10,000件。CNNと転移の比較は同じ最大10,000件subsetで行い、50,000件CNNは単独実験として報告（[ADR-0002](../adr/0002-plan-corrections.md)） |
| nlp | groupを保つ最大2,000件 | 全train、MiniLMはfrozen |

profileごとにデータsnapshotが異なる場合、同じholdout上の同条件比較とは報告しない。画像CNNと転移モデルの比較時は同じtrain subsetを使う。メモリ・所要時間に収まらなければ、timeoutと失敗を記録し、事前宣言した小profileの新実験を作る。

評価は、schema/性質 → smoke → dev比較 → 固定候補の受入 → 運用/SLO → 限定配備の順に進める。95% CIとcase別の最小改善幅/非劣性幅をG01でdevから確定する。手続き上の初期下限は分類の陽性50・陰性50、推薦の評価顧客100、forecastの有効な日block 30とするが、これを検出力十分の証明にはしない。不足なら`inconclusive`とする。多スライスの検査には事前に検査集合と多重性の扱いを定め、都合の良い結果だけ選ばない。

オンラインA/Bの統計設計はS06で別に行う。期間・最小標本・label成熟を満たすまで性能の勝者を出さない。安全停止、機構検査の成功、品質上の勝者決定は別の判定である。学習済み公開モデルの優位性は仮定せず、事前学習への公開benchmark混入の有無を確認できない場合も限界として記録する。
