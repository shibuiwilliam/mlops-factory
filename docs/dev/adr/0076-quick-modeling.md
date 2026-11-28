# ADR-0076: Quick modeling（M11）

- 関連：[ADR-0066](0066-separate-dev-and-user-materials.md)（開発用と利用用の分離）、[ADR-0069](0069-optuna-tuning.md)（Optuna・探索の値は楽観的）、[ADR-0070](0070-tabular-models-and-serving-backends.md)（表形式のブースターとnative保存）、[ADR-0074](0074-claude-code-first-and-console-i18n.md)（Claude Codeを主な入口にする。M10の前例）、[ADR-0075](0075-regression-verify-deadline.md)（回帰taskの期限）、[ADR-0033](0033-task-scoped-verification.md)（task単位の検証と全件回帰）
- 仕様：[18-quick-modeling](../../design/18-quick-modeling.md)。計画：[m11.md](../plan/m11.md)。task：[tasks/H14.yaml](../../../tasks/H14.yaml)

## 状態

採用（2026-11-28、依頼者の指示）。2026-11-28に、仕様の持ち主の決定（decisions.md と、そのあとのレビューへの決定 decisions2.md）を、設計18の本文へ反映した。決定の対応は設計18 §11.2 の表にある。この文書は結果を主張しない。実装の状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`である。

## 対象

- 表形式データ（CSV・TSV・Parquet）で、目的変数の予測可能性を素早く検証する機能（`factory quick run|list|show|report`）。
- 設計の仕様：[18-quick-modeling](../../design/18-quick-modeling.md)。
- 計画：M11（[m11.md](../plan/m11.md)）。H14（土台）、A01〜A07（機能）、K13（文書）、T11（全件回帰）。

## 背景

依頼（2026-11-28、依頼者の言葉）：

> Quick modelingという機能を追加せよ。Quick modelingではデータと目的変数、最小限のパラメータを指定することで、自動的に適切な手順でデータ分割、特徴量エンジニアリング、ベースラインモデル開発、ハイパーパラメータチューニング、評価、記録、レポートまで実行する機能とする。プロジェクト名等は{date-UUID}形式で自動で作られ、各実行は単独で記録されるものとする。目的は簡単にモデル開発を検証することである。

目的は、利用者が手元のデータで「このデータで目的変数をどこまで予測できそうか」を、手順を自分で組まずに、ベースラインとの比較つきで素早く知ることである。6ケースの仕組み（契約・受入評価・permit・配備）は、このための手順として重すぎる。一方で、6ケースの評価の仕組みを弱めることは、依頼の目的ではない。そこで、6ケースとは別の、dev の評価だけの砂場を作る。

その後のレビュー（独立レビュー）で、ブロッカーと大きな指摘が出た。test を1回だけに保つ仕組みがクラッシュをまたがなかったこと、分割が重複行を分けうること、再開の規則がなかったこと、label に依存する検査が train の外を見うること、などである。決定 14〜20 は、その修正である。

## 決定

1. **6ケースとは別の dev 評価の砂場とする。** 受入評価・holdout・permit・配備・Registry・候補の固定には接続しない。保護 path は読み取りの再利用だけにする。
2. **対象は表形式の二値分類・多クラス分類・回帰とする。** 時系列予測の専用機能、文章・画像の特徴量、深層学習、複数の目的変数、アンサンブル・スタッキング、特徴量選択の探索は、非目的とする。
3. **run id は `{YYYYMMDD}-{uuid4}` とし、実行ごとに独立した記録を作る。** 日付はローカルの実行日、uuid は標準表記（小文字）とする。run id は「project 名」に当たる。ディレクトリ（`.factory/quick/<run_id>/`・`.factory/reports/quick/<run_id>/`）・MLflow の実験（`quick/<run_id>`）・study・レポートは、実行ごとに別にする。台帳に project の実体は作らない。1つの実行を消しても、他に影響しない。
4. **台帳には監査イベントだけを残す。job の行は作らず、予算の予約は使わない。** `Ledger.record("quick_run", <run_id>, kind, actor, **detail)` で `started`・`step_done`・`finished`・`failed`・`stopped` を残す（detail は digest・件数・指標・理由コードだけ）。監査イベントは **at-least-once**（手順の checkpoint のあとに出し、再開で重複しうる。detail に `attempt`）。理由は次のとおり。
   - `profile:lite` の trial 数は6ケースと共有されている。quick が予約すると、6ケースの予算と混ざる。
   - `budgets.yaml` は保護された設定であり、quick の都合で変えられない。上限は quick が profile の値から自分で守る。
   - 未登録の job は、kill switch と reconcile が誤って扱う。
5. **test は1回だけ使う。探索の値は楽観的と表示する。verdict 語に合否を使わない。** verdict は `better`・`worse`・`no_detectable_difference`・`inconclusive` の4語とし、「合格」「不合格」「配備可」「因果」の語を使わない。test の使用は、次の順序で宣言する（決定 14）。
6. **新しい依存を足さない。** `pyproject.toml` と `uv.lock` は共有ファイルであり、この機能の都合で変えない。既存の基本依存（pandas・pyarrow・scikit-learn・skops・optuna・evidently・matplotlib）と、既存の dependency group（`tabular`：xgboost・lightgbm、`reports`：matplotlib）だけを使う。`threadpoolctl` は scikit-learn の推移的な依存で、pyproject には宣言しない。import は guard つきとし、使えないときは環境変数で代替する（設計18 §11.2 の 54）。
7. **排他リース・kill switch・上限を守る。**
   - 排他リース（`runtime.exclusive.hold(paths, "training", detail="quick:<run_id>")`）は、run のディレクトリを作る前に取り、`intake` から `report` までの実行の全体で保持する。`--resume` も同じ。取れなければ終了73で、ディレクトリは作らない。
   - kill switch（`orchestration.ledger.read_kill_switch(root)`）は、排他リースを取る前に読む。立っていれば、ディレクトリは作らず、終了75、状態 `stopped`、監査イベント `stopped` を1つ残す。読めなければ（`sqlite3.Error`）終了1（`kill_switch_unknown`）、監査 `failed` を best-effort で残す。実行中は、各手順の前と各 trial の前後で読む。立っていれば停止（状態 `stopped`、終了75）し、ディレクトリは残って `--resume` で再開できる。
   - 上限は profile の値と `--minutes`（実行全体）、`max_trial_minutes`（1 trial。soft）、`cpu_threads`（スレッド）、ファイル・行・列・メモリ・保存の上限とする。trial の数は profile では変えず、`--trials` は 1〜200 の固定の範囲とする（profile の `max_trials_per_request` は quick に適用しない）。
8. **出力は集計だけにする。Claude Code の権限は人が設定する。** stdout・stderr・ログ・MLflow・台帳・レポート・summary に、データの値を出さない。レポートに出すのは集計（件数・比率・指標・列名（安全な形のもの）・理由コード）だけとする。目的変数のクラスのラベルは、クラスが20以下、各ラベルが40文字以下、かつ `^[A-Za-z0-9_.\- ]+$` に一致するときだけ件数とともに出す（canary の試験は、特徴量の値・カテゴリ名・列の値・ID の値に置く）。Claude Code が `factory quick …` を実行するための許可は、人が `.claude/settings.json` または `settings.local.json` で設定する。この機能は許可を自動で付けない。`.factory/quick/**` は file tool から読めない（`.factory/**` の規則）が、hook の許可により `manifest.json` は読める。quick の `manifest.json` には、run id・手順の状態・digest・件数・理由コードだけを入れる。列名もデータの値も入れない。
9. **新しいマイルストーン M11 を置く。** M10のH12の前例に従い、H14で土台（taskの`milestone`に M11 を許す。M11 の plan と、plan と task の一致の検査。v1 ガードの更新。ADR-0076 と設計18）を作る。契約v1の中身は変えない。機能は A01〜A07、文書は K13、回帰は T11 とする。
10. **終了コードの方針。** 入力の内容による拒否（`path_refused`・`header_missing`・`too_few_rows`・`encoding_unreadable`・`split_too_small`・`class_too_small`・`group_split_unbalanced`・`split_invariant_violated`・`too_many_classes`・`single_class`・`too_large_for_profile`・`storage_cap_reached`・`no_model`・`test_already_used`・`run_corrupt`・`code_changed`・`not_resumable`・`kill_switch_unknown`・`internal_error`）は**終了1**（`reason` つき）。使い方の誤り（必須の欠落・選択肢外・範囲外・`column_not_found`・`metric_not_allowed`・`time_group_conflict`・`resume_with_args`・`run_not_found`）は**終了64**。資源の競合（排他）は**終了73**。kill switch は**終了75**。確認の順序（引数の形 → パス → ヘッダ → kill switch → 排他 → dir）は設計18 §3.7 のとおり。既存のコマンド名と終了コードは変えない。
11. **`--time-column` と `--group-column` の同時指定は拒否する**（終了64、`time_group_conflict`）。方針の優先順位（時間 > グループ > 層化（分類）> 無作為（回帰））は、同時指定しないことで守る。
12. **特徴量の重要度は探索の段階のモデルで、元の列ごとに測る。** train だけで fit した最良の設定のモデルを valid で測る（permutation importance、n_repeats = 5、seed 固定）。最終モデル（train+valid で再学習したもの）では計算しない（valid を見ていないモデルで測るため）。レポートには「探索の段階のモデル（train だけ）の重要度」と明記する。
13. **trial の割当は、利用できる族の数で等分し、合計をちょうど `--trials` にする。** 割当の優先順は `hgb`・線形・`lightgbm`・`xgboost`（同点の優先順は別：線形・hgb・lightgbm・xgboost）。`trials` が族の数より少ないときは、先頭の族だけを探索し、残りは警告 `family_skipped_budget` を残す。ベースラインは常に評価する。ブースターが使えないときは、その族を数えない（警告 `booster_unavailable`）。
14. **test は1回だけ使う（宣言と保存の順序）。** 最終評価は、(1) 最良の設定とベースラインを train+valid で再学習し、(2) モデルを原子的に保存して digest を記録し、(3) test の使用を宣言し（manifest の `test_claim = {model_digests, at}` を fsync して書く。test の X・y に触れる前）、(4) test の予測を計算して予測値だけを原子的に保存し、(5) 保存した予測から指標と区間を計算し、(6) 結果を書く。再開は宣言の状態で分岐する。宣言が無ければ (3) から。宣言があり予測が保存済みなら予測を再利用する（再評価しない）。宣言があり予測が無いときは、宣言のモデル digest と保存済みのモデルが一致するときだけ、同じモデルの予測の再計算を許す。一致しなければ `test_already_used`（終了1、再開不能）。`test_evaluations` は「異なるモデル digest の組での評価の回数」で、常に 1 である。
15. **分割は quick 専用とする（`data.split` は使わない）。** 理由：`data.split` の `SPLITS` の名前は `train`・`dev`・`acceptance` で、日単位の切りと層ごとの丸めが、この仕様の分割（行の比、正確な件数、グループの丸ごと割り当て）と合わない。キーは特徴量の内容のハッシュ（seed を込め、目的変数を含めない）で、同じ内容の行は同じ分割に入る（重複行が分割をまたがない）。分類は層ごとの正確な件数、時間順は行の比、グループは丸ごと、回帰と時間なしは全体の 70・15・15。ずれたら拒否する（`group_split_unbalanced`・`split_invariant_violated`）。
16. **再開と状態の規則。** `request.json` と `manifest.json` は run のディレクトリを作った直後に原子的に書く。状態は `running`・`succeeded`・`failed`・`stopped`。`stopped` と、排他リースが取れる `running`（`crashed` とみなす）は再開する。`succeeded` は保存した結果をそのまま返す（終了0）。`failed` は再開させず、新しい実行を始める（`not_resumable`）。`quick_format`（整数の版。この版は1）または主要なライブラリの版（numpy・pandas・scikit-learn・optuna）が変わったら `code_changed`（終了1）。手順の `result_digest` が食い違えば `run_corrupt`（終了1）。再開は元のデータのパスを使わず、保存した `data/frame.parquet` を使う。RUNNING のまま残った Optuna の trial は FAIL にして、完了済みの数を数え直す。
17. **手順は10とする。`screen` を `features` の前に置き、label に依存する検査はここで train だけで行う。** `intake → profile → split → screen → features → baseline → tune → final → record → report`。`profile` は label 非依存（型・欠損・分布・task の判定だけ）。`screen` は `target_reproduction`（train の列ごとの検査）と `leak_suspect`（train の中の2つの部分で測る）を行う。test と valid の目的変数は、`screen` では見ない。
18. **MLflow のタグは `quick=1` だけとし、資源は型で渡す。** `factory.`・`mlflow.` で始まるタグは `TrialRecord` が拒否するので使わない。record は checkpoint に保存した値（wall 秒・RSS）だけを読み、凍結した run を書き換えない（`TrackingConflict` を避ける）。peak RSS は process の最大値（`peak_rss_mib_process`）で、手順ごとの値ではない。未定義の指標は記録しない。artifact は `store.client`（`MlflowClient`）で書く。
19. **再利用は読み取りの関数に限る。** `target_reproduction` の検査は `data.validate.detect_target_reproduction` を使わない（遅く、仕様より狭いため。quick の検査は、目的変数と同一・単調・完全に決める列を、train の上で検査する）。`evaluation.bootstrap`・`evaluation.metrics`・`tabular/params.py`・`tuning/study.py` の純粋な関数は、読み取りで再利用する。

## 変えないもの

- 評価基準・承認 policy・予算上限・契約v1・M5 の証拠。
- CLI の既存の契約（既存のコマンド名・終了コード）。`factory quick` は新しい命令であり、既存の命令の名前と終了コードを変えない。
- 保護 path（`tasks/`・`contracts/`・`.claude/`・`src/mlops_factory/{evaluation,policy,harness,control}/`・`assets/audit-exceptions.yaml`）。quick はこれらを編集しない。読み取りの再利用だけにする。
- 6ケースの受入評価と配備。この機能は、それらを実行せず、接続もしない。

## 結果と限界

- **この ADR は結果を主張しない。** 機能の実装・試験・実行の結果は、`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`が正本である。
- Claude Code の file tool が、利用者の CSV を直接読むことを技術的に止められていない。生の行が会話に入るおそれがある。手順書は「データの行を会話に出さない」と書き、人の運用で守る。
- 実データでの有効性は示さない。
- 結果は1つの標本からの推定であり、分割の偶然に左右される。`n < 200` では、test が 30 行未満になりうるため、verdict は `inconclusive` になりうる。反復の hold-out は将来の検討とし、この版は行わない。
- 多クラスにはブースターを使わない（boosters の objective は binary と regression だけ）。
- 時系列の特性（季節・自己相関の特徴量）は作らない。
- **区間の方法は分割に合わせる**（決定 40 相当。設計18 §6.2）：グループ分割は cluster、時間順は block、その他は paired の bootstrap。方法の名前はレポートに書く。
- **決定性の主張は狭める**（設計18 §11.1）：同じデータ・引数・ライブラリの版・スレッド数で、`--minutes` に切られなければ、分割は同一で、指標は浮動小数の誤差の範囲で同じ。時間で切られたときは `time_cut: true` を記録し、再現を主張しない。
- **引数の列名の予約語**：`--target`・`--exclude` などの列名に `start`・`done`・`verify`・`release`・`sweep` が含まれると、subagent・loop の hook が拒否する（対話の Claude Code では起きない）。手順書に書く。
- **調整済みと未調整の比較**：探索で選んだ調整済みのモデルは、調整しない `linear` ベースラインと比べる。比較の差は調整の差を含む。
- Claude Code の許可は人が設定する。この機能は許可を自動で付けない。
- 仕様の矛盾・未定義の点は、仕様の持ち主の決定で本文へ反映した（設計18 §11.2 の表）。レビューで残った5点（`metric_not_allowed` の検査、leak probe、理由コードの名前、threadpoolctl、`storage_cap_gib`）は、決定 52〜57 で追認した。

## 検証

この ADR と設計18の作成時に、次を確かめた（読んで確かめたもの。実行の試験ではない）。

- 仕様が名指す関数・定数が、コードに実在すること：`control/ledger.py` の `Ledger.record(entity, entity_id, kind, actor, **detail)`、`runtime/exclusive.py` の `hold(paths, kind, *, detail)`、`orchestration/ledger.py` の `read_kill_switch(root)`、`data/split.py` の `stratified`・`grouped`・`time_ordered_by_unit`（quick は使わない。決定 15）、`data/validate.py` の `detect_target_reproduction`（quick は使わない。決定 19）、`evaluation/metrics.py` の `average_precision`・`macro_f1`・`mae`・`rmse`・`accuracy`、`tuning/study.py` の `derive_sampler_seed`・`startup_trials`、`tabular/io.py` の `save_model`、`profiles.py` の `rss_target_gib`・`cpu_threads`・`max_trial_minutes`・`max_request_minutes`。`paths.py` の `control.sqlite`・`operator`・`data/raw`・`reports`。
- 仕様の `roc_auc`・`log_loss`・`f1`・`r2` は `evaluation/metrics.py` に関数が無い（決定 14 により `sklearn.metrics` を使う）。
- 読取りの制限の現状：`.claude/settings.json` の読取りの deny は `.factory/operator/**` だけ。`hooks.py` の読取りの許可リストは `**/manifest.json` を含む。
- `pyproject.toml` の dependency group：`reports`（matplotlib）と `tabular`（xgboost・lightgbm）は、既定の group に含まれる。
- `.claude/settings.json` の `permissions.allow` に、`factory quick run・list・show・report` の Bash の許可が4件ある。
- `profiles.py` の `Profile.storage_cap_gib`（lite 3・standard 10・extended 20）が既存の項目であること（決定 5）。

## 人の決定が要るもの

- `.claude/settings.json` の許可：依頼者は2026-11-28に、`permissions.allow` へ次の4件を追加している（事実。この計画は `.claude/settings.json` を編集していない）：`Bash(uv run factory quick run:*)`・`Bash(uv run factory quick list:*)`・`Bash(uv run factory quick show:*)`・`Bash(uv run factory quick report:*)`。
- data の読取りの deny の追加（任意）：利用者の CSV の読取りを止めるかどうか。技術的には止められていない（§結果と限界）。
- M11 の commit（作業ツリーは未コミット）。

## 実装中に確認した決定（A04〜A07。2026-11-28）

- **verdict は区間だけで決める。** A04 の最初の実装は、区間に加えてラベルの置換検定を `better`・`worse` の条件にしていた（設計・ADR のどこにも無い）。独立したレビューで、置換の帰無分布が予測の分散に依存し、rmse・mae・log_loss・r2 で `worse`・`better` が出なくなることを再現したため、取り除いた。小標本での偽の `better` は、仕様の限界として設計18 §6.4 に書く（Average Precision は n_test = 450 でも約13%、多クラスの `macro_f1` は dummy に対して信号が無くても `better`）。
- **final の順序を入れ替えた。** train と valid だけで決まる特徴量の重要度と、test の値を読まない検査は、test の使用の宣言の前に行う。宣言の後に失敗して test を使い切ることを避ける。宣言したモデルの読み戻しは、manifest の宣言の digest と照合する。
- **`--minutes` は探索の上限である。** 最終の評価・記録・レポートには予算が無く、再開ごとに時計を数え直す（設計18 §10）。
- **`--data` は絶対 path にして保存する**（symlink は解決しない。intake が拒否する）。取り込み前に中断した実行を別の directory から再開できるようにする。
- **MLflow のタグ**：自分では `factory.`・`mlflow.` のタグを付けないが、冪等のためにトラッキングのアダプタが書く `factory.trial_key`・`factory.baseline`・`factory.dataset.*` は残る。
- **回帰の目的変数が定数なら `single_class`（理由 `constant_target`）で拒否する。**
- 上の限界の数値（約11%・約13%・30/30・約89秒）は、エージェントが実行して測った値で、証拠ファイルには残していない。再現が要るときは、A07 の `test_a07_quick_evaluation.py` の seed と n から測り直す。
