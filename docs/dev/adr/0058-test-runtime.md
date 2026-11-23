# ADR-0058: テストの実行時間の測定と短縮（M4のH07）

- 状態：採用（2026-11-18、H07。主セッションが実施。2026-11-18に主セッションがH07のverify（終了0）とdoneを行った。証拠は[tasks/evidence/H07.json](../../../tasks/evidence/H07.json)）
- 実装：
  - `tests/integration/test_explain_cases.py`（複数ケースを順に回す3つのテストをケースごとにparametrize）
  - `tests/conftest.py`（xdistのworkerごとのスレッド制限、`-m`なしの実Claude・実networkのテストのskip）
- 検査：`tests/integration/test_explain_cases.py`（parametrizeした受入テスト）、`tests/unit/test_worker_threads.py`、`tests/unit/test_explicit_only_markers.py`
- 関連：ADR-0033（検証の範囲）、ADR-0048（M4の計画、テストの実行時間の規則）、ADR-0007の追記（実Claudeの意図しない呼出し）、ADR-0006の追記（H02-R2）

## 背景

- 全件の時間は、T03（M3の終わり）の194秒、E04の後の301秒と伸びた。利用者の指示は「テストは実行時間が長くなりすぎないように、必要に応じてリファクタリングや分散実行等を取り入れること」である。
- M4ではtaskが増え、全件は1,100件を超えた。

## 測定（この機械：Apple M5 Max、18コア、128 GiB。`FACTORY_NO_NETWORK=1 uv run pytest -q -n 8 tests --durations`）

| 時点 | 件数 | pytestの時間 | 最長のテスト |
|---|---|---|---|
| 変更前（2026-11-17） | 1,100 passed | 460.0秒 | 103.2秒 `test_harness_observe.py::test_recorded_failures_have_regressions` |
| 変更後（2026-11-18） | 1,109 passed | 412.9秒 | 67.2秒（同じテスト） |

- 変更前の実行は`-m`を付けなかったため、実Claudeのテスト2件（約34秒分のworker時間）を含む（下記「事故」）。変更後は`-m "not network and not real_claude"`（T04と同じ）。件数の差は、この2件と、M4の間に足した回帰テスト（H02-R2・H07）による。
- 短縮は約10%（460→413秒）に留まった。総CPU時間の大半は、学習・説明・loopの実処理である。

## 決定

1. **複数ケースを1つのテストで順に回す重いテストを、ケースごとに分ける**（E02のtest file）。
   - `test_faithfulness_holds_for_every_case` → 5ケースのparametrize（最長52.9秒 → 1ケース最長27.8秒）
   - `test_fraud_and_forecast_units_respect_the_request_rules` → fraud・forecast（58.6秒 → 最長32.7秒）
   - `test_vision_patches_and_nlp_words_are_faithful` → vision・nlp（44.0秒 → 最長30.2秒）
   - 各節の本体は補助関数へ移しただけで、assertは変えていない。関数の間で変数を受け渡していないことをASTで確かめた。受入シナリオのnode id（関数単位）は、全ケースのparametrizeを選ぶ。
2. **xdistのworkerごとに、numpy・scikit-learn・torchのスレッドをコア数の等分にする**（`tests/conftest.py`）。
   - 8 workerがそれぞれ全コアのスレッドを使い、18コアを大きく超えて奪い合っていた。子processを起動するテスト（`test_recorded_failures_have_regressions`）は、単独では5〜8秒、全件の中では103秒だった。
   - `PYTEST_XDIST_WORKER_COUNT`があるとき、`OMP_NUM_THREADS`ほか5つを`max(1, コア数 // worker数)`にする（`setdefault`、利用者の指定は保つ）。xdistなしでは何もしない。
3. **`-m`なしの`pytest tests`で、実Claude・実networkのテストを走らせない**（`tests/conftest.py`、ADR-0007の追記）。測定のために全件を直接実行したとき、実Claudeが呼ばれたため。

## 事故（測定の途中で見つかったもの）

- **実Claudeの意図しない呼出し**：主セッションが`-m`を付けずに全件を2回実行し、実Claudeのテスト2件が実際のCLIを呼んだ（見積もり計約0.75 USD、承認なし）。ADR-0007の追記に詳細と対策を記録した。
- **psutilの`SystemError`（H02-R2）**：変更後の最初の全件で、S08のテストのprocess走査が`proc_cmdline`の`SystemError`で失敗した。L03のverifyで見つかったものと同じ原因である。packageの読込み時に`psutil.Process.environ`・`cmdline`のこの例外を`AccessDenied`にした（ADR-0006の追記、H05の`RECORDED`のH02-R2）。学習工程のimport集合が変わるので、4ケースの「値に影響しないmodule」の一覧に加えた（fraud・visionはtest file、forecast・nlpはケースpackage。forecast・nlpは再学習した）。

## 代替案

- **worker数を増やす（`-n 12`など）**：スレッドの奪い合いが増える。まず奪い合いを減らした。
- **重いテストのfixtureやデータをさらに小さくする**：検査の強さが落ちる。今回は行わない。
- **長いテストを`slow` markerで外す**：全件回帰から外れる検査ができる。行わない。

## 限界

- 短縮は約10%で、全件は約7分（`-n 8`）である。残る長いテストは、L01の実験loop（30〜50秒が数件）、説明の検査（30〜40秒）、`test_stack_spike.py::test_empty_venv_rebuilds_from_lock_only`（48秒）など、実際に学習・説明・環境構築をするものである。
- 時間は機械の負荷で大きく変わる（同じテストで単独5秒、全件の中で67〜103秒）。数値はこの機械の1回ずつの測定である。
- スレッド数の制限は、数値の結果を変えない設定である。変更後の全件1,109件が通ったことを根拠にしている。全ての数値の一致を個別に確かめてはいない。

## 検証

- `FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 8 tests/integration/test_explain_cases.py`：14 passed（分割前8件）。
- `tests/unit/test_worker_threads.py`、`tests/unit/test_explicit_only_markers.py`：pass。skipを無効にすると後者は失敗する。
- 変更後の全件：1,109 passed、412.9秒（上表）。

## ADR-0033への追記

M4の回帰（T04）の前に、全件の時間を測り、長いテストを分けた（このADR）。以後、マイルストーンの回帰taskの前に`--durations`で上位を記録する。
