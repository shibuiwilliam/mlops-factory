<!-- 2026-11-22 利用者向け文書のための実機確認の記録（M7）。ネットワークなし・fixture projectでの実行。実データの `pipeline run` と acceptance は未実施。 -->
# RUNLOG: MLOps Factory 利用者向け手順の実機検証 (2026-11-22)

検証者: 実行のみ(文書は書かない)。マシン: Apple M5 Max / 128 GiB / macOS 27.0.1。load average 約22 > CPU 18 の共有・高負荷状態なので、時間は上限値。
印: ◎=実行して動いた / ×=実行して失敗 / △=未実行(理由付き)。
生ログ: 作業用の一時領域に置いた（このリポジトリには含まれない）。以下は要点の転記。

## 0. 検証の方法と制約(重要)

- リポジトリ本体の `.factory`(実データ821 MBを持つ開発者の台帳)は**変更していない**。`make doctor/check/smoke` と `fixtures check` だけをリポジトリで実行した(smoke は一時ディレクトリ、check は読取り+cache)。
- 以降の C は、scratch の fixture project で実行した: `usage/base/proj`(anomaly)と `usage/base3/proj`(fraud+booster)。作り方は開発用の `mlops_factory.testing.<case>.make_project(base)`(= `tests/` が使う builder)。呼出しは `.venv/bin/python -c ...`、実行は `FACTORY_PROJECT_ROOT=<scratch> .venv/bin/factory ...`(`uv run` は使っていない)。
- **利用者はこの builder を使えない。** 利用者の経路は `make fetch` → `pipeline run` で、ネットワークが要るため**検証できない**(△)。この環境で `.factory/data/raw/ai4i2020` を scratch へコピーしようとしたが deny rule で拒否された(`.factory` の読取りは hook が禁止)。よって「実データでの `pipeline run`」は未検証。fixture は合成データで、dev の陽性が11件しかなく(契約の最小 positives 50 未満)、指標の信頼区間は意味を持たない。
- 拒否・不可: `make verify`(hook が拒否。開発者向けなので正しい)、acceptance(禁止指示)、`make setup/fetch`(ネットワーク)、`console-check`/`console-e2e`(console/dist をリポジトリ内で作り直す恐れがあるため △)、実 Claude を使う `experiment run --proposer claude`。
- 全 command に `FACTORY_NO_NETWORK=1`。作った process は全部止めた(末尾の pgrep)。

## A. はじめて使う

| # | command(cwd=repo) | 結果 | 時間 | 要点 |
|---|---|---|---|---|
| A1 | `make doctor PROFILE=lite` | ◎ exit 0 | 3.6 s | `[ok] temporal 1.6.1 / node v22.14.0 / npm 11.4.2 / libomp あり`。`[WARN] host_load load average 22.1 > CPU 18`。`[info] m7_ports ... 現在使用中: temporal_grpc:7233, temporal_ui:8233`(Docker が占有。Factory は 17233/17234 を使う) |
| A2 | `make check` | ◎ exit 0 | **164 s**(README は「おおむね数十秒」) | `ruff-format 0.1s / ruff-lint 0.0s / mypy 2.4s / schema-drift 0.8s / pytest-fast 159.9s`。docs 検査の行は出ない(`factory check --help` は docs を含むと書く)。 |
| A3 | `make setup PROFILE=lite` | △ not run: needs network | | |
| A4 | `make fetch CASE=anomaly` | △ not run: needs network | | |
| A5 | `factory doctor --profile lite` | ◎ exit 0 | 5 s | `make doctor` と同じ報告。 |
| A6 | `factory fixtures check` | ◎ exit 0 | <1 s | `15 fixtures match the seed` |

README の「クイックスタート」の確認状況:
1. doctor ◎ 2. setup △ 3. check ◎ 4. fetch △ / smoke ◎(下の B) 5. `pipeline run`: 実データ△、fixtureで ◎(C1) 6. `make demo`: permit なし ◎(`waiting_human`)。

新人が知るべき前提(README 未記載または不十分):
- **`make doctor` は「標準ライブラリだけ」(README:86)だが、`uv` が PATH に無いと動かない**: `PATH=/usr/bin:/bin make doctor` → `/bin/bash: uv: command not found` / `make: *** [doctor] Error 127`(exit 2)。Makefile が `uv run --no-project --python 3.12 python -m mlops_factory.doctor` を呼ぶため。
- doctor が `[WARN] host_load` を出しても exit 0。警告であり失敗ではない。

## B. サンプル(ネットワーク不要)

`make smoke CASE=<c> PROFILE=lite`(一時ディレクトリに合成 fixture project を作り、validate/split/features → 学習 → dev 予測 → candidate freeze → 検証済み load → predict まで)。出力は JSON 要約のみ。

| case | exit | 時間 | 出力の要点(合成データ。品質の証拠ではない) |
|---|---|---|---|
| anomaly | 0 | 16 s | models: baseline, iforest。candidate digest 2件、predicted 32 |
| fraud | 0 | 26 s | models: baseline, logreg, hgb(**xgboost/lightgbm は含まれない**)。`matches_dev_predictions: true` |
| forecast | 0 | 46 s | models: baseline, hgb(**lightgbm/xgboost なし**)。`fallback: 3`, `dev_mae_status: ok` |
| recommendation | 0 | 17 s | `fallbacks: {none: 30, no_usable_history: 10}` |
| vision | 0 | 22 s | `matches_dev_predictions: true`。**実 backbone ではなく fixture**(取得なしで動く) |
| nlp | 0 | 17 s | `refused_invalid: 4`, `ham_fpr_cap_status: proposal_pending_business_owner` |

- smoke は **実データ不要**(ネットワーク不要・`.factory` 不要)。「実データで動く確認」ではない。smoke が実行する train の出力は「dev average_precision=ok」のように値を出さない。
- `factory smoke --case all`: × exit 69「`factory smoke --case all` is not implemented yet (planned in task U02–U06); see docs/dev/plan/status.md」。`--help` は「case id or 'all'」と書く。
- `make smoke CASE=foo`(綴り違い): exit 2(make) / 69「... is not implemented yet (planned in task U02–U06)」。**誤解を招く**(未実装ではなく未知のケース)。
- `make demo` はネットワーク不要だが、permit が無いので配備せず待つ(下の C)。サンプルの「一発デモ」ではない。
- `factory fixtures generate/check`: fixtures/ の再生成・検査(開発者向け)。利用者の「サンプルデータ」ではない。

## C. fixture project での端末間(scratch。以降 `factory` は `.venv/bin/factory` + `FACTORY_PROJECT_ROOT=usage/base/proj`)

| # | command | 結果 | 時間 | 要点 |
|---|---|---|---|---|
| C1 | `factory pipeline run --case anomaly` | ◎ exit 0 | 13 s(初回、wall_seconds 12.4) | JSON: `state: succeeded`, `ran: [validate, split, features, train, predict_dev]`, `cache_hits: []`。Temporal dev server と worker を**自動で起動し、終わると止めた**(`temporal status` → `stopped`)。README の記述どおり |
| C1b | 同じ command を再実行 | ◎ exit 0 | 4 s(wall_seconds 2.5) | `disposition: revalidated`, `ran: []`, `cache_hits: [5 stage]`。guide の「cache hit の再実行は 1 秒未満」(cases/README.md:299)は**不正確**(約2.5〜4 s) |
| C2 | `factory candidate freeze --case anomaly --model baseline --request-id req-anomaly-1 --reservation-id res-anomaly-base` | ◎ exit 0 | 4 s | 出力: `candidate: sha256:6ad6...`, `created: true`, `model_id: robust-distance`, `inference_config.threshold ...`。`iforest` も同様(`sha256:1656...`) |
| C3 | `factory candidate verify <digest> --data` | ◎ exit 0 | 2 s | `ok: true`、data 検査で `operator/acceptance/anomaly/acceptance.parquet` は `skipped`(中身は読まない) |
| C4 | `factory lineage trace <digest>` | ◎ exit 0 | <1 s | candidate → pipeline → data までの path、`complete: true` |
| C5 | `factory report cards --case anomaly --candidate <d> --out <dir>` | ◎ exit 0 | 4 s | `outcome: not_evaluated`、`model_card`/`data_card` の path。**`--out` の既定は `docs/dev/report/cards`(開発用の場所)**。利用者は `--out` を指定すべき |
| C6 | `factory serve --candidate <d> --port 8101`(背景) → `curl /readyz` | ◎ | 起動 <3 s | `{"status":"ready",...,"explain":{"available":true,...}}` |
| C7 | `curl -X POST /v1/predict -d @req.json`(`scripts/user/case_sample_request.py anomaly` の出力) | ◎ HTTP 200 | 0.02 s | `{"candidate":..,"predictions":[{"anomaly_score":0.4537,"threshold":0.586,"review_recommended":false}]}` |
| C8 | `POST /v1/explain` / `factory explain local --candidate <d> --input record.json` | ◎ 200 / exit 0 | 2 s | `method: exact_shapley`、`stored: false`、`basis: ... not causal ...` |
| C9 | `Idempotency-Key` 同一で2回 / 不正入力 / `POST /v1/jobs`(plain serve) | ◎ 200,200 / 422 / **404** | | `factory serve` は `/v1/jobs` を持たない(404)。docs が「`--jobs on` の worker だけ」と書くとおり |
| C10 | serve を SIGINT | ◎ | | `Application shutdown complete`、port 解放 |
| C11 | `factory serve` を booster で(fraud xgboost、C20 参照) | ◎ HTTP 200 | | `{"fraud_score":0.133,"threshold":0.967,"review_recommended":false,"policy":"score_gte_threshold"}` |
| C12 | `factory temporal start` / `status` / `worker --detach` / `worker --status` / `run anomaly` / `reconcile` / `workflow status <id>` / `reconcile` | ◎ すべて exit 0 | 各 1 s | `address 127.0.0.1:17233`、worker RSS 約130→300 MB、`temporal run` は `disposition: existing_finished, cache_hits: 5`、reconcile `consistent: 1`。`factory reconcile` → `0 action(s) / workflows: consistent=1` |
| C13 | `temporal worker --stop` / `temporal stop` | ◎ exit 0 | 1〜2 s | `{"ok": true, "stopped": true}` |
| C14 | `factory batch submit --case anomaly --candidate <d> --input <parquet> --wait` | ◎ exit 0 | 5 s | 入力 parquet は `row_id` + 入力列(自作・合成20行)。出力: `chunks_run:1, coverage:1.0, failed_rows:0, job_key: bj-...`。`factory batch status <job_key>` ◎ |
| C15 | 非同期 job: `python -m mlops_factory.serving.worker --candidate <d> --port 8101 --jobs on` → `POST /v1/jobs` | **部分◎** | | **`Authorization: Bearer <actor token>` が必須**(無いと 401 `unauthorized`)。agent role の token で 202 `{"job_id":"ij-...","state":"queued",...,"status_url":"/v1/jobs/<id>"}`。router が無いので job は `running`(attempt 3)→ `failed / reason: upstream_unavailable / http_status: 503`(attempt 4、約12 s)。**router を通した成功は未検証**(router は permit 済み release が要る=acceptance が要る。△) |
| C16 | `factory console serve`(背景、port 8300) | ◎ | 起動 5 s | `console listening on http://127.0.0.1:8300 (loopback only)`。**`console/dist` が無い project では `GET /` が 401 JSON `{"error":"not_authenticated"}` で、画面が出ない**(dist をコピーすると HTML が出る)。dist は gitignore(`console/.gitignore: dist/`)で、**利用者向け文書に `make console-build` / dist の記述が無い** |
| C17 | console ログイン API: `permit actor-add` で agent role の token を作り、`POST /api/session {"token":..}` + `Origin: http://127.0.0.1:8300` | ◎ | | `{"actor_id":"verifier-agent","role":"agent","read_only":true,"expires_in_s":899}`(**session は約15分で失効**。文書に無い)。`/api/overview /pipelines /tuning /cases /candidates /releases /inference /kill-switch /health` が全て 200。`/api/pipelines` は C1 の workflow を、`/api/tuning` は tune loop を、`/api/candidates` は `integrity: verified` を表示 |
| C18 | agent token で `POST /api/kill-switch/stop`(CSRF 付) | ◎ HTTP 403 `read_only_role` | | 「agent は読取り専用」の記述どおり |
| C19 | console を2つ目起動 | ◎ 拒否 exit **5** | | `console refused: reason=port_busy: 127.0.0.1:8300 is already in use; nothing was changed` |
| C20 | fraud の booster: `make_project(boosters=True)` → `pipeline run --case fraud` | ◎ exit 0 | 16 s | `work/fraud/model/{baseline,hgb,logreg,lightgbm,xgboost}` が学習された |
| C21 | `factory candidate freeze --case fraud --model xgboost ...`(lightgbm も) | **◎ 拒否を確認** exit 1 | 4 s | `{"refused": "provenance_missing", "detail": "xgboost is frozen as candidate.v2, which records the producing workflow's pipeline provenance ... none was given"}`。`--model hgb` は exit 0 で固定できる |
| C22 | booster 候補を得る唯一の方法(Python): `freeze_candidate(root, "xgboost", MlflowTracking.local(FactoryPaths(root).mlflow), request_id=.., budget_reservation_id=.., pipeline=pipeline_provenance(root, "fraud"))` | ◎ | 4 s | `.venv/bin/python -I usage/scripts/freeze_booster.py <proj> xgboost` → `sha256:78df... factory.candidate/v2`(lightgbm も)。**利用者は repo の `.venv/bin/python` を `FACTORY_PROJECT_ROOT` つきで使う。`uv run python` でも可(未実行)**。スクリプトは `usage/scripts/freeze_booster.py` |
| C23 | `factory tune run anomaly --request req-anomaly-tune-1 --max-trials 1 --trials-per-range 1` | ◎ exit 0 | 29 s | 初回は× exit 64 `{"reason":"budget_missing","detail":"contracts/policy/budgets.yaml is missing"}`(scratch に policy が無かったため。利用者の project では起きない)。結果: `final.outcome: incumbent_kept`, `reason: trial_cap`, `search.dev_values_are_optimistic_after_selection: true`, `sampler: tpe`, `seed: 0` |
| C24 | `factory tune run anomaly --request req-anomaly-tune-2`(既定 lite 上限3) | ◎ exit 0 | 51 s | `outcome: incumbent_kept, reason: stagnation`。**3 trial すべて `state: failed / reason: evidence_insufficient`**(fixture の dev 陽性 11 < 50)。実データでの挙動は未検証 |
| C25 | `tune status` / `tune records` / `tune report --request <id>` | ◎ exit 0 | 各 1 s | status は budget/loop、records は型付き JSON 行、report は `optimism_ja: "探索で選んだ値であり楽観的(受入評価の結果ではない)"` |
| C26 | `tune report --request <id> --reproduce` | **× exit 2**(両方) | 1 s | `reproduction.status: not_reproducible`、`reasons: ["no trial was told a value: there is nothing to reproduce from"]`。`--max-trials 1` だと探索 trial が 0 件なので**必ず**exit 2。fixture では3件でも全 failed のため exit 2。**exit 0 の経路は未検証**(README の主張は Q05 の記録のみ) |
| C27 | `tune run fraud --request r1` | ◎ exit 64 | 1 s | `{"detail":"no dev comparison for fraud yet","exit_code":64,"reason":"case_not_supported","state":"refused"}` |
| C28 | `factory experiment run anomaly --request req-exp-1 --proposer deterministic --max-trials 1`(費用なし) | ◎ exit 0 | 25 s | `incumbent_kept / trial_cap`。`experiment status` / `experiment search --case anomaly --outcome kept` ◎、`experiment clean` ◎(`removed_workspaces: [2 loop]`) |
| C29 | `factory drift init --case anomaly --reference <dev.parquet> --split dev` | ◎ exit 0 | 1 s | `{"baseline":"sha256:6401...","path":".factory/monitoring/drift/anomaly/baselines/...json","config":1}`。`drift check` は release の online records が要る(△ 未実行) |
| C30 | `factory dashboard build` | ◎ exit 0 | 1 s | `.factory/reports/dashboard/{metrics.csv,...html}` |
| C31 | `factory eval propose-thresholds --case anomaly` | ◎ exit 0 | 1 s | `status: draft, requires_confirmation_by: evaluation_owner`、`.factory/reports/evaluation/anomaly/threshold-proposal-v2.json`(dev 予測のみ) |
| C32 | `make demo`(= `factory demo --case anomaly`、背景) | ◎ `waiting_human` | 約20 s で待機状態 | `mlflow: ready` → `review: ready` → `{"deployed": false, "reasons": ["no release permit for anomaly yet", "no passing acceptance report for anomaly yet: run the pipeline, ... `factory acceptance` first"], ...}` → `waiting_human: no servable release for anomaly; review at http://127.0.0.1:8200/`。8200 と 5001 が LISTEN(`curl` 200)。**router(8000)・worker は起動しない** |
| C33 | `factory stop --reason ...`(kill switch) | ◎ exit 0 | 2 s | `supervisor stopped / review stopped / mlflow stopped`、`kill switch set; 0 active job(s) handled. Clear with factory resume`。demo は exit 75 `runtime: stopped (SIGTERM)`。`factory resume --reason ...` ◎ `kill switch cleared`(非対話で通った) |
| C34 | `factory stop` の後の Temporal | **△ 注意** | | **`temporal start` / `worker --detach` で常駐させた server と worker は `factory stop` で止まらなかった**(`temporal status` は running のまま、worker RSS 300 MB)。`temporal worker --stop` → `temporal stop` で止める |
| C35 | `factory release status --case anomaly`(release 前) | ◎ exit 0 | 3 s | `deployed: null, consistent: false, route: null, ...`(未配備なのに `consistent: false`) |
| C36 | `factory release deploy --case anomaly --candidate <d> --permit nonexistent --shadow-input <parquet>` | ◎ 拒否 exit 64 | 3 s | `{"state":"refused","reasons":["anomaly has no recorded release: the first release is served by the supervisor"]}`。**最初の release は `release deploy` ではなく `make demo`(supervisor)で行う**(README 6 章の説明は順序が曖昧) |
| C37 | `permit actor-add --actor-id x --role business_owner`(非対話) | ◎ 拒否 exit 64 | | `actor-add shows a token once and needs an interactive terminal`。pty(`script`)で `y` を渡すと作れる。確認文: `create a new token for <id> (<role>)? an existing one stops working [y/N]` |
| C38 | `db verify` / `permit verify` / `events export` / `lifecycle ttl` / `lifecycle audit` / `experiment clean` | ◎ すべて exit 0 | 各 1〜3 s | `audit chain ok` / `approval audit ok` / `{"adopted":0,"exported":3,...}` / `"tombstones": 0` / `"residual": []` / removed workspaces |

未実行(△):
- 受入評価(`make acceptance`)、permit 発行、release deploy の成功、rollback、A/B(`abtest template` は `--experiment-id` が要る)、`drift check`、feedback/review/ops: release/permit が前提で、acceptance 禁止のため。
- `console-check` / `console-e2e` / `make console-setup` / `console-build`: ネットワークまたは repo の `console/dist` を再作成する恐れ。
- `make setup` `make fetch` `fetch --offline`(scratch に `assets/assets.yaml` が無く traceback。scratch 固有)。
- `make acceptance`(`Makefile` は `CANDIDATE` 未指定を検査しない: `$(RUN) acceptance --case ... --candidate  --request-id ...` が走る。未実行で未確認)。
- `factory bench`、`report coverage`(tasks/ が要る)。

## D. 新人がぶつかるエラー(正確な文言と対処)

| 状況 | 実行 | exit | 出力 | 対処 |
|---|---|---|---|---|
| `uv` が無い | `make doctor` | 2 | `/bin/bash: uv: command not found` / `make: *** [doctor] Error 127`(`make check` は `make: uv: No such file or directory`) | uv を入れる(README の動作環境 表に「ツール: uv」あり。doctor が stdlib 専用でも uv は必要) |
| `temporal` CLI が無い | `PATH=/usr/bin:/bin factory temporal start` | 1 | `temporal: [temporal_missing] no \`temporal\` binary on PATH or at .factory/tools/temporal. Install it yourself (for example \`brew install temporal\`); the Factory does not download or install tools.` | `brew install temporal`(Homebrew の 1.6.1 を doctor が確認) |
| node が無い | `PATH=/usr/bin:/bin factory console-check` | 10 | `console-check: FAIL reason=node_missing: node is not on PATH; a human installs Node (^22.13 or ^24); setup does not install it` | Node 22.13 以上を人が導入。(メッセージは `^22.13 or ^24`、README/console.md は「25 未満」。同義) |
| Temporal の port 使用中 | `factory temporal start --port 8105`(他 process が占有) | 1 | `temporal: [port_in_use] gRPC port 127.0.0.1:8105 is already in use; not starting (the other process was not touched)` | `--port` / `--ui-port` を変える。既定 7233/8233 は Docker が使用(doctor が表示)。Factory の既定は 17233/17234 |
| serve の port 使用中 | `factory serve --candidate <d> --port 8105` | **75** | `serving: refused to start: port 8105 on 127.0.0.1 is already in use (another process accepts connections)` | 別の `--port`。**exit 75 は README では `waiting_human` の意味なので紛らわしい** |
| console の port 使用中 | `factory console serve`(2つ目) | **5** | `console refused: reason=port_busy: 127.0.0.1:8300 is already in use; nothing was changed` | `--port 8310`。exit 5 は README の終了コード表に無い |
| データ未取得 | `factory pipeline run --case nlp`(manifest 無し) | 1 | `pipeline request invalid: PipelineSpecError: .factory/data/manifests/model-all-minilm-l6-v2.manifest.json does not exist` | `make fetch CASE=<case>`(ネットワーク)。文言は「fetch せよ」と言わない |
| `--case all` | `factory pipeline run --case all` | 1 | `pipeline request invalid: PipelineSpecError: case 'all' has no default params; give a params file` | 1 ケースずつ実行(README に「使えない」とあるが、`--help` は `case id or 'all'` と書く) |
| booster freeze | `factory candidate freeze --case fraud --model xgboost ...` | 1 | `{"refused": "provenance_missing", "detail": "xgboost is frozen as candidate.v2 ... none was given"}` | C22 の Python API |
| 綴り違いの case | `make smoke CASE=foo` | 2(make) / 69 | `\`factory smoke --case foo\` is not implemented yet (planned in task U02–U06)` | 綴りを直す。メッセージは誤誘導 |
| digest が別名 | `factory serve --candidate anomaly-latest --port 8101` | 65 | `serving: refused to start: 'anomaly-latest' is not a candidate digest (sha256:<64 hex>); aliases and paths are not resolved` | `candidate freeze` の出力の `sha256:...` を使う |
| 未知の digest | `factory serve --candidate sha256:000...0` | 65 | `serving: refused to start: refused candidate sha256:000...: LineageError: candidate ... failed` | |
| 対象外ケースの探索 | `factory tune run fraud --request r1` | 64 | `{"detail": "no dev comparison for fraud yet", "exit_code": 64, "reason": "case_not_supported", "state": "refused"}` | anomaly / forecast だけ |
| budget 契約が無い | `factory tune run anomaly ...` | 64 | `{"detail": "contracts/policy/budgets.yaml is missing (information missing)", "reason": "budget_missing"}` | 利用者の project には `contracts/policy` がある。自作 scratch 向け |
| 非対話の actor-add | `factory permit actor-add ...`(pipe/非tty) | 64 | `actor-add shows a token once and needs an interactive terminal` | 自分の端末で実行 |
| release 前の deploy | `factory release deploy ...` | 64 | `anomaly has no recorded release: the first release is served by the supervisor` | 最初は `make demo CASE=<case>`(permit が要る) |
| permit 無しの demo | `make demo` | 75(停止時) | `waiting_human: no servable release for anomaly; review at http://127.0.0.1:8200/` | 仕様。人が permit を出す |
| /v1/jobs に token 無し | `POST /v1/jobs` | 401 | `{"error":"unauthorized","detail":"a valid actor token is required (Authorization: Bearer ...)"}` | `permit actor-add` の token を Bearer で |
| router 無しの /v1/jobs | | | job が `failed / upstream_unavailable / 503` | router(release 済み)が要る |
| console の UI が出ない | ブラウザで `http://127.0.0.1:8300/`(dist 無し) | HTTP 401 | `{"error": "not_authenticated", "reasons": ["sign in first (no live session)"]}` | `console/dist` を作る(`make console-setup` + `make console-build`、ネットワークと Node)。dist があれば HTML |
| tune の再現 | `tune report --reproduce` | 2 | `not_reproducible` / `no trial was told a value: there is nothing to reproduce from` | trial 数 1 では常に 2。 |

## E. 推奨する学習の順序(この machine での上限時間)

| 段 | 内容 | command | 時間(上限) | 必須/任意 | ネットワーク |
|---|---|---|---|---|---|
| 0 | 前提: uv、git、Homebrew の `temporal`(brew install temporal)、(任意)Node・libomp | `make doctor PROFILE=lite` | 4 s | 必須 | 道具の導入のみ |
| 1 | 環境構築 | `make setup PROFILE=lite` | 未測定 | 必須 | 要(△ 未実行) |
| 2 | 高速検査 | `make check` | 約3分 | 推奨(初回だけ) | 不要 |
| 3 | 6 ケースの縦断 smoke(データ不要) | `make smoke CASE=<case>` × 6 | 計約2.5分(16〜46 s/ケース) | 推奨(まず anomaly だけでも可) | 不要 |
| 4 | 実データ取得(anomaly は約1 MB) | `make fetch CASE=anomaly` | 未測定 | 必須(以降の実データの前提) | 要(△) |
| 5 | 学習(Temporal)| `uv run factory pipeline run --case anomaly` | fixture 13 s(実データは未測定。cache hit 4 s) | 必須 | 不要 |
| 6 | 候補の固定・検証・由来 | `candidate freeze`(基準と比較の両方)/ `candidate verify <d> --data` / `lineage trace <d>` | 各 3〜4 s | 必須 | 不要 |
| 7 | 試す(serve → curl → 停止) | `factory serve --candidate <d> --port 8101`、`scripts/user/case_sample_request.py`、`/readyz` `/v1/predict` `/v1/explain`、Ctrl-C | 起動3 s、応答0.02 s | 必須(最初の成功体験) | 不要 |
| 8 | Model Card | `report cards --case <c> --candidate <d> --out <dir>` | 4 s | 任意 | 不要 |
| 9 | バッチ推論 | `batch submit ... --wait`(入力 parquet は `row_id`+入力列) | 5 s | 任意 | 不要 |
| 10 | Temporal の運用 | `temporal start/status/worker --detach/run/reconcile/worker --stop/stop` | 各 1〜2 s | 任意 | 不要 |
| 11 | 管理コンソール | (`make console-setup`+`make console-build`)→ `factory console serve` → `http://127.0.0.1:8300/` | 起動5 s | 任意 | 初回のみ要(△。dist 未生成の project では UI が出ない) |
| 12 | パラメータ探索 | `tune run anomaly --request <id> --max-trials 1 --trials-per-range 1` → `tune status/records/report`、(`--reproduce`は trial≥2 が要る。実データ未検証) | 29〜51 s(fixture) | 任意(anomaly/forecast のみ) | 不要 |
| 13 | 実験 loop(決定的) | `experiment run anomaly --request <id> --proposer deterministic --max-trials 1` | 25 s | 任意 | 不要。`--proposer claude` は費用。未実行 |
| 14 | しきい値案(dev のみ) | `eval propose-thresholds --case <c>` | 1 s | 任意(人の決定の材料) | 不要 |
| 15 | XGBoost/LightGBM(fraud/forecast) | `pipeline run` で学習される。固定は Python API だけ(CLI は `provenance_missing`)。scripts を参照 | 学習 16 s、固定 4 s | 上級 | 不要(libomp が要る) |
| 16 | 受入評価 → permit → `make demo` → `release deploy` / rollback、drift/feedback/review/ops、`/v1/jobs`(router 要) | | 未測定 | 上級(人の判断が要る) | 不要 | △ 未実行 |
| 17 | 停止・復旧・削除 | `make stop` → `resume`、`reconcile`、`temporal worker --stop` + `temporal stop`(`make stop` は常駐 Temporal を止めない)、`lifecycle ttl/audit`、`experiment clean` | 各 1〜3 s | 必須(後始末) | 不要 |

## F. 文書の欠陥(引用 + 実測)

1. README.md:86「`# 1. 診断(setup 前でも動きます。標準ライブラリだけを使用)`」: `uv` 無しでは動かない(Error 127)。「uv が要る」を足すべき。
2. README.md:92 と :183「おおむね数十秒」(`make check`): 実測 164 s(load 22 の高負荷下)。負荷が低くても数十秒で済むか未確認。「1〜3 分」が安全。出力に docs 検査の行は無い。
3. docs/user/guides/cases/README.md:299「cache hit の再実行は 1 秒未満」: `wall_seconds` 2.5 s、コマンド全体 4 s。
4. README.md の「終了コード」表: exit 5(console port_busy)、65(serve の候補が不正)、69(smoke 未実装/未知ケース)、75 が `serve` の port 使用中にも使われる(`waiting_human` と同じ値)は記載が無い/紛らわしい。
5. docs/user/guides/console.md §1〜2、README の管理コンソール節: **`console/dist`(gitignore)が無いと `http://127.0.0.1:8300/` は 401 JSON で、画面が出ない。** `make console-build`(Makefile にある)を準備に加える必要。また session は約15分(`expires_in_s: 899`)で失効し、UI/API のログインは `Origin: http://127.0.0.1:8300` が要る(ブラウザは自動)。
6. 非同期 job(README 推論表、operations.md:21、16-serving-backends.md:29): `POST /v1/jobs` は `Authorization: Bearer <actor token>` が必須(401)。user 向け文書に token の記載が無い。router が無いと `upstream_unavailable`/503 で終わる。router は release(permit)が必要=受入評価の後。
7. README の `factory release status --case anomaly` の例: release 前は `deployed: null, consistent: false`(「不整合」に見える)。cases/README.md ⑥ と README「典型的な流れ」6: **最初の release は `release deploy` では行えない**(`the first release is served by the supervisor`)。`make demo` が最初の配備。
8. operations.md:28「`make stop` ... 所有するprocessだけを停止し状態を保存」/ :23: `temporal start` / `temporal worker --detach` で起動した常駐の Temporal server/worker は `make stop` / `factory stop` で止まらなかった(`factory stop` が止めるのは `make demo` の runtime と active job)。後始末の手順に `temporal worker --stop` + `temporal stop` を明記すべき。
9. acceptance-walkthrough.md:76 と README(Model Card): `factory report cards` の `--out` 既定は `docs/dev/report/cards`(開発者向けの場所)。利用者向けの手順は `--out` を明示するか、既定を利用者向けにする。
10. docs/user/guides/tuning.md「`tune report --reproduce` の終了コード」: `--max-trials 1`(探索 trial 0 件)では**常に exit 2**。探索 trial が `evidence_insufficient`(dev の陽性 < 50)だと全 trial が `failed` になり、`tune run` は exit 0 のまま `--reproduce` は exit 2。この条件を書くべき。`tune run` の「最小の試し方」(`--max-trials 1 --trials-per-range 1`)は再現検査の例にならない。
11. README の 6 ケース表と smoke: `smoke` は xgboost/lightgbm を含まない(fraud: baseline/logreg/hgb、forecast: baseline/hgb)。booster の確認は `pipeline run` から。
12. `factory smoke --help`/`demo --help` の「case id or 'all'」: `smoke --case all` は exit 69 未実装。`pipeline run --help` も同様に `all` と書くが `--case all` は exit 1。`--help` を直すか README に明記。
13. `make smoke CASE=<typo>` が「not implemented yet (planned in task U02–U06)」と出す(文言が開発者向けで誤解を招く)。
14. README.md:233〜(推論表)「`python -m mlops_factory.serving.worker ... --jobs on`」: 実行は問題なし。ただし `uv run python -m ...` と repo cwd 前提。scratch から `.venv/bin/python -m` + `FACTORY_PROJECT_ROOT` では動く。
15. `permit actor-add` は pty でないと拒否(文書は「対話端末のみ」と書く: 一致)。確認プロンプト `[y/N]`(既存 token が失効する)は文書に無い。
16. cases/README.md §「確認状況」の印(◎ 今回実行 など)が、実際に◎を付けたものでも利用者の経路(実データ・`make fetch`)ではなく fixture/テスト経由の実行を含む。本ログの C は fixture であり、実データの `pipeline run` は未検証。
17. `uv run factory fetch --offline`(scratch で assets/assets.yaml 欠落)は `FileNotFoundError` の traceback を出す(利用者の project では assets/ があるので起きないはずだが、エラーが traceback のまま)。

## G. pgrep の衛生

完了時: `pgrep -fl "factory |mlflow|temporal|uvicorn|http.server|mlops_factory"`(zsh -c ラッパと VS Code の isort LSP を除く)は**空**。`lsof` で 8000/8101/8102/8105/8200/8300/5001/17233/17234 の LISTEN は無し。(作業の最初から Docker が 7233/8233 を占有していたが、それは触っていない。) リポジトリの `git status` は開始時と同一で、`.factory` の更新は無し。scratch は `usage/base`, `usage/base3`(削除可)。
