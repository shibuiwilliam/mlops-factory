# Runbook：MLflow Tracking server（起動・停止・backup・照合・aliasと固定version）

対象：`.factory/mlflow/`（R01）。単一Macのloopback上の手順であり、HAではない。MLflowは**投影**で、jobの正本は制御台帳（`docs/user/runbooks/control-ledger.md`）。（開発者向け：docs/dev/adr/0015-mlflow-tracking.md）

| path | 内容 |
|---|---|
| `.factory/mlflow/mlflow.db` | tracking＋registryの専用SQLite（制御DBとは別） |
| `.factory/mlflow/artifacts/` | run artifact（server経由、`mlflow-artifacts:/`） |
| `.factory/mlflow/server.json` | 起動したserverのpid・開始時刻・ownership token・port |
| `.factory/mlflow/server.log` | serverのログ（起動ごとに`--- <時刻> start`行） |
| `.factory/mlflow/home/` | serverの私有HOME |

## 起動・状態・停止

CLI があります（`factory mlflow start|status|stop|reconcile`、`--help` で確認）。M7 の実機確認では、MLflow は `make demo` の中で起動し（○：`mlflow: ready`）、`factory stop` で止まりました（○）。下の 3 つの CLI を直接実行した記録は M7 にはありません（△）。

| コマンド | 印 | 注意 |
|---|---|---|
| `uv run factory mlflow start` | △ | `.factory/mlflow/mlflow.db` の server を 127.0.0.1 の port（既定 5001）で起動する。既定の待機は 300 秒 |
| `uv run factory mlflow status` | △ | 記録された server の状態を表示する |
| `uv run factory mlflow stop` | △ | 自分が起動したものだけを止める（pid・開始時刻・token が一致したときだけ） |

CLI と同じ処理を Python から直接呼ぶ方法は、次のとおりです。

```bash
uv run --frozen python -c "from mlops_factory.paths import project_paths as p; from mlops_factory.tracking.server import start_server; print(start_server(p().ensure().mlflow, port=5001).describe())"
uv run --frozen python -c "from mlops_factory.paths import project_paths as p; from mlops_factory.tracking.server import server_status; print(server_status(p().mlflow))"
uv run --frozen python -c "from mlops_factory.paths import project_paths as p; from mlops_factory.tracking.server import stop_server; print(stop_server(p().mlflow))"
```

- UI：`http://127.0.0.1:5001`（loopbackのみ）。Hostヘッダは`127.0.0.1:5001`/`localhost:5001`だけ受け付ける。
- 起動は負荷により20〜60秒以上かかる（既定の待機300秒）。`/health`が`OK`になるまで戻らない。
- 同じportで既に自分のserverが動いていれば、そのhandleを返す（二重起動しない）。別portで動いていれば`AlreadyRunning`。
- **portが使用中**なら`PortInUse`で失敗し、相手のプロセスには何もしない。`lsof -nP -iTCP:5001 -sTCP:LISTEN`で持ち主を確認し、他案件のものなら止めずに別portを使う。
- `stop`はpid・開始時刻・環境変数のtokenが一致するプロセス群だけにSIGTERM→20秒→SIGKILLを送る。一致しない記録（Mac再起動後のpid再利用など）は`stale`として削除するだけで、何も停止しない。
- 学習・負荷測定と同時に常時起動しておく必要はない（RSSは約520 MiB）。liteでは使う時だけ起動する。（開発者向け：ADR-0015）

## MLflowが止まっていた・応答が返らなかった（X05）

`TrackingUnavailable`の間、`record_or_queue`は記録を制御台帳のoutbox（kind `tracking.record`）へ残す。jobの状態は台帳で進み続ける。serverを起動してから照合する。`uv run factory mlflow reconcile`（`--url` の既定は `http://127.0.0.1:5001`）が同じ処理を行いますが、M7 の記録では未実行です（△）。以下は直接呼ぶ方法です。

```bash
uv run --frozen python - <<'PY'
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import project_paths
from mlops_factory.tracking.mlflow_adapter import MlflowTracking
paths = project_paths().ensure()
store = MlflowTracking.for_server("http://127.0.0.1:5001", lock_dir=paths.locks / "tracking")
with Ledger(paths.control_db) as led:
    print(store.reconcile(led).to_json())
PY
```

| 報告 | 意味 | 人の対応 |
|---|---|---|
| `replayed` | outboxの記録を再生した（冪等。既にあれば増えない） | 不要 |
| `attached` | jobに`external_run_id`を初めて記録した（各job1回） | 不要 |
| `terminated` | failed/cancelledのjobで`RUNNING`のまま残ったrunをFAILED/KILLEDで閉じた | 不要 |
| `missing` | trial keyを持つjobにrunも未送信記録もない | 学習側が記録前に落ちた。runを捏造せず、必要なら新しいattemptで再実行 |
| `incomplete` | succeededなのに結果が届いていないrun | FINISHEDにはしない。成果物とmanifestを確認し、記録を再送するか候補にしない |
| `conflicts` | 同じtrial/candidate keyで内容が違う | 自動では直さない。どちらが正しいか調べ、新しいkeyで記録し直す |
| `unavailable` | まだ届かない | serverを確認して再実行。台帳は変更されていない |

再実行しても`changed`が偽なら収束している。登録応答を失った場合も、`ensure_model_version`を同じ`candidate_key`で再実行すれば既存の数値versionが返る（新しいversionは作られない）。

## aliasと固定version

- aliasは可変のポインタ。`resolve_alias(name, "champion")`は**その時点**の数値versionを返す。
- release・評価・配備の記録には`(model name, 数値version)`と候補束のdigestを保存し、aliasは保存しない。aliasを後で動かしても、固定した数値versionのrun・source・tagは変わらない（R01-S2で検査）。
- registryのstageは使わない。`factory.candidate_key`が1候補＝1versionの同一性、`factory.duplicate_of`は迂回writerなどで生じた重複の印（最小versionが正）。
- nativeでは同一OSユーザーがDBを直接編集できる。配備前の正しさは数値versionだけでなく、候補束とartifactのdigest照合で確かめる（R02）。

## backupと復元

MLflowのDB・artifactはbackupの正本ではない（制御台帳・object store・資産manifestが正本）。それでもUI上の履歴を残したい場合：

```bash
# 1) serverを止める（停止中なら不要）
uv run --frozen python -c "from mlops_factory.paths import project_paths as p; from mlops_factory.tracking.server import stop_server; stop_server(p().mlflow)"
# 2) SQLiteの一貫したcopy（serverが動いていても安全なbackup API）とartifact
mkdir -p .factory/backups
uv run --frozen python -c "import sqlite3; s=sqlite3.connect('.factory/mlflow/mlflow.db'); d=sqlite3.connect('.factory/backups/mlflow-$(date -u +%Y%m%dT%H%M%SZ).db'); s.backup(d); d.close(); s.close()"
rsync -a .factory/mlflow/artifacts/ ".factory/backups/mlflow-artifacts-$(date -u +%Y%m%d)/"
```

復元：serverを止め、`mlflow.db`とartifactを戻し、起動してから上の照合を実行する。backup後に作られたrun・versionはMLflowから消えるが、outboxに残った記録は再生され、jobに記録済みの`external_run_id`がMLflowに無い場合は、R02の凍結・配備がそのrunを解決できずに止まる（`KeyError`）。その候補は再登録せず、証拠を失効扱いにする。backupは`.factory`の保存上限（lite 3 GiB）に計上される。

## テレメトリ・外部通信の確認

```bash
curl -s http://127.0.0.1:5001/ajax-api/3.0/mlflow/ui-telemetry     # "disable_ui_telemetry": true
ps -E -p "$(python3 -c 'import json;print(json.load(open(".factory/mlflow/server.json"))["pid"])')" | tr ' ' '\n' | grep -E 'MLFLOW_DISABLE_TELEMETRY|DO_NOT_TRACK'
```

serverとclientは`MLFLOW_DISABLE_TELEMETRY=true`・`DO_NOT_TRACK=true`で動く（`tracking/env.py`）。job executionは無効、`--dev`は使わない。パケット観測による無通信の実証はしていない。（開発者向け：ADR-0015）
