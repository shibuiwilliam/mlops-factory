# 隔離profile（isolated）の運用（Q02）

候補のコードをDocker Desktop（Linux VM）のcontainerで動かす。設計と限界は[14-threat-model](../../design/14-threat-model.md)。**nativeは隔離ではない**（同一UIDの論理分離）。isolatedが守るのは候補のコードだけで、agent自体はhost上で動く。（開発者向け：決定は [ADR-0062](../../dev/adr/0062-security-and-isolation.md)）

## 前提

- Docker Desktopが起動している（`docker version`でServerが返る）。operatorがVMを管理する。candidate/agentにはDocker socketも`DOCKER_HOST`も渡さない。
- 対象はanomaly_demoのみ。他のcaseは`case_not_supported`で拒否する。
- この検査は`isolated` markerで、`-m isolated`を付けた時だけ実行する（通常の全件には入らない。`make check`にも入らない）。

## imageの名前・版・作成・削除

| 項目 | 値 |
|---|---|
| 取得した公開image（1回） | `python:3.12-slim@sha256:af4e85f1cac90dd3771e47292ea7c8a9830abfabbe4faa5c53f158854c2e819d`（Python 3.12.7、Debian bookworm、約150 MB）。digestで固定。tagは人のための記録 |
| このprojectが作るimage | `mlops-factory-isolated-anomaly:<12桁>`（現在`59f75cf1a48f`、約529 MB）。`<12桁>`は、base・`uv.lock`のclosure・取得script・commit設定のdigestの先頭で、どれかが変わると別のtagになる |
| container | `mlops-factory-isolated-run-<hex>`（実行ごとに作成し、終了後に`docker rm -f`）。build用は`mlops-factory-isolated-build-<hex>` |
| 識別 | 全objectにlabel `org.mlops-factory.isolated=1`と名前prefix `mlops-factory-isolated`。削除はこの両方を満たすものだけ |
| 置き場 | Docker Desktopの記憶域（このdirectoryの外）。projectの`.factory/`にimageは作らない |

```bash
uv run --frozen python -m mlops_factory.isolation.image status   # 現在のspec・image・wheelのsha256・自分のimage一覧（無ければ終了1）
uv run --frozen python -m mlops_factory.isolation.image build    # 無ければ作る（pipのためnetworkを使う、唯一の用途）
uv run --frozen python -m mlops_factory.isolation.image remove   # このprojectのcontainerとimageだけを削除
```

`build`は、Dockerfileもbuild cacheも使わない。base imageからbuild containerを作り、`uv.lock`のclosure（numpy・pandas・scikit-learn・skops・pydantic・pyyamlとその依存）を1つずつ`pip download --only-binary=:all: --no-deps`で取得し、名前とversionがlockと一致すること、platform非依存のwheelは`uv.lock`のsha256と一致することを検査し、すべてのsha256を`/opt/mlops-factory/wheels.lock.json`へ記録して、offlineで入れ（`pip check`）、commitしてbuild containerを消す。

手動の削除（`remove`が使えない時）：

```bash
docker rm -f $(docker ps -a --filter label=org.mlops-factory.isolated=1 -q)   # 無ければ引数なしでエラーになるだけ
docker image rm mlops-factory-isolated-anomaly:59f75cf1a48f
docker image rm python:3.12-slim        # 取得した公開image。他のprojectが使っていなければ（使っている場合は残す）
```

`remove`は公開のbase imageを削除しない（他が使うため）。

## 実行時の制限

`--network none`、`--read-only`、`/tmp`は16 MiBの`noexec,nosuid,nodev` tmpfs、`--cap-drop ALL`、`no-new-privileges`、`--ipc none`、PID 64、CPU 1、RAM 768 MiB（swapなし）、`nofile` 256、非root（65534:65534）、logging driver無し、読取り専用mountは`/candidate`（検証済みbundle・コード・runner）と`/input`（特徴量だけの`records.json`）の2つのみ。時間は既定120秒、stdoutは行数×512 B＋4 KiBまで（超えるとkill）、stderrは個数とhashだけ残して捨てる。

起動前に`docker inspect`を上の要求と照合し、一つでも違えば**起動せずに削除する**（`container_config`）。候補の出力は1つのstrict JSON配列で、frozenな出力schemaと全件が一致しなければ`output_schema`/`coverage`で拒否する。

## 評価

`isolation.evaluate.evaluate_isolated`：入口は受入のintake（同じ検査・同じ枠）。評価器がholdoutを1回だけ読み、特徴量だけで要求を作り、候補は容器内で推論し、予測を保存した**後で**labelを復号して突合し、G01 gateが指標を再計算する。結果は`EvaluationReport`ではなく、現行証拠にならない（`evidence=False`）。正式な受入評価を容器で動かすには`evaluation/acceptance.py`の変更が要る。（開発者向け：ADR-0062の要求）

## 検査

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/security/test_q02_isolated.py tests/scenarios/test_x16_malicious_candidate.py -m isolated  # 開発者向け
```

Dockerが無い時は**skipせず失敗する**（検査できないことを成功にしない）。実行すると各検査がcontainerを作り、終わるまでに削除する（残ったら失敗）。失敗した時の確認：`docker ps -a --filter label=org.mlops-factory.isolated=1`。

## 限界（隠さない）

- container内の挙動は、`docker inspect`の設定と、候補（探索用probe）から観測した結果で確認した。seccomp profileの内容、user namespaceの有無、各optionのkernelでの強制は独立に実証していない。
- VM逃げ・host管理者・Docker daemonは信頼する。
- `uv.lock`はmacOSだけを解決するため、Linux wheelはversion固定とfirst-useのsha256記録（trust on first use）。脆弱性DBは参照しない。
