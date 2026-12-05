# container の ComputeRunner（このMacのDocker、linux/arm64）

> この手順書は、台帳の job を、このMacのDocker（Docker Desktop の Linux の VM、linux/arm64）の container の中で実行する adapter の準備と限界をまとめます。仕様は[設計 19](../../../design/19-ports-and-plugins.md)の §3（ComputeRunner の口）と §7（変えると無効になるもの）です。**今は、container で実行してよい操作が1つも宣言されていません。** そのため、設定で container を選んでも、理由を示して拒否されます（[2 章](#2-選び方人が行う)）。adapter 自体は、このMacで実際の container を使って検査しています。

## 1. 位置づけ

- 手元の ComputeRunner と同じ口（`submit`・`poll`・`cancel`・`collect`・`reap`）を、container の中での実行で提供します。job の状態、予算、kill switch は手元の台帳に残ります。
- job ごとに、手元に**監督の process** が1つ動きます。台帳にはこの process の pid が記録されるので、`factory stop`、kill switch、`factory reconcile` は、手元の job と同じように container の job にも効きます。
- 受入評価、holdout、permit の発行・失効、Registry、管理コンソールには接続しません。
- 既定は今までどおり手元の ComputeRunner です。設定ファイルが無ければ、何も変わりません。

## 2. 選び方（人が行う）

container で実行してよい操作は、コードの中で明示して宣言します。**今は空**です（どの操作も宣言していません）。どの操作を container で動かすかは人の決定です。`pipeline.repro` は、project の作業場所と data の木を使うので、container では動かせず、設定の検査で理由を示して拒否されます。

操作を宣言したあとは、設定ファイル `.factory/operator/compute_runner.yaml` で選びます。

```yaml
schema_version: factory.compute-runner/v1
kind: container
image:
  ref: mlops-factory-compute:<spec>
  digest: "sha256:<image の内容の digest>"   # `image status` が示す値を写す
operations: [<宣言された操作の名前>]
mount_source: true        # 工場のソースコードを読取り専用で見せる
# docker_host: unix:///…  # 省略すると、CLI が解決した unix の socket を使う
```

- 設定ファイルは link であってはならず、持ち主は自分で、他の人が書けない権限でなければなりません。設定の誤りの文は、入力の値を引用しません。
- Docker の endpoint は `unix://` だけです。呼び出した人の `DOCKER_HOST`・`DOCKER_CONTEXT` は使いません。daemon が Linux で、image と同じ arch であることを、実行の前に確かめます。

## 3. image の準備（人が行う。network を1回使う）

```bash
uv run python -m mlops_factory.adapters.container.image build    # 作る（base image の取得と pip に network を使う）
uv run python -m mlops_factory.adapters.container.image status   # ref と digest を示す
uv run python -m mlops_factory.adapters.container.image remove   # 消す
```

- base image は `python:3.12-slim` を digest で固定しています（linux/arm64）。
- 依存は `uv.lock` の Linux arm64 の解決から書き出し、全ての行の hash を pip に確かめさせて入れます（`--require-hashes`）。
- 既定の image に入るのは本体の依存だけです。torch・xgboost・lightgbm を使う操作は、この image では動きません。
- この adapter が Docker に作るものは、label `org.mlops-factory.compute=1` と名前の接頭辞 `mlops-factory-compute-` を持ちます。消すのはその両方を持つものだけで、ほかの container や image には触れません（prune もしません）。

## 4. container の中の制限

- job は uid 65534 で、能力（capability）を持たずに動きます。network は無く、root の file system は読取り専用です。
- job から見えるのは、入力の `/job/in`（読取り専用）と、出力の `/job/out` だけです（`mount_source: true` なら工場のソースコードも読取り専用で見えます）。`/tmp` は 256 MiB の tmpfs です。
- container の中の監視役（root、kill の能力だけ）は job から止められません。監督の process が途絶えると、監視役が job を止めます（既定 10 秒）。
- mount の元の host の path の名前は、job から `/proc/self/mountinfo` で見えます。名前が見えるだけで、そこに入ることはできません。

## 5. 手元で確かめること

- 出力は、container が無くなった後に監督の process が調べてから、手元の `out/` に移します。link・特別な file・深すぎる入れ子・予約した名前（大文字と小文字、Unicode の正規化の違いも同じ名前として扱う）は、job の失敗です。
- 出力の大きさは実行中にも測り、上限を超えたら job を止めます（`compute_resource`）。
- 結果の manifest の digest を手元で確かめてから、成功を記録します。
- job 自身が、監督の process が使う終了の符号で終わっても、job の誤り（`implementation_bug`）として記録します。

## 6. 限界と前提

- 動かしたのはこのMac（Apple silicon、Docker Desktop、linux/arm64）だけです。ほかの arch・OS・実行基盤では確かめていません。
- stage cache の鍵には OS・arch・container の image の digest が入ります。手元の macOS の記録と container の実行の記録は、互いに一致しません。
- 監督の process が強制終了されたときなどは、job を見失います（基盤の失敗として記録します）。止まった container は、次の `reap` が消します。
- 出力の大きさは、測る間隔の間に書ける分だけ上限を超えることがあります。
- Docker Desktop の VM の memory は、このMacの profile の RSS の目標には数えられません。

開発者向け：検査は `tests/integration/test_v09_container_runner.py`（marker `isolated`、明示したときだけ実行。Docker や image が無ければ skip ではなく失敗）と `tests/unit/test_v09_environment_facts.py` です。
