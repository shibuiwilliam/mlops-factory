# 19. ports・adapters・plugins（実行環境とMLライブラリの抽象化）

> **この文書は仕様であり、実装済みの状態を主張しない。** 2026-11-30に、[ADR-0079](../dev/adr/0079-ports-adapters-plugins.md)に基づいて書いた。実装の状況の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`である。名前（package・class・method）は案で、実装の時点で確かめて直す。

## 1. 目的と、分けるもの

コア機能・周辺機能・外部接続の口・plugin機能を分け、それぞれを疎結合に、独立して開発・検査できるようにする。実行環境（手元のMac、container、cloud）とMLライブラリを、コアを変えずに足せることを目指す。

| 区分 | 役割 | 今のpackage（目安） |
|---|---|---|
| kernel | 契約と正規化。何にも依存しない | `contracts`・`canonical` |
| domain（コア） | 台帳の意味、予算、承認の判定、評価、系譜 | `control`・`policy`・`evaluation`・`lineage`・`objects`・`snapshot`・`paths` |
| application | 手順の組み立て | `pipelines`・`orchestration`・`tuning`・`release`・`runtime`・`serving`・`batch`・`abtest`・`approval`・`feedback`・`labeling`・`monitoring`・`explain`・`lifecycle` |
| ML（case・backend） | caseと推論backend | `cases`・`backends`・`tabular`・`data`・`skops_io` |
| 周辺 | 表示・報告・診断・素早い検証 | `console`・`quick`・`report`・`obs`・`bench`・`isolation`・`cli`・`tracking`・`doctor` |
| 開発用 | 製品はimportしない | `harness`・`testing`・`loops`の一部・`spike` |

## 2. 層と依存の向き

```text
kernel ← domain ← application → ports ← adapters / plugins
CLI・console は入口。adapter を import するのは composition root だけ。
```

- 新しい置き場（案）：`src/mlops_factory/ports/`（標準library・pydantic・`contracts`・`canonical`だけに依存）、`src/mlops_factory/adapters/local/`と`adapters/<vendor>/`、`src/mlops_factory/composition.py`、`src/mlops_factory/plugins/`（manifest・host・適合試験）、第三者のpluginは root の`plugins/<name>/`（自分の環境とlock）。
- 今のfileは動かさない。adapterは、今の実装を包むところから始める。
- 境界の検査：層の表、理由つきの許可一覧（使われなくなった項目は失敗）、循環の数の上限（減らす方向にだけ変える）、vendorのSDKは`adapters/<vendor>/`とpluginだけ、MLライブラリは名前を挙げたpackageだけ、portsは純粋（実装を持たない）。

## 3. 口（port）の一覧

| 口 | 主な操作（案） | 今の実装 |
|---|---|---|
| ObjectStore | `put(files, meta) -> digest`・`verify(digest)`・`materialize(digest, dir)`・`exists` | `objects.py`（digestの方式は変えない） |
| StateStore（job・予算・監査・outbox） | `submit`・`transition(expected_version)`・`request_cancel`・`reserve/settle/release`・`record/verify_chain`・`put/pending/done` | `control/ledger.py`・`budget.py`（口だけ。remoteの実装は作らない） |
| Orchestrator | `start(plan, key) -> handle`・`describe`・`cancel(reason)`・`result` | `pipelines`・`orchestration`（Temporal） |
| ComputeRunner | `submit(operation, input digests, env digest, limits, token)`・`poll`・`cancel(grace)`・`collect`・`reap` | `control/executor.py`（編集しない） |
| ExperimentTracker | `ensure_experiment/run`・`record`・`get_run`・`find_runs` | `tracking`（MLflow） |
| ModelRegistry | `ensure_version(key)`・`get(name, n)`・`set/resolve_alias` | `release`の`AliasRegistry` |
| ServingTarget | `start`・`find`・`ready`・`stop`・`switch_route(expected_generation)` | `release/slots.py`・`runtime/router.py` |
| DataSource | `resolve(asset)`・`fetch(spec, dir, limits) -> digests` | `data/fetch.py` |
| SecretProvider | `get(ref, purpose) -> 直列化できないsecret`（adapterだけが使う。子processへ渡さない） | 操作者のfile（holdoutとpermitの鍵は手元のまま） |
| AgentProvider | `probe`・`run(request)`・`cancel(call)` | `harness/claude_adapter.py`（[設計20](20-agent-interfaces.md)） |

全ての口の約束：時間の上限、同じ要求の再送で二重に実行しない、応答を失った場合の確かめ方、取消、壊れたbyteの拒否。値は閉じた型で返し、vendorの例外は口の例外に変える。

## 4. plugin

- **manifest**（dataだけ。importせずに読む）：id、版、APIの版、種類（backend・case・storage・compute・agent）、対応する課題と形式、device、networkの要否、決定性、隔離の要件、配布物のdigest。
- **発見と許可**：entry pointの群`mlops_factory.plugins`で見つけても、読み込むのは、人が持つ許可一覧にあるidと配布物のdigestだけ。許可一覧は`contracts/`の下に置く（保護path）。
- **実行**：別process（`python -I`）、環境変数の許可一覧、fileでの受け渡し（JSON・Parquet・npz）。pickle・joblib・`trust_remote_code`・候補のdataに書かれたmodule名の読込みは使わない。
- **残る限界（P09の実装と独立レビュー、2026-12-03）**：pluginの子processは本体と同じOSのユーザーで動くので、利用者のfile・鍵・`.factory`・台帳・MLflowを読め、socketを開け、同じユーザーの他のprocessに触れられる。manifestの`network`は宣言で、遮断ではない。session・環境・作業directoryをすべて抜け出す子processは、監視の間隔の間に取り逃しうる。venvに入れた配布物の`.pth`はinterpreterの起動時に実行されるので、子は`-I -S -B`で起動し、発見は`sys.path`の外の明示した場所に限り、`RECORD`に`.pth`がある配布物は拒否する（その結果、pluginは当面、標準libraryだけを使える）。Parquetとnpzは、metadataと各memberのheaderだけを検査する。OSのsandboxが無い限り、これらは除けない。
- **証拠**：source snapshotは`site-packages`を含まないので、候補がpluginを使う場合は、pluginのidと配布物のdigestを候補の契約に入れる（新しい版。M17）。それまで、pluginはdevだけの経路（quick）に限り、受入評価に使わない。

## 5. 手元に残すもの

受入評価とholdoutのlabel、操作者の鍵、permitの発行・失効と:8200、正本の台帳、予算とkill switch、候補の固定とdigestの検証、認証の無いコンソール。外の部品はbyteとdigestを返し、手元で再検証する。

## 6. 検査

- 口ごとに1つの適合試験を作り、偽の実装・local・vendor（偽の転送）に同じ試験をかける。timeout・応答の喪失・二重の送信・取消・壊れたbyteを含める。
- 実cloudの試験は`network` markerで、人が実行する。skipは成功にしない。実cloudの記録があるまで、cloudの対応は「未確認」と述べる。
- cloudの実証は、保存（M16のV07：S3互換のObjectStore）と、実行（M17のV12：remoteのComputeRunner。Linuxの実行が前提）の2段である。
- localの挙動を変えないことを、golden試験（stage cacheの鍵が変わらない等）で確かめる。

## 7. 変えると無効になるもの（M17でまとめて扱う）

| 変更 | 無効になるもの |
|---|---|
| `pipeline.yaml`の`code_deps`にあるfile（82。`uv.lock`を含む） | stage cacheの鍵。再学習と`provenance_mismatch` |
| 評価器の構成file（16） | holdoutに固定した評価器のdigest（evaluation_ownerの再固定） |
| caseのpackage・`serving/loader.py`・`interfaces/predictor.py` | 固定した候補の受入（M5の候補はM7以降すでに拒否） |
| recommendationが固定するmodule | 読込み（serving）まで拒否 |
| 契約v1のschema（caseの列挙を埋め込む） | 新しい版が要る |

## 8. 未確認

Linuxのwheel、containerでの実行、cloudのSDK、別環境のpluginと`uv`・snapshot・materialsの規則の共存、TypeScript側の依存は未検証である。
