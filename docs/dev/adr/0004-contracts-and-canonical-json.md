# ADR-0004: 契約・manifestの型、canonical JSON、schemaの版

- 状態：採用（2026-11-14、C01）
- 実装：`src/mlops_factory/canonical.py`、`src/mlops_factory/contracts/`、`contracts/schemas/v1/`

## 決定

- **型**：すべての文書はfrozenなPydanticモデルで、未知fieldを拒否する（`extra="forbid"`）。任意コマンドを書けるfieldは存在せず、操作は閉じた列挙`Operation`だけで表す。YAMLはSafeLoaderの派生（重複キーも拒否）で読み、Pythonオブジェクトを構築しない。
- **時刻**：timezone付きの値だけを受け、UTCへ正規化する。naiveな値（timezone不明）は拒否する。データ契約で元のtimezoneが提供されない場合は`source_timezone: unprovided`と再生上の仮定（`assumption`）を必須にする。
- **unknown**：未確定値は`Unknown{owner, resolution_task, blocks[], note}`で表し、所有者・解決task・止める操作のどれかが欠けると拒否する。`blocked_operations()`が、その値に依存する操作だけを止める（例：評価閾値のunknownは`evaluate`/`approve_release`だけを止め、学習は止めない）。主体（owner）など、unknownにできない項目は型で禁止する。
- **canonical JSON**：UTF-8、キーをcode point順、区切り`,`/`:`、空白なし。NaN/Infinityは拒否、`-0.0`は`0.0`へ正規化、整数と浮動小数は区別（`1`と`1.0`は別digest）。datetimeは`YYYY-MM-DDTHH:MM:SS.ffffffZ`。digestは`sha256:<64 hex>`。既知ベクトル（`{}`のdigest）をテストに固定し、規則の変更を検知する。
- **循環しないdigest**：参照の向きをDataManifest←Trial/Run←Candidate←EvaluationReport←ReleasePermit←ReleaseManifest←PredictionEvent←FeedbackEventに固定し、文書は自身のdigestを持たない（持とうとすると未知fieldとして拒否）。`check_reference_graph()`はindexのkeyと内容digestの不一致、自己参照、参照の循環を報告する。
- **schemaの版**：各文書は`schema_version`（`factory.<kind>/vN`）を持ち、registryが版でモデルを選ぶ。未知の版は拒否する。旧版は明示的なmigration関数（`MIGRATIONS`）を通した場合だけ受ける（v1には前身がない）。JSON Schemaは`uv run factory schema export`で`contracts/schemas/v1/`へ生成してcommitし、`make check`がモデルとのdriftを検査する。schemaを変えるときは版を上げ、既存の証拠を書き換えない。

## 検証

`tests/unit/test_contracts.py`（valid 12種、invalid 29種＋fixture 6種、循環・自己申告digest、unknownのblock範囲、UTC正規化、schema drift）、`tests/property/test_canonical.py`（key順非依存、round-trip固定点、非有限値拒否、timezone正規化、既知ベクトル）。
