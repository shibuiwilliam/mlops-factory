# ADR-0003: 依存lock、CPUスパイク、profile上限の初期確定

- 状態：採用（2026-11-14、B02）
- 証拠：`.factory/evidence/B02/`（spike-lite*.json、rebuild.json、intel-core.log、pip-audit.json、licenses.json）、`tasks/evidence/B02.json`

## 決定

### Pythonと依存

- Python 3.12（`.python-version`、`requires-python = ">=3.12,<3.13"`）。実測は CPython 3.12.9（uv管理）。
- `uv.lock`は macOS arm64 / x86_64 の2環境でuniversalに解決する（`[tool.uv] environments`）。Linuxは`isolated` profile（Q02）でADRを追加して加える。
- 依存はcore（`[project.dependencies]`）と`dev`/`vision`/`nlp`/`reports`の4 group。`uv run`がgroupを削除しないよう全groupを`default-groups`にした。`vision`/`nlp`はmarkerでApple Siliconに限定した。
- 主要版（lock時点）：pydantic 2.14.3、typer 0.29.1、**numpy 2.4.6**、**pandas 2.3.3**、scipy 1.18.1、pyarrow 26.0.1、scikit-learn 1.9.1、skops 0.16.0、mlflow 3.18.0、dvc 3.67.1、duckdb 2.0.0、openlineage-python 1.55.0、fastapi 0.162.7、torch 2.15.0、torchvision 0.29.2、timm 1.0.31、sentence-transformers 6.3.0、transformers 5.23.0、huggingface-hub 2.4.0、evidently 0.7.23。

### 実測で判明した問題と対処

| 問題 | 証拠 | 対処 |
|---|---|---|
| evidently 0.7.23がpandas 3.1.1で`import`できない（`pandas.core.dtypes.common.infer_dtype_from_object`削除） | 空venv再構築後のimport失敗（rebuild.log） | `pandas>=2.2,<3`に制約。再構築後のimportが成功 |
| diskcache 5.6.3（dvc→dvc-data）にPYSEC-2026-2447（pickle逆直列化、修正版なし） | pip-audit.json | 理由・期限付きの例外として`assets/audit-exceptions.yaml`に記録（期限2027-02-14）。同一UIDのcache書込みが前提であり、native profileの信頼境界内。評価器・routerはdiskcacheを読まない |
| Intel Mac：cryptography 50.0.2（mlflow・evidentlyが依存）にmacOS x86_64 wheelがなく、ソースビルド（Rust）が必要。antlr4-python3-runtimeはpure-Pythonのsdistのみ | intel-core.log | **Intelのcore経路は未検証**とする。vision/nlpはmarkerで除外済み。Intel機での確認はQ03 |
| numpy 2.5.4とpandas 2.3.3の組合せで`pd.Timedelta`の生成が`'generic' unit`の非推奨警告を出す（将来のnumpyでエラー化） | H03のfixture生成中に`-W error`で再現 | `numpy>=2.0,<2.5`に制約（2.4.6）。警告が消えることを確認。pandas 3系へ移る時に再評価 |
| 依存のlicense：grandalf（GPLv2）、pygit2（GPLv2+linking exception）、dulwich（Apache-2.0 OR GPL-2.0+）、huey（metadataなし）がDVC経由で入る | licenses.json（240件中4件） | ローカル実行のみで環境を再配布しない。安全と断定せず、data_owner/factory_adminの確認事項（契約の`data-rights`）に含める |

### スパイク結果（Apple M5 Max、RAM 128 GiB、macOS 27.0.1、2 thread、offline再実行）

測定時のホストは他プロセスで高負荷（load average 57–69、18 CPU）だった。**wall timeは競合を含む上限値**であり、CPU時間とRSSのほうが工程固有の費用を表す。性能値はQ03で排他条件で再測定する。

| 工程 | 結果 | wall s | CPU s | 子プロセスpeak RSS MiB |
|---|---|---:|---:|---:|
| import_core（numpy/pandas/pyarrow/duckdb/sklearn） | ok | 101.8 | 1.6 | 169 |
| sklearn_skops（Pipeline/HGBのfit・skops保存・型allowlistでload・予測一致） | ok。LogReg Pipelineはuntrusted型なし、HGBは`TreePredictor`1型 | 62.1 | 4.2 | 356 |
| mlflow_registry（SQLite backend、run、artifact、数値version登録、alias移動、tag検索） | ok。alias移動後も固定version 1は不変、tag検索で1 run | 39.0 | 3.6 | 226 |
| torch_cpu（小CNNのforward/backward、同seed再実行） | ok。CPUで損失がbit一致。MPSはbuilt/available（任意の別実験のみ） | 37.1 | 2.6 | 294 |
| weights_vision（MobileNetV3 small、safetensorsのみ、`pretrained=False`+strict load） | ok。logits 1×1000 | 28.3 | 3.0 | 341 |
| weights_nlp（MiniLM、safetensorsのみ、`trust_remote_code=False`、`local_files_only`、`HF_HUB_OFFLINE=1`） | ok。384次元 | 77.9 | 6.7 | 555 |

- 空venvへ`uv sync --frozen --all-groups`で再構築：成功、81秒。主要パッケージのimport成功。
- `.venv`は1.8 GiB、公開重み2件は`.factory/models/`に97 MiB（`HF_HOME`をproject内に固定、ADR-0001）。

### profile上限

設計値（docs/design/02-mac-runtime.md）を初期値として維持する。根拠：単一プロセスのpeak RSSは最大555 MiB（MiniLM）。liteの2 GiB目標に対し、MLflow server（約230 MiB）＋control＋router＋MiniLMのBlue/Green 2 worker（約1.1 GiB）で約1.5–1.7 GiBと見積もり、収まるが余裕は小さい。S04/Q03で実プロセス群のRSS合計を測り、超えればADRで改定する。時間上限は競合下でも各工程のCPU時間が数秒であり、lite 1試行10分を変えない。

### 公開モデルのrevision（`assets/models.yaml`）

| id | repo | revision | license |
|---|---|---|---|
| mobilenetv3_small_100 | timm/mobilenetv3_small_100.lamb_in1k | 76b303ec28c466e9df37f4745dfb7aef20ab87ae | apache-2.0（model card metadata） |
| all-MiniLM-L6-v2 | sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 | apache-2.0（model card metadata） |

取得はallow_patternsでsafetensors・設定・tokenizer・READMEに限定し、`.bin`/ONNX/OpenVINO/TF/学習scriptを取得しない。

## 再現手順

```bash
uv sync --frozen
HF_HUB_OFFLINE=1 uv run --frozen python -m mlops_factory.spike all --out .factory/evidence/B02/spike.json
./scripts/b02_lock_checks.sh   # 空venv再構築、Intel binary解決、pip-audit（network）
```
