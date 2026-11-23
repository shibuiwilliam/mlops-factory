# Z01の測定scriptと再現手順

`../m7-spike.md`の測定に使ったscriptの複製である。小さなファイルだけで、出力・データ・秘密は含まない。測定は使い捨ての環境で行い、プロジェクトの`.venv`・`.factory`・`uv.lock`には触れない。**リポジトリのテストはこれらを実行しない**（ネットワーク・Temporal・Node・browserが要る）。テストはreportの形式と、reportが参照するscriptの存在だけを検査する。

測定のときは、使い捨て領域を`S`として、そこに環境（`envB`＝tabular groupだけ、`envD`＝tabular＋vision＋nlp）を作った。reportのコマンド欄の`$S`・`$PY`・`$PYD`はそれを指す。scriptの絶対pathは含めず、`$WORK`・`$PY`の環境変数か、scriptのあるdirからの相対pathで指定する。

## 環境の作り方（lockの案は`../m7-spike.md`のS5）

```
cp pyproject.toml uv.lock README.md <scratch>/proj/ ; cp -R src <scratch>/proj/src     # 本体は変えない
# <scratch>/proj/pyproject.tomlの[dependency-groups]へ tabular を足す（案B：onnxruntimeは arm64のmarkerつき）
cd <scratch>/proj && uv lock
UV_PROJECT_ENVIRONMENT=<scratch>/envB uv sync --frozen --no-default-groups --group tabular
UV_PROJECT_ENVIRONMENT=<scratch>/envD uv sync --frozen --no-default-groups --group tabular --group vision --group nlp
```

skl2onnx・onnxmltoolsを使う`inference/`のscriptは、これらも足したlock（案C）の環境（`envD`）で動かす。

## 各script

| 場所 | 目的 | 実行の例（環境） |
|---|---|---|
| `rec.sh` | コマンドの出力と終了コードを`$WORK/log`へ記録する | `WORK=<dir> ./rec.sh LABEL cmd...`（pipeを含めない） |
| `temporal/run_temporal.sh` | S1の一連（起動・loopback・RSS・負荷・payload・永続・kill -9・sandbox import） | `WORK=<dir> PY=<temporalioとpsutilと工場のsrcが入ったpython> ./run_temporal.sh`。`temporal`がPATHに要る。127.0.0.1の17233・17234を使う |
| `temporal/srvctl.py` | dev serverを起動しreadyまでの時間を測る | `python3 srvctl.py 17233 17234 <db> [--headless]` |
| `temporal/drive.py` | `load N`・`long`・`check`・`signal`・`blob BYTES`・`sandbox`・`sandbox_nopass` | `T_ADDR=127.0.0.1:17233 $PY drive.py load 200` |
| `temporal/wf*.py`・`kill9.py`・`check2.py`・`drain.py`・`rss.sh` | 上のscriptが使うworkflow・補助 | |
| `deps/wheels.py`・`lockver.py`・`lic.py` | PyPIのwheel一覧、lockの版とwheel、インストール済みのlicense | `python3 wheels.py`（ネットワーク）、`python3 lockver.py <uv.lock>...`、`$PY lic.py` |
| `deps/imp.py`・`threads.py` | import時間とRSS、スレッド制限（CPU÷実時間） | `$PY imp.py xgboost`、`$PY threads.py xgb 1` |
| `deps/deny.sb` | Homebrewのlibompの読取りだけを拒否するsandbox | `sandbox-exec -f deny.sb $PY -c "import xgboost"` |
| `deps/roundtrip.py`・`rejectpickle.py` | native形式の往復・決定性・pickleの拒否 | `$PY roundtrip.py <書込み可能なdir>` |
| `deps/optuna_det.py` | 逐次TPE（seed固定・ask/tell・sqlite）の再現とstorageの検査 | `$PY optuna_det.py <db>`を2回 |
| `deps/omp.py`・`bis.py`・`mix.py`・`helper_check.py`・`rss_import.py` | torchとboosterの同居でprocessが落ちる件と、プロジェクトのskops helperの効果 | `$PYD helper_check.py helper,xgbfit`、`$PYD omp.py torch,xgbfit`（`mlops_factory`をimportできる環境） |
| `inference/prep2.py`・`prep_other.py` | S4の成果物（native・ONNX）を`inference/art/`へ作る（`mkdir art`が先） | `$PYD prep2.py sk`、`prep2.py gb`（別process）、`prep_other.py reco\|cnn\|minilm`。minilmは`minilm_copy/`にローカルのモデルの複製が要る |
| `inference/bench.py`・`bench_other.py` | 1 (family, backend)ずつ新しいprocessで遅延・スループット・RSS・一致を測る | `OMP_NUM_THREADS=2 SKOPS_IMPORT=helper $PYD bench.py logreg native`（`SKOPS_IMPORT=plain`で素の`import skops.io`） |
| `inference/ort_torch.py` | onnxruntimeとtorchの同居 | `$PYD ort_torch.py torch,ort` |
| `node/` | S3の使い捨てproject（Vite・React・TypeScript・vitest・Playwright）。`package-lock.json`つき | `npm ci --ignore-scripts`、`npx tsc --noEmit`、`npx vitest run`、`npx vite build`、`PLAYWRIGHT_BROWSERS_PATH=<dir> npx playwright install chromium && npx playwright test`。`src/api.d.ts`は`$PY gen_openapi.py openapi.json`と`npx openapi-typescript openapi.json -o src/api.d.ts`で生成する（`$PY`にfastapiが要る） |

## 注意

- `inference/bench.py`の`SKOPS_IMPORT=helper`は`src/mlops_factory/skops_io.py`（torchを隠して`skops.io`をimportする）を使う。`plain`は素の`import skops.io`で、torchを引き込む。
- `deps/threads.py`・`roundtrip.py`などの数値は、共有された機械では時間が約1.5倍ばらつく（reportの限界を参照）。
