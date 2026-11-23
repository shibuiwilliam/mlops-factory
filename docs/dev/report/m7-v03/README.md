# V03: 実在のM5候補での旧経路の不変性と、PyTorch対ONNX Runtimeの実重み測定

## 結果

- **4/4 一致、不一致 0。** 対象はvision（linear-pixels・small-cnn）とnlp（tfidf-logreg・minilm-logreg）の凍結済みM5候補、計4件。各候補で、固定した合成入力（vision 11枚、nlp 12文。乱数の画像と無害な単語列。実画像・実SMSは使わない）の予測digest（バッチ、1件ずつ）とロード状態を比べた。4件ともロードでき、online = batch。
- before：`before.json`（V03の最初のコード編集の前、2026-11-21に記録）。after：`after.json`（backend・Predictorの変更が済んだ後、2026-11-21に記録）。
- 測定の数値と採否：`measurements.md`（実重み×合成入力。torchが既定、ONNXは任意）。m7-serving-selection.md（V01）のV03の行はここだけに置く。

## 各ファイル（読取り専用の範囲）

| ファイル | 内容 | 実行 |
|---|---|---|
| `baseline.py` | 4候補を`.factory/`から読取りのみでロードし、digestを出す。`.factory/`へは書かない。出力はdigest・件数・ロード状態だけ | `uv run --frozen python -I docs/dev/report/m7-v03/baseline.py OUT.json` |
| `m_prep.py` | 実重み（凍結small-cnn・MiniLM、作業領域のMobileNet head）からONNXを作り、一致を測る。作業ディレクトリへ書く（`.factory/`は読むだけ）。MobileNet・MiniLMの変換は`onnx`パッケージを`PYTHONPATH`に足して実行（ロック済みの依存ではない） | `m_prep.py ROOT ART OUT.json` |
| `m_bench.py` | 1つの（モデル×backend）を新しいprocessで測る（batch-1を300回、batch-32、RSS） | `m_bench.py ROOT ART MODEL BACKEND` |
| `mutate.py` | V03のテストの変異検査（任意） | `mutate.py SCRATCH_DIR [index...]` |
| `prep.json`・`bench.jsonl` | 上の出力（数値とdigestだけ） | |

## 限界

- 入力は合成。一致は実重み×合成入力の値で、実データでの一致ではない。
- 実M5候補のv2版は存在しないので、Predictor経由の実候補測定は`not_measured`（backend単体の測定）。
- ONNXファイルの`ModelArtifact.loader`に`onnx`が無い（契約の語彙）。テストは`json`を代用している。M02／契約の担当が語彙を足すまでの既知の制限。
- 共有machineでの測定（load average約10–12）。約3倍未満の差は根拠にしない。
