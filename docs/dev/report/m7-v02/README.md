# V02: 実在のM5候補での旧経路の不変性（before/after）

目的：V02（backend実装と、各caseのPredictorへのbackend経由の読込）の前後で、M5で固定した実在の候補の**旧経路（`legacy`）の予測が変わっていない**ことの証拠。vision・nlpはV03の範囲。

## 結果

- **8/8 一致、不一致 0。** 対象は anomaly（iforest・robust-distance）、fraud（hgb-weighted・amount-rule）、forecast（hgb-lag・seasonal-naive）、recommendation（popularity・item-cosine）の各1候補、計8件。各候補で、固定した入力バッチ（made-up・決定的。anomaly 16件、fraud 12件、forecast 8件、recommendation 10件）の予測のdigest（バッチ、1件ずつ）とロードの状態を比べた。
- before：`before.json`（V02の最初のコード編集の前、2026-11-20に記録）。after：`after.json`（backend・Predictorの変更が済んだ後の最終コード、2026-11-21に記録）。
- 6件は旧loaderでロードでき、予測のdigestが前後で一致する。バッチと1件ずつの結果も一致する（online = batch）。
- **recommendationの2候補は、V02の前から旧loaderが拒否している**（`recommendation predictor code changed since this candidate was frozen`：凍結時の`predictor_code_digest`と現在のコードが違う）。凍結（2026-11-15）の後に、`canonical.py`と`recommendation/__init__.py`が2026-11-19に編集されたため。V02が起こした拒否ではなく、前後で同じ拒否のまま（`after.json`の`load_status`に同じ理由が残る）。この2件のランキングのコードの比較は、実在の`model.npz`から`RecommendationPredictor`を直接組み立てて行った（`load_status`に`| direct`）。**直すには、その2候補を再凍結する別の作業が要る（M5の証拠・候補は書き換えない）。**

## 再現（読取り専用）

```
uv run --frozen python -I docs/dev/report/m7-v02/baseline.py /tmp/out.json
```

`.factory/`へは書き込まない。出力は、digest・件数・ロードの状態だけで、入力レコードも予測も含まない（生のデータを出さない）。`tests/integration/test_v02_tabular_backends.py`が、この2つのjsonとこのREADMEの数が一致していることを検査する。
