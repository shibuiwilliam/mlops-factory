# ADR-0065: M5の結果（故障・隔離・性能・再現性・全6ケースの縦断）と、報告できないこと

- 状態：採用（2026-11-19、M5の終わり、オーケストレータ）
- 対象：H08・Q01–Q04・T05（[m5.md](../plan/m5.md)）、利用者の決定（[ADR-0059](0059-m5-plan.md)）
- 関連：ADR-0060（H08）、0061（Q01）、0062（Q02）、0063（Q03）、0064（Q04）
- 最終報告（生成物）：[docs/dev/report/verification-report.md](../report/verification-report.md)、[測定](../report/measurements.md)、[Card](../report/cards/)

## 実施の経過（事実）

- 前のセッションがM5のbatch 1（H08・Q01・Q02・Q03）の実装中に中断され、実装役のclaim 4件が残った。未検証の途中成果物（`make check`がruff 69件・mypy 2件で失敗）を引き継ぎ、claimを解放して実装役を再起動し、見直し・完成・検証させた。
- Q04は定義がなかったため、オーケストレータが[tasks/Q04.yaml](../../../tasks/Q04.yaml)を書いた（道具＝task、実行＝主セッションの分離）。
- 統合した共有ファイル：`cli/main.py`（`scenarios matrix`・`bench`・`report`）、`.claude/loop-settings.json`（`.git`への書込み拒否の追加のみ）、`catalog.yaml`（X16・X20）、`obs/log.py`（`fct_`トークンの秘匿、Q02が見つけた欠陥）、`snapshot.py`と`harness/evidence.py`・`tasks.py`（下記`code_digest`）。
- H08・Q01・Q02・Q03・Q04を依存順に`verify`→`done`した（Q03はQ02に依存するため順序を入れ替え、Q02のdone後に再検証した）。

## 決定：証拠に`code_digest`を追加する

`task done`は`tasks/**`と`docs/dev/plan/status.md`を書き換えるため、厳格なsource digestでは先に完了したtaskの証拠がすべて古く見え、報告のcoverage表が一つも`verified`にならない（Q04の実装役の指摘）。`EvidenceRecord.code_digest`（`tasks/**`・`docs/dev/plan/status.md`・`docs/dev/handoff/**`・`docs/dev/report/**`を除いたdigest）を任意項目として加えた。`complete`の判定（厳格なdigest）は変えていない。既存の証拠は書き換えず、`code_digest`を持たない証拠は厳格な規則のままである。現在のcodeで合格した回帰task（T05）が、そのmilestoneのtaskを`verified by regression`として覆う（coverageの規則、ADR-0064）。

## 実測の結果（lite、Apple M5 Max・RAM 128 GiB・macOS 27.0.1・18 CPU）

| 項目 | 結果 | 注意 |
|---|---|---|
| 負荷（tabular 5 req/s・vision/NLP 1 req/s、各120 s） | 6ケースともp95は上限（300 ms / 2 s）を大きく下回り、5xx率0 | 候補を直接workerで配った測定（permitがなくrouterとreleaseが無い）。anomalyの測定時は他のsessionで負荷が高く、報告に`NOT quiet`と自動記載 |
| p95（ms） | anomaly 24.1、fraud 33.2、forecast 33.6、recommendation 20.2、vision 17.9、nlp 28.1 | 合成と公開データの小さな入力。本番の入力・同時数ではない |
| rollback 30秒 | **未測定** | release（permit）が無いため。S05のtestでの機構の確認のみ |
| RSS | **未測定**（外部起動のworkerのRSS標本が取れなかった） | profile別のRSS実測値は報告しない |
| 再学習による再現 | 6ケースとも由来・実行・指標・結論が再現（校正後の許容差） | 同じ機械・同じCPU・同じlock。他機種、MPSは未検証 |
| 全故障シナリオ（X01–X22） | 21件passed、X16は`incomplete` | X16のDocker版は`-m isolated`の明示が要るため`skipped`。Q02のverifyで3件passed。at-least-once＋冪等性による収束で、exactly-onceの保証ではない |

## 全6ケースの受入評価（accessible holdout、1候補1回）

| case | 基準 | 候補 | 判定 | 結論 |
|---|---|---|---|---|
| anomaly | AP 0.218（pass、floor） | iforest 0.172 | `inconclusive`（差が明確でない） | **現状維持**（候補は上がらなかった） |
| fraud | AP 0.059 | hgb 0.206 | `inconclusive`（閾値未決、slice小） | 改善の兆候。閾値と損失仮定は人の決定待ち |
| forecast | MAE 68.3 | hgb 37.2 | `inconclusive`（閾値未決） | 改善の兆候。閾値は人の決定待ち |
| recommendation | recall@10 0.030 | item-cosine 0.089 | `inconclusive`（閾値未決） | 改善の兆候。閾値は人の決定待ち |
| vision | macro-F1 0.798 | cnn 0.630 | `inconclusive`（閾値未決） | **現状維持**（候補は上がらなかった） |
| nlp | AP 0.986 | minilm 0.977 | `inconclusive`（閾値未決、slice小） | **現状維持**（差は信頼区間内） |

- 6ケースとも、demoは`waiting_human`（permitなし、exit 75）で止まり、配備しなかった。人が決めるべき評価閾値・損失仮定が未決のため、`pass`にできるのはanomalyの基準のfloor判定だけである。
- anomalyの改善候補は、dev上のL01（下記）では上がったが、固定候補の受入では基準を上回らなかった。devの探索と受入を分ける設計どおりの結果であり、成功として報告しない。

## 実Claudeの利用（利用者の決定：見積もり合計2 USDまで）

- L01（異常検知の実験loop、1 trial、`claude-sonnet-5-5`）：見積もり**0.164 USD**。仮説1件がdevのAPを0.097から0.135へ改善した（探索的、受入の結果ではない）。`session:claude`を事前に1.2 USDへ絞って実行した。
- L03（工場改善loopの小さな比較、`add-correct` 1課題・2 arm各1 run、H08の強化後）：見積もり**0.339 USD**。run上限0.4 USD・比較全体0.8 USDに絞った複製のtask set（scratchpad）で実行した。
- 合計は見積もり約0.50 USD（請求額ではない）。両者は`report:claude`のscopeを通していない（Q04の道具の導入前に、各loop自身の台帳の予約で守った）。
- 費用が不明のrunはない。実Claudeの意図しない呼出しはなかった。

## 見つかった欠陥・限界

- **L03の`report`**：実CLIの比較は、`report`・`status`に`--claude`が無く、pin（`claude_cli`）が合わず`report`が拒否される（`status`は読める）。次の改善候補。
- **Q03のRSS**：外部で起動したworkerを測るとRSS標本が空になる。profile別のRSS実測値は未取得。
- **rollback 30秒**：permit・releaseを人が行うまで測れない。
- **kill switch**：`make stop`は工場の状態を`stopped`のまま残し、次のloopを拒否する（今回、解除は`factory resume`で行った）。意図した仕様だが、runbookに明記する価値がある。
- **`pytest -n 6`**：特定のfile群で収集が空になる現象を1回見た（`-n 0`では通る）。原因は未調査。

## 報告できないこと

- 人のreview・承認・訂正（F02の画面操作、permitの発行、`Human-in-the-loop`の確認）は行われていない。`docs/dev/report/human_decisions.yaml`は作っていない。
- 評価閾値・損失仮定・A/Bの設計値・F01のcoverageなど、[引継ぎ2026-11-18](../handoff/2026-11-18.md)の「人の判断（pending）」は変わっていない。
- 未確認の機種（Intel、standard/extended、MPS）、合成のA/B応答、公開データのholdout、nativeは同一UIDの論理分離、単一MacでHAなし。法令準拠、本番不正への有効性、実利用者のCTR、因果効果は保証しない。
- isolatedの評価は候補のコードだけの隔離で、エージェント自体はnativeで動く。isolatedの評価は`EvaluationReport`ではなく、anomalyだけを覆う（Q02）。

## 検証

各taskの受入シナリオ（H08・Q01・Q02・Q03・Q04）はdone。全件回帰T05と、証拠の位置づけはこの後に記録する（[引継ぎ](../handoff/2026-11-19.md)）。
