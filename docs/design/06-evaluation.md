# 評価の不変条件

> CLAUDE.md §7 から分割（2026-11-14）。目的・制約の正本の一部であり、要約はCLAUDE.mdにある。

EDAはtrainと許可されたdevを対象にし、受入正解の探索に使わない。スキーマ・欠損・重複・ラベル比率・時間範囲・外れ値・対象外行・画像破損・文長をJSONとHTMLへ出す。前処理、標準化、語彙、特徴選択、埋込み後の分類器はtrainでfitする。

devでの探索と、固定候補に対する受入評価を分ける。評価器は保存された予測から指標を再計算する。候補の自己申告値は証拠にしない。Average Precisionは`average_precision_score`の定義とし、台形積分のPR-AUCと混同しない。閾値・校正はdevで決め、受入時に動かさない。

主指標の改善幅、非劣性幅、重要スライス、必要標本数、CI法を契約へ固定する。分類は対となるbootstrap、顧客が反復する場合は顧客単位、時系列は時間blockで不確実性を扱う。点推定だけで昇格しない。標本不足・片方のclass欠落・必須証拠欠損は`inconclusive`。受入評価は1候補・1評価契約につき1論理実行、1改善要求あたり最大2候補、同一holdoutで累計10候補までとする。要求・契約の作り直しで照会履歴をリセットさせない。使い切ったら新しい独立データによる評価設計を人が確定するまで昇格を停止する。

閾値の数値は初回baselineの**dev**測定後、受入集合を開く前に固定する。初回baseline配備には絶対的な品質下限と運用検査を適用し、以降は現行版に対する比較も要求する。改善の証拠不足でもローカルの学習・評価デモは完了できるが、候補の昇格は行わない。

seedだけで完全再現を保証しない。同一CPU・同一lockでの指標許容差を決め、MPS/CPU間は別条件として比較する。重みのbit一致と、性能・結論の再現を区別する。[PyTorch再現性](https://docs.pytorch.org/docs/stable/notes/randomness.html)

**M7で加えたパラメータ探索（実装済み、anomaly_demoとforecast_demoだけ）**：Optunaの目的関数は学習データ内の検証分割の主指標だけを使い、受入データに触れない。探索の報告（`factory tune report`）は、dev値を「探索で選んだ値であり楽観的」と表示する。他の4ケースは`case_not_supported`で終了64。並列trialとprunerは無い（[ADR-0069](../dev/adr/0069-optuna-tuning.md)）。

**M20で加えたcase idの改名と評価（[ADR-0086](../dev/adr/0086-rename-demo-cases.md)。評価基準は不変）**：組み込みの6caseのidは`<case>_demo`である。holdoutの識別は、`<case>_demo`でも旧名から計算する。row idの集合が同じなら識別は旧名のときと同じで、同一holdoutで使った候補の数と上限10、1要求2候補は引き継ぐ（改名で数え直さない）。評価器は、旧名のcase idを受入の入力にすると`case_not_supported`で拒否し、黙って省かない。旧名で固定した候補と、固定済みのholdoutは、新しいidでは受入に使えない。holdoutは、人（`evaluation_owner`）が`factory evaluation refreeze`で固定し直す。agentのsessionでは拒否し、データから再計算した識別・行数・受入fileが記録と一致しないときは何も固定せず、以前の報告は書き換えない。候補は固定し直さない（新しいidで固定する）。再固定は受入評価を実行しない。

**M17で加えた評価器の版2（V11で実装、`tasks/V11.yaml`。評価基準は不変）**：評価器のbundleの版2（`factory.evaluator-bundle/v2`）は、servingの読み込みの経路（`serving/loader.py`・`interfaces/predictor.py`）を評価器のdigestから外し、候補ごとに固定したsource snapshotと照合する（評価の受付の時に記録し、後で変われば実行を拒んで報告を古いものとする）。指標は、受入の実行が保存した予測（`evaluation/saved.py`）を読み戻した値から計算する（読み戻した値がモデルの返した値と違えば報告にしない）。版1に固定したholdoutは、evaluation_ownerの再固定（承認policyの`change_evaluator`）が要ると明示して拒む。独立の再計算（`evaluation/recheck.py`）は、既存の報告を保存した予測から再計算し、指標・判定・報告のdigestが一致するかを示す（何も書かない。再固定の前にevaluation_ownerが実行する）。再固定と再計算はPythonの関数で、`factory`の命令は無い。版1の証拠は書き換えず、検証も通る。6caseで古い評価器と同じ指標を得た。評価基準・閾値・承認policy・受入の回数の上限は変えていない。holdoutの再固定とM5の候補の扱いは人の決定で、まだ行っていない。V11は依頼者の指示で独立レビューを省いた（[ADR-0084](../dev/adr/0084-m17-versioned-changes.md)、[m17-results](../dev/report/m17-results.md)）。
