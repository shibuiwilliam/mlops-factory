# ADR-0017: M1独立レビューの指摘と修正

- 状態：採用（2026-11-14）
- 経緯：並列開発の実践（ADR-0014）の一環として、R01/R02の実装役と並行に、読取り専用のレビュー役サブエージェントにM1のコードを敵対的に検査させた（一時ディレクトリでの再現probe付き）。13件すべてを妥当と判断し、修正と回帰検査（`tests/integration/test_m1_review_regressions.py`、`tests/unit/test_parallel.py`）を加えた。

| # | 指摘 | 修正 |
|---|---|---|
| 1 | サブエージェントが他者のclaimに自分を束ねられる（束縛がclaim実行前・文字列一致だけで起き、ownerも照合しない）（高） | 束縛はPostToolUseで、claim fileが存在し`--owner`が一致し未束縛の時だけ行い、`agent_id`をclaim fileへ記録する（最初の束縛が勝つ）。書込み判定はclaim fileの`agent_id`との一致を要求する。修正前に作られたclaimは従来の束縛で扱う（実行中の束縛を書き換える操作はauto modeが拒否したため、移行はclaimの解放で行う） |
| 2 | オーケストレータ専用操作の検出が表記揺れ（`task sweep`、`make TASK=X verify`、`python -m mlops_factory.cli.main`、引用符付き`'done'`、`task release`）で回避できる（高） | CLI/make/`mlops_factory.cli`の文脈で`done/sweep/release/verify/start`を含むコマンドをサブエージェントから拒否する。Bash経由のファイル書込みは引き続き完全には防げない（native profileの限界）ので、統合時に差分を照合する |
| 3 | dispatcherのleaseが30秒で失効し更新されず、生きている保持者から奪える（高） | 保持者のpidと開始時刻が生きている限り、期限切れでもleaseを渡さない |
| 4 | 失敗したpipelineでも`repro_job`が有効な`result.json`を書き、回復時に`succeeded`へ採用され得る（高） | 失敗時はresult manifestを書かない（`pipeline-run.failed.json`だけを残す） |
| 5 | payload引数の検査がspawn時だけで、不正なjobがoutboxの先頭で後続をすべて止める（高） | `submit`の時点でoperationと引数を検査する。起動不能なjobは`failed`にして予約を解放し、後続へ進む |
| 6 | `verify_result`が絶対パス・`..`・空のmapを通し、非dictで例外を出す（高） | いずれもFalseを返す。照合は1つのjobの例外で全体を止めない |
| 7 | 採用したjobはwall timeと取消しか監視せず、wall clockが採用時に再開する（高） | RSS・log・出力容量・heartbeat・kill switchも監視し、wall timeはプロセス開始時刻から測る |
| 8 | 予約の冪等keyでscopeを照合しない（高） | amountsに加えscopeの集合も一致しなければ`IdempotencyConflict` |
| 9 | `stop_all`が停止前の状態で精算/解放を決める。dispatch/startがkill switchを見ない（中） | 停止後の状態で判断（走ったものは精算、走っていないものは解放）。kill switch中はdispatchを保留し、`start`も拒否する |
| 10 | 取消要求後にexit 0した子が`succeeded`になる（中） | 取消要求・kill switch中のexit 0は`cancelled`（結果を採用しない） |
| 11 | forecastの同一時間帯の天気が特徴に入り、禁止列検査も時点検査も捉えられない（影響大） | data契約の列に機械可読な`available_after`（例`1h`）を追加し、そうした列を直接の特徴にすると`LeakageError`。pipelineでは`lagged_inputs`として`lagged_input__*`の名前で渡し、U03がずらしてから使う。`check_point_in_time`は「利用可能時刻（行時刻＋lag）≤ t」で打ち切る |
| 12 | 展開物がpin照合の前に公開され、モデルも照合前に配置される（中、影響小） | 展開物はdigest照合後にrename。モデルはstaging dirへ取得→形式・pin照合→置換。HF endpointを`https://huggingface.co`に固定 |
| 13 | group分割の層が先頭行に依存し、行順で割当てが変わる（低） | 群の層を構成員の層の最小値にする（行順非依存）。実データのnlpはラベル混在群が0のため割当ては不変 |

## 影響

- `ColumnSpec`に任意項目`available_after`を追加した（v1の後方互換な拡張、JSON Schemaを再生成）。forecastのdata契約が変わったため、`pipelines/forecast/params.yaml`を再生成した。
- 影響を受けるタスク（W02・W03・W04・D01・D02・P01・H06）の受入シナリオに回帰検査を加え、M1完了時にまとめて再検証する。
