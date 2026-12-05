# M17の結果（版を上げる変更：candidate v3・Linuxのlockとcontainer・caseの記述子・評価器の新しい版・remoteの実行）

> 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`、一覧は[status.md](../plan/status.md)。この文書は状態を主張しない。決定は[ADR-0084](../adr/0084-m17-versioned-changes.md)、計画は[m17.md](../plan/m17.md)。2026-12-05に記録した。全件回帰（T17）は2026-12-05に2回目で通った（結果の正本は`tasks/T17.yaml`）。

## 依頼者の決定（2026-12-05）

ADR-0084の「依頼者の決定」のとおり（保護pathの変更は新しい版として承認、Linux arm64のlockとこのMacのDocker、V12はSDKなし・偽の転送、pushはT17の後）。

## 実装したもの

| task | 内容 |
|---|---|
| V08 | `factory.candidate/v3`（caseの開いたIDと予約語、device、実行先、pluginの参照）。v1・v2は変えない |
| V09 | `uv.lock`にLinux arm64（macOSは不変）、stage cacheの鍵の版3（OS・arch・imageのdigest）、containerのComputeRunner（`adapters/container/`、手元の監督process） |
| V10 | caseの記述子（`contracts/case_descriptors.py`）。本体の外のcaseはpluginとしてそのprocessの間だけ登録 |
| V11 | 評価器の版2（servingの読み込みをdigestから外し、候補ごとのsnapshotで確かめる。指標は保存した予測の読み戻しから計算。版1の固定は再固定が要ると拒む。独立の再計算`evaluation/recheck.py`。6caseで古い評価器と同じ指標） |
| V12 | remoteのComputeRunner（`adapters/remote/`、SDKなし、偽の転送とloopback） |

主sessionの統合：固定のfileの変更を記録する表（`contracts/pins/accepted-changes.yaml`）と、それを読む固定の検査。負荷で不安定だった口の適合試験の「遅れて答える」検査で、試験側の作業の時間を期限から除いた。containerの手順書（`docs/user/guides/plugins/container-runner.md`）。

## 独立レビュー

V08・V09・V10・V12は、実装と別のsubagentが敵対的にレビューし、直してから検証した（V09は3回）。重大なもの：

- V08：remoteの`endpoint_id`が`host:port`や資格情報のような文字列を通した。
- V12：`factory reconcile`の後にremoteのjobを追えなくなった。MLflowのrun idを持つ`external_run_id`を上書きした。長すぎる出力の名前、素の404でjobが止まった。
- V09：`factory stop`がcontainerに届かなかった。jobが置いたlinkを通してhostの任意の場所に書けた。jobが監視役を止められた。深い入れ子で大きさの検査をすり抜けた。予約した終了符号と名前（大文字小文字）の誤り。
- V10：caseの記述子の読み込みが早すぎて、fraud・visionの試験と異常検知のsandboxが壊れた。登録した間に書いたtraceが他のprocessで読めなかった。

V11は、依頼者の「速く完了させる」指示（2026-12-05）で、独立レビューを省き、実装役の試験とtaskの検証だけで完了とした。

## 限界と、決めていないこと

- containerで実行してよい操作は空（宣言は人の決定）。製品の設定で`container`を選ぶと理由つきで拒否する。
- 本体の外のcaseを登録する製品の呼び出し元は無い。そのcaseの契約・固定・受入の新しい版も作っていない（人の決定）。
- remoteの実cloud・HTTPSでの実行は未確認。
- holdoutの再固定はevaluation_ownerの人が行う。M5の候補は今までどおり拒否される。
- 全てのstage cacheの記録が外れ、固定した候補のprovenanceの照合は以後一致しない（受け入れ済み）。
- 異常検知のcandidateのsandboxが、予測器が読むcode（`backends/`・`profiles.py`）を持ち込んでいない可能性を、V10の実装役が見つけた（M17の前からある。`-m isolated`のQ02の試験は通る）。未調査。

## 推奨（2026-12-05、依頼者の問いへの回答。決定ではない）

- containerで実行する操作：今は宣言しない。登録された操作は`pipeline.repro`だけで、container では動かせない。入力だけを読み出力だけを書く操作（例：固定した候補の一括の採点）ができたら、containerの適合試験を通してから宣言する。
- 本体の外のcase：今はdevの評価に留める。通すなら、契約の新しい版（業務・data・評価。dataの権利・評価基準・evaluation_ownerは人が決める）で固定と受入を先に、配備は別の段で。
- holdoutの再固定：次に受入評価が要るときに、使うholdoutだけを再固定する。その前に`evaluation.recheck`で古い報告の指標・判定・digestが一致することを確かめる。
- M5の候補：復元しない（M7〜M17のcodeを戻すことになる）。要るなら今のcodeで固定し直し、M5の証拠は履歴として残す。受入はholdoutの上限（候補ごとに1回、1要求2候補、累計10候補）を使うので、各caseでdevで選んだ1〜2候補に絞る。

## 人の決定が要るもの

- containerで実行する操作の宣言。
- 本体の外のcaseを固定・受入・配備に通すか（契約の新しい版）。
- holdoutの再固定と、M5の候補の扱い。
