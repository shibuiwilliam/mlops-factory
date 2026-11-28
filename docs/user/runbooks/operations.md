# Runbook：運用（起動・停止・再開・rollback・人の承認・kill switch・復旧）

対象：単一Macのloopback上のFactory（HAではない）。この文書は手順であり、**人が実施した記録はまだない**（末尾の表を実施時に埋める）。個別の詳細は[control-ledger](control-ledger.md)・[human-review](human-review.md)・[mlflow](mlflow.md)（開発者向け：設計の根拠は [ADR-0052](../../dev/adr/0052-runtime-release-integration.md)・[ADR-0064](../../dev/adr/0064-final-acceptance-tooling.md)）。

## 起動

```bash
make doctor PROFILE=lite                  # 機種・容量・port・Claude CLIの診断（setup前でも動く）
make setup PROFILE=lite                   # ネットワーク：lockからの環境構築
make demo CASE=<case> PROFILE=lite        # MLflow → review → worker → routerの順に起動（常駐）
```

- 配備するrelease（または有効なpermit）が無いと`waiting_human`で止まり、reviewのURLと再開方法を出す。待機は配備ではない。
- 起動は同時1件（case）。ポートが使用中なら起動しない（他のprocessには触れない）。
- ケースごとの手順を、状態を記録しながら進めるには`uv run factory report case --case <case>`を使う。状態は`.factory/control.sqlite`に残り、途中で止まっても続きから再開する。`--status`は記録された状態だけを表示する（実行はしない）。受入評価は人が行う（[受入評価の手順](acceptance-walkthrough.md)）。Claude Code に `--candidate`・`--request-id` を渡させないでください（渡すと、受入評価（`make acceptance`）が agent の名で走ります）。

## M7 の操作（Temporal・探索・バッチ・非同期・コンソール）

- **パイプラインの実行**は Temporal の workflow です。`factory pipeline run` は、この実行のために dev server と worker を起動し、終わると止めます。学習中に止まったとき（worker の死亡、server の停止）の手順は[Temporal の運用手順](temporal.md)にあります。自動では再学習しません。
- **探索**（`factory tune run`、`anomaly` と `forecast` だけ）は、[探索の手順書](../guides/tuning.md)に従います。探索の dev 値は楽観的です。
- **バッチ推論**（`factory batch submit`）と**非同期の推論 job**（`/v1/jobs`、`--jobs on` の serving worker だけが提供）は、Temporal の workflow で動きます。`/v1/jobs` のすべての経路は `Authorization: Bearer <actor token>` が要ります（無いと 401 `unauthorized`。記録 ○）。job の結果は release 済みの router を通して得るため、router が無いと job は `failed`（`upstream_unavailable`、503）で終わります（記録 ○）。job の取消は `DELETE /v1/jobs/<job_id>` です（実行中の job を取り消す）。成功した job への DELETE は結果を消す操作で、失敗・期限切れの job は取り消せません（409）。
- **管理コンソール**（`factory console serve`、`127.0.0.1:8300`）は、ブラウザで全画面を見る別の入口です。**ログインはありません。閲覧も操作も認証なしです。** `127.0.0.1:8300` に届く、このMacの任意のプロセス（agent の `curl` を含む）が、停止・解除・取消・review の操作をできます。安全な仕組みではなく、利用者が受け入れた限界です。ポートを外へ転送しないでください。操作は、起動時に決まる操作の主体（登録済みの人の role を持つ actor。`--as <actor-id>` で指定できる）の権限で行い、既存の policy が判定します。主体が決まらないときは閲覧のみで起動し、操作は無効になります。起動には `make setup` が要ります。actor の登録は、閲覧だけなら要りません。登録の後は、コンソールの再起動が要ります（主体は起動時に決まるため）。**permit の発行・失効は、コンソールではできません。** `factory permit issue`・`factory permit revoke`（CLI）と、`factory permit serve` の審査画面（:8200）で行います。agent の役割の actor は主体になれません（起動を拒否します）。ただし agent の `curl` を含む任意のローカルプロセスは、解決済みの主体として操作できます。手順は[管理コンソールの手順書](../guides/console.md)にあります（開発者向け：[ADR-0073](../../dev/adr/0073-console-usability.md) の決定の記録 D-3）。
- `make stop` と `factory stop` は、`make demo` の runtime（supervisor・review・MLflow）と進行中の推論 job を止め、状態を保存します。進行中の pipeline workflow の取消は [Temporal の運用手順](temporal.md)の 5.11 です。**常駐の Temporal server と worker は止まりません**（`temporal start`・`temporal worker --detach` で起動したもの。記録 ○）。止めるには次の 2 つを使います。

## 停止

```bash
make stop                                 # Ctrl-Cでも同じ。所有するprocessだけを停止し状態を保存（常駐のTemporalは対象外）
uv run factory temporal worker --stop     # 常駐の worker を止める（記録されたものだけ）
uv run factory temporal stop              # 常駐の Temporal server を止める（DB は残る）
```

停止はprocess group全体にSIGTERM、猶予、SIGKILL。台帳のpid・開始時刻・tokenが一致しないprocessには触れない（`not_owned`と表示する）。DB・成果物・MLflowの記憶域は残る。

## 再開

- `make demo CASE=<case>`をもう一度：記録済みのreleaseを再び配備する（新しいpermitは不要。permitが失効・撤回されていれば拒否する）。
- crash・再起動の後は先に`uv run factory reconcile`（[control-ledger](control-ledger.md)の表）。
- ケースの手順は台帳から続きへ進む：`uv run factory report case --case <case>`。終わったstepは繰り返さず、途中で終わったstepはそのstepからやり直す。失敗したstepは原因を直してから`--retry`（最大3試行）。`--candidate`・`--request-id` を渡すと、acceptance step が `make acceptance` を agent の名で走らせます。Claude Code にはこの 2 つを渡させず、受入評価は人が実行します。

## 人の承認

1. `waiting_human`の理由とreviewのURLを確認する（`factory report case --case <case> --status`、または`make demo`の出力）。
2. reviewは別端末で`uv run factory permit serve`（127.0.0.1:8200。case driverが`demo`を止めた後はportが空く）を起動し、評価報告・Model Cardを読んで、人の権限（`business_owner`等）のtokenでrelease permitを発行する（`factory permit show` → `factory permit issue --report <digest> --review <digest>`）。**agentとserviceのtokenは拒否される。** tokenの渡し方は[ケース別の手順書](../guides/cases/README.md)の4.5を参照する。
3. driverへ記録する：`uv run factory report case --case <case> --approve demo --by <自分のid> --role <role>`、続けて`uv run factory report case --case <case>`。`--role agent|service`は拒否される。
4. この承認の記録はdriverが続ける許可にすぎず、配備の許可ではない（permitがなければdemoは配備しない）。

## 配備の切替とrollback

```bash
uv run factory release status --case <case>
uv run factory release deploy --case <case> --candidate <digest> --permit <permit-id> --shadow-input <parquet>
uv run factory release rollback --case <case> --reason "<理由>"      # 置き換えた前のreleaseへ
```

切替はGreenを起動して検査し、permitの下でrouteを原子的に切り替え、Blueをdrainする。rollbackは前のreleaseへ戻す（理由が操作の記録に残る）。operation途中で止まった場合は`factory release reconcile`。

## kill switch

```bash
uv run factory stop --reason "<理由>"      # flagを立て、所有jobを止める。新しい予約は拒否される
uv run factory resume --actor operator     # 原因を確認してから解除（監査に残る）
```

kill switchが立っている間、ケースの手順（`report case`）は次のstepを始めず`stopped`（exit 77）で終わり、実Claudeの費用の予約も拒否される。探索・実験のloop（`tune`・`experiment`）は`stopped`相当として終了コード75で止まる。

## 復旧

| 症状 | 確認 | 対応 |
|---|---|---|
| processが残る・portが塞がる | `factory stop`の出力、`ps` | `not_owned`は触れない。自分のものだけ`make stop` |
| stepが`running`のまま（driverが落ちた） | `factory report case --case <case> --status`の`running`/`incomplete` | 次の`factory report case`が`lost`にして、そのstepから続ける |
| 同じstepが失敗し続ける | 台帳のjobの`exit_code`、`.factory/reports/case-runs/<case>/`のlog | 原因を直す。3試行で止まる。盲目的に再実行しない |
| 監査chainが壊れた | `factory db verify` | [control-ledger](control-ledger.md) |
| 判定が`inconclusive`・不合格 | Model Cardの「採否と現状」 | **現状維持**が正常な結果。再試行の理由にしない |

## 実施の記録

| 日時 | 担当（id・role） | 操作 | 結果・気付き |
|---|---|---|---|
| （未実施） | | | |
