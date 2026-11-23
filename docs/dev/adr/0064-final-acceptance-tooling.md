# ADR-0064: 最終受入の道具（coverage表・限界・Card・case driver・実Claude費用・報告）

- 状態：採用（2026-11-19、Q04、実装役）
- 対象：Q04（[m5.md](../plan/m5.md#q04)）。関連：[ADR-0059](0059-m5-plan.md)、[ADR-0014](0014-parallel-subagents.md)、ADR-0033、[traceability.md](../plan/traceability.md)

## 背景

Q04は、6ケースの縦断・実Claudeのloop・最終の検証報告を主セッションがMac上で行うための道具を作る。報告が実装・実測を**過大に述べない**ことが目的であり、道具は「完了」の主張ではなく証拠から結論を計算する。実行の結果は`docs/dev/report/`に置き、taskのdoneの根拠にしない。

## 決定

### 1. coverage表（`report/coverage.py`）

- `docs/dev/plan/traceability.md`の表（要求→主実装のtask）を機械的に読み、各taskを辿る。行は`verified / partial / not_done / human_pending / out_of_scope`。
- **`verified`の条件（すべて）**：行が挙げるtaskがすべて`done`、`tasks/evidence/<ID>.json`が存在し、`EvidenceRecord`として検証でき（`status`はcommandとscenarioから再計算し、ファイルの自己申告を信じない）、そのtaskの証拠で、**証拠のsource digestが現在のsource snapshotと一致**し、その行に必要な人の判断が未確定でない。
- どれかを欠くと行は`verified`にならず、理由（taskの状態、証拠が無い、証拠が不正、他taskの証拠、失敗、source digest不一致、人の判断待ち）が行に残る。task未定義・範囲指定の読み違いも理由になる。偽造・手編集された行（理由なしの`partial`、verifiedなのにtaskがverifiedでない）は`inconsistencies()`で検出し、rendererが拒否する。
- 人の判断：`Human-in-the-loop`の行は、`docs/dev/report/human_decisions.yaml`に**人のrole**による`confirmed`が記録されるまで`human_pending`。`agent`/`service`の確認は数えない（自己承認の拒否）。taskの`status: waiting_human`も`human_pending`。
- `out_of_scope`：法令準拠・本番不正への有効性・実利用者のCTR・因果効果・HAは行として載せ、限界の文を理由に書く（主張しない）。

### 2. 既知の問題とその扱い：source digestの厳密な一致では、ほとんど`verified`にならない

taskのsource snapshotは`tasks/*.yaml`と`tasks/evidence/*.json`と`docs/dev/plan/status.md`を含む。`task done`はこれらを書き換えるので、**あるtaskをdoneにするたびに、それ以前のすべての証拠のsource digestが現在と一致しなくなる**（2026-11-19の作業木で27行すべてが`partial`だった）。この道具は条件を緩めず、次の順で判定する（主セッションが`Snapshot.code_digest`・`BOOKKEEPING`・`EvidenceRecord.code_digest`を追加した後の規則）：

1. taskがdoneで、証拠が有効・passで、そのtaskのものであること（これを欠けば、以下は適用しない）。
2. **自身の証拠が現在**：証拠の`source_digest`が現在のsnapshotと一致、または証拠の`code_digest`（snapshotから`snapshot.BOOKKEEPING`のfileを除いたdigest）が現在の`Snapshot.code_digest`と一致。
3. そうでなければ**回帰taskによる確認**：`kind: regression`でdoneのtaskの最新の証拠が有効・passで、`code_digest`が現在と等しく、かつ対象taskのmilestoneを覆う（そのtaskが回帰taskの`depends_on`の推移閉包に入る、または回帰taskより前のmilestone）とき`verified`とし、理由に`verified by regression T0n`を残す。回帰taskの証拠に`code_digest`が無い・古い・不合格、回帰taskが未完了、featureのtaskである場合は何も確認しない。
4. どれでもなければ`partial`と理由（stale）。

回帰による確認は、taskが未完了・証拠が無い/不正/不合格・人の判断待ち、のいずれも緩めない（`tests/unit/test_q04_coverage.py`の「regression」節が反例で確認する）。

### 3. 限界（`report/limits.py`）

必須の限界（未確認の機種・Intel・extended、合成のA/B応答、合成取引、公開holdout、nativeは同一UIDの論理分離、単一MacでHAなし、法令・本番不正・CTR・因果の非保証）を、id付きの固定文として持つ。rendererは、いずれかが無い、またはidはあるが文が弱められている入力を拒否し（`ReportRefused`）、描画後の本文にも全文があることを再検査する。

### 4. Model Card・Data Card（`report/cards.py`）

- Model CardはR02の`render_model_card`（指標はtracking runと評価報告から、件数はmanifestから）に、採否の節と限界の節を足す。結論は評価報告から計算する：`pass`でも「配備の許可ではない」、`fail`・`inconclusive`・評価なしは**現状維持**（性能が上がらない場合を含む正常な結果）と書く。
- Data Cardはdata contract、split manifestの系譜、EDA profileから作る。EDA profileは**許可リスト**越しに読む（train/devのint・float・boolを識別子形のkeyで）。文字列・入れ子・行・labelは写さない。`acceptance`を含むprofileは拒否する。生のrow・SMS・画像・labelは入力にしない。

### 5. case driver（`report/casedriver.py`）

- caseごとに`setup → doctor → fetch → check → demo → acceptance`。**状態はSQLite台帳**に置く。新しいtable・migrationは作らない（0017はQ02）：各試行は`jobs`（operation `report.case_step`、idempotency key `<label>:<case>:<profile>:<step>#<n>`、pid、exit code、結果としてexit code・秒・RSS・出力のSHA-256）、人の待機と承認は追記専用の`events`（entity `case_step`、kind `waiting_human`/`approved`）。
- `done`のstep（成功した試行がある）は再実行しない。途中でkillされたrunはjobが`running`でpidが無いので、次のrunが`lost`（interrupted）にして**そのstepから**続ける。失敗は`--retry`なしでは再試行せず、中断を含めて1stepあたり最大3試行。kill switchは次のstepの前に止める。
- 人が要る場面（runnerが`waiting_human`を返す、または`approval_before`のgate）で`waiting_human`（exit 75）として止まり、**承認の記録があるまで進まない**。`approve`は`agent`/`service`のroleを拒否する。この承認はdriverが続けてよいという記録であって、release permit（G03）ではない：`make demo`自身がpermitなしには配備しない。
- `make demo`はsupervisorが常駐するので、`CommandRunner`はそのJSON状態行を読む：`waiting_human`ならSIGINTで止めて待機として報告し（reviewページはdemoが動く間だけ立つので、人は別に`factory permit serve`でreview・permit発行する。runbook参照）、配備済みの`running`なら成功として止める。実行はMakefileの入口をprocess groupで起動し、`wait4`でRSSを得る。
- runnerは注入できる（testは速い偽物）。実fetch・network・Claudeはtestで呼ばない。

### 6. offline replay

`offline_env`はPATHから`claude`のあるdirectoryを除き、`ANTHROPIC_*`/`CLAUDE*`を落とし、`FACTORY_NO_NETWORK=1`・`HF_HUB_OFFLINE=1`を立てる。`offline_replay`は子環境から`claude`が見えるなら開始を拒否し、smoke（任意でdemo）を`python -m mlops_factory.cli.main`で再実行して台帳に記録する。

### 7. 実Claudeの費用（`report/claude_spend.py`）

利用者の決定（見積り合計2 USD、ADR-0059）を台帳の予約で守る：scope `report:claude`に`llm_usd_estimated`の上限2.0を置き（それより大きい上限の設定は拒否）、予約はW03の原子的な`used + reserved + amount <= limit`で判定する。2 USD超・0以下の見積り、上限超過、kill switch、費用不明の後の新規予約は拒否し、拒否も監査に残す。使った見積り・model・実行の参照だけを記録し、promptやtranscriptは記録しない。CLIの`--max-budget-usd`はclient側の見積りで請求の上限ではない。実際の呼出しは主セッションが`reserve`と`settle`の間で行う。

### 8. 検証報告（`report/render.py`）

設計（coverage・Card）と実測（Q03・Q01・Q02の証拠JSON、caseごとの縦断、費用）を節で分ける。証拠が無い・読めない節は「未実施」。Q01–Q03の証拠は形式を解釈せず、ファイル名・SHA-256・scalarの値だけを写す。verified以外の行があれば「全要求の完了を示さない」と書く。

## 代替案

- **source digestを緩める**（変更されたfileが無関係なら通す等）：何が無関係かを道具が決めることになり、過大報告の入口になる。緩和は、証拠の側が`code_digest`として責任を持つ経路だけにした。
- **driver専用のtableを足す**：台帳の`jobs`と`events`で足りる。migrationはQ02が持つ。
- **demoの常駐をdriverが保持する**：承認をreviewページで受けるには便利だが、driverの再開・kill・資源の責任が重複する。停止して再実行する方が、状態が台帳にだけある。

## 検証

`tests/unit/test_q04_coverage.py`（S1）と`tests/integration/test_q04_report.py`（S2–S6）。主な反例：改ざん・他task・失敗・偽の`pass`・欠落・done-without-evidence・古いdigestの証拠、agent承認、カナリアを行・label・EDAに置いたcard、`os._exit`で殺したdriver、`claude`を含むPATH、2 USDを超える予約。検査を1つずつ外す変異を入れ、受入testが検出することを確認した（確認の範囲は実装報告に記載）。

## 限界

実Claude・6ケースの縦断・最終の報告は、この道具を使った別の実行であり、このADRの範囲外。`human_decisions.yaml`の確認は記録であり、人が実際に操作した証明ではない（同一UIDのため、`confirmed`をエージェントが書くことをファイル上は防げない。役割の検査は誤記と自己承認の宣言を拒否するだけ）。
