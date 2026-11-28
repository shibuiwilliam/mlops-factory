# ADR-0075: 回帰taskのverify共通期限を3600秒にする（M10・H13）

- 状態：採用（2026-11-28、H13）。依頼者（人）が決定した：「T10の期限を延長せよ」。
- 関連：[ADR-0033](0033-task-scoped-verification.md)（task単位の検証と全件回帰の分離）、[ADR-0064](0064-final-acceptance-tooling.md)（回帰の限界）、[ADR-0074](0074-claude-code-first-and-console-i18n.md)（M10）、[tasks/H13.yaml](../../../tasks/H13.yaml)、[m10.md](../plan/m10.md)
- この文書は結果を主張しない。T10の実行結果は`tasks/T10.yaml`と`tasks/evidence/T10.json`が正本である。

## 対象

- 実装：`src/mlops_factory/harness/tasks.py`（`DEFAULT_VERIFY_TIMEOUT`、`REGRESSION_VERIFY_TIMEOUT`、`verify_timeout_for(kind)`、`verify(..., timeout=None)`）
- 検査：`tests/unit/test_h13_regression_deadline.py`、`tests/integration/test_harness.py`

## 背景

`factory verify`は、taskの全てのverify commandに共通の1つの期限を課す。既定は1800秒である（`src/mlops_factory/harness/tasks.py`の`verify`）。

M10の回帰T10は、次の2つを走らせる。

- pytest（全階層）
- `factory check`（内部に`pytest-fast`を含む）

実測は次のとおり。

- pytestは約1355秒。
- `factory check`は、最後の実行では期限の残り約444秒で打ち切られた。別に単独で実行すると、約445秒で終わった（うち`pytest-fast`が約443秒。この単独の実行の記録は作業用の置き場にあり、リポジトリの証拠には無い）。
- 合計が約1800秒になる。

T10は5回実行した（このほかに、負荷が下がらず実行を見送った1回がある）。最後の実行では、pytest 6541件と全シナリオ（S1〜S4）が通った。しかし`factory check`が、期限の残り約444秒で打ち切られた（終了コード124）。理由は期限だけである。合格しなかった。

以前のT09も、約1490秒で余裕が小さかった。

## 決定

1. kindが`regression`のtaskのverifyは、全commandに共通の期限3600秒を使う（`REGRESSION_VERIFY_TIMEOUT`）。
2. featureのtaskは1800秒のまま（`DEFAULT_VERIFY_TIMEOUT`）。止まったcommandを早く見つけるための上限を、回帰以外では変えない。
3. 呼び出し側が明示した`timeout`引数は、常にそれが勝つ。
4. 期限は共通の1つである。commandごとの期限には変えない。
5. 期限切れは従来どおり終了コード124で、failとして記録する。成功として扱わない。
6. 期限切れの記録（出力・証拠）は、実際に適用した秒数を述べる。

## 変えないもの

- 評価基準、承認policy、予算上限、契約v1、M5の証拠、CLIの契約。
- 受入評価は実行しない。
- 期限は、候補を合格させるための値ではない。検査が終わるために要る時間である。
- T10のverify command（pytestの引数・`factory check`）は変えていない。変えるのは、共通期限の秒数だけである。

## 結果・限界

- 期限を延ばすと、回帰taskで止まったcommandの検出が最大3600秒遅れる。
- 負荷の高い機械では、3600秒でも足りない可能性がある。その場合はfailのまま残る。静かな機械で単独で実行する。
- `factory check`の`pytest-fast`が、全件のpytestと重複しているかどうかは、この決定では見直していない。別の判断として残す。
- この決定は、T10の合格を保証しない。T10の結果は`tasks/T10.yaml`が正本である。

## 検証

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/unit/test_h13_regression_deadline.py tests/integration/test_harness.py
```

- `tests/unit/test_h13_regression_deadline.py`：定数、kindごとの期限、明示値の優先、期限切れの文言、共通期限の性質。
- `tests/integration/test_harness.py`：verifyの既存の振る舞い。
