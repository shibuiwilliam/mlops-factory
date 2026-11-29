# ADR-0077: 管理コンソールで全ての開発・実験・推論を表示する（M12）

- 関連：[ADR-0073](0073-console-usability.md)（ログインの廃止と認証なしの操作。D-3 の限界）、[ADR-0071](0071-management-console.md)（管理コンソール）、[ADR-0072](0072-console-open-read.md)（閲覧の認証なし）、[ADR-0069](0069-optuna-tuning.md)（探索の値は楽観的）、[ADR-0076](0076-quick-modeling.md)（quick modeling。dev の評価だけの砂場）、[ADR-0066](0066-separate-dev-and-user-materials.md)（開発用と利用用の分離）、[ADR-0033](0033-task-scoped-verification.md)（task単位の検証と全件回帰）
- 仕様：[設計17](../../design/17-management-console.md) の §8。計画：[m12.md](../plan/m12.md)。task：[tasks/H15.yaml](../../../tasks/H15.yaml)

## 状態

提案（実装前）。2026-11-29に、依頼者の依頼により起草した。この文書は結果を主張しない。実装の状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`である。

## 背景

依頼（2026-11-29、依頼者の言葉）：

> quick modelingを含めて、コンソールではmlops factoryで実践したモデル開発や実験、推論等を全て表示して管理、確認できるようにせよ。

現状（調査の結果。コードと文書を読んだ結果で、実行はしていない）：

- quick の run は、コンソールに出ない（コードに quick の扱いが無い）。
- MLflow の実験と run は、コンソールに出ない（コンソールは MLflow を読まない）。
- 実験loop の仮説と結果の中身は出ない（状態と件数だけ）。
- 受入評価の結果と評価報告は、digest だけが出る。
- case run・smoke・demo の報告、データの manifest、Data Card は出ない。
- 推論は集計だけで、要求ごとの記録は設計上出さない。

コンソールは、呼び出し元を認証しない（ADR-0073 D-3）。そのため、操作を足すことは、同じ Mac の任意の process が工場の資源（CPU・予算・保存領域）を使えることになる。依頼の目的は「確認」と「管理」であり、学習や探索の開始は含まれない。そこで、M12 は読み取りの追加を中心にする。

## 決定

1. **読み取りの追加が中心。開始の操作は足さない。** コンソールから学習・探索・quick・batch を開始する操作は足さない。理由は、コンソールが呼び出し元を認証しない（ADR-0073 D-3）ため、開始を足すと、同じ Mac の任意の process（agent の curl を含む）が、CPU・予算・保存領域を使えるようになるからである。policy は保護 path であり、変えない。quick の画面には、読み手が CLI で実行するための**コマンドの文字列**だけを表示し、実行はしない。既存の操作（停止・解除・取消・review の保留・却下）は変えない。開始の操作を足すかどうかは、人の決定として残す。
2. **MLflow は、専用の SQLite（`.factory/mlflow/mlflow.db`）を `mode=ro` で、素の SQL と表の許可リストで読む。** `mlflow` を import しない。理由は、import の時に no-egress の環境変数を設定し、表を作成・移行するおそれがあるからである。Optuna の study DB と同じ前例（`readmodels/search.py`）に従う。タグ・artifact の名前・URI は、許可リストと vocabulary の marker だけを出す。
3. **quick は `manifest.json` と `summary.json` だけを読む。** manifest は digest つきの包みとして検査する。`request.json`・`steps/*.json`・取り込んだ後のコピー（frame）・保存したモデルの中身は読まない。summary.json が持つ列名・クラス名は、vocabulary の形に合うものだけを表示し、合わないものは `text-sha256` の marker にする。生の行・値は出さない。
4. **表示の規則は変えない。** 数値は小数第3位に丸め（`<0.001`。正確な値は title・data-raw）、日時は `yyyy-mm-dd hh:mm:ss (tz)`、dev の値と探索の値は「楽観的」と表示し、測っていない値を 0 や空で描かない。quick の結果に「合格」「配備可」「因果」の語を使わない。quick は、受入・permit・配備・Registry に接続しない旨を、画面に出す（dev only）。
5. **project の範囲。** quick の run と MLflow の experiment は、6ケースに属さない。scope の分類は、一覧が global、詳細が by_id とする。台帳に project の実体は作らない（ADR-0076 決定3と同じ）。
6. **変えないもの。** 評価基準・承認 policy・予算上限・契約v1・M5 の証拠・CLI の契約（コマンド名・終了コード）・保護 path（`evaluation`・`policy`・`harness`・`control`・`tasks`・`contracts`・`.claude`・`assets/audit-exceptions.yaml`）。M12 でも受入評価は実行しない。ブラウザへの保存は、Getting Started の帯の1つだけにする。ログインは無い。

## 検討して退けた案

- **開始の操作を足す案**（コンソールから quick・学習・探索・batch を起動する）。退けた理由：決定1のとおり。コンソールは呼び出し元を認証しないため、開始を足すと、任意の process が工場の資源を使えるようになる。停止・取消などの既存の操作と同じ扱いにはできない（開始は資源を消費する）。
- **MLflow の client を import する案**。退けた理由：決定2のとおり。import の時に環境変数を設定し、表を作成・移行するおそれがある。読み取り専用の接続で足りる。
- **quick の `request.json` も読む案**。退けた理由：決定3のとおり、読む範囲を `manifest.json` と `summary.json` に限り、安全な表示の検査の対象を狭く保つ。`request.json` の中身を表示へ出す必要は、依頼の範囲に無い。

## 結果と限界

- **この ADR は結果を主張しない。** 実装・試験・実行の結果は、`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`が正本である。
- **表示は読み取りだけである。** コンソールからの開始が無いので、quick・学習・探索は、CLI（`factory quick` など）と Claude Code から行う。
- **認証なしの限界は残る**（ADR-0073 D-3）。閲覧だけでも、同じ Mac の任意の process が、表示された内容を読める。M12 で増えるのは閲覧の範囲であり、操作の範囲は増えない。
- **表示の安全は検査で守る。** canary（生の値らしい文字列）の試験を、API・画面・process の出力に対して行う（Y31・Y35・Y38）。試験が通ることは、この表示のすべての経路で安全であることを意味しない。
- 候補の dev 指標の値の出所、評価報告・受入結果の保存の path、MLflow のパラメータの扱い、推論記録の保存の場所は、未確認である（各 task で確かめる）。

## 検証（予定）

この ADR の作成時には、実行の試験を行っていない。M12 の検証は、次の task の試験による（[m12.md](../plan/m12.md) の各 task の検証を参照）。

- H15：planと task の一致、ADR と設計17 の存在（`tests/unit/test_h15_m12_foundation.py`、`tests/unit/test_m12_plan.py`）。
- Y31・Y35・Y38：canary の試験（`tests/security/`）。
- Y38：全画面の閲覧のみの確認（`console/e2e/m12.spec.ts`）。
- T12：全件回帰と `factory console-check`・`factory console-e2e`。

## 人の決定が要るもの

- **開始の操作を足すかどうか。** 本 ADR は足さない。足す場合は、認証（または別の主体の確認）の設計が要る。決定は依頼者が行う。
- **日本語の訳の確認。** 新しい画面の en・ja の文言と用語集（ja）は、人が確認する。
- **M12 の commit。** 作業ツリーは未コミット。
