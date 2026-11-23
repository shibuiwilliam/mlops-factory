# ADR-0005: 操作ポリシーとdecision関数

- 状態：採用（2026-11-14、C02）
- 実装：`contracts/policy/operations.yaml`、`contracts/cases/<case>/*.yaml`、`src/mlops_factory/policy/decide.py`

## 決定

- **判定は純関数**：`decide(request, context) -> allow | deny | inconclusive`。token・現行release・route世代・取消済みpermit・kill switch・時刻はすべて`PolicyContext`で渡す。controller、hook、テストが同じ関数を使う。
- **判定順**：未知の操作→deny、認証（actorごとのtoken hashと登録role）→deny、kill switch（停止中に許す操作だけ通す）→deny、role/grant→deny（期限切れgrantは理由を明示）、path（project外・secret・受入データ・保護path・grant範囲外）→deny、egress domain→deny、unknownな契約値→inconclusive、必須証拠の欠損→inconclusive、permitの取消・期限・candidate差替え・対象case・期待する現行release・route世代→deny、rollback先が既知の安全版でない→deny、予算/契約/評価器の変更に新版と独立検査がない→deny。欠損を`allow`にする経路はない。
- **agentの権限**：agentはpolicyのroleに含まれ、かつ有効なstanding grant（または事前許可の`stop`/`rollback`）がある操作だけを行える。`approve_release`・`deploy`・`review`・`change_*`のroleにagentを含めないため、grantを書いても自己承認はできない。grantの付与者がagentである契約は型で拒否する。
- **人が確定する項目**：各ケースのautonomy契約に`human_decisions`（損失の仮定、データ権利の確認、評価閾値、候補ごとの配備許可）をpendingで置く。評価閾値は評価契約のunknown（G01で確定）として、評価と承認だけを止める。
- **初期の包括許可**：agentにケースごとの開発操作（inspect、fetch、submit_trial、get_job、cancel_job、freeze、evaluate、submit_batch、edit_source、egress）を、許可path・domainの範囲で2027-02-14まで付与する。`contracts/**`、`src/mlops_factory/evaluation/**`、`.claude/settings.json`は保護pathとし、agentの`edit_source`を拒否する。
- **bootstrap期間の扱い**：H04（上限付きClaudeループ）までは、Claude Codeを利用者の指示の下で対話的に使い、契約の原案もClaudeが書いた。人が確定すべき項目はすべてpendingのまま残してあり、確定済みとは扱わない。

## 検証

`tests/unit/test_policy.py`：6ケースの契約、認証不足、期限切れ、candidate差替え、現行版・route世代の不一致、許可外path/domain/operation、自己承認、必須証拠欠損、unknown値、kill switch中の停止・既知版復旧、保護変更。
