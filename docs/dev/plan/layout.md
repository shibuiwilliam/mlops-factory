# ディレクトリ構成

> docs/dev/PLAN.md §3 から分割（2026-11-14）。2026-11-19に、開発用と利用用の分離（[ADR-0066](../adr/0066-separate-dev-and-user-materials.md)）で書き直した。全ファイルの分類は[materials.md](../materials.md)。タスクの状態の正本は`tasks/<ID>.yaml`、一覧は[status.md](status.md)。

凡例：**[利用]** 利用者が工場を動かす・使うために読む／使う、**[開発]** 開発者（とClaude Code）が工場を作る・検証するために使う、**[共有]** 両方が依存する、**[実行時]** 生成物。

```text
mlops-factory/
├── README.md                              [利用] 利用者向けREADME
├── DEVELOPMENT.md                         [開発] 開発者向けREADME
├── CLAUDE.md                              [開発] 開発契約（Claude Codeがルートから読む）
├── LICENSE / Makefile / pyproject.toml / uv.lock / .python-version     [共有]
├── src/mlops_factory/                     [共有] 製品コード。開発用のモジュールへ依存しない（K02）
│   ├── cli/ / contracts/ / control/ / interfaces/ / policy/ / ...      API・契約・台帳・予算
│   ├── data/ / tracking/ / lineage/ / pipelines/ / evaluation/
│   ├── cases/{anomaly,fraud,forecast,recommendation,vision,nlp}/
│   ├── serving/ / batch/ / runtime/ / release/ / abtest/ / feedback/ / labeling/ / approval/
│   ├── monitoring/ / explain/ / obs/ / isolation/ / lifecycle/ / bench/ / report/
│   ├── loops/{experiment,operations}/     利用の2つのループ（L01・L02）
│   ├── harness/ / loops/{dev,factory}/ / testing/                       [開発] タスク検証・hook・開発ループ・test補助
│   └── layout.py                          docs・生成物の配置の定数
├── contracts/                             [共有] ケース契約・policy・schema（保護path）
├── pipelines/<case>/dvc.yaml / params.yaml    [共有] ケース別のDVC pipeline
├── assets/                                [共有] 出典・license・revisionの台帳
├── fixtures/                              [共有] 小さな非機密・再生成可能入力（smokeとtestが読む）
├── tests/{unit,property,integration,scenarios,security}/               [開発]
├── tasks/                                 [開発] タスク定義と完了証拠（保護path）
├── scripts/{user,dev}/                    user：利用の補助、dev：開発の補助
├── .claude/                               [開発] hook・subagent・設定（保護path。秘密を含めない）
├── docs/
│   ├── README.md                          誰が何を読むかの地図
│   ├── user/{guides,runbooks,cards}/      [利用] ケース別手順書・運用のrunbook・Data Card
│   ├── design/                            [共有] 仕様の正本
│   └── dev/{plan,adr,handoff,report,runbooks,research}/ と dev/PLAN.md    [開発]
└── .factory/                              [実行時] Git対象外、すべて実行時生成
    ├── control.sqlite / mlflow/ / data/ / work/
    ├── objects/sha256/ / events/ / reports/ / evidence/
    ├── logs/ / checkpoints/ / quarantine/ / runtime/
    └── operator/                          # nativeでは論理分離に留まる
```

`.factory/operator`という名前自体には隔離能力がない。`isolated` profileでは保護データと鍵をoperator管理の別領域へ移し、candidate/agentの実行主体にmountしない。評価器はソースを固定bundleへexportしてhashを持ち、学習trialの途中で差し替えられないようにする。

動かさないもの：`tasks/`・`contracts/`・`.claude/`・`assets/audit-exceptions.yaml`・`src/mlops_factory/{evaluation,policy,harness,control}/`は、ケース契約の保護pathで、動かすには契約の新しい版と独立した受入検査が要る（ADR-0066）。

Git rootが上位にある場合は上位を初期化し直さず、DVCのsubdirectory利用を検査して設定する。親プロジェクトのPython環境・lockを誤利用しないよう、すべてのwrapperでproject rootを固定する。[DVC init](https://doc.dvc.org/command-reference/init)、[uv project](https://docs.astral.sh/uv/guides/projects/)

## M7で加わった場所（実装済み、[m7.md](m7.md)）

`src/mlops_factory/{orchestration,tuning,tabular,backends,console}/`（製品・共有。分類は`docs/dev/materials.yaml`の`src/**`の規則が覆う）、`console/`（TypeScriptのfrontend。`node_modules`・`dist`はGitに入れない）、`pipelines/<case>/pipeline.yaml`（J04でDVCの`dvc.yaml`・`dvc.lock`を置き換えた）、`.factory/temporal/`・`.factory/tuning/`（実行時）。
