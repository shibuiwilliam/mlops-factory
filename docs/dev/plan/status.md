# タスク状態（生成物）

> `uv run factory task status --write`が`tasks/*.yaml`から生成する。手で編集しない。状態の正本は`tasks/<ID>.yaml`、完了証拠は`tasks/evidence/<ID>.json`。

| ID | タスク | 計画 | 状態 | 依存 | 証拠 |
|---|---|---|---|---|---|
| B01 | project境界とMac診断 | [m0.md](m0.md) | done |  | [B01](../../../tasks/evidence/B01.json) |
| B02 | 依存lockとCPUスパイク | [m0.md](m0.md) | done | B01 | [B02](../../../tasks/evidence/B02.json) |
| C01 | 契約とmanifestのschema | [m0.md](m0.md) | done | B02 | [C01](../../../tasks/evidence/C01.json) |
| C02 | case契約と操作ポリシー | [m0.md](m0.md) | done | C01 | [C02](../../../tasks/evidence/C02.json) |
| H01 | コマンドと証拠生成のハーネス | [m0.md](m0.md) | done | B02、C01 | [H01](../../../tasks/evidence/H01.json) |
| H02 | Claude Code adapter・hook・最小権限 | [m0.md](m0.md) | done | C02、H01 | [H02](../../../tasks/evidence/H02.json) |
| H03 | fixtures、故障注入、検査の階層 | [m0.md](m0.md) | done | H01 | [H03](../../../tasks/evidence/H03.json) |
| W01 | 永続台帳と状態遷移 | [m1.md](m1.md) | done | C01、C02、H03 | [W01](../../../tasks/evidence/W01.json) |
| W02 | 制限付きjob executor | [m1.md](m1.md) | done | W01、H01 | [W02](../../../tasks/evidence/W02.json) |
| W03 | 予算予約・費用・停止 | [m1.md](m1.md) | done | W01、W02 | [W03](../../../tasks/evidence/W03.json) |
| W04 | outbox・照合・再起動回復 | [m1.md](m1.md) | done | W01、W02、W03 | [W04](../../../tasks/evidence/W04.json) |
| D01 | 公開資産取得と独自合成取引 | [m1.md](m1.md) | done | C02、H01、H03 | [D01](../../../tasks/evidence/D01.json) |
| D02 | データ契約・分割・時点整合性 | [m1.md](m1.md) | done | D01、C01、H03 | [D02](../../../tasks/evidence/D02.json) |
| D03 | 6ケースのEDA | [m1.md](m1.md) | done | D02 | [D03](../../../tasks/evidence/D03.json) |
| P01 | DVCパイプラインとcache | [m1.md](m1.md) | done | D02、W02、H01 | [P01](../../../tasks/evidence/P01.json) |
| R01 | MLflow TrackingとModel Registry | [m1.md](m1.md) | done | B02、W01、D02 | [R01](../../../tasks/evidence/R01.json) |
| R02 | 候補固定・リネージ・Model Card | [m1.md](m1.md) | done | R01、P01、C01 | [R02](../../../tasks/evidence/R02.json) |
| H06 | サブエージェントによる並列開発のハーネス（追加タスク） | [m1.md](m1.md) | done | H02、H03 | [H06](../../../tasks/evidence/H06.json) |
| U01 | 異常検知の基準・比較・推論 | [m2.md](m2.md) | done | D03、P01、R01 | [U01](../../../tasks/evidence/U01.json) |
| G01 | dev評価と品質ゲート | [m2.md](m2.md) | done | U01、R02、C02 | [G01](../../../tasks/evidence/G01.json) |
| G02 | 固定版の受入評価器 | [m2.md](m2.md) | done | G01、R02、W03 | [G02](../../../tasks/evidence/G02.json) |
| G03 | 人の配備許可と取消 | [m2.md](m2.md) | done | G02、C02、W01 | [G03](../../../tasks/evidence/G03.json) |
| S01 | 共通Predictorとオンライン推論 | [m2.md](m2.md) | done | U01、R02、H01 | [S01](../../../tasks/evidence/S01.json) |
| S02 | 推論イベント・冪等性・durable記録 | [m2.md](m2.md) | done | S01、W01 | [S02](../../../tasks/evidence/S02.json) |
| S03 | バッチ推論と再開 | [m2.md](m2.md) | done | S01、S02、W02 | [S03](../../../tasks/evidence/S03.json) |
| S04 | 起動・停止・再起動の統合 | [m2.md](m2.md) | done | W04、S01、S02、S03、R01 | [S04](../../../tasks/evidence/S04.json) |
| S05 | Blue-Green、route切替、rollback | [m2.md](m2.md) | done | S03、S04、G03 | [S05](../../../tasks/evidence/S05.json) |
| H04 | 上限付きのClaude開発ループ | [m2.md](m2.md) | done | H02、H03、W03、S04 | [H04](../../../tasks/evidence/H04.json) |
| H05 | ハーネスの観測と失敗の回帰化 | [m2.md](m2.md) | done | H04 | [H05](../../../tasks/evidence/H05.json) |
| T02 | M2の全件回帰検査 | [m2.md](m2.md) | done | U01、G01、G02、G03、S01、S02、S03、S04、S05、H04、H05 | [T02](../../../tasks/evidence/T02.json) |
| U02 | 不正検知 | [m3.md](m3.md) | done | D03、G01、G02、S01、S02、S03、S04、U01 | [U02](../../../tasks/evidence/U02.json) |
| U03 | 時系列需要予測 | [m3.md](m3.md) | done | D03、G01、G02、S01、S02、S03、S04、U01 | [U03](../../../tasks/evidence/U03.json) |
| U04 | レコメンデーション | [m3.md](m3.md) | done | D03、G01、G02、S01、S02、S03、S04、U01 | [U04](../../../tasks/evidence/U04.json) |
| U05 | 画像認識 | [m3.md](m3.md) | done | B02、D03、G01、G02、S01、S02、S03、S04、U01 | [U05](../../../tasks/evidence/U05.json) |
| U06 | 自然言語処理 | [m3.md](m3.md) | done | B02、D03、G01、G02、S01、S02、S03、S04、U01 | [U06](../../../tasks/evidence/U06.json) |
| G04 | 受入評価の5ケース対応 | [m3.md](m3.md) | done | G01、G02、G03 | [G04](../../../tasks/evidence/G04.json) |
| U07 | M3の縦断 | [m3.md](m3.md) | done | G04、U02、U03、U04、U05、U06 | [U07](../../../tasks/evidence/U07.json) |
| S07 | 推論記録の入力digestを鍵付きにする（U06のレビューから追加） | [m3.md](m3.md) | done | S02、U06 | [S07](../../../tasks/evidence/S07.json) |
| T03 | M3の全件回帰 | [m3.md](m3.md) | done | G04、U02、U03、U04、U05、U06、U07、S07 | [T03](../../../tasks/evidence/T03.json) |
| S06 | 安定割付とA/B統計判定 | [m4.md](m4.md) | done | S02、S05、U04、U05、U06、G01 | [S06](../../../tasks/evidence/S06.json) |
| S08 | supervisorとrelease controllerのつなぎ（追加タスク） | [m4.md](m4.md) | done | S04、S05 | [S08](../../../tasks/evidence/S08.json) |
| S09 | オンラインのA/B割付と記録の一致（追加タスク） | [m4.md](m4.md) | done | S06、S08、G03 | [S09](../../../tasks/evidence/S09.json) |
| F01 | 遅延ラベルと新しいデータsnapshot | [m4.md](m4.md) | done | S02、S03、U02、U03、U04、U05、U06、W04 | [F01](../../../tasks/evidence/F01.json) |
| F02 | Human-in-the-loopのレビュー画面 | [m4.md](m4.md) | done | F01、G03 | [F02](../../../tasks/evidence/F02.json) |
| L01 | 内側の実験ループ | [m4.md](m4.md) | done | H04、H05、W03、G02、U01、U02、U03、U04、U05、U06 | [L01](../../../tasks/evidence/L01.json) |
| L02 | 外側の運用・診断ループ | [m4.md](m4.md) | done | L01、F01、F02、S06、O02、O03 | [L02](../../../tasks/evidence/L02.json) |
| L03 | 工場自体を改善するループ | [m4.md](m4.md) | done | H05、L01、L02 | [L03](../../../tasks/evidence/L03.json) |
| O02 | ドリフト検知の基盤（追加タスク） | [m4.md](m4.md) | done | D03、S02、S03、G01 | [O02](../../../tasks/evidence/O02.json) |
| O03 | 6ケースのドリフトのユースケースと再生シナリオ（追加タスク） | [m4.md](m4.md) | done | O02、F01、U02、U03、U04、U05、U06 | [O03](../../../tasks/evidence/O03.json) |
| O01 | 製品と工場の可観測性 | [m4.md](m4.md) | done | S04、S06、S09、F01、F02、L01、L02、O02 | [O01](../../../tasks/evidence/O01.json) |
| H07 | テストの実行時間の測定と短縮（追加タスク） | [m4.md](m4.md) | done | S06、S08、S09、F01、F02、L01、L02、L03、O01、O03 | [H07](../../../tasks/evidence/H07.json) |
| T04 | M4の全件回帰検査 | [m4.md](m4.md) | done | S06、S08、S09、F01、F02、L01、L02、L03、O01、O02、O03、E01、E02、E03、E04、H07 | [T04](../../../tasks/evidence/T04.json) |
| E01 | 説明の契約と共通library（追加タスク） | [m4.md](m4.md) | done | U01、G01、R02、S01 | [E01](../../../tasks/evidence/E01.json) |
| E02 | 5ケースの説明単位（追加タスク） | [m4.md](m4.md) | done | E01、G04、U02、U03、U04、U05、U06 | [E02](../../../tasks/evidence/E02.json) |
| E03 | 説明の証拠化と表示（追加タスク） | [m4.md](m4.md) | done | E01、G03、R02 | [E03](../../../tasks/evidence/E03.json) |
| E04 | オンラインの説明（追加タスク） | [m4.md](m4.md) | done | E02、S01、S02 | [E04](../../../tasks/evidence/E04.json) |
| Q01 | crashと整合性の総合試験 | [m5.md](m5.md) | done | S06、F01、L01、L02、O01 | [Q01](../../../tasks/evidence/Q01.json) |
| Q02 | セキュリティとisolated評価profile | [m5.md](m5.md) | done | H02、G02、G03、F02、Q01 | [Q02](../../../tasks/evidence/Q02.json) |
| Q03 | Mac性能・資源・再現性 | [m5.md](m5.md) | done | U01、U02、U03、U04、U05、U06、S05、S06、Q02 | [Q03](../../../tasks/evidence/Q03.json) |
| Q04 | 全ケース受入・runbook・検証報告 | [m5.md](m5.md) | done | H08、Q01、Q02、Q03 | [Q04](../../../tasks/evidence/Q04.json) |
| H08 | harnessの強化（gitの安全な呼出し・bytecode・ネストしたproject）（追加タスク） | [m5.md](m5.md) | done | H01、H04、L03 | [H08](../../../tasks/evidence/H08.json) |
| T05 | M5の全件回帰検査 | [m5.md](m5.md) | done | H08、Q01、Q02、Q03、Q04、T04 | [T05](../../../tasks/evidence/T05.json) |
| K01 | 配置の分離（docs・ルート・scripts）（追加タスク） | [m6.md](m6.md) | done | Q04 | [K01](../../../tasks/evidence/K01.json) |
| K02 | コードの境界（共有部の抽出とtest補助の移設）（追加タスク） | [m6.md](m6.md) | done | K01 | [K02](../../../tasks/evidence/K02.json) |
| K03 | 資料の分類表と混在の防止（追加タスク） | [m6.md](m6.md) | done | K02 | [K03](../../../tasks/evidence/K03.json) |
| K04 | 入口の整理（CLI・文書・Makefile）（追加タスク） | [m6.md](m6.md) | done | K03 | [K04](../../../tasks/evidence/K04.json) |
| T06 | M6の全件回帰検査 | [m6.md](m6.md) | done | K01、K02、K03、K04、T05 | [T06](../../../tasks/evidence/T06.json) |
| Z01 | M7の依存と実行条件の実測（スパイク） | [m7.md](m7.md) | done | K04 | [Z01](../../../tasks/evidence/Z01.json) |
| H09 | M7の土台（snapshot・分類・doctor・Makefile・ルートdir） | [m7.md](m7.md) | done | Z01 | [H09](../../../tasks/evidence/H09.json) |
| C03 | 契約の新版（candidate.v2・experiment契約v2・pipeline仕様・trial.v2） | [m7.md](m7.md) | done | Z01 | [C03](../../../tasks/evidence/C03.json) |
| M01 | 表形式モデルのdependency group（XGBoost・LightGBM）と保存・読込 | [m7.md](m7.md) | done | Z01、C03 | [M01](../../../tasks/evidence/M01.json) |
| M02 | 不正検知にXGBoost・LightGBMの候補を追加 | [m7.md](m7.md) | done | M01、V02、C03 | [M02](../../../tasks/evidence/M02.json) |
| M03 | 需要予測にLightGBM・XGBoostの候補を追加 | [m7.md](m7.md) | done | M01、V02、C03、M02 | [M03](../../../tasks/evidence/M03.json) |
| V01 | 推論backendの選定基準と共通の契約 | [m7.md](m7.md) | done | Z01、C03 | [V01](../../../tasks/evidence/V01.json) |
| V02 | 表形式・推薦・sklearnのbackend実装 | [m7.md](m7.md) | done | V01、M01 | [V02](../../../tasks/evidence/V02.json) |
| V03 | 画像・NLPのbackend実装（PyTorchとONNX Runtimeを測定して選ぶ） | [m7.md](m7.md) | done | V01 | [V03](../../../tasks/evidence/V03.json) |
| V04 | 非同期推論API（job方式）とオンライン・バッチ一致 | [m7.md](m7.md) | done | J05、V02 | [V04](../../../tasks/evidence/V04.json) |
| J01 | Temporalのローカル実行基盤（取得・起動・停止・診断） | [m7.md](m7.md) | done | Z01、H09 | [J01](../../../tasks/evidence/J01.json) |
| J02 | workflow契約・stage activity・stage cache | [m7.md](m7.md) | done | J01、C03 | [J02](../../../tasks/evidence/J02.json) |
| J03 | ケースpipelineのworkflowと台帳の整合 | [m7.md](m7.md) | done | J02 | [J03](../../../tasks/evidence/J03.json) |
| J04 | pipelineの切替とDVCの退役（同値の検査つき） | [m7.md](m7.md) | done | J03、C03、M02 | [J04](../../../tasks/evidence/J04.json) |
| J05 | バッチ推論のworkflow | [m7.md](m7.md) | done | J03 | [J05](../../../tasks/evidence/J05.json) |
| N01 | Optunaの探索基盤（探索空間・study・目的関数） | [m7.md](m7.md) | done | Z01、C03 | [N01](../../../tasks/evidence/N01.json) |
| N02 | 実験loopへのOptuna統合（trialをworkflowで実行） | [m7.md](m7.md) | done | N01、J03 | [N02](../../../tasks/evidence/N02.json) |
| N03 | 探索の証拠・再現・過学習の限界の記録 | [m7.md](m7.md) | done | N02 | [N03](../../../tasks/evidence/N03.json) |
| Y01 | コンソールのbackend基盤（FastAPI・認証・Origin/CSRF・OpenAPI） | [m7.md](m7.md) | done | H09 | [Y01](../../../tasks/evidence/Y01.json) |
| Y02 | コンソールの読取りAPI（既存の領域） | [m7.md](m7.md) | done | Y01 | [Y02](../../../tasks/evidence/Y02.json) |
| Y03 | TypeScriptフロントエンドの基盤（build・型付きclient・配信） | [m7.md](m7.md) | done | Y01、H09 | [Y03](../../../tasks/evidence/Y03.json) |
| Y04 | コンソールの画面（モデル・release・推論・監視・台帳） | [m7.md](m7.md) | done | Y02、Y03 | [Y04](../../../tasks/evidence/Y04.json) |
| Y05 | コンソールの画面（pipeline・探索・非同期job） | [m7.md](m7.md) | done | Y04、J03、N02、V04 | [Y05](../../../tasks/evidence/Y05.json) |
| Y06 | コンソールの操作（停止・再開・取消・permit・review）と監査 | [m7.md](m7.md) | done | Y04、J03 | [Y06](../../../tasks/evidence/Y06.json) |
| Y07 | コンソールの実ブラウザ検査・security検査・利用者向け手順書 | [m7.md](m7.md) | done | Y05、Y06 | [Y07](../../../tasks/evidence/Y07.json) |
| Q05 | M7の故障注入・資源の実測・再現 | [m7.md](m7.md) | done | J04、J05、N03、V03、V04、M02、M03、Y07 | [Q05](../../../tasks/evidence/Q05.json) |
| K05 | M7の文書の整備（結果の記録・利用者向け手順・引継ぎ） | [m7.md](m7.md) | done | Z01、J04、J05、N03、M02、M03、V03、V04、Y07、Q05 | [K05](../../../tasks/evidence/K05.json) |
| T07 | M7の全件回帰検査 | [m7.md](m7.md) | done | Z01、H09、C03、M01、M02、M03、V01、V02、V03、V04、J01、J02、J03、J04、J05、N01、N02、N03、Y01、Y02、Y03、Y04、Y05、Y06、Y07、Q05、K05 | [T07](../../../tasks/evidence/T07.json) |
| H10 | M8の土台（milestone M8・planの検査・v1ガードの更新） | [m8.md](m8.md) | done | K05 | [H10](../../../tasks/evidence/H10.json) |
| Y08 | コンソールのbackend：読取りをセッションなしで許す（書込みは従来どおり） | [m8.md](m8.md) | done | H10、Y06 | [Y08](../../../tasks/evidence/Y08.json) |
| Y09 | コンソールのfrontend：ログインなしで開いて全画面が見える（操作の時だけログイン） | [m8.md](m8.md) | done | Y08 | [Y09](../../../tasks/evidence/Y09.json) |
| Y10 | コンソールの実ブラウザ検査・security検査（認証なし閲覧） | [m8.md](m8.md) | done | Y08、Y09 | [Y10](../../../tasks/evidence/Y10.json) |
| Y11 | コンソール：actor未登録でも閲覧の起動ができる | [m8.md](m8.md) | done | Y08 | [Y11](../../../tasks/evidence/Y11.json) |
| K06 | M8の文書の整備（ADR・設計・利用者向け手順・README・結果の記録） | [m8.md](m8.md) | done | Y08、Y09、Y10、Y11 | [K06](../../../tasks/evidence/K06.json) |
| T08 | M8の全件回帰検査 | [m8.md](m8.md) | done | H10、Y08、Y09、Y10、K06、Y11 | [T08](../../../tasks/evidence/T08.json) |
| H11 | M9の土台（milestone M9・planの検査・v1ガードの更新） | [m9.md](m9.md) | done | K06 | [H11](../../../tasks/evidence/H11.json) |
| Y12 | 表示の整形とtheme（数値・日時・明るい配色） | [m9.md](m9.md) | done | H11 | [Y12](../../../tasks/evidence/Y12.json) |
| Y13 | 説明チップと用語集 | [m9.md](m9.md) | done | H11 | [Y13](../../../tasks/evidence/Y13.json) |
| Y14 | Projectの絞り込み（backend） | [m9.md](m9.md) | done | H11 | [Y14](../../../tasks/evidence/Y14.json) |
| Y15 | Project選択（frontend） | [m9.md](m9.md) | done | Y14 | [Y15](../../../tasks/evidence/Y15.json) |
| Y16 | グラフと図解の部品 | [m9.md](m9.md) | done | Y12 | [Y16](../../../tasks/evidence/Y16.json) |
| Y17 | 各画面へのグラフ・図解の適用 | [m9.md](m9.md) | done | Y13、Y15、Y16、Y18 | [Y17](../../../tasks/evidence/Y17.json) |
| Y18 | 詳細画面と相互リンク | [m9.md](m9.md) | done | Y14 | [Y18](../../../tasks/evidence/Y18.json) |
| Y19 | Getting Startedページ | [m9.md](m9.md) | done | Y13、Y16、Y22 | [Y19](../../../tasks/evidence/Y19.json) |
| Y20 | ログインの廃止と認証なしの操作（backend） | [m9.md](m9.md) | done | H11 | [Y20](../../../tasks/evidence/Y20.json) |
| Y22 | ログインの廃止と認証なしの操作（frontend） | [m9.md](m9.md) | done | Y20 | [Y22](../../../tasks/evidence/Y22.json) |
| Y23 | 実ブラウザ検査・security検査 | [m9.md](m9.md) | done | Y12、Y13、Y14、Y15、Y16、Y17、Y18、Y19、Y20、Y22 | [Y23](../../../tasks/evidence/Y23.json) |
| K07 | M9の文書の整備 | [m9.md](m9.md) | done | Y17、Y19、Y23 | [K07](../../../tasks/evidence/K07.json) |
| T09 | M9の全件回帰検査 | [m9.md](m9.md) | done | H11、Y12、Y13、Y14、Y15、Y16、Y17、Y18、Y19、Y20、Y22、Y23、K07 | [T09](../../../tasks/evidence/T09.json) |
| H12 | M10の土台（milestone M10・planの検査・v1ガードの更新） | [m10.md](m10.md) | done | K07 | [H12](../../../tasks/evidence/H12.json) |
| Y24 | i18nの基盤と言語のプルダウン（shell） | [m10.md](m10.md) | done | H12 | [Y24](../../../tasks/evidence/Y24.json) |
| Y25 | 部品（components・links・scope・format・api）の文言 | [m10.md](m10.md) | done | Y24 | [Y25](../../../tasks/evidence/Y25.json) |
| Y26 | 画面（views）の文言（前半の14画面） | [m10.md](m10.md) | done | Y24 | [Y26](../../../tasks/evidence/Y26.json) |
| Y27 | Getting Startedと説明チップ・用語集（英日） | [m10.md](m10.md) | done | Y24 | [Y27](../../../tasks/evidence/Y27.json) |
| Y29 | 画面（views）の文言（後半の6画面） | [m10.md](m10.md) | done | Y24 | [Y29](../../../tasks/evidence/Y29.json) |
| Y30 | 図（charts）の文言 | [m10.md](m10.md) | done | Y24 | [Y30](../../../tasks/evidence/Y30.json) |
| Y28 | 実ブラウザ検査・security検査（M10） | [m10.md](m10.md) | done | Y25、Y26、Y27、Y29、Y30 | [Y28](../../../tasks/evidence/Y28.json) |
| K08 | 利用者向けの文書をClaude Code中心に改める | [m10.md](m10.md) | done | Y28 | [K08](../../../tasks/evidence/K08.json) |
| K09 | ARCHITECTURE.mdとMLOPS_FACTORY.md | [m10.md](m10.md) | done | K08 | [K09](../../../tasks/evidence/K09.json) |
| H13 | 回帰taskのverify共通期限を3600秒にする（featureは1800秒のまま） | [m10.md](m10.md) | done | K09 | [H13](../../../tasks/evidence/H13.json) |
| K10 | 文書の不整合の修正（印・開発者向けタグ・再試行・古いdocstring・用語集の誤記） | [m10.md](m10.md) | done | K09 | [K10](../../../tasks/evidence/K10.json) |
| K11 | 6文書の図解（Mermaid）と読みやすさの改善（READMEの現状の節を削除） | [m10.md](m10.md) | done | K10、H13 | [K11](../../../tasks/evidence/K11.json) |
| K12 | コンソールのスクリーンショットと操作の解説（console.md） | [m10.md](m10.md) | done | K10、H13 | [K12](../../../tasks/evidence/K12.json) |
| T10 | M10の全件回帰検査 | [m10.md](m10.md) | done | H12、Y24、Y25、Y26、Y27、Y28、Y29、Y30、K08、K09、H13、K10、K11、K12 | [T10](../../../tasks/evidence/T10.json) |
| H14 | M11の土台（milestone M11・planの検査・v1ガードの更新・ADR-0076） | [m11.md](m11.md) | done | K12 | [H14](../../../tasks/evidence/H14.json) |
| A01 | Quick modeling：実行の骨格（run id・入力の安全・上限・排他・kill switch・監査・manifestとcheckpointと再開・結果の型） | [m11.md](m11.md) | done | H14 | [A01](../../../tasks/evidence/A01.json) |
| A02 | Quick modeling：データの理解（label非依存）・screen（label依存）・分割 | [m11.md](m11.md) | done | A01 | [A02](../../../tasks/evidence/A02.json) |
| A03 | Quick modeling：特徴量・ベースライン・候補モデル・指標・ブースターの有無 | [m11.md](m11.md) | done | A01 | [A03](../../../tasks/evidence/A03.json) |
| A04 | Quick modeling：ハイパーパラメータ探索（Optuna）と最終の評価（testは1回） | [m11.md](m11.md) | done | A02、A03 | [A04](../../../tasks/evidence/A04.json) |
| A05 | Quick modeling：MLflowの記録とレポート（Markdown・HTML・JSON） | [m11.md](m11.md) | done | A04 | [A05](../../../tasks/evidence/A05.json) |
| A06 | Quick modeling：実行の統合（pipeline・resume）とCLI（factory quick run|list|show|report） | [m11.md](m11.md) | done | A05 | [A06](../../../tasks/evidence/A06.json) |
| A07 | Quick modeling：シナリオ・セキュリティ・品質の評価（正解のある合成データ） | [m11.md](m11.md) | done | A06 | [A07](../../../tasks/evidence/A07.json) |
| K13 | Quick modeling：文書（利用者の手順書・README・全体像・構成・開発の地図） | [m11.md](m11.md) | done | A07 | [K13](../../../tasks/evidence/K13.json) |
| T11 | M11の全件回帰検査 | [m11.md](m11.md) | done | H14、A01、A02、A03、A04、A05、A06、A07、K13 | [T11](../../../tasks/evidence/T11.json) |
| H15 | M12の土台（milestone M12・planの検査・v1ガードの更新・ADR-0077・設計17のM12節） | [m12.md](m12.md) | done | K13 | [H15](../../../tasks/evidence/H15.json) |
| Y31 | Quick（/quick・/quick/:run）：backend・views・i18n・用語集・試験 | [m12.md](m12.md) | done | H15 | [Y31](../../../tasks/evidence/Y31.json) |
| Y32 | Tracking（MLflowの読取り：/tracking・/tracking/:experiment・/tracking/runs/:run） | [m12.md](m12.md) | done | Y31 | [Y32](../../../tasks/evidence/Y32.json) |
| Y33 | Evaluations（/evaluations・/evaluations/:report）：評価報告と受入の結果の閲覧 | [m12.md](m12.md) | done | Y32 | [Y33](../../../tasks/evidence/Y33.json) |
| Y34 | Developmentの深さ（/development/:loop・Optunaの試行の詳細） | [m12.md](m12.md) | done | Y33 | [Y34](../../../tasks/evidence/Y34.json) |
| Y35 | Data & Reports（/data）：データのmanifest・Data Card・Model Card・報告の状態 | [m12.md](m12.md) | done | Y34 | [Y35](../../../tasks/evidence/Y35.json) |
| Y36 | Inferenceの補完（候補・release・backend別の内訳、job結果の要約、説明の状態） | [m12.md](m12.md) | done | Y35 | [Y36](../../../tasks/evidence/Y36.json) |
| Y37 | Activity（/activity：全実行の時系列）とOverviewの追加 | [m12.md](m12.md) | done | Y36 | [Y37](../../../tasks/evidence/Y37.json) |
| Y38 | M12のe2e・fixture project・security試験 | [m12.md](m12.md) | done | Y37 | [Y38](../../../tasks/evidence/Y38.json) |
| K14 | M12の文書（console.md・設計17・README・MLOPS_FACTORY・ARCHITECTURE・DEVELOPMENT・quick-modeling.md） | [m12.md](m12.md) | done | Y38 | [K14](../../../tasks/evidence/K14.json) |
| T12 | M12の全件回帰検査 | [m12.md](m12.md) | todo | H15、Y31、Y32、Y33、Y34、Y35、Y36、Y37、Y38、K14 |  |
| H16 | M13〜M18の土台（milestoneの追加・planの検査・v1ガードの更新・ADR-0078〜0081・設計19・20） | [m13.md](m13.md) | done | K14 | [H16](../../../tasks/evidence/H16.json) |
| G05 | 人の操作の認証（permit actor-add・resume・human-resume・abandon・acceptance）とagent実行の印の一般化 | [m13.md](m13.md) | done | H16 | [G05](../../../tasks/evidence/G05.json) |
| I12 | 開発の待ち時間の測定の道具と、変更前の基準値 | [m13.md](m13.md) | done | H16 | [I12](../../../tasks/evidence/I12.json) |
| I01 | Vitestのキャッシュと並列数の上限 | [m13.md](m13.md) | done | I12 | [I01](../../../tasks/evidence/I01.json) |
| I02 | コンソールのbuildとブラウザの巡回を、1回の実行につき1回にする | [m13.md](m13.md) | done | I01 | [I02](../../../tasks/evidence/I02.json) |
| I03 | 変異試験を分け、持ち主の変更がある検証と回帰で実行する | [m13.md](m13.md) | done | I02 | [I03](../../../tasks/evidence/I03.json) |
| I04 | lintの断片の試験とVitestの二重実行をまとめる | [m13.md](m13.md) | done | I03 | [I04](../../../tasks/evidence/I04.json) |
| I05 | 回帰の静的検査だけのflagと、単体の試験の分配の見直し | [m13.md](m13.md) | done | I12 | [I05](../../../tasks/evidence/I05.json) |
| I06 | 長い検査の前の1分のpreflight（静的検査と文書の試験） | [m13.md](m13.md) | done | I05 | [I06](../../../tasks/evidence/I06.json) |
| I07 | 検証中の記録（handoff・report・status）の書き込みで不合格にしない | [m13.md](m13.md) | done | I12 | [I07](../../../tasks/evidence/I07.json) |
| I08 | コンソールの画面の登録を1か所の宣言にする | [m13.md](m13.md) | done | I04 | [I08](../../../tasks/evidence/I08.json) |
| I09 | 文書の試験の固定した件数・digest・数値を、コードからの導出にする | [m13.md](m13.md) | done | I08、G05 | [I09](../../../tasks/evidence/I09.json) |
| I10 | tyを併用で導入し、指摘を直す | [m13.md](m13.md) | done | I06、I07、I09 | [I10](../../../tasks/evidence/I10.json) |
| I11 | 型検査のゲートをtyへ切り替え、mypyを外す | [m13.md](m13.md) | done | I10 | [I11](../../../tasks/evidence/I11.json) |
| K15 | コードのコメントとdocstringを英語にし、日本語が戻らない検査を置く | [m13.md](m13.md) | done | I11 | [K15](../../../tasks/evidence/K15.json) |
| T13 | M13の全件回帰検査と、時間の目標の測定 | [m13.md](m13.md) | done | H16、G05、I01、I02、I03、I04、I05、I06、I07、I08、I09、I10、I11、K15、I12 | [T13](../../../tasks/evidence/T13.json) |
| P02 | 層と依存の境界の検査（理由つき許可一覧と、循環の上限を下げる一方向の検査） | [m14.md](m14.md) | done | I11、K15 | [P02](../../../tasks/evidence/P02.json) |
| P03 | 口（ports）のpackage・偽の実装・適合試験のkit | [m14.md](m14.md) | done | P02 | [P03](../../../tasks/evidence/P03.json) |
| P04 | composition rootと、ObjectStore・DataSource・SecretProviderのlocal実装 | [m14.md](m14.md) | done | P03 | [P04](../../../tasks/evidence/P04.json) |
| P05 | packageの循環の解消（固定されたfileを除く） | [m14.md](m14.md) | done | P02 | [P05](../../../tasks/evidence/P05.json) |
| P06 | ComputeRunnerの口（今のexecutorを包む） | [m14.md](m14.md) | done | P04、P05 | [P06](../../../tasks/evidence/P06.json) |
| P07 | ExperimentTrackerとModelRegistryの口 | [m14.md](m14.md) | done | P06 | [P07](../../../tasks/evidence/P07.json) |
| P08 | OrchestratorとServingTargetの口 | [m14.md](m14.md) | done | P07 | [P08](../../../tasks/evidence/P08.json) |
| P09 | pluginのmanifest・host・合成のtoy plugin・許可一覧 | [m14.md](m14.md) | done | P03 | [P09](../../../tasks/evidence/P09.json) |
| T14 | M14の全件回帰検査 | [m14.md](m14.md) | done | P02、P03、P04、P05、P06、P07、P08、P09 | [T14](../../../tasks/evidence/T14.json) |
| G06 | 他のagentの設定とguard・pluginのコードの保護と、実agentの試験を通常の検査から外す登録 | [m15.md](m15.md) | done | P08、P09 | [G06](../../../tasks/evidence/G06.json) |
| G07 | guard protocol（factory.guard/v1）とClaude Codeのtranslator | [m15.md](m15.md) | done | G06 | [G07](../../../tasks/evidence/G07.json) |
| G08 | agent adapterの口とsupervisorの分離（Claude Codeだけ） | [m15.md](m15.md) | done | G07 | [G08](../../../tasks/evidence/G08.json) |
| G09 | 使用量と費用の記録、agent別の予算 | [m15.md](m15.md) | done | G08 | [G09](../../../tasks/evidence/G09.json) |
| G10 | 隔離した作業treeとOSの境界（開発loop） | [m15.md](m15.md) | done | G09 | [G10](../../../tasks/evidence/G10.json) |
| G11 | 指示の正本と、各agent向けのfileの生成（factory agents render） | [m15.md](m15.md) | done | G10 | [G11](../../../tasks/evidence/G11.json) |
| G12 | OpenAI Codexのadapter・translator・設定・偽のCLI | [m15.md](m15.md) | done | G11 | [G12](../../../tasks/evidence/G12.json) |
| G13 | OpenCodeのadapter・translator・設定・偽のCLI（OSの境界を必須にする） | [m15.md](m15.md) | done | G12 | [G13](../../../tasks/evidence/G13.json) |
| G14 | 提案役・開発loop・工場改善loopのagentの指定と、表示・文書の中立化 | [m15.md](m15.md) | done | G13 | [G14](../../../tasks/evidence/G14.json) |
| G15 | 型つき操作のbrokerと、agentをまたぐ並列開発 | [m15.md](m15.md) | done | G14 | [G15](../../../tasks/evidence/G15.json) |
| T15 | M15の全件回帰検査 | [m15.md](m15.md) | done | G06、G07、G08、G09、G10、G11、G12、G13、G14、G15 | [T15](../../../tasks/evidence/T15.json) |
| V05 | quickのモデル族を記述子にする | [m16.md](m16.md) | done | G15 | [V05](../../../tasks/evidence/V05.json) |
| V06 | torchの表形式モデルを別processのpluginとしてquickに足す（ライブラリの実証） | [m16.md](m16.md) | done | V05 | [V06](../../../tasks/evidence/V06.json) |
| V07 | S3互換のObjectStoreのplugin（cloudの実証、偽の転送で試験） | [m16.md](m16.md) | done | P08、P09 | [V07](../../../tasks/evidence/V07.json) |
| T16 | M16の全件回帰検査 | [m16.md](m16.md) | done | V05、V06、V07 | [T16](../../../tasks/evidence/T16.json) |
| V08 | 契約の新しい版（caseの開いたID・device・実行先・pluginを含むcandidate） | [m17.md](m17.md) | done | V06、V07 | [V08](../../../tasks/evidence/V08.json) |
| V09 | Linuxの依存の固定、containerのComputeRunner、cacheの環境の事実の拡張 | [m17.md](m17.md) | done | V08 | [V09](../../../tasks/evidence/V09.json) |
| V10 | caseを記述子とpluginにする | [m17.md](m17.md) | done | V09 | [V10](../../../tasks/evidence/V10.json) |
| V11 | 評価器をservingと固定の表から分け、固定されたPythonのコメントを新しい版で英語にする | [m17.md](m17.md) | done | V10 | [V11](../../../tasks/evidence/V11.json) |
| V12 | cloudの実行基盤（remoteのComputeRunner）の実証 | [m17.md](m17.md) | done | V11 | [V12](../../../tasks/evidence/V12.json) |
| T17 | M17の全件回帰検査 | [m17.md](m17.md) | done | V08、V09、V10、V11、V12 | [T17](../../../tasks/evidence/T17.json) |
| K16 | 英語版の置き場・鮮度の検査・翻訳の規則 | [m18.md](m18.md) | done | H16 | [K16](../../../tasks/evidence/K16.json) |
| K17 | 利用者の入口の英語版（README・getting-started・全体像） | [m18.md](m18.md) | done | K16 | [K17](../../../tasks/evidence/K17.json) |
| K18 | 利用者向けの手順書とrunbookの英語版 | [m18.md](m18.md) | done | K17 | [K18](../../../tasks/evidence/K18.json) |
| K19 | 設計文書の英語版 | [m18.md](m18.md) | done | K16、G15、V06、V07 | [K19](../../../tasks/evidence/K19.json) |
| K20 | 開発者向けの文書の英語版（DEVELOPMENT・ARCHITECTURE・開発の入口） | [m18.md](m18.md) | done | K16、G15、V06、V07 | [K20](../../../tasks/evidence/K20.json) |
| T18 | M18の全件回帰検査 | [m18.md](m18.md) | done | K16、K17、K18、K19、K20 | [T18](../../../tasks/evidence/T18.json) |
| H17 | M19〜M22の土台（milestoneの追加・planの検査・v1ガードの更新・ADR-0085〜0088） | [m19.md](m19.md) | done | K20 | [H17](../../../tasks/evidence/H17.json) |
| K21 | 利用者向け文書の依頼の型を、コマンドを書かない自然な依頼にする | [m19.md](m19.md) | done | H17、H23 | [K21](../../../tasks/evidence/K21.json) |
| G16 | 自然な依頼からケースの手順を実行するproject skill（factory-case） | [m19.md](m19.md) | done | K21 | [G16](../../../tasks/evidence/G16.json) |
| D04 | 固定モデルの取得の検査を直す（版の照合、tokenを送らない） | [m19.md](m19.md) | done | H17、H23 | [D04](../../../tasks/evidence/D04.json) |
| Y39 | 実行状況の軽い読み取り（実行中、または直近の失敗と完了） | [m19.md](m19.md) | done | H17、H23 | [Y39](../../../tasks/evidence/Y39.json) |
| Y40 | ヘッダの下の実行状況の欄（資源の画面へのリンクつき、en・ja） | [m19.md](m19.md) | done | Y39 | [Y40](../../../tasks/evidence/Y40.json) |
| Y41 | 外部リンクの部品と、MLflowのexperiment・run・モデル版へのリンク | [m19.md](m19.md) | done | Y40 | [Y41](../../../tasks/evidence/Y41.json) |
| Y42 | Temporalのworkflowへのリンク（pipeline・tuning・非同期の推論job） | [m19.md](m19.md) | done | Y41 | [Y42](../../../tasks/evidence/Y42.json) |
| Y43 | M19のコンソールの仕様と手順書、実ブラウザの検査 | [m19.md](m19.md) | done | K21、Y40、Y42 | [Y43](../../../tasks/evidence/Y43.json) |
| T19 | M19の全件回帰検査 | [m19.md](m19.md) | done | H17、K21、G16、D04、Y39、Y40、Y41、Y42、Y43 | [T19](../../../tasks/evidence/T19.json) |
| V13 | case idの対応の一本化（旧名と新名の表。挙動は変えない） | [m20.md](m20.md) | done | D04、G16、Y43 | [V13](../../../tasks/evidence/V13.json) |
| V14 | 評価器：holdoutの識別を引き継ぎ、人の再固定のcommandを足す | [m20.md](m20.md) | done | V13 | [V14](../../../tasks/evidence/V14.json) |
| V15 | 新しいcase idの契約と型（contracts/cases/<case>_demo、旧記録の読取り） | [m20.md](m20.md) | done | V14 | [V15](../../../tasks/evidence/V15.json) |
| V16 | 6ケースのpackage・pipeline・登録を<case>_demoに切り替える | [m20.md](m20.md) | done | V15 | [V16](../../../tasks/evidence/V16.json) |
| V17 | CLI・Makefile・コンソールなど利用者の面を新しい名前にする | [m20.md](m20.md) | done | V16 | [V17](../../../tasks/evidence/V17.json) |
| V18 | 改名の文書と作業ルール（日本語・英語版・CLAUDE.md・AGENTS.md） | [m20.md](m20.md) | done | V17 | [V18](../../../tasks/evidence/V18.json) |
| T20 | M20の全件回帰検査 | [m20.md](m20.md) | done | V13、V14、V15、V16、V17、V18 | [T20](../../../tasks/evidence/T20.json) |
| D05 | Hugging Faceの許可一覧・ライセンスの関門・inspect・fetch | [m21.md](m21.md) | done | V18 | [D05](../../../tasks/evidence/D05.json) |
| D06 | 取り込んだ表形式のdatasetをquickで使う | [m21.md](m21.md) | done | D05 | [D06](../../../tasks/evidence/D06.json) |
| D07 | 固定したencoderで文章の列を埋め込むpluginと、quickからの利用 | [m21.md](m21.md) | done | D06 | [D07](../../../tasks/evidence/D07.json) |
| D08 | Hugging Face取込みの仕様・手順書と、実接続の確認の記録 | [m21.md](m21.md) | done | D07 | [D08](../../../tasks/evidence/D08.json) |
| T21 | M21の全件回帰検査 | [m21.md](m21.md) | done | D05、D06、D07、D08 | [T21](../../../tasks/evidence/T21.json) |
| A08 | 目的の整理と、目的変数なしのデータ調査（factory discover init・profile） | [m22.md](m22.md) | done | V18 | [A08](../../../tasks/evidence/A08.json) |
| A09 | 施策の案の検査と、人が選ぶ関門（discover propose・decide） | [m22.md](m22.md) | done | A08 | [A09](../../../tasks/evidence/A09.json) |
| A10 | 表形式の雛形：scaffold・evaluate・report（quickへの橋渡し） | [m22.md](m22.md) | done | A09 | [A10](../../../tasks/evidence/A10.json) |
| A11 | 推薦の雛形（user・item・時刻、人気順・item cosine・SVD、時間分割） | [m22.md](m22.md) | done | A10 | [A11](../../../tasks/evidence/A11.json) |
| A12 | 目的の形の依頼を受けるskill（discover-measures）と作業ルールの入口 | [m22.md](m22.md) | done | A11 | [A12](../../../tasks/evidence/A12.json) |
| A13 | 設計21と手順書、合成データでの通しの例（日本語・英語版） | [m22.md](m22.md) | done | A12 | [A13](../../../tasks/evidence/A13.json) |
| T22 | M22の全件回帰検査 | [m22.md](m22.md) | done | A08、A09、A10、A11、A12、A13 | [T22](../../../tasks/evidence/T22.json) |
| H18 | M23の土台（milestoneの一覧の一元化・件数の固定の解消・planの検査の汎用化・ADR-0089） | [m23.md](m23.md) | done | H17 | [H18](../../../tasks/evidence/H18.json) |
| H19 | 検証レーン（verify --lane と done --at） | [m23.md](m23.md) | done | H18 | [H19](../../../tasks/evidence/H19.json) |
| H20 | 失敗した試験だけの直列の再実行（不安定な試験の記録） | [m23.md](m23.md) | done | H19 | [H20](../../../tasks/evidence/H20.json) |
| H21 | 変更の影響を受ける試験だけを実行する（make test-changed） | [m23.md](m23.md) | done | H18 | [H21](../../../tasks/evidence/H21.json) |
| H22 | CLIの新しいcommandを別のmoduleとして足せるようにする | [m23.md](m23.md) | done | H18 | [H22](../../../tasks/evidence/H22.json) |
| H23 | 手順書とagent定義の更新、実測の報告 | [m23.md](m23.md) | done | H20、H21、H22 | [H23](../../../tasks/evidence/H23.json) |
| T23 | M23の全件回帰検査 | [m23.md](m23.md) | done | H18、H19、H20、H21、H22、H23 | [T23](../../../tasks/evidence/T23.json) |

集計：done 239、todo 1
