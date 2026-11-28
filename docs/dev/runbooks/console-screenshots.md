# Runbook：管理コンソールのスクリーンショットを撮り直す（K12）

対象：`docs/user/guides/images/console/`のPNG。利用者向けの手順書（[console.md](../../user/guides/console.md)）が参照する。
目的：画面が変わったときに、同じ画面・同じ状態の画像を再現できる形で撮り直す。

## 1. 前提

- Node（`console/package.json`の`engines`の範囲）と、取得済みの`console/node_modules`。
- Playwrightのcacheに、このPlaywrightが要るChromium（r1254。`chromium`と`chromium_headless_shell`）があること。**撮影の道具はブラウザを取得しない。** 無ければ`browser_missing`（終了17）で止まる。取得は人が、ネットワークを使って一度だけ行う（`cd console && npx playwright install chromium`）。
- ネットワークは使わない。ブラウザが`127.0.0.1`のコンソール以外へ出す要求は中止され、撮影は失敗する。
- `console/dist`は要らない。道具が毎回、一時ディレクトリへ新しく`npm run build`する（`factory console-e2e`と同じ。オフライン）。

## 2. 撮り直す

```
uv run --frozen python scripts/dev/capture_console_screenshots.py
```

これは次を行う。

1. `factory console-e2e`と同じ合成のfixtureプロジェクトを一時ディレクトリに作る（`build_fixture_project`）。
2. 新しいbundleを作り、`factory console serve --as operator`を空いているloopbackのportで起動する（`prepare_stack`）。
3. `console/scripts/screenshots.mjs`を`node`で実行し、Chromiumで`scripts/dev/capture_console_screenshots.py`の`SHOTS`の一覧どおりに撮る。viewportは1280x800、deviceScaleFactor 1、ライトの配色、timezoneは`Asia/Tokyo`、localeは`ja-JP`。
4. 全部の撮影が成功したときだけ、`docs/user/guides/images/console/`の画像を置き換える。途中で失敗すると、既存の画像は変わらない。
5. コンソールのprocessと一時プロジェクトは、成功・失敗・Ctrl-C・SIGTERMのどれでも必ず消す。

終了コード：0成功、17 `browser_missing`（10〜16は`factory console-e2e`のtoolchainと同じ理由code）、18 `fixture_failed`、19 `server_failed`、20 禁止文字列が画面にあった、21 画面が期待の画面ではなかった。

## 3. 撮影の前の検査（canary）

撮影の前に毎回、ページの可視テキスト・HTML・入力欄の値を調べ、fixtureの禁止文字列が1つでもあれば、その画面の画像を書かずに終了20で止める。禁止文字列は、`FixtureProject.secrets()`（生のSMS・画像・顧客履歴・ラベル・秘密のcanary、操作の主体のtoken、`CANARY-`・`/Users/`・`Traceback`、プロジェクトのpath）と、その長い文字列のbase64・16進・エスケープの形である。ログには文字列ではなく**名前**だけを出す。道具は起動時に自己検査を行う（禁止文字列を含む文章は検出され、含まない文章は通ること）。画像そのものの文字は読めないので、検査は画面のテキストとHTMLに対して行う。

## 4. 画像の一覧

データはすべて**e2eのfixtureの合成データ**であり、実データの画面ではない。日付は撮影の時刻になる。操作の画面（08）は確認の段を開くだけで、確認ボタンは押さない（fixtureの状態は変えない）。

| ファイル | 画面 | 状態 |
|---|---|---|
| `01-getting-started.png` | はじめに（Getting Started） | 日本語の最初の画面 |
| `02-overview.png` | 概要 | 全体の状態（日本語） |
| `03-cases.png` | ケース | ケースの一覧 |
| `04-models-project-selected.png` | モデルと候補 | ヘッダでProjectに`anomaly`を選んだ状態（ProjectとModelの選択が見える） |
| `05-explanation-chip-open.png` | 操作 | 「停止」の説明チップ（ⓘ）をEnterで開いた状態 |
| `06-language-select-en.png` | Overview（英語） | ヘッダの`Language / 言語`の選択（閉じた状態。ネイティブの選択肢の一覧は画像に写らない） |
| `07-operations-open.png` | 操作 | 「操作は開放されています」の帯がある状態 |
| `08-operations-confirm.png` | 操作 | 停止の理由を入力し、確認の段を開いた状態（確認ボタンは押していない） |
| `09-ledger.png` | 台帳 | 予算・job・停止の状態 |
| `10-pipelines.png` | パイプライン | workflowの一覧 |
| `11-pipeline-detail.png` | パイプラインのworkflow | 一覧の最初のworkflowの詳細 |
| `12-search.png` | パラメータ探索 | experimentとstudy（devの値は「楽観的」と示される） |
| `13-inference.png` | 推論 | 件数・遅延・エラー |
| `14-chart-as-table.png` | パラメータ探索 | 「試行のdev値」の図を「表で表示」に切り替えた状態 |
| `15-empty-state-monitoring.png` | 監視とレビュー | データが無いときの表示（fixtureにdrift報告が無く「データなし」） |

fixtureに実データが無い画面（リリースの公開済みの経路、開発loop、非同期job）は、意味のある画像にならないので撮らない（リリースは「経路なし」、監視は「データなし」の表示しか出ない）。

## 5. 制約（検査が見る）

- 画像は幅1280のPNG、1枚250 KB以下、全体で3 MB以下、名前は`NN-英小文字と数字とハイフン.png`（`tests/unit/test_k12_console_screenshots.py`）。
- 1枚が大きくなったら、`scripts/dev/capture_console_screenshots.py`の`SHOTS`で、その画像の`height`を下げる。
- 画像はviewportで切り取る（ページ全体ではない）。画面の主な表が下にある場合は、`SHOTS`の`action`でスクロールする。

## 6. いつ撮り直すか

- コンソールの画面（`console/src/`の表示・配置・文言）を変えたとき。
- `console/src/i18n/messages/`の文言を変えたとき（画像は日本語の画面と、06の英語の画面）。
- 画面の名前・ボタンの名前を変えたとき（`console.md`の本文と画像が食い違わないようにする）。

撮り直したら、画像を目で見て、期待の画面（エラー画面・空白・`not_found`ではない）であることを確かめる。画像の差分は、日付の表示だけが変わるのが通常である。
