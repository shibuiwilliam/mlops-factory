# ADR-0007: 検査の階層、fixture、test double、故障シナリオ台帳

- 状態：採用（2026-11-14、H03）
- 実装：`tests/conftest.py`、`src/mlops_factory/testing/{fixtures,doubles,procs,netguard,fake_claude}.py`、`fixtures/`、`tests/scenarios/catalog.yaml`

## 決定

| 層 | 場所 | marker（自動付与） | 何を確かめるか | 通常の実行 |
|---|---|---|---|---|
| fast | `tests/unit`、`tests/property` | `fast` | 型・規則・性質。子プロセスなし | `make check`（並列） |
| process | `tests/integration` | `process` | 実プロセス・CLI・SQLite・MLflow・DVC | `make test`、`make verify` |
| scenario | `tests/scenarios` | `scenario` | X01–X20の故障注入と回復 | `make test`、`factory scenarios run Xnn` |
| security | `tests/security` | `security` | 権限・隔離・漏洩 | `make test` |
| 有償・外部 | どこでも | `network`、`real_claude` | 実ネットワーク・実Claude | 明示した時だけ |

- markerはディレクトリから自動付与し、`-m fast`等で層を選べる。`make check`/`make verify`は`FACTORY_NO_NETWORK=1`でloopback以外の接続とDNSを遮断し、`network`/`real_claude`を除外する。CI相当の検査にネットワークとClaude認証は不要。
- **並列化**：pytest-xdistで並列に実行する（`make test WORKERS=auto`）。子プロセスを使う検査はtmp領域とランダムportで互いに独立させ、共有するのは読取り専用のproject fileだけにする。時間に依存する検査は短い上限（秒単位）と十分な余裕で書き、ホストが高負荷でも偽の失敗にならないようにする。重いimport（torch、mlflow）はそれを必要とする検査の子プロセスに閉じ込める。
- **fixture**：6ケースの小さな合成look-alike（実レコードを含まない）を`fixtures/`にcommitする。`seed=20261114`から決定的に生成し、`factory fixtures check`と`test_committed_fixtures_match_seed`がbyte単位で一致を検査する。注入した問題（欠損7件、未知カテゴリ3件、重複4件、未来特徴、ラベル未着3件・遅延4件、長文2件、空文・prompt injection・電話番号様文字列、壊れた/偽装/巨大header PNG）は`fixtures/injections.json`に件数とともに記録する。**fixtureは構造と故障経路の検査専用であり、性能の証拠に使わない。**
- **test double**：`FakeClock`（仮想時計。Macのsuspendも表現し、OS時計を変えない）、`FakeTracker`（MLflow相当。停止と「commit後の応答喪失」を注入）、`procs`（ok/fail/hang/heartbeat/孫process/log洪水/SIGTERM無視/RSS増加/device error/SIGKILL自死）、`fake_claude`。
- **故障シナリオ台帳**：`tests/scenarios/catalog.yaml`がX01–X20を所有taskと検査へ対応付ける。未実装は所有taskを明示した`pending`として残し、`factory scenarios run`は`pending`を成功と扱わない（終了コード69）。

## 検証

`tests/unit/test_fixtures.py`（再生成のbyte一致、commit済みとの一致、注入件数、未来特徴、欠測時間、遅延/未着ラベル、取消invoice、壊れた画像、pickleなしnpz、文の境界値、台帳の網羅）、`tests/unit/test_doubles.py`（仮想時計、tracker障害、子プロセスの終了コード、層の選択と有償markerの除外）。

## 追記（2026-11-17、M4：markerなしの全件実行が実Claudeを呼んだ）

- 事実：主セッションが`-m`を付けずに`uv run pytest -n 8 tests`を2回実行し、そのたびに`real_claude`のテスト2件（H02の接続確認、H04の実際の開発loop）が実際のClaude CLIを呼んだ。利用者の承認を得ていない費用である。
  - 2026-11-16 03:51（JST、E04の後の早期の全件実行）：H02 0.161 USD、H04 0.198 USD（どちらもCLIの見積もり）
  - 2026-11-17 23:41（JST、H07の基準の測定）：H02 0.161 USD、H04 0.227 USD
  - 合計で約0.75 USD（見積もり。請求額ではない）。記録は`.factory/evidence/H02/`・`H04/`（`llm-reservations.jsonl`、`real-claude-*.json`、`real-dev-loop-*.json`）にある。H04は2回とも1回の試行で`done`だった。
- 原因：`real_claude`と`network`のテストは、`make test`・`make verify`が`-m "not network and not real_claude"`で外していた。`pyproject.toml`の`addopts`とconftestには既定の除外がなく、`pytest tests`を直接実行すると選ばれた。
- 対策：`tests/conftest.py`が、`-m`の式が無いとき、`real_claude`・`network`のテストにskipを付ける（`explicit_only_reason`）。明示の`pytest -m real_claude ...`では従来どおり実行し、`-m "not ..."`では従来どおり外す。
- 回帰：`tests/unit/test_explicit_only_markers.py`（判定の単体検査と、`--collect-only`で2つの実Claudeのfileの全itemにskipが付くこと。収集だけなのでCLIは呼ばない）。skipを無効にすると失敗することを確かめた。
