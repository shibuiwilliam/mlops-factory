# ADR-0001: project境界、`.factory`、source snapshot、保存量の計上

- 状態：採用（2026-11-14、B01）
- 関連：docs/design/02-mac-runtime.md、docs/design/10-security.md、docs/dev/plan/layout.md

## 決定

### project rootの検出

`pyproject.toml`に`[tool.mlops-factory] root = true`を持つ最も近い祖先をproject rootとする（`mlops_factory.paths.find_project_root`）。markerのない親のpyprojectは採用しない。`FACTORY_PROJECT_ROOT`で明示した場合もmarkerを検査する。見つからなければ終了コード3で失敗する。すべてのwrapper（Makefile、CLI、hook）はrootへ固定して動く。

現状のGit rootはこのディレクトリ自身で、親Gitはない。親Git配下に置かれた場合、doctorは親の未コミット件数だけを記録して警告し、親へ書き込まない。

### 実行時状態

実行時に生成する状態はすべて`.factory/`（Git対象外）に置く。配置は`FactoryPaths`が唯一の定義である。外部の共有キャッシュ（`~/.cache/uv`等）は勝手に削除しない。

### 保存量の計上

profileの`.factory`上限（3/10/20 GiB）に計上するものを明確にするため、次をproject内の`.factory`へ置く。

| 対象 | 配置 | 理由 |
|---|---|---|
| DVC cache | `.factory/dvc-cache`（`dvc config cache.dir`） | 上限と削除追跡の対象にする |
| 公開モデルの重み | `.factory/models/`（`HF_HOME`を指定） | revision固定・offline利用。共有HF cacheに触れない |
| MLflow DB・artifact | `.factory/mlflow/` | 専用DB |

`.venv`と`~/.cache/uv`は環境でありデータではないため上限に含めず、doctorが別に報告する（B02で実測）。

### source snapshot

`git ls-files --cached --others --exclude-standard`（追跡＋ignoreされていない未追跡）を候補とし、次の規則で除外したものは**理由付きで`excluded`へ列挙する**。黙って除外しない。

| 理由 | 例 |
|---|---|
| secret | `.env*`、`*.pem`、`*.key`、`*credentials*` |
| runtime-state | `.factory/**`、`.dvc/cache/**` |
| cache | `__pycache__`、`.pytest_cache`、`.venv` |
| editor-local | `.vscode/**`、`.idea/**`、`.claude/settings.local.json` |
| data | `*.csv`、`*.parquet`、`*.zip`、`*.safetensors`、`*.pkl`等（`fixtures/`配下の小さな検査用は対象に含める） |
| too-large / symlink | 5 MiB超、symlink |

snapshot digestは`{"schema_version", "files": [{path, sha256, mode}]}`（path順）のcanonical JSONのSHA-256である。Git SHAとdirty有無も併記する。`.vscode/`・`.idea/`は利用者の個人設定である。2026-11-14に利用者が`.gitignore`へ追加したため、通常はGitの候補に現れない。ignoreされていない場合でもsnapshotは`editor-local`として理由付きで除外する。

### `.gitignore`

GitHubのPythonテンプレートにあった`*.manifest`、`*.spec`、`lib/`、`lib64/`は、データmanifest等のproject成果物を黙って隠し得るため削除した。`.factory/`、`.dvc/cache`、`.claude/settings.local.json`を追加した。

### doctorの終了コード

| code | 意味 |
|---|---|
| 0 | blockingな失敗なし（warn/infoは許容） |
| 2 | blockingな失敗あり（RAM不足、空き容量不足、`.factory`上限超過、port使用中、uv/git不在） |
| 3 | project境界エラー |
| 64 | 使い方の誤り（未知のprofile等） |

MPS不在は失敗ではなく`info`（CPU経路が必須のため）。Intel Macは`warn`（vision/nlpは未検証）。port使用中は他プロセスを停止せず失敗とする。doctorは環境変数を出力せず、allowlistの事実だけを出す。

## 検証

`tests/unit/test_paths.py`、`tests/unit/test_snapshot.py`、`tests/integration/test_doctor.py`：異なるcwd、project外、親Git、port使用中、容量不足、MPS不在、Intel、秘密を含む環境変数の非出力。
