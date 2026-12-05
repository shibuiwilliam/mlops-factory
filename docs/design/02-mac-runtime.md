# MacBookの実行条件と資源方針

> CLAUDE.md §3 から分割（2026-11-14）。目的・制約の正本の一部であり、要約はCLAUDE.mdにある。

CPUで完走する経路を必須にする。Apple Siliconのarm64を主対象とし、Intel MacはCPU経路の互換性を確認する。Pythonは3.12系から開始し、対応OS・wheel・依存の成立を初期タスクで確認して固定する。機種、RAM、macOS、空き容量は実行時の`doctor`が測定する。

| プロファイル | 想定機 | Factoryプロセス群のRSS合計目標 | 学習・探索の上限 | 用途 |
|---|---|---|---|---|
| `lite` | RAM 8 GiB以上 | 2 GiB、CPUスレッド2 | 学習1件、1試行10分、1要求3試行・30分 | 小標本で6ケースの工程を確認 |
| `standard` | RAM 16 GiB以上 | 6 GiB、CPUスレッド4 | 学習1件、1試行30分、1要求8試行・120分 | 標準データと比較評価 |
| `extended` | RAM 32 GiB以上 | 10 GiB、CPUスレッド4 | 学習1件、1試行60分、1要求12試行・240分 | 複数seed、画像転移学習の追加検証 |

数値は未実測の初期設計値である。起動前にOS用メモリと最低空き容量5 GiBを残せるか検査し、不足なら明示的に小さいプロファイルを選ぶ。初回セットアップは依存・重みキャッシュ込みで空き15 GiBを推奨する。`.factory`の保存上限は順に3/10/20 GiBとし、超過前に新規実行を止める。外部の共有キャッシュは勝手に削除しない。

PyTorchのMPSは、利用可能性と対象演算を検査した場合だけ選択できる。MPSで失敗した試行を、黙ってCPU上の同一試行として継続しない。CPUでの新しい試行として記録する。Macの通常のLinuxコンテナへPyTorch MPSを透過的に渡せるとは仮定せず、MPS学習はmacOSネイティブで行う。[PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html)、[DockerのGPU対応範囲](https://docs.docker.com/desktop/features/gpu/)

学習と負荷測定は排他にし、常時6モデルを起動しない。一度に1ケース、Blue/Greenの最大2モデルを起動する。深層学習の標準はFP32、DataLoaderのworkerは0から始める。各ライブラリのスレッド数も制限する。Macのスリープ中は処理が進まず、常時稼働やHAは保証しない。

Claude Codeはローカルの開発クライアントだが、モデル利用には外部サービスへの通信が必要になる。ML学習・推論・記録はローカルで動かし、通常の検査と再生デモはClaudeへの接続なしで実行可能にする。外部送信は許可したコード、仕様、秘匿化した集計に限定し、生のSMS、画像、顧客履歴、評価ラベルをプロンプトやツール出力へ載せない。

**M7で加わったprocess（実装済み、Q05で測定）**：Temporalのdev server（loopback）・pipeline worker・管理コンソール（FastAPI）・非同期推論の推論worker（`--jobs on`）。Q05では各成分のpeak RSSの和が883.2 MiBで、lite目標（2 GiB）の43.1％。ただし測定はfixtureの規模で、MLflow・router・supervisorは未測定のため、Factory全体が目標内かは分からない（測った範囲で超過は無い）。収まらない場合は黙って続けず、予算の改定を人の決定として報告する。目標を通すために測定の条件を変えない（[ADR-0067](../dev/adr/0067-m7-plan.md)、[m7-results](../dev/report/m7-results.md) 2・7章）。

**M17で加えたcontainerでの実行（V09で実装、`tasks/V09.yaml`。containerで実行してよい操作は未宣言）**：containerのComputeRunner（`src/mlops_factory/adapters/container/`）は、台帳のjobをこのMacのDocker（Docker DesktopのLinuxのVM、linux/arm64）のcontainerで実行する。jobのmemoryはcontainerのcgroupの上限（swapなし）で縛るが、Docker DesktopのVMのmemoryは、このMacのprofileのRSS合計目標（2/6/10 GiB）には数えない（executorが監視するRSSは手元の監督processの分だけ）。jobごとに手元の監督processが台帳にpidとtokenで記録されるので、台帳にとってcontainerのjobは手元のjobと同じで、予算・`factory stop`・kill switch・`factory reconcile`が同じく効く。学習の同時1件の制約は手元の台帳と制御の側の制約のままで、containerの実行で緩めない。containerでMPSは使わない（MPS学習はmacOSネイティブのまま）。今は、containerで実行してよい操作が1つも宣言されていない（宣言は人の決定）ので、containerでの学習は無く、設定で`container`を選ぶと理由つきで拒否する。動かしたのはこのMac（Apple silicon、Docker Desktop）だけである（[ADR-0084](../dev/adr/0084-m17-versioned-changes.md)、[m17-results](../dev/report/m17-results.md)）。
