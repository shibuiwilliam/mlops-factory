# ADR-0083: pluginの実行の環境`project`（工場の固定された環境のsite-packagesを足す）（M16・V06）

- 関連：[ADR-0079](0079-ports-adapters-plugins.md)（ports・adapters・plugins。決定4・7）、[ADR-0076](0076-quick-modeling.md)（Quick modeling）
- 仕様：[設計19](../../design/19-ports-and-plugins.md) §4、[設計18](../../design/18-quick-modeling.md) §7.1・§11.1。計画：[m16.md](../plan/m16.md)のV06

## 状態

採用（2026-12-05）。V06の実装と同時に書いた。実装の状態の正本は`tasks/V06.yaml`と`tasks/evidence/V06.json`で、この文書は結果を主張しない。

## 背景

ADR-0079の決定7は、ライブラリの実証として「quickのモデル族を記述子にし、torchの表形式モデルを別processのpluginで足す（torchは固定済みで、契約も固定fileも変えない）」とした。P09のplugin hostは、子processを`python -I -S -B`で起動する。`-S`はsiteを読み込まないので、venvの`.pth`（起動時に動くcode）が動かない。その代わり、pluginは標準libraryしか使えなかった（設計19 §4の「pluginは当面、標準libraryだけを使える」）。torchのpluginを動かすには、numpyとtorchがpathに要る。

torchは本体の`uv.lock`の依存（arm64）として既に固定されている。pluginごとの別の環境を作ると、torchを2つ入れることになり、本体の`uv.lock`を変えずに作る手段も今は無い。

## 決定

依頼者が2026-12-05に、V06のために保護path（`src/mlops_factory/plugins/host.py`・`manifest.py`）の変更を承認した。その範囲で、次のとおり決めた。

1. **manifestに`environment`を足す**。値は`stdlib`（既定。今までの挙動）と`project`。未知の値はmanifestの検査で拒否する。
2. **`environment`はdigestの対象**である。ただし既定の`stdlib`のときはdigestの本体に含めない。そのため、V06の前のmanifest（toyなど）のdigestは変わらず、許可一覧の承認もそのまま使える。`project`へ切り替えると別の配布物になり、人が許可一覧の承認をやり直す。
3. **`project`のpathはhostが決める**。hostが自分のinterpreterから、venvのsite-packages（`sys.prefix`のpurelib）を求める。venvの中で、hostと同じinterpreterで、`sys.prefix`の下にあるときだけ使う。manifestや環境変数からは取らない。用意できないhostは、読み込む前（admission）に拒否する（`env_not_allowed`）。
4. **子は`-I -S -B`のまま**起動する。`project`のときは、固定の短いcode（`PROJECT_BOOTSTRAP`）を`-c`で渡す。このcodeは、そのdirectoryを1つ`sys.path`の末尾（標準libraryの後ろ）に足し、配置したentry fileを`__main__`として実行する。`.pth`は自動では動かないので、工場自身のパッケージ（editableの`.pth`）は既定のpathに無い。子の環境変数は`stdlib`と同じ最小の集合である。
5. **torchのplugin**（`plugins/torch_tabular/`、id `torch-tabular`）を`environment = "project"`で置く。quickの族`torch_mlp`は組み込みの記述子だが、projectの許可一覧がそのidを載せた実行の間だけ候補になる。実際の許可一覧（`contracts/plugins/allow-list.yaml`）に載せるのは人の決定である。試験は自分の許可一覧を使う。**2026-12-05に依頼者が`torch-tabular`の登録を承認し、そのdigest（`sha256:1f5d84fd…50b7`）で許可一覧に載せた**。pluginのコードかmanifestを変えるとdigestが変わり、承認をやり直すまで族は使われない。

## 結果と限界

- **既定のpathで、強制ではない**。子は本体と同じOSのユーザーのprocessで、OSのsandboxは無い。pluginが自分で`site.main()`や`site.addsitedir(...)`を呼べば、`stdlib`でも`project`でも、工場のパッケージを含め、そのinterpreterが読めるものを読める（V06の独立レビューの試し：両方の環境で`import mlops_factory`ができた）。同じユーザーとして、利用者のfile・鍵・`.factory`・台帳・MLflowも読める（設計19 §4の残る限界のまま）。統制は、人が確認したcodeを、digestで許可一覧に載せることである。
- `project`のpluginは、本体のvenvのpackageの版に縛られる。本体の`uv.lock`を変えると、pluginの動作も変わりうる（配布物のdigestは変わらない）。pluginごとの別の環境は作っていない。
- `-c`で渡すcodeは、hostのsourceの中の文字列の定数である。hostのsourceのAST走査（P09）は、文字列の中の`import runpy`を見ない。このcodeは子の中で、配置したentryを実行するだけで、hostの中では何も読み込まない。
- 呼び出しごとにtorchを読み込むprocessを起動する（Macで1回に数秒）。quickの最終の評価は、permutation importanceの予測を1回のprocessにまとめ、列の数によらず4回のprocessで済むようにした（設計18 §11.1に測定の値）。
- pluginはdevの経路（quick）だけで、受入評価・permit・配備・Registryには使わない（hostは`dev`以外のstageを拒否する。M17まで）。

## 検証

- `tests/integration/test_v06_torch_plugin.py`：`environment`とdigest（既定は同じdigest、`project`は別のdigestで、古い承認では拒否される）、`project`の既定のpathにnumpyがあり工場が無いこと、`site`を自分で動かすと届くこと（限界の記録）、用意できないhostの拒否、torchの族の学習・予測・保存・読込み、boosterと同じ実行で衝突しないこと、最終の評価のprocessの数が列の数によらないこと、kill switchで止まること。
- P09の試験（`tests/unit/test_p09_plugin_host.py`、`tests/security/test_p09_plugin_boundaries.py`）は変えずに通る（toyのdigestは変わらない）。
