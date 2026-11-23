# ADR-0047: 推論記録の入力digestを鍵付き（HMAC-SHA256）にする

- 状態：採用（2026-11-15、S07）。2026-11-16のレビュー指摘を反映した（末尾「レビュー修正」）。
- 実装：`src/mlops_factory/serving/records.py`
  - `DigestKey`、`RecordDigester`（`ensure`・`current`・`pin`・`for_key_id`）、`DigestKeyUnavailable`、`digest_key_of`、`latest_key_id`
  - `rotate_digest_key`と、その入口`python -m mlops_factory.serving.records rotate-digest-key [--old-key-lost]`
  - `PredictionStore`の予約・照合・event
- 検査：`tests/security/test_record_digests.py`
  - S07-S1〜S3の3件
  - レビュー修正の2件
- 前提：ADR-0025（推論記録、S02）、ADR-0004（canonical JSON）、docs/design/10-security.md
- 変更していないもの：共有interface・契約（`PredictionEvent`、`InputRef.digest: Digest`）、migration
- 主セッションが統合時に変更したもの（S07の範囲外のfile）：
  - `serving/app.py`：`InferenceOutcome.input_digest`のcommentと、誤り表の`idempotency_key_digest_changed`の行
  - `control/db.connect`：WAL切替の再試行
  - ADR-0025：追記
  - S02・S05の検査3か所：鍵付きのdigestと比べるように変更

## 背景

U06のレビューで、S02の記録が入力の素のSHA-256（`digest_json`）を残すことが分かった。

- 要求単位：`prediction_requests.input_digest`
- record単位：`PredictionEvent.input_ref.digest`（exportしたJSONLにも残る）

短いSMS本文や公開コーパスの本文は、辞書の各文をcanonical JSONにしてSHA-256を計算すれば、一致を探して逆引きできる。nlpでは、digestが生本文の指紋として働く。そのため「本文を保存せず、Claude・log・ツール出力へ載せない」という10-securityの規則が、実質的に破れていた。

## 決定

### digest

- 計算：`HMAC-SHA256(key, label + "\n" + canonical JSON)`。labelで用途を分け、互いに同じ入力にならないようにする。
  - 鍵id：`mlops-factory/record-digest/key-id/v1`
  - 要求：`mlops-factory/record-digest/request/v1`（recordsの配列）
  - record：`mlops-factory/record-digest/record/v1`（1つのrecord）
- 鍵id：`HMAC(key, 鍵idのlabel)`の先頭16 hex。鍵を明かさずに鍵の版を区別する。
- 要求の行（`prediction_requests.input_digest`）：`hmac-sha256:<鍵id>:<64 hex>`。
  - 列はTEXTで制約がないので、migrationを足さずに鍵の版を行ごとに残せる。
  - `PredictionRecord.digest_key_id`で読める。
- event（`input_ref.digest`）：契約の`Digest`型（`sha256:<64 hex>`）は変えられない。
  - 値はHMACで、形だけを契約に合わせる。この`sha256:`は素のSHA-256を意味しない。
  - どの鍵のHMACかは`input_ref.uri`の末尾に書く：`urn:mlops-factory:online-input:<試行id>:<index>:hmac-sha256:<鍵id>`。
- 同じ鍵なら、同じ入力は同じdigestになる（決定的）。冪等keyの照合はS02と同じに働く。
  - 同じkeyで別の入力は409 `idempotency_key_reused`。
  - 同じkeyで同じ入力は、保存した応答を返す。
- 鍵を持つ側（operator。例：成熟labelをeventへ突合するjudge）は、`RecordDigester.for_paths(paths).record_digest(record)`で再計算する。
  - 交換前の鍵のdigestは`RecordDigester.for_key_id(paths, <uriの鍵id>)`で再計算する。

### 鍵fileと検査

- 場所：`.factory/operator/keys/record-digest.key`（operator領域）。
  - `PredictionStore.open(path)`は`<pathのdirectory>/operator/keys/`を使う。`digest_key=`で明示もできる。
  - `**/*.key`はpathrulesの秘密globに当たるので、agentのhookは読み書きを拒否する。
- 書き方（`_install_key`）：
  - 32 byteの`secrets.token_bytes`を、一時名に0600で書いてfsyncする（`O_EXCL|O_NOFOLLOW`、`fchmod`）。
  - 作成は`os.link`で本名へ結ぶ。linkは既存fileを置き換えないので、同時に起動した複数のworkerのうち最初の1つの鍵だけが残る。
  - 交換は`os.replace`で行う。
  - directoryは0700で作る。既存のdirectoryにgroup/otherの権限があれば外す（緩めはしない）。directoryもfsyncする。
- 読込みの検査（`_read_key`）：次のどれかに反すれば`DigestKeyUnavailable`とする。
  - symlinkでない（`O_NOFOLLOW`）、regular fileである。
  - 所有者が自UIDで、group/otherの権限がない。
  - ちょうど32 byteである。
  - directoryが自UIDのもので、group/otherが書き込めない。
- 要求ごと（`RecordDigester.current`）：fileとdirectoryの`stat`（inode・mode・所有者・size・時刻）を見る。前回の検査時と同じなら記憶した鍵を使い、違えば検査し直す。
- メモリ上の鍵は`DigestKey`の中だけにある。reprは鍵idだけを示し、pickle/copyは`TypeError`になる。

### 鍵が変わるのは明示した手順だけ（レビュー修正1）

- **作成**：storeを開くとき（`ensure(latest)`）、次の両方を満たすときだけ鍵を作る。
  - 鍵fileが無い。
  - 鍵付きのdigestを持つ行が1つも無い（`latest_key_id`がNone）。新しいproject、またはS02の素のdigestだけを持つprojectがこれに当たる。素のdigestの行がある場合は、その件数をwarningで出す。
- **鍵付きの行があり、鍵が無い・使えない**：storeは開かない（`DigestKeyUnavailable`。workerは74で起動しない）。
  - 新しい鍵は作らない。
  - 誤り文は、最新の行の鍵idと、復旧の手順（鍵fileを戻す、または`--old-key-lost`での交換）を示す。
- **固定（pin）**：storeは開いたときの鍵idに固定される。
  - 稼働中のworkerは、別の鍵idの鍵へ移らない。fileが別の鍵に置き換わると、`reserve`が503 `record_unavailable`を返す。
  - 固定した鍵が戻れば、その次の要求から記録を再開する。
- **開くときの照合**：鍵fileの鍵idが最新の鍵付きの行の鍵idと違う場合、次のどちらかのときだけ開く。
  - その鍵idの鍵が交換で退避されている（`keys/retired/<id>.key`が、その鍵を持つ）。
  - 喪失として記録されている（`keys/retired/<id>.lost`）。
  - それ以外（手で置いた別の鍵、別projectの鍵の誤コピー）は開かない。

### operatorの交換手順

1. `python -m mlops_factory.serving.records rotate-digest-key`を実行する（`rotate_digest_key(paths)`）。主セッションへ`factory`のCLIへの追加を依頼してよい。
   - 今の鍵を`keys/retired/<旧id>.key`へhard linkで退避する（0600、directoryは0700）。
   - 新しい鍵を一時名に書き、`os.replace`で置き換える。
   - 出力は`{"retired_key_id", "key_id", "restart_workers"}`で、鍵idだけを含む。
   - 途中で止まった場合は、再実行すればよい。退避済みで同じ鍵ならそのまま進む。
2. workerを再起動する。それまで稼働中のworkerは古い鍵に固定されたまま、503を返す（記録は混ざらない）。
3. 再起動の後：
   - 新しい要求は新しい鍵idを持つ。
   - 旧鍵の冪等keyへの再送は409 `idempotency_key_digest_changed`になる（新しいkeyで送り直す）。
   - 旧eventのlabel突合は、uriの鍵idから`RecordDigester.for_key_id`で退避した鍵に届く。
4. 鍵を失って戻せない場合だけ：`rotate-digest-key --old-key-lost`を使う。
   - 鍵fileが無いときに限り受け付ける。
   - 最新の行の鍵idを`keys/retired/<id>.lost`として記録し、新しい鍵を作る。
   - 失った鍵のdigestは二度と再計算できない（`for_key_id`は`DigestKeyUnavailable`）。
5. 退避した鍵を意図して消せば、そのdigestは再計算できなくなる（暗号学的な消去）。
   - 新しい鍵で行が記録される前に消すと、最新の行の鍵が退避済みでなくなる。その場合、storeは開かない。

### 失敗の扱い（fail closed）

- storeを開くとき、次の場合は開かない（`DigestKeyUnavailable`は`RecordUnavailable`の派生）。workerは`EXIT_RECORDS`（74）で起動しない。
  - 鍵を読めない・作れない。
  - 上の規則で作ってはならない。
  - 照合に合わない。
- 稼働中に次のことが起きた場合：
  - 対象：鍵が消えた、権限が緩んだ、長さが違う、symlinkになった、読めない、directoryを他者が書けるようになった、別の鍵に置き換わった。
  - `reserve`が`DigestKeyUnavailable`を出し、appは503 `record_unavailable`を返す。保存済みの再送も503になる（入力を比べられないため）。
  - 予約も推論も行の書込みもしない。素のdigestへは戻らない。要求の処理中に鍵を作ることもない。
- 誤り文とlogに出すのは、鍵fileのpath・鍵id・理由（missing、mode、長さ等）だけで、鍵は含めない。

### 既存の行

- 既存の行は書き換えない。S02の素のdigest（`sha256:<hex>`）のまま残り、event JSONも追記専用のままである。
- 照合：保存された行の鍵id（素のdigestなら「なし」）が今の鍵idと違う場合、入力を比べられない。
  - 409 `idempotency_key_digest_changed`（"use a new key"）とし、再送（`ok`）も引継ぎ（`reserved`/`failed`）もしない。
  - この判定は`idempotency_key_reused`の判定より先に行う。
  - そのため、変更・交換をまたいだ冪等keyの再送は黙って通らない。
  - 未完了の古い行はbundleを参照し続け、`expire_stale`（24時間）で`expired`になる。

### 同時起動のWAL切替

- 当初（S07の最初の版）：records.pyの`connect_control`で`control.db.connect`全体を再試行していた。
  - X08の2 worker同時起動で、`PRAGMA journal_mode=WAL`が"database is locked"で落ちることがあった。変更前のcodeでも8回中3回再現した。
- 問題：レビューで、再試行のたびに通常のbusy timeoutを待つため、待ちが掛け算になると分かった（1秒のtimeoutで約30秒、15秒で約400秒）。
- 今：主セッションが`control/db.connect`の中で、WAL切替だけを200 msの短いbusy timeoutで再試行するようにした。その後は通常のtimeoutに戻る。records.pyは`connect`を直接呼び、`connect_control`は削除した。

## 検討した代替案

- **行ごとのランダムなsalt**：同じ入力が別のdigestになり、冪等keyの照合もlabelの突合もできない。
- **素のdigestを残し、鍵付きdigestを併記する**：辞書逆引きの問題が残る。
- **digestを保存しない**：冪等keyの照合（同じkeyで別の入力は409）と、eventの入力参照ができなくなる。
- **鍵をDBや環境変数に置く**：
  - DBは記録と同じ場所にあり、exportやbackupに乗る。
  - 環境変数は子プロセスやlogへ漏れやすく、workerごとに違う鍵になり得る。
  - そこでoperator領域のfileにした。
- **契約の`InputRef`に`digest_alg`/`key_id`を足す**：共有契約の変更（C01）になる。uriの末尾で表し、契約の変更は将来の版に任せた。
- **鍵が無ければ、storeを開くたびに作る**（S07の最初の版）：レビューで次の問題が再現した。そこで、鍵付きの行がある間は作らないことにした。
  - 鍵を隠した間に別のworkerが新しい鍵を作ると、稼働中のworkerも次の要求から新しい鍵へ移った。
  - その間の行は、元の鍵を戻した後にlabel突合で再計算できなくなった。
- **稼働中のworkerがfileの変化に追従して新しい鍵へ移る**：交換の途中で鍵の系列が混ざる。固定して503とし、再起動を交換の手順に含めた。
- **鍵が無いときは素のdigestで記録を続ける**：S07の目的に反する。
- **migrationで`digest_key_id`列を足す**：`control/migrations`は共有でS07の範囲外にある。digestの文字列に埋め込めば足りる。
- **鍵idを鍵のSHA-256や鍵の一部にする**：一部は鍵そのものを漏らす。そこで、鍵の素のhashをどこにも置かない、固定labelのHMACを選んだ。

## 限界

- **`native_logical`（native profile）**：agentと同じUIDで動くので、file mode 0600とhookの拒否は論理的な分離にすぎない。
  - 同じUIDのプロセスは鍵（退避した鍵も）を読め、読めば辞書逆引きができる。
  - 守れる相手は「記録・export・log・Claude向けの出力だけを見る者」であり、同じUIDの悪意ある主体ではない（10-security）。
  - isolated profileでは、鍵をcandidateやagentの実行主体へ渡さないことが前提になる（未検証）。
- **鍵を持つ者には効かない**：低エントロピーの入力は、鍵があれば辞書×HMACで当てて確かめられる。HMACが効くのは、鍵を持たない者に対してだけである。
- **推測の確認器になる（レビュー指摘5）**：digestは決定的である。workerへPOSTでき、かつexportやDBを読める者は、候補の文を送れば、返る記録のdigestを保存済みのdigestと比べられる。
  - 鍵なしで、1件ずつ推測を確かめられる。
  - 防ぐには、推論の入口と記録の閲覧を別の主体に分ける必要がある（POSTの件数制限や認証は未実装）。
  - loopbackと同一UIDのnative profileでは、両方を持つ主体を区別できない。
- **鍵の喪失**：鍵付きの行がある間は、鍵を失うとstoreが開かない。
  - 復旧は鍵fileを戻すか、`--old-key-lost`で喪失を記録して新しい鍵へ移るかのどちらか。
  - 後者では、古いdigestは再計算できず、古い冪等keyの再送は409になる。
  - 鍵のbackupは未実装（operatorの手作業）。
- **交換**：workerの再起動が必要で、それまで稼働中のworkerは503を返す。交換をまたぐ冪等keyは409になる。
- **手作業の鍵**：鍵付きの行が1つも無いprojectに、operatorが手で置いた鍵は、そのまま使われる。照合するのは、最新の鍵付きの行の鍵idだけである。
- **eventのdigestの形**：`input_ref.digest`は契約上`sha256:`の形で、値がHMACであることはuriの末尾でしか分からない。uriを読まずに`digest_json(record)`と比べる利用者は一致を得ない（不一致なので安全側）。
- **対象外のdigest**：
  - batchの`input_digest`（入力fileのSHA-256、S03）と、他のlineageのdigestは対象外である。1行だけのbatch入力fileなら、同じ理由で当てられ得る（content addressingに使うので鍵付きにしていない）。
  - `explain/units.py`の`request_digest`は、`LocalExplanation.input`に素の`digest_json(request)`を入れる（レビュー指摘4）。今は呼出し元へ返すだけで保存しない。説明の記録を保存するタスク（E04）は、`RecordDigester`の鍵付きdigestを使わなければならない。
  - app.pyの非予約recorder（S01の継ぎ目だけを実装したもの）には、今も素の`digest_json(records)`が渡る（commentに明記済み）。本番のworkerは`PredictionStore`を使うので、この値は保存されない。
  - S07より前の行は、素のdigestのまま残る。
- **鍵fileの改ざん**：同じUIDが鍵fileを別の32 byteに置き換えると、稼働中は503、開くときは拒否になる。ただし、最新の行の鍵を退避済みの鍵へ差し替える細工までは検出しない。
- **crashの残り**：鍵の作成・交換の途中でprocessが落ちると、keys directoryに一時file（`.record-digest.key.<pid>.<乱数>.tmp`、0600）が残り得る。使われはしないが、自動では消さない。
- **費用**：要求ごとに`stat`を2回呼ぶ。開くときは、最新の鍵付きの行を1件読む（`ORDER BY rowid DESC LIMIT 1`）。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/security/test_record_digests.py`（5件）。

- 入力は短い合成文（コーパスのSMSではない）を、nlpの形`{"text": str}`で送る。
- 期待するdigestは、実装を使わずに検査の側で計算する。鍵fileのbytesから、上の枠組み（`hmac.new(secret, label + b"\n" + canonical, sha256)`、鍵idは`HMAC(secret, 鍵idのlabel)[:16]`）で求める。
- 漏れの検査は、鍵（交換したものを含む）の任意の8 byteの窓を探す。
  - 形：生のbytes、hex（大小）、base64・urlsafe・base32、鍵全体のbase64の11文字の窓、repr。
  - 探す場所：DBの全table、`.factory`以下の全file（keys directory以外。WAL・exportを含む）、uri、log、誤り文、応答、CLIの出力。

### S1 `test_record_digests_resist_dictionary_lookup`

- 次のすべてが、鍵fileから計算したHMACと一致する。
  - 要求の行、`PredictionStore.get`の値、recorderへ渡る`InferenceOutcome.input_digest`
  - eventとexportの`input_ref.digest`
  - uriの鍵id、logに出た鍵id
- 鍵を持つ側の`record_digest`/`request_digest`も、保存値と一致する。
- 同じ文は同じdigest、違う文は違うdigestになる。
- 攻撃者の辞書（検査で1,000件を超えることを確かめる）のどれとも一致せず、DBとexportの文字列にも現れない。辞書の作り方：
  - 辞書の全文と実際に送った要求を、素のSHA-256の各形にする。
  - さらに、保存された公開値（鍵id、uri、candidate等）とADRのlabelだけで鍵付けしたSHA-256/HMACの各形にする。
- 別projectの鍵では、同じ文のdigestが一つも一致しない。
- 鍵idは鍵のhexの一部でも、鍵の素のSHA-256の先頭でもない。鍵の8 byteの窓はどこにも無い。

### S2 `test_idempotency_still_detects_a_different_input`

- 同じkey・同じ入力（空白違い）は、保存したbodyをbyte単位で同じに返し、推論しない。
- 1文字違い・件数違い・順序違いは409 `idempotency_key_reused`で、行もeventも変わらない。
- 別のkeyで同じ入力を送ると、同じdigest（鍵fileから計算した値）になる。行とuriに鍵idが残る。storeを開き直しても同じに働く。
- 素のdigestを持つ行（S02の形、`ok`と`failed`）への再送は409 `idempotency_key_digest_changed`。推論も再送も引継ぎもせず、行は変わらない。
- 鍵を交換した場合：
  - `rotate_digest_key`の後、稼働中のstoreは503で、行を作らない。
  - 再起動の後の新しい行は、新しい鍵fileから計算した値になる。
  - 旧鍵の行への再送は409になり、行は変わらない。
  - 新しい行の再送と照合は、従来どおり働く。

### S3 `test_key_is_private_and_missing_key_fails_closed`

- 作成：
  - 8 threadが同時に`ensure(None)`しても、鍵は1つで、作成は1回だけ。
  - 0600・32 byte・自UID、directoryは0700で、一時fileが残らない。
  - storeを開き直しても書き換えない（inode・mtime・内容が同じ）。
- 稼働中の失敗：鍵を消す、0644、16 byte、symlink、directory 0777、0000にする。
  - どれも503 `record_unavailable`で、推論0回・行なし。消した鍵は作り直されない。
  - 戻せば200で、同じ入力は同じdigestになる。
  - 保存された行は、すべて鍵付きである。
- 開くときの失敗：
  - 鍵が0644ならstoreは開かず、fileも変えない。`worker.main`は74で起動せず、"chmod 600"を含む理由を出す。
  - 16 byteと33 byteの鍵は、開くときに長さで拒否する。
  - 書き込めないdirectoryでは鍵を作れず、失敗する。
- 漏れの検査：鍵の8 byteの窓は、DB・file・log・worker/export CLIの出力・応答・誤り文・reprのどこにも無い。

### レビュー修正の検査

- `test_a_missing_key_is_never_replaced_while_keyed_records_exist`（レビューの`probe_app.py`の手順）：
  - 稼働中に鍵を隠すと、再送も新しい要求も503になる。
  - 2つ目のstoreは開かない。誤り文は鍵idと"restore"を示し、鍵fileも一時fileも作られない。`worker.main`は74。
  - 手で別の鍵を置いても、稼働中は503で、新しいstoreは開かない（"rotat"を含む理由）。
  - 元の鍵を戻すと、同じ鍵idで記録が再開し、保存した応答を返す。すべての行が元の鍵で再計算できる。
  - 素のdigestだけのprojectでは鍵が作られ、件数のwarningが出る。
- `test_key_rotation_is_an_explicit_operator_step`：
  - module入口での交換で、旧鍵が0600のまま`retired/<旧id>.key`に同じbytesで退避される。
  - 稼働中のworkerは503（再送も）。
  - 再起動したstoreは新しい鍵で開き、旧keyへの再送は409、新しい要求は新しい鍵で記録される。
  - 両方のeventのdigestが、uriの鍵idから`for_key_id`で再計算できる。不正な鍵idは`ValueError`、未知の鍵idは`DigestKeyUnavailable`。
  - 鍵を失った場合：
    - storeは開かない。普通の交換も拒否される。
    - `--old-key-lost`は`.lost`を記録して新しい鍵を作る。失った鍵は`for_key_id`で拒否される。
    - 新しい鍵でstoreが開く。鍵がある間は`--old-key-lost`を拒否する。
  - 交換の出力・log・DBに、3つの鍵のどの窓も現れない。

### mutation確認

`src/`をscratchへ複製し、1つずつ壊して`PYTHONPATH`で実行した。共有のcheckoutは変えていない。無変更のcontrolでは5件とも通った。レビューの2つの変異（`key_id = secret.hex()[:16]`、`sha256(key_id ‖ label ‖ "\n" ‖ canonical)`）は、修正前の検査をすべて通っていた。今はどちらも5件すべてを失敗させる。

| 壊した箇所 | 失敗した検査 |
|---|---|
| 鍵idを鍵のhexの先頭16文字にする（レビュー変異1） | 5件すべて |
| 公開の鍵idで鍵付けしたSHA-256にする（レビュー変異2） | 5件すべて |
| 素のSHA-256にする（レビュー変異3） | 5件すべて |
| labelを外したHMACにする | 5件すべて |
| 鍵idを鍵の素のSHA-256にする | 5件すべて |
| 鍵を固定値にする | 5件すべて |
| 鍵idの照合（409 digest_changed）を外す | S2、交換 |
| 鍵が読めないとき固定の鍵で続ける | S2、S3、修正1、交換 |
| 稼働中に消えた鍵を作り直す | S3、修正1 |
| 鍵付きの行があっても鍵を作る | 修正1、交換 |
| 稼働中の鍵idの固定を外す | S2、修正1、交換 |
| 開くときの退避の照合を外す | 修正1 |
| 交換で旧鍵を退避しない | S2、交換 |
| 喪失の記録を書かない | 交換 |
| 鍵を0644で作り、modeの検査も外す | S3、交換 |
| modeの検査を外す | S3 |
| symlinkを辿る | S3 |
| directoryの検査を外す | S3 |
| 長さの検査を緩める | S3（開くときの16/33 byte） |
| 一度読んだ鍵を検査し直さない | S2、S3、修正1、交換 |
| 鍵をlogに出す | S3、交換 |
| 鍵の8 byteをlogに出す | S3、交換 |
| reprに鍵を出す | S3 |
| 既存の鍵を上書きして作る | 5件すべて |
| uriから鍵idを外す | S1、S2、交換 |

レビューの`probe_app.py`も今のcodeで実行した。鍵を隠した間の再送は503になり、2つ目のstoreは開かずに止まった（鍵idと復旧の手順を示す`DigestKeyUnavailable`）。

## 再現

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/security/test_record_digests.py tests/integration/test_prediction_records.py tests/scenarios/test_x07_x08_prediction_retry.py
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_serving.py tests/integration/test_runtime.py tests/integration/test_release.py tests/integration/test_ledger.py
uv run --frozen ruff check src/mlops_factory/serving/records.py tests/security/test_record_digests.py
uv run --frozen mypy src/mlops_factory/serving
```
