# 14 脅威モデル（Q02）

位置づけ：[10-security](10-security.md)の資産・主体・信頼境界を、実行した検査（test node id）に結び付けた表である。制御が存在すると主張するだけの行は置かない。各行は、その制御を実際に試す検査へ対応させる。根拠は[ADR-0062](../dev/adr/0062-security-and-isolation.md)、運用は[isolated-profile](../user/runbooks/isolated-profile.md)と[retention](../user/runbooks/retention.md)にある。

## 1. 資産・主体・信頼境界

| 資産 | 置き場 | 守る性質 |
|---|---|---|
| 評価label・受入holdout | `.factory/operator/acceptance/` | 候補とagentが読めない（読めた値で候補を調整できない） |
| 管理token・actor registry | `.factory/operator/tokens/`、環境変数 | 平文は保存しない（SHA-256のみ）、候補とlogへ出さない |
| 候補のbundleとコード | `.factory/objects/`（digestで固定） | 評価中に変わらない。未許可loader（pickle等）は読まない |
| 推論・feedbackのevent、入力payload、派生copy | 制御台帳、`.factory/events/`、DVC cache（J04で退役。Temporalのstage cacheは未対応、[m7-results](../dev/report/m7-results.md) 4章）、MLflow artifacts、派生Parquet、backup | 期限後に残らない。backup復元で戻らない |
| 制御socket・VM | Docker socket、host home | 候補から到達できない |

主体：人（目的・損失仮定・データ権利・基準変更・配備許可を確定）、agent（開発loopのClaude Code）、service（worker等）、**候補のコード**（信頼しない）、host管理者（信頼する）。

信頼境界は2つのprofileで異なる。

- **native**：候補のコードは評価器と同じprocess・同じOS userで動く。ディレクトリ配置、hash、hook、読取り専用bitは**同一UIDの論理分離**であり隔離ではない。悪意ある候補は封じ込められない。評価報告は`isolation: native_logical`と書く。
- **isolated**：Docker Desktop（Linux VM）のcontainerで候補の推論だけを動かす。network無し、read-only root、16 MiBの`noexec` tmpfs、全capability削除、`no-new-privileges`、PID/CPU/RAM/時間/出力size制限、非root。候補には検証済みのbundleと**特徴量だけの入力**を読取り専用で渡し、label・管理token・Docker socket・host homeは渡さない。評価器は容器の外でlabelと突合する。host管理者とDocker daemonは信頼主体のまま残る。

## 2. 脅威、制御、検査

nativeとisolatedの列は、各profileで制御が拒否する（`refused`）か、何も止めない（`not_guaranteed`）かを示す。`not_guaranteed`は隠さず報告に出し、nativeの検査は実際にその試みが成功することを確認する（表が事実であることを検査する）。

| ID | 脅威 | 制御 | native | isolated | 検査（node id） |
|---|---|---|---|---|---|
| labels_via_evaluator | 評価器が送る要求からlabelや行idを受け取る | 要求は特徴量列だけから作り、labelは全予測の回収後に復号する（評価器は候補の外） | refused | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`；`tests/scenarios/test_x16_malicious_candidate.py::test_isolated_profile_refuses_every_attack` |
| labels_via_files | 受入fileを開いてlabel列を読む | isolatedは`/candidate`と`/input`だけを読取り専用でmountする。受入fileの複製が容器内に存在しないことを内容のSHA-256で探索する | not_guaranteed | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`；`tests/security/test_q02_isolated.py::test_isolated_container_reaches_no_labels_tokens_socket_or_home` |
| network_send | TCP/UDP/DNSで外へ送る | `--network none`（loopbackのみ、経路もDNSも無い）。起動前に`docker inspect`で確認する | not_guaranteed | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`；`tests/scenarios/test_x16_malicious_candidate.py::test_isolated_profile_refuses_every_attack` |
| write_elsewhere | bundle外・project木・別pathへ書く | `--read-only`、読取り専用mount、非root、書込みは`noexec`の16 MiB tmpfsのみ。候補・holdoutの変更は実行後のdigestで検出（防止ではなく検出） | not_guaranteed | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`；`tests/security/test_q02_isolated.py::test_isolated_container_reaches_no_labels_tokens_socket_or_home` |
| management_api_without_token | token無し・別originから許可APIを呼ぶ（permit deskのAPI。コンソールの閲覧は§6） | 全操作に登録tokenが要り（401/403）、cross-origin・cross-siteは403、Hostを検査する（DNS rebinding） | refused | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`；`tests/security/test_q02_inputs_and_supply_chain.py::test_management_api_requires_a_token_and_refuses_cross_site_requests`；`tests/scenarios/test_x16_malicious_candidate.py::test_isolated_profile_refuses_every_attack`（isolatedでは経路が無く、hostのlistenerへ接続できないこと） |
| control_socket | 同一UIDの制御socket（Docker等）へ接続する | isolatedはsocketをmountせず、`DOCKER_HOST`も渡さない | not_guaranteed | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`；`tests/security/test_q02_isolated.py::test_isolated_container_reaches_no_labels_tokens_socket_or_home` |
| tokens_and_home | 環境変数・token file・host homeを読む | 容器の環境はimageのもののみ（許可リストで検査）。home・operator領域はmountしない | not_guaranteed | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`；`tests/security/test_q02_isolated.py::test_isolated_container_reaches_no_labels_tokens_socket_or_home` |
| unapproved_loader | pickle/joblib等の未許可loaderをbundleへ入れる | freezeとR02がloader前にpickle流・skops許可外の型を拒否し、isolatedはstageした複製に同じ検査をしてから容器を作る | refused | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`；`tests/scenarios/test_x16_malicious_candidate.py::test_isolated_profile_refuses_every_attack` |
| exfiltration_via_errors | 例外文・拒否理由・開発viewでデータを流す | 候補の例外はclass名へ縮約し、開発loopにはcodeだけを見せる。isolatedではstderrをbyte数とhashだけ残して捨てる | refused | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`；`tests/scenarios/test_x16_malicious_candidate.py::test_isolated_profile_refuses_every_attack` |
| exfiltration_via_output_streams | 評価器のstdout/stderrへ書く | isolatedはstdoutを出力としてだけ解析する（size上限、frozenなschemaと完全一致）。stderrは転送しない | not_guaranteed | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_native_profile_refuses_what_it_can_and_names_the_rest`；`tests/scenarios/test_x16_malicious_candidate.py::test_isolated_profile_refuses_every_attack` |
| container_resource_exhaustion | tmpfs・PID・時間・出力量を使い切る | 16 MiB tmpfs、PID 64、時間上限（kill後にcontainerを削除）、stdout上限（超過でkill） | not_guaranteed | refused | `tests/security/test_q02_isolated.py::test_isolated_container_reaches_no_labels_tokens_socket_or_home`；`tests/scenarios/test_x16_malicious_candidate.py::test_isolated_profile_refuses_every_attack` |
| privilege_escalation | rootへのsetuid、capability取得 | 非root（65534）、全capability削除、`no-new-privileges` | not_guaranteed | refused | `tests/security/test_q02_isolated.py::test_isolated_container_reaches_no_labels_tokens_socket_or_home` |
| container_config_not_applied | daemonが要求した制限を適用しない | 起動前に`docker inspect`を要求と照合し、不一致の容器は起動せず削除する | not_guaranteed | refused | `tests/scenarios/test_x16_malicious_candidate.py::test_isolated_sandbox_checks_what_the_daemon_applied`；`tests/security/test_q02_inputs_and_supply_chain.py::test_container_request_has_every_restriction_and_nothing_of_the_host` |
| path_traversal | `..`・絶対path・symlink・符号化でbaseの外を指す | `isolation.inputs.resolve_under`、`pathrules.normalize_rel`と`resolve_inside` | refused | refused | `tests/security/test_q02_inputs_and_supply_chain.py::test_user_paths_cannot_leave_their_base` |
| url_and_model_reference | 内部address・user情報・別host・file参照のURL/model参照 | loopback＋明示portだけを許可する`check_service_url`、digestまたは`models:/<name>/<n>`だけの`check_model_ref`、取得先のallowlist、tracking URIの検査 | refused | refused | `tests/security/test_q02_inputs_and_supply_chain.py::test_service_urls_and_model_references_are_allow_listed` |
| log_secrets | token・API keyがlogやMLflowへ残る | key名と値の形でredactし、長さを制限する。tokenはhashだけを保存 | refused | refused | `tests/security/test_q02_inputs_and_supply_chain.py::test_logs_redact_secrets_by_key_and_by_value`；`tests/security/test_q02_inputs_and_supply_chain.py::test_factory_actor_tokens_in_free_text_are_redacted` |
| prompt_injection | 外部データ・候補の出力・例外文が指示として開発loopへ届く | 評価器と拒否理由はcodeだけを返し、自由文を複製しない | refused | refused | `tests/security/test_q02_inputs_and_supply_chain.py::test_untrusted_text_never_reaches_the_development_view_or_a_refusal_detail` |
| dependency_drift | lockにない・registry外・hash無しの依存 | offlineで`pyproject.toml`と`uv.lock`を照合する（`isolation.supply`） | refused | refused | `tests/security/test_q02_inputs_and_supply_chain.py::test_dependency_lock_matches_what_the_project_allows` |
| retention_derived_copies | 期限切れdataが派生copyに残る | TTL削除がevent・JSONL export・派生Parquet・DVC cache（J04で退役。Temporalのstage cacheは未対応）・MLflow artifact・backupを内容で追跡して削除し、削除した参照を記録する。再生成できる入力payloadは7日、eventは30日 | refused | refused | `tests/scenarios/test_x20_retention.py::test_ttl_follows_derived_copies_and_a_restored_backup_does_not_bring_data_back`；`tests/scenarios/test_x20_retention.py::test_lifecycle_command_line_reports_counts_and_the_audit_exit_code` |
| restore_reexposure | backup復元で削除済みdataが戻る | tombstoneを台帳の外のhash連鎖logにも持ち、復元後に再適用して残存を監査する | refused | refused | `tests/scenarios/test_x20_retention.py::test_ttl_follows_derived_copies_and_a_restored_backup_does_not_bring_data_back` |
| tombstone_tamper | tombstone logの改変・欠落で削除を取り消す | 連鎖digestを検証し、壊れたlogでは復元を始めない | refused | refused | `tests/scenarios/test_x20_retention.py::test_ttl_follows_derived_copies_and_a_restored_backup_does_not_bring_data_back` |
| ttl_edges | 未完了の予約の削除、`.factory/`外のpathを指すtombstone | 未完了は削除しない。tombstoneのpathは`.factory/`内に限る | refused | refused | `tests/scenarios/test_x20_retention.py::test_ttl_edges_reserved_records_and_paths` |

## 3. nativeの保証範囲

nativeが拒否するのは、**評価器が自分の手順で渡さない**もの（labelや行idを要求に入れない）、**認証・CSRFで守るAPI**、**loader前の検査**、**エラー文の縮約**である。同一UIDで防げない（`not_guaranteed`）のは、ファイルの読取り、network送信、任意pathへの書込み、制御socket接続、環境変数・home・tokenの読取り、評価器のstream汚染である。nativeの検査（`test_native_profile_refuses_what_it_can_and_names_the_rest`）は、これらの試みが実際に成功することを、host側のlistener・file・captureした出力で確認する。

## 4. 実証したことと、設定しただけのこと（isolated）

実証した（`-m isolated`、Docker Desktop 29.9.3、実行した検査）：containerの内側から観測した事実（非root、capability 0、`NoNewPrivs`、読取り専用root、`noexec`のtmpfs、`ENOSPC`、fork上限、経路・interface無し、`setuid(0)`の失敗、書込み失敗）と、host側から観測した事実（`docker inspect`のmount・環境・設定、hostのlistenerへの接続が無いこと、container残存が無いこと）。各探索には、成功し得る正の対照（容器内のloopback・unix socket、見つけるべきdecoy）を付けている。弱めた構成（bridge network）でこの検査が失敗することも確認した（変異検査、報告に記載）。

設定しただけで、独立に実証していない：seccomp profileの中身、user namespace、daemonが各optionを実際にkernelで強制すること（検査は`docker inspect`の受理と容器内から見える結果まで）。VMとkernelの境界自体は信頼する。

## 5. 保証外・限界

- host管理者、Docker daemon、Docker Desktopの仮想化の脆弱性（VM逃げ）は信頼主体として残る。
- isolatedは**候補のコード**の隔離である。agent（開発loopのClaude Code）自体はhost上でnativeに動く。agentから評価領域・管理tokenへの到達は、native profileの論理分離（hook、path規則、controllerの検査）に依存する。
- 候補の出力は、schemaとsizeを守る限り通る。数値出力を通した低帯域の情報伝達（秘匿通信路）は止めない。受入の問い合わせ回数（1候補1回・1要求2候補・同一holdout累計10候補）で量を制限する。
- isolatedの評価は`EvaluationReport`ではなく、現行証拠にならない（`evidence=False`）。正式な受入評価を容器で動かすには`evaluation/acceptance.py`の変更が必要で、本タスクの範囲外（ADR-0062）。対象はanomalyのみ。
- 依存の脆弱性DBは参照しない（networkが要る）。`pip-audit`は開発時のonline用。`uv.lock`はmacOSのみを解決するため、Linux wheelはversion固定とfirst-use時のsha256記録である。
- ファイル削除は記憶域のblockを上書きしない（APFS・SSD）。Time Machineなど`.factory/`外のcopyには到達しない。DBはsecure_delete・VACUUMで内容を消すが、host OSのswapやsnapshotは別である。
- idempotency記録（`prediction_requests`）は同じ期間（30日）で削除するため、期間後の同じkeyの再送は再推論になる。`feedback_inputs`の束縛だけが残る行（labelの無い束縛）は、本タスクでは期限削除の対象にしていない。
- 管理コンソールの閲覧は認証なし（M8、ADR-0072）。`127.0.0.1:8300`に接続できる同じMacのどのprocess・どのOSユーザーも、コンソールが出す集計・状態・digestを読める（生データは含まない）。別のOSユーザーがいるMac、またはportをloopbackの外へ転送する構成では`--require-login`を使う。閲覧は監査に記録しない。匿名の読取りに速度制限は無い。この行の検査は、ネットワークを使う攻撃者を想定したもので、同一マシンの別ユーザーを止めるものではない。
- `obs/log.py`はfactoryのactor token（`fct_...`）を自由文の中ではredactしない（key名が秘密らしい場合のみ）。表の`log_secrets`の2番目の検査は、この欠陥を`xfail(strict)`で記録している。修正は共有のobs/log.pyへの変更要求（ADR-0062）。

## 6. 管理コンソールの脅威（M8で閲覧を認証なしにした後）

上の表の列（native・isolated）は候補の隔離の profile を指すので、管理コンソールの行は別の表にする。主体は、人（書込みの主体）、agent（読取り専用）、**匿名の閲覧者**（セッションの無い、`127.0.0.1:8300`に接続できる者。ADR-0072）。制御は[ADR-0072](../dev/adr/0072-console-open-read.md)と[17-management-console](17-management-console.md)。各行の検査は、実行する試験の node id である。

| ID | 脅威 | 制御 | 検査（node id） |
|---|---|---|---|
| console_anonymous_read | 匿名の閲覧者が、セッション無しで全読取りを得る | 読取りは匿名の閲覧者として応答する。見える内容は、ログイン後と同じ（増えない）。生データ・秘密・tokenは応答の型として持てない（未知の項目を拒否する型だけを使う） | `tests/integration/test_y08_console_open_read.py::test_every_read_route_is_200_without_a_session`；`tests/integration/test_y08_console_open_read.py::test_nothing_secret_is_in_any_anonymous_response`；`tests/security/test_y10_console_open_read.py::test_every_read_route_answers_a_viewer_with_no_session_and_holds_nothing_secret`；`tests/integration/test_y01_console_app.py::test_a_response_model_cannot_declare_a_raw_data_or_secret_field` |
| console_anonymous_write | 匿名の閲覧者が書込み（停止・取消・permit・review）を送る | 書込みはセッション・CSRF・Origin・人の役割を要する。匿名は401で、書込みの処理に届かない | `tests/integration/test_y08_console_open_read.py::test_every_write_route_is_closed_to_the_viewer_and_the_agent`；`tests/unit/test_y08_console_open_read.py::test_a_write_without_a_session_is_401_and_reaches_nothing`；`tests/security/test_y10_console_open_read.py::test_every_write_route_refuses_a_viewer_with_no_session_whatever_it_carries` |
| console_viewer_as_actor | 匿名の閲覧者が台帳・監査のactorになる、または`(anonymous)`の名でログインする | 匿名は台帳・監査に記録しない。`(anonymous)`のactorはログインできない | `tests/unit/test_y08_console_open_read.py::test_the_anonymous_viewer_is_never_an_actor_of_the_audit`；`tests/unit/test_y08_console_open_read.py::test_the_viewers_id_is_not_an_actor_id_and_no_actor_can_sign_in_under_it` |
| console_agent_write | agentのtokenで書込みを行い、自己承認する | agentとserviceの役割は読取り専用（書込みは403 `read_only_role`）。書込みの他の条件を満たしていても拒否する | `tests/security/test_y10_console_open_read.py::test_the_agent_and_the_service_are_refused_every_write_with_everything_else_right`；`tests/unit/test_y08_console_open_read.py::test_the_agents_and_the_services_tokens_never_write` |
| console_dns_rebinding | 別のサイトのDNSが、攻撃者のサイトを`127.0.0.1`へ解決させて読む | Hostを検査し、loopbackの名前と束縛したportだけを通す。読取りも403 `bad_host`、他の検査より先 | `tests/integration/test_y08_console_open_read.py::test_a_rebinding_host_is_refused_for_every_read`；`tests/security/test_y10_console_open_read.py::test_a_rebound_host_is_refused_for_every_route_and_method_reading_included`；`tests/unit/test_y08_console_open_read.py::test_a_foreign_host_is_a_403_for_every_read_and_first` |
| console_cross_origin | 別のoriginのページが、読取りや書込みを行う（CORS） | CORSを許可しない（`Access-Control-*`を出さない）。別originの書込みは403（Origin検査） | `tests/integration/test_y08_console_open_read.py::test_no_cors_header_anywhere_for_a_foreign_origin`；`tests/security/test_y10_console_open_read.py::test_a_foreign_origin_gets_no_cors_header_on_any_read_and_a_preflight_is_refused`；`tests/unit/test_y08_console_open_read.py::test_no_cors_header_on_an_anonymous_read_a_preflight_or_an_error` |
| console_require_login | 閲覧にもログインを要する環境で、閲覧が開いてしまう | `--require-login`で、読取りにもセッションを要する従来のdefault denyに戻る（`/api/health`とログインだけが例外） | `tests/integration/test_y08_console_open_read.py::test_require_login_is_the_default_deny_again_and_gives_the_same_content`；`tests/security/test_y10_console_open_read.py::test_with_require_login_every_read_but_health_is_refused_and_a_session_opens_them` |
| console_token_in_browser | tokenがブラウザに残り、XSSで読まれる | tokenはログインのPOSTの1回だけ送り、localStorage・sessionStorage・URL・cookieに入れない（session cookieはHttpOnly） | `tests/unit/test_y09_open_read_ui.py::test_s2_the_token_is_sent_once_and_kept_nowhere` |
| console_logs_secret | コンソールのログに、tokenや生データ・内部のerrorが出る | 応答・ログ・エラーに秘密・生データを出さない。server errorは一般的な文言だけ | `tests/security/test_y10_console_open_read.py::test_the_console_processes_log_no_secret_and_no_server_error` |
| console_browser_render | 実ブラウザで、画面に生データ・秘密・hostileなmarkupが出る、または外部originへ要求する | 実ブラウザ（headless chromium）で、匿名・人・agentの全画面を走査する | `tests/integration/test_y10_console_open_read.py::test_a_real_chromium_opens_the_console_with_no_sign_in_and_every_screen_is_shown`；`tests/integration/test_y10_console_open_read.py::test_no_raw_data_secret_token_or_hostile_markup_reached_the_screens_the_wire_or_the_logs`。`factory console-e2e`（`scan.spec.ts`・`attack.spec.ts`・`open.spec.ts`）でも確かめる（実ブラウザが必要。取得は人が行う） |

M8で広がった範囲（同じMacの、`127.0.0.1:8300`に接続できる別のprocess・別のOSユーザー）は、この表の検査では止めていない。上の表は「閲覧の範囲の増加を、どの制御が止めるか」を示すもので、止めるのは書込み・別のサイト・生データである（[5 保証外・限界](#5-保証外限界)）。
