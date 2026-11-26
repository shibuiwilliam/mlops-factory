import { OPERATION_NAMES } from "../api/operations";
import { Heading } from "../components/Heading";
import { InfoChip } from "../components/InfoChip";
import { Num, Time } from "../format";
import { GlossaryLookup } from "../gettingStarted/GlossaryLookup";
import { ScreenLink } from "../gettingStarted/ScreenLink";
import { ScreenMap } from "../gettingStarted/ScreenMap";
import {
  COMMANDS,
  NUMBER_EXAMPLES,
  OPERATIONS_PATH,
  OPERATION_GUIDE,
  REVIEW_PORT,
  TIME_EXAMPLE,
  WALKTHROUGH,
} from "../gettingStarted/content";
import { NAV } from "../nav";

const labelOf = (path: string) => NAV.find((item) => item.path === path)?.label ?? path;
/** The screens that show the console's reads: every screen of the navigation but this one. */
const READ_SCREENS = NAV.filter((item) => item.path !== "/getting-started")
  .map((item) => item.label)
  .join("、");

/**
 * Getting Started (Y19, ADR-0073 decision 8): static text, no read of the API. It says what the console can and cannot
 * do, a three-minute walkthrough, a map of the screens (drawn in the chart frame, with its table), how to read the
 * Project and Model, the chips, the numbers and the times, how to operate (there is no login), and the entrance to the
 * glossary. The list of operations comes from the registry of `api/operations.ts`, not from a copy written here.
 */
export function GettingStarted() {
  return (
    <section aria-labelledby="getting-started-title" data-testid="getting-started">
      <Heading level={2} id="getting-started-title" term="screen.getting_started">
        Getting Started
      </Heading>
      <p className="hint">
        このコンソールで、MLOps Factoryの状態を見て、いくつかの操作を行えます。このページは静的な案内で、台帳の値は読みません。Projectを選んでも、このページは変わりません。
      </p>

      <section aria-labelledby="start-scope" data-section="scope">
        <Heading level={3} id="start-scope" term="concept.start_scope">
          できること・できないこと
        </Heading>
        <p>
          <strong>できること</strong>
        </p>
        <ul>
          <li>
            状態を見る：{READ_SCREENS}の各画面は、台帳とdashboardの読取りの写しを示します。値には、状態（測定済み・未測定・拒否）と出所が付き、測っていない値は0ではなく理由で示されます。
          </li>
          <li>
            操作する：Operations画面で、{OPERATION_NAMES.length}つの操作を行えます（下の「操作のしかた」に一覧があります）。どの操作が成功するかは、操作主体のroleで決まります。roleが許さない操作は、backendが403で拒みます。
          </li>
        </ul>
        <p>
          <strong>できないこと</strong>
        </p>
        <ul data-testid="cannot-do">
          <li>生のメッセージ本文・画像・顧客履歴・評価ラベルは表示されません。このコンソールは、それらを持ちません。</li>
          <li>受入評価は実行できません。このコンソールに、その操作はありません。</li>
          <li>モデルの昇格や配備（Blue/Greenの切替）は行えません。Release画面は閲覧だけです。</li>
          <li>
            配備許可（permit）の発行・失効は、このコンソールでは行えません。<code>{COMMANDS.permitIssue}</code>と<code>{COMMANDS.permitRevoke}</code>（どちらもoperator tokenが要ります）か、{REVIEW_PORT}の審査画面で行います。このコンソールのpermitの表示は閲覧だけです。
          </li>
          <li>評価基準・承認policy・予算上限は、このコンソールから変えられません。</li>
          <li>ラベルの訂正・付与は、このコンソールでは行えません。{REVIEW_PORT}の審査画面で行います。</li>
        </ul>
      </section>

      <section aria-labelledby="start-walkthrough" data-section="walkthrough">
        <Heading level={3} id="start-walkthrough" term="concept.start_walkthrough">
          3分の案内
        </Heading>
        <ol data-testid="walkthrough">
          {WALKTHROUGH.map((step, index) => (
            <li key={`${String(index)}-${step.path}`}>
              <ScreenLink path={step.path} label={labelOf(step.path)}>
                {labelOf(step.path)}
              </ScreenLink>：{step.text}
            </li>
          ))}
        </ol>
      </section>

      <ScreenMap />

      <section aria-labelledby="start-project" data-section="project">
        <Heading level={3} id="start-project" term="control.project">
          ProjectとModelの選び方
        </Heading>
        <ul>
          <li>
            画面の上のProjectは、ケース（anomaly・fraud・forecast・recommendation・vision・nlp）です。All projectsなら絞りません。
          </li>
          <li>
            Projectを選ぶと、Modelの選択が現れます。Modelは、そのケースのモデルです
            <InfoChip term="control.model" />
          </li>
          <li>選んだ内容はアドレスの<code>?project=…&amp;model=…</code>に入ります。再読込・戻る・アドレスの共有で、同じ選択になります。</li>
          <li>ケースに属さない情報（kill switch、全体の予算など）は絞られません。そのとき画面は「Projectで絞られません」と示します。</li>
        </ul>
      </section>

      <section aria-labelledby="start-chips" data-section="chips">
        <Heading level={3} id="start-chips" term="concept.info_chip">
          説明チップ（ⓘ）の読み方
        </Heading>
        <ul>
          <li>見出し・項目名・状態・指標・操作の横のⓘを押すと、意味・見方・注意・出典が開きます。EnterかSpaceで開き、Escで閉じます。</li>
          <li>操作のチップには、何が起きるか・誰が実行できるか・元に戻せるか・監査に残るものも書かれています。</li>
          <li>説明は画面の読み方の記述です。評価の合否、配備の可否、原因を示すものではありません。</li>
        </ul>
      </section>

      <section aria-labelledby="start-formats" data-section="formats">
        <Heading level={3} id="start-formats" term="concept.start_formats">
          数値と日時の読み方
        </Heading>
        <ul>
          <li>
            小数部が4桁以上の数は、小数第3位で丸めて示します（末尾の0は削ります）。0でない極小の値は<code>&lt;0.001</code>と示します。丸めた数値にポインタを載せると、元の値が出ます。
          </li>
          <li data-testid="number-examples">
            例：小数部が4桁以上の値は、
            {NUMBER_EXAMPLES.map((raw, index) => (
              <span key={raw}>
                {index === 0 ? "" : "、"}
                <Num value={raw} />
              </span>
            ))}
            のように示されます。ポインタを載せると、それぞれの元の値が出ます。
          </li>
          <li>
            日時は<code>yyyy-mm-dd hh:mm:ss (timezone)</code>で、このブラウザのタイムゾーンで示します。例：
            <span data-testid="time-example">
              <Time value={TIME_EXAMPLE} />
            </span>
            。ポインタを載せると、元の時刻の表記が出ます。
          </li>
          <li>探索（Search）が選んだdevの値は、多数のtrialから選んだ楽観的な値です。受入の結果として読まないでください。</li>
        </ul>
      </section>

      <section aria-labelledby="start-operating" data-section="operating">
        <Heading level={3} id="start-operating" term="concept.start_operating">
          操作のしかた
        </Heading>
        <ul>
          <li>ログインはありません。サインインの画面も、tokenの入力欄もありません。</li>
          <li>
            操作は、コンソールが起動時に決めた人の操作主体として実行されます。<code>{COMMANDS.serveAs}</code>で指定したactor、または登録済みの人のactorがちょうど1人ならそのactorです（人のactorは<code>{COMMANDS.actorAdd} {COMMANDS.actorAddArgs}</code>で登録します）
            <InfoChip term="concept.operating_actor" />。決まらなかったときは閲覧だけで、操作の部品は無効になり、理由が出ます。
          </li>
          <li>
            画面の上の帯が、操作が開いているか、誰として実行されるか、実行できないなら理由を、全ページで示します。この帯は閉じられません
            <InfoChip term="concept.operations_bar" />。
          </li>
          <li>
            呼び出す側の本人確認（ログイン）はありません。このMacで動くどのprocessも、このコンソールのportに届けば、解決した操作主体として操作を依頼でき、人かagentかは区別されません。ただし、操作はその主体のroleで承認policyにかけられ、roleが許さない操作はbackendが403で拒みます。操作は監査に残ります。
          </li>
          <li>
            起動後に、その主体の登録が変わると（tokenの更新など）、書込みは<code>subject_changed</code>で拒まれます。コンソールを再起動してください。
          </li>
        </ul>
        <p>
          操作は<ScreenLink path={OPERATIONS_PATH} label={labelOf(OPERATIONS_PATH)}>
            {labelOf(OPERATIONS_PATH)}
          </ScreenLink>画面にあり、実行の前に確認の段（影響・実行する主体・理由）があります。結果は直前の操作に残ります
          <InfoChip term="concept.last_operation" />。
        </p>
        <ul data-testid="operation-list" aria-label="Operations">
          {OPERATION_NAMES.map((name) => (
            <li key={name} data-operation={name}>
              <code>{name}</code>
              <InfoChip term={OPERATION_GUIDE[name].term} /> {OPERATION_GUIDE[name].summary}
              <span data-roles={OPERATION_GUIDE[name].roles.join(" ")}>（成功するrole：{OPERATION_GUIDE[name].roles.join("・")}）</span>
            </li>
          ))}
        </ul>
        <p data-testid="permit-note">
          配備許可（permit）は、このコンソールで発行も失効もできません。<code>{COMMANDS.permitIssue}</code>と<code>{COMMANDS.permitRevoke}</code>（operator tokenが要ります）か、審査画面（{REVIEW_PORT}）で行います。審査画面は<code>{COMMANDS.permitServe}</code>で開きます（既定のportは{REVIEW_PORT}で、起動したときだけ開いています）。コンソールのpermitの表示は閲覧だけです
          <InfoChip term="concept.permit" />。
        </p>
      </section>

      <section aria-labelledby="start-glossary" data-section="glossary">
        <Heading level={3} id="start-glossary" term="concept.glossary_lookup">
          用語集
        </Heading>
        <p className="hint">チップの説明は、すべて用語集にあります。ここから探せます。</p>
        <GlossaryLookup />
      </section>
    </section>
  );
}
