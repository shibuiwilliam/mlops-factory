"""Limits every verification report must state (Q04, docs/dev/plan/traceability.md, the section on what the
final report must contain).

A report that lacks one of these is refused by the renderer: a limit is not optional prose that a
generator may drop when it is inconvenient. The texts are facts about what the checks cannot show.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from mlops_factory.caseids import CaseTable


class LimitsMissing(ValueError):
    """The report would omit a mandatory limit; it is not rendered."""


@dataclass(frozen=True)
class Limit:
    id: str
    text: str


MANDATORY_LIMITS: tuple[Limit, ...] = (
    Limit(
        "unverified_hardware",
        "未確認の環境：検証した機種・OS・profile以外（他のMac機種、Intel Mac、extended profile）"
        "で動くことは確認していない。",
    ),
    Limit(
        "synthetic_ab",
        "A/Bテストの応答は合成である。割付・SRM・解析の機構は確かめたが、実利用者の反応や効果は測っていない。",
    ),
    Limit(
        "synthetic_transactions",
        "不正検知の取引は独自に合成したデータである。実取引の分布・不正の手口・ラベルの遅れとは一致しない。",
    ),
    Limit(
        "public_holdout",
        "受入のholdoutは公開benchmarkに由来し、そのrowは既に公開されている。未知の将来分布での性能を示さない。",
    ),
    Limit(
        "native_isolation",
        "nativeの隔離は同一UIDの論理分離にとどまる。悪意ある候補やagentに対する強い境界ではない"
        "（強い隔離は別のisolated profileで検査する）。",
    ),
    Limit(
        "single_mac_no_ha",
        "単一のMacで動かした。可用性の冗長化（HA）はなく、停止・電源断・disk故障からの無停止は保証しない。",
    ),
    Limit(
        "no_guarantee_legal",
        "法令・規制への準拠は保証しない。",
    ),
    Limit(
        "no_guarantee_fraud",
        "本番の金融不正に対する有効性は保証しない。",
    ),
    Limit(
        "no_guarantee_ctr",
        "実利用者のCTRなど事業指標の向上は保証しない。",
    ),
    Limit(
        "no_guarantee_causal",
        "因果効果は保証しない。説明・A/B・ローカル再生の成功を因果や実業務での有効性へ読み替えない。",
    ),
)

LIMIT_IDS: tuple[str, ...] = tuple(x.id for x in MANDATORY_LIMITS)
_BY_ID = {x.id: x for x in MANDATORY_LIMITS}

# cards state the limits that bear on the case; the report states all of them
_CASE_LIMIT_IDS_ROWS: dict[str, tuple[str, ...]] = {
    "anomaly_demo": ("public_holdout",),
    "fraud_demo": ("synthetic_transactions", "no_guarantee_fraud"),
    "forecast_demo": ("public_holdout",),
    "recommendation_demo": ("public_holdout", "synthetic_ab", "no_guarantee_ctr"),
    "vision_demo": ("public_holdout",),
    "nlp_demo": ("public_holdout",),
}
# the other name of a built-in case answers too (V16, `caseids.CaseTable`)
CASE_LIMIT_IDS: dict[str, tuple[str, ...]] = CaseTable(_CASE_LIMIT_IDS_ROWS)
COMMON_CARD_LIMIT_IDS = (
    "unverified_hardware",
    "native_isolation",
    "single_mac_no_ha",
    "no_guarantee_legal",
    "no_guarantee_causal",
)


def limit(limit_id: str) -> Limit:
    return _BY_ID[limit_id]


def card_limits(case: str) -> list[Limit]:
    return [_BY_ID[i] for i in (*CASE_LIMIT_IDS.get(case, ()), *COMMON_CARD_LIMIT_IDS)]


def missing_limits(limits: Iterable[Limit]) -> list[str]:
    """Mandatory limit ids absent from `limits`, or present with another text than the mandatory one."""
    have = {x.id: x.text for x in limits}
    return [i for i in LIMIT_IDS if have.get(i) != _BY_ID[i].text]


def require_limits(limits: Sequence[Limit]) -> None:
    gone = missing_limits(limits)
    if gone:
        raise LimitsMissing(f"the report must state these limits and does not: {', '.join(gone)}")


def missing_in_text(markdown: str) -> list[str]:
    """Mandatory limit ids whose text is not in the rendered report."""
    return [i for i in LIMIT_IDS if _BY_ID[i].text not in markdown]
