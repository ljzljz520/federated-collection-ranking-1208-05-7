"""装箱核验：用最新有效模型对每个箱位的照片逐件识别，给出可封箱/待核/误装判定。

判定口径（与验收约定一致）：

* 槽位照片的平均最大类置信度 < ``threshold`` → ``review_low_conf``，
  该实物必须拎出人工复核，不得封箱；
* 置信度足够但多数投票货号与箱单槽位应装实物不一致 → ``mispack``（高置信误装）；
* 其余 → ``verified``，该箱所有槽位均 verified 才允许落签。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import REVIEW_THRESHOLD, PhotoModel
from .photos import PackingSlot


@dataclass
class SlotVerdict:
    crate_idx: int
    crate_id: str
    expected_idx: int
    item_id: str
    recognized_idx: int
    recognized_id: str
    confidence: float
    agreement: float
    photo_count: int
    status: str  # verified / review_low_conf / mispack
    reasons: list[str] = field(default_factory=list)
    photo_ids: list[str] = field(default_factory=list)
    model_version: int = 0

    @property
    def sealable(self) -> bool:
        return self.status == "verified"


def verify_slot(model: PhotoModel, slot: PackingSlot,
                threshold: float = REVIEW_THRESHOLD) -> SlotVerdict:
    feats = np.stack([np.asarray(p.feature, dtype=np.float64) for p in slot.photos])
    pred, conf, _ = model.predict_matrix(feats)
    n = model.n_items
    votes = np.bincount(pred, minlength=n)
    recognized_idx = int(np.argmax(votes))  # 平票取最小序号
    agreement = float(votes[recognized_idx] / len(pred))
    mean_conf = float(np.mean(conf))
    expected_id = model.item_ids[slot.expected_idx] if slot.expected_idx < n else f"SLOT-{slot.expected_idx}"

    reasons: list[str] = []
    if mean_conf < threshold:
        status = "review_low_conf"
        reasons.append(f"平均置信度 {mean_conf:.4f} < 阈值 {threshold:.2f}，转人工复核")
    elif recognized_idx != slot.expected_idx:
        status = "mispack"
        reasons.append(
            f"箱位应装 {expected_id}，模型高置信认出 {model.item_ids[recognized_idx]}"
            f"（conf={mean_conf:.4f}，一致率 {agreement:.2f}），判为误装"
        )
    else:
        status = "verified"

    return SlotVerdict(
        crate_idx=slot.crate_idx,
        crate_id=f"BOX-{slot.crate_idx + 1:02d}" if hasattr(slot, "crate_idx") else "",
        expected_idx=slot.expected_idx,
        item_id=expected_id,
        recognized_idx=recognized_idx,
        recognized_id=model.item_ids[recognized_idx],
        confidence=mean_conf,
        agreement=agreement,
        photo_count=len(slot.photos),
        status=status,
        reasons=reasons,
        photo_ids=[p.photo_id for p in slot.photos],
        model_version=model.version,
    )


@dataclass
class PackingPlan:
    model_version: int
    threshold: float
    verdicts: list[SlotVerdict]
    review_item_ids: list[str] = field(default_factory=list)
    mispacks: list[dict] = field(default_factory=list)
    sealable_crate_idx: list[int] = field(default_factory=list)
    held_crate_idx: list[int] = field(default_factory=list)

    def verdict_for(self, crate_idx: int, expected_idx: int) -> SlotVerdict:
        for v in self.verdicts:
            if v.crate_idx == crate_idx and v.expected_idx == expected_idx:
                return v
        raise KeyError((crate_idx, expected_idx))


def build_packing_plan(
    model: PhotoModel,
    slots: list[PackingSlot],
    threshold: float = REVIEW_THRESHOLD,
    crate_id_fn=None,
) -> PackingPlan:
    verdicts = [verify_slot(model, s, threshold) for s in slots]
    if crate_id_fn is not None:
        for v in verdicts:
            v.crate_id = crate_id_fn(v.crate_idx)

    review = sorted({v.item_id for v in verdicts if v.status == "review_low_conf"})
    mispacks = [
        {
            "crate_id": v.crate_id,
            "crate_idx": v.crate_idx,
            "slot_item_id": v.item_id,
            "slot_item_idx": v.expected_idx,
            "recognized_id": v.recognized_id,
            "recognized_idx": v.recognized_idx,
            "confidence": round(v.confidence, 6),
            "agreement": round(v.agreement, 6),
            "photo_ids": v.photo_ids,
            "model_version": v.model_version,
        }
        for v in verdicts if v.status == "mispack"
    ]
    by_crate: dict[int, list[SlotVerdict]] = {}
    for v in verdicts:
        by_crate.setdefault(v.crate_idx, []).append(v)
    sealable = sorted(c for c, vs in by_crate.items() if all(x.sealable for x in vs))
    held = sorted(c for c in by_crate if c not in sealable)
    return PackingPlan(
        model_version=model.version,
        threshold=threshold,
        verdicts=verdicts,
        review_item_ids=review,
        mispacks=mispacks,
        sealable_crate_idx=sealable,
        held_crate_idx=held,
    )


def verify_groups_against_latest(
    model: PhotoModel,
    groups: dict[str, list],
    threshold: float = REVIEW_THRESHOLD,
) -> list[dict]:
    """未封箱项逐件核验：``groups`` 为 {实物号: 照片列表}，全部用最新有效模型。

    返回每件实物的核验记录（含模型版本、置信度、结论），供封箱前逐件核对与审计。
    """
    records = []
    for item_id, photos in groups.items():
        feats = np.stack([np.asarray(p.feature, dtype=np.float64) for p in photos])
        pred, conf, _ = model.predict_matrix(feats)
        votes = np.bincount(pred, minlength=model.n_items)
        rec_idx = int(np.argmax(votes))
        mean_conf = float(np.mean(conf))
        records.append({
            "item_id": item_id,
            "model_version": model.version,
            "recognized_id": model.item_ids[rec_idx],
            "confidence": round(mean_conf, 6),
            "agreement": round(float(votes[rec_idx] / len(pred)), 6),
            "photo_count": len(photos),
            "passed": mean_conf >= threshold,
        })
    return sorted(records, key=lambda r: r["item_id"])
