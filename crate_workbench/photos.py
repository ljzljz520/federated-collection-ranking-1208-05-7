"""可重放的巡展货照世界：96 件实物、12 箱、到站照/封签照/留出照/装箱照。

所有图像都是确定性特征向量（不依赖外部图片），但完整保留工作台所需的业务结构：

* 每件实物有稳定实物号 ``EXH-0001`` 与归属箱 ``BOX-01``（每箱 8 件）；
* 两件贴错封签的实物 W1=EXH-0007、W2=EXH-0023，其封签照按错误货号标注；
* 两件高噪声“硬货”（EXH-0014、EXH-0061）留出置信度必然偏低，进待复核池；
* 一箱（BOX-06 的 EXH-0045 槽位）故意混入 EXH-0046 的照片，构成高置信误装；
* 封签照按规范序轮流路由到 H1/H2 两馆席位，同一箱的照片必然拆到两个席位；
* H2 批处理被构造成 5 个满批 + 孤零零 1 张的尾批；
* 回执流掺入 16 条重复投递的回执与 2 条换回执号的同图重传。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .model import MODEL_DIM, SEED, photo_feature

N_ITEMS = 96
N_CRATES = 12
ITEMS_PER_CRATE = 8

ARRIVAL_PER_ITEM = 3
SEAL_PER_ITEM = 2
HOLDOUT_PER_ITEM = 4
PACKING_PER_SLOT = 3
CALIB_PER_VICTIM = 2

HARD_ITEMS = [13, 60]          # EXH-0014（BOX-02）、EXH-0061（BOX-08）
HARD_NOISE = 2.6               # 角噪声足够大：留出/装箱置信度必然低于阈值
NORMAL_NOISE = 0.14            # 正常货照：与原型几乎同向，置信度接近 1
ARRIVAL_NOISE = 0.10
SEAL_NOISE_FACTOR = 0.8       # 封签照噪声 = 本件正常噪声 * 因子 + 0.04

# 两件贴错封签的实物 -> 封签上错标的货号序号
WRONG_SEALS = {6: 30, 22: 53}  # EXH-0007->EXH-0031(BOX-04)；EXH-0023->EXH-0054(BOX-07)
# 故意误装：BOX-06（crate_idx=5）中 EXH-0045（item_idx=44）槽位混入 EXH-0046（45）的照片
MISPACK_CRATE = 5
MISPACK_SLOT = 44
MISPACK_SOURCE = 45

SEAT_H1 = "H1"
SEAT_H2 = "H2"
H1_BATCH_SIZE = 24
H2_HEAD_BATCH = 19
H2_HEAD_BATCHES = 5  # 95 张满批 + 1 张尾批


def item_id_of(idx: int) -> str:
    return f"EXH-{idx + 1:04d}"


def crate_id_of(crate_idx: int) -> str:
    return f"BOX-{crate_idx + 1:02d}"


def content_hash(feature: np.ndarray) -> str:
    return "imgsha:" + hashlib.sha256(
        np.ascontiguousarray(feature, dtype=np.float64).tobytes()
    ).hexdigest()[:16]


@dataclass
class Photo:
    photo_id: str
    item_idx: int            # 照片真实拍摄的实物序号（真值，验收用）
    item_id: str             # 实物号
    kind: str                # arrival / seal / holdout / packing / calib
    crate_idx: int
    seq: int
    feature: np.ndarray
    label_idx: int           # 进入模型更新时使用的标注货号（错封签时与 item_idx 不同）
    receipt_id: str = ""
    content_sha: str = ""
    seat: str = ""

    def __post_init__(self) -> None:
        if not self.content_sha:
            self.content_sha = content_hash(self.feature)


@dataclass
class Receipt:
    receipt_id: str
    photo: Photo
    wave: int = 1


@dataclass
class PackingSlot:
    crate_idx: int
    expected_idx: int         # 箱单槽位应装实物
    photos: list[Photo] = field(default_factory=list)


@dataclass
class CrateWorld:
    seed: int
    n_items: int
    n_crates: int
    item_ids: list[str]
    crate_ids: list[str]
    crate_items: list[list[int]]
    noise_levels: np.ndarray
    arrival: list[Photo]
    seal: list[Photo]                 # 去重后的封签照规范序（192 张，含两张错标）
    holdout: list[Photo]             # 留出考试照
    packing_slots: list[PackingSlot]  # 装箱核验槽位（含故意误装）
    calibration: list[Photo]           # 两件错封签的正确校准照
    receipts: list[Receipt]           # 完整回执流（含重复）
    duplicate_receipt_ids: list[str]
    content_retry_photo_ids: list[str]
    shard_batches: dict[str, list[list[Photo]]]
    shard_photo_count: dict[str, int]
    split_crates: list[int]
    tail_sizes: dict[str, int]
    routing_rule: str

    def photos_by_kind(self, kind: str) -> list[Photo]:
        if kind == "packing":
            out: list[Photo] = []
            for slot in self.packing_slots:
                out.extend(slot.photos)
            return out
        return [p for p in getattr(self, kind) if p.kind == kind]


def noise_for(item_idx: int) -> float:
    return HARD_NOISE if item_idx in HARD_ITEMS else NORMAL_NOISE


def _make_photo(
    photo_id: str,
    true_idx: int,
    kind: str,
    seq: int,
    noise: float,
    seed: int,
    label_idx: Optional[int] = None,
) -> Photo:
    crate_idx = true_idx // ITEMS_PER_CRATE
    seq_key = seq * 1000 + _kind_code(kind)
    feat = photo_feature(true_idx, seq_key, noise, dim=MODEL_DIM, seed=seed)
    return Photo(
        photo_id=photo_id,
        item_idx=true_idx,
        item_id=item_id_of(true_idx),
        kind=kind,
        crate_idx=crate_idx,
        seq=seq,
        feature=feat,
        label_idx=true_idx if label_idx is None else label_idx,
    )


def _kind_code(kind: str) -> int:
    return {"arrival": 11, "seal": 22, "holdout": 33, "packing": 44, "calib": 55}[kind]


def build_world(seed: int = SEED) -> CrateWorld:
    rng_seed = seed
    item_ids = [item_id_of(i) for i in range(N_ITEMS)]
    crate_ids = [crate_id_of(c) for c in range(N_CRATES)]
    crate_items = [list(range(c * ITEMS_PER_CRATE, (c + 1) * ITEMS_PER_CRATE))
                   for c in range(N_CRATES)]
    noise_levels = np.array([noise_for(i) for i in range(N_ITEMS)], dtype=np.float64)

    # ---- 到站照片：筹展人标好实物号导入，用于构建完全相同的初始模型 M0 ----
    arrival: list[Photo] = []
    for i in range(N_ITEMS):
        for s in range(ARRIVAL_PER_ITEM):
            arrival.append(_make_photo(
                f"ARR-{i + 1:04d}-{s + 1}", i, "arrival", s, ARRIVAL_NOISE, rng_seed))

    # ---- 封签照片：每件 2 张；两件错封签实物按错货号标注（照片内容仍是实物本人）----
    seal: list[Photo] = []
    for i in range(N_ITEMS):
        label = WRONG_SEALS.get(i, i)
        for s in range(SEAL_PER_ITEM):
            seal.append(_make_photo(
                f"SEAL-{i + 1:04d}-{s + 1}", i, "seal", s,
                noise_for(i) * SEAL_NOISE_FACTOR + 0.04, rng_seed, label_idx=label))
    seal.sort(key=lambda p: (p.crate_idx, p.item_idx, p.seq, p.photo_id))

    # ---- 留出照片：更新后统一考试，每件 4 张，永不参与更新 ----
    holdout: list[Photo] = []
    for i in range(N_ITEMS):
        for s in range(HOLDOUT_PER_ITEM):
            holdout.append(_make_photo(
                f"HOLD-{i + 1:04d}-{s + 1}", i, "holdout", s, noise_for(i), rng_seed))

    # ---- 装箱核验槽位：每件 3 张；BOX-06/EXH-0045 槽位混入 EXH-0046 的照片 ----
    slots: list[PackingSlot] = []
    for c in range(N_CRATES):
        for i in crate_items[c]:
            photos: list[Photo] = []
            source = MISPACK_SOURCE if (c == MISPACK_CRATE and i == MISPACK_SLOT) else i
            for s in range(PACKING_PER_SLOT):
                photos.append(_make_photo(
                    f"PACK-{i + 1:04d}-{s + 1}"
                    + ("-SWAP" if source != i else ""),
                    source, "packing", s, noise_for(source), rng_seed))
            slots.append(PackingSlot(crate_idx=c, expected_idx=i, photos=photos))

    # ---- 两件错封签实物的先后校准照（正确货号）----
    calibration: list[Photo] = []
    for victim in WRONG_SEALS:
        for s in range(CALIB_PER_VICTIM):
            calibration.append(_make_photo(
                f"CAL-{victim + 1:04d}-{s + 1}", victim, "calib", s,
                NORMAL_NOISE, rng_seed, label_idx=victim))

    # ---- 回执流：192 条首波回执 + 前 16 条重复投递 + 前 2 张同图换号重传 ----
    receipts: list[Receipt] = []
    for k, p in enumerate(seal):
        rid = f"RCV-{k + 1:05d}"
        p.receipt_id = rid
        receipts.append(Receipt(receipt_id=rid, photo=p, wave=1))
    duplicate_ids: list[str] = []
    for p in seal[:16]:
        duplicate_ids.append(p.receipt_id)
        receipts.append(Receipt(receipt_id=p.receipt_id, photo=p, wave=2))
    content_retry_ids: list[str] = []
    for j, p in enumerate(seal[:2]):
        retry = replace(
            p,
            photo_id=f"{p.photo_id}-RETRY{j + 1}",
            receipt_id=f"RCV-RETRY-{j + 1:03d}",
        )
        content_retry_ids.append(retry.photo_id)
        receipts.append(Receipt(receipt_id=retry.receipt_id, photo=retry, wave=2))

    # ---- 两馆分片路由：规范序轮流，保证同箱拆席；H2 末尾构造单图尾批 ----
    h1_photos = [p for k, p in enumerate(seal) if k % 2 == 0]
    h2_photos = [p for k, p in enumerate(seal) if k % 2 == 1]
    for k, p in enumerate(h1_photos):
        p.seat = SEAT_H1
    for k, p in enumerate(h2_photos):
        p.seat = SEAT_H2

    h1_batches = [h1_photos[i:i + H1_BATCH_SIZE]
                  for i in range(0, len(h1_photos), H1_BATCH_SIZE)]
    h2_head_size = H2_HEAD_BATCH * H2_HEAD_BATCHES  # 95 张：5 个 19 张满批
    h2_head = h2_photos[:h2_head_size]
    h2_tail = h2_photos[h2_head_size:]
    h2_batches = [h2_head[i:i + H2_HEAD_BATCH]
                  for i in range(0, len(h2_head), H2_HEAD_BATCH)]
    h2_batches.append(list(h2_tail))  # 最后一批恰好 1 张

    shard_batches = {SEAT_H1: h1_batches, SEAT_H2: h2_batches}
    tail_sizes = {sid: len(batches[-1]) for sid, batches in shard_batches.items()}
    split_crates = sorted({
        p.crate_idx for p in seal
        if any(q.crate_idx == p.crate_idx and q.seat == SEAT_H1 for q in seal)
        and any(q.crate_idx == p.crate_idx and q.seat == SEAT_H2 for q in seal)
    })

    return CrateWorld(
        seed=seed,
        n_items=N_ITEMS,
        n_crates=N_CRATES,
        item_ids=item_ids,
        crate_ids=crate_ids,
        crate_items=crate_items,
        noise_levels=noise_levels,
        arrival=arrival,
        seal=seal,
        holdout=holdout,
        packing_slots=slots,
        calibration=calibration,
        receipts=receipts,
        duplicate_receipt_ids=duplicate_ids,
        content_retry_photo_ids=content_retry_ids,
        shard_batches=shard_batches,
        shard_photo_count={sid: sum(len(b) for b in bs) for sid, bs in shard_batches.items()},
        split_crates=split_crates,
        tail_sizes=tail_sizes,
        routing_rule="canonical-round-robin; H2=5x19+1 singleton tail",
    )
