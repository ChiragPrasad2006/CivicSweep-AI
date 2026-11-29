#!/usr/bin/env python3
"""Curate the 3-class roadside waste detector dataset (YOLO format).

Sources (all open access; see download_sources.py):
  * TACO  - 1,500 roadside litter photos with 60-category COCO annotations
  * CLICK Trash - 1,126 outdoor ground/litter photos, reviewed SAM3 polygons
  * Domestic Trash (Dataclusterlabspvtltd) - Indian trash piles, Pascal VOC
  * Indian-Vehicle-Dataset - clean road scenes used as hard negatives

Idempotent: re-running clears and rebuilds only the output dataset directory.
"""
from __future__ import annotations

import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from common import (DATASETS, RAW, SEED, WASTE_NAMES, clean_box, dhash,
                    is_duplicate, log, parse_voc_xml, random_split, save_resized_image,
                    stratified_split, write_yolo_labels)

OUT = DATASETS / "waste_detection"
STAGE = RAW / "_staged_waste"
PREFIX = "waste"

TACO_BAG_IDS = {34, 35, 38, 40, 41}          # paper/garbage/carrier/polypropylene bags
TACO_PILE_IDS = {25, 58}                     # food waste / unlabeled litter, when big
PILE_AREA = 0.08

CLICK_NAMES = ["Bottle Cap", "Cardboard", "Crumbled Paper", "Match Box", "Metal Can",
               "Others", "Paper Cup", "Paper Pack", "Plastic Bag", "Plastic Bottle",
               "Plastic Packet", "Silver Foil", "Slippers"]
CLICK_BAG_IDS = {8}


class Stager:
    def __init__(self):
        STAGE.mkdir(parents=True, exist_ok=True)
        self.records: list[dict] = []
        self.seen: list[int] = []
        self.n = 0
        self.done: set[str] = set()
        manifest = STAGE / "manifest.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            self.records = saved.get("records", [])
            self.done = set(saved.get("done", []))
            self.n = len(self.records)
            for r in self.records:
                h = dhash((STAGE / f"{r['stem']}.jpg").read_bytes())
                if h is not None:
                    self.seen.append(h)
            log("waste", f"resumed staging: {self.n} images, done={sorted(self.done)}")

    def is_done(self, source: str) -> bool:
        return source in self.done

    def mark_done(self, source: str) -> None:
        self.done.add(source)
        self.save()

    def save(self) -> None:
        (STAGE / "manifest.json").write_text(
            json.dumps({"records": self.records, "done": sorted(self.done)}), encoding="utf-8")

    def add(self, data: bytes, labels: list[tuple[int, float, float, float, float]],
            primary: int | str, source: str) -> bool:
        h = dhash(data)
        if is_duplicate(h, self.seen):
            return False
        self.n += 1
        stem = f"{PREFIX}_{self.n:05d}"
        img_path = STAGE / f"{stem}.jpg"
        if save_resized_image(data, img_path) is None:
            img_path.unlink(missing_ok=True)
            self.n -= 1
            return False
        write_yolo_labels(labels, STAGE / f"{stem}.txt")
        if h is not None:
            self.seen.append(h)
        self.records.append({"stem": stem, "primary": str(primary), "source": source,
                             "n_boxes": len(labels)})
        return True


def map_taco(cid: int, w: float, h: float, cat_names: dict[int, str]) -> int:
    if cid in TACO_BAG_IDS:
        return 0
    if cid in TACO_PILE_IDS and w * h >= PILE_AREA:
        return 1
    return 2


def stage_taco(st: Stager) -> None:
    if st.is_done("taco"):
        log("waste", "TACO already staged")
        return
    taco_dir = RAW / "taco"
    ann_path = taco_dir / "taco_annotations.json"
    cat_names = {}
    if ann_path.exists():
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        cat_names = {c["id"]: c["name"] for c in data.get("categories", [])}
    shards = sorted(taco_dir.glob("*.parquet"))
    if not shards:
        log("waste", "TACO parquet shards missing - skipped")
        return
    kept = 0
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=32, columns=["image", "bbox", "categories"]):
            for row in batch.to_pylist():
                img = row.get("image") or {}
                data = img.get("bytes") if isinstance(img, dict) else img
                if not data:
                    continue
                try:
                    from PIL import Image
                    import io
                    with Image.open(io.BytesIO(data)) as im:
                        iw, ih = im.size
                except Exception:
                    continue
                labels: list[tuple[int, float, float, float, float]] = []
                cats = row.get("categories") or []
                boxes = row.get("bbox") or []
                for cid, (x, y, bw, bh) in zip(cats, boxes):
                    if iw <= 0 or ih <= 0:
                        continue
                    box = clean_box((x + bw / 2) / iw, (y + bh / 2) / ih, bw / iw, bh / ih)
                    if box is None:
                        continue
                    labels.append((map_taco(int(cid), box[2], box[3], cat_names), *box))
                if labels and st.add(data, labels, max(Counter(l[0] for l in labels).items(),
                                                      key=lambda kv: kv[1])[0], "taco"):
                    kept += 1
    log("waste", f"TACO staged {kept} images")
    st.mark_done("taco")


def stage_click(st: Stager) -> None:
    if st.is_done("click"):
        log("waste", "CLICK Trash already staged")
        return
    zp = RAW / "click_trash" / "data.zip"
    if not zp.exists():
        log("waste", "CLICK Trash archive missing - skipped")
        return
    kept = 0
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        label_entries = [n for n in names if n.lower().endswith(".txt")
                         and "labels" in n.lower()]
        multi = [n for n in label_entries if "multi class" in n.lower()]
        label_map = {}
        for n in (multi if multi else label_entries):
            label_map[Path(n).stem] = n
        images = [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))
                  and "images" in n.lower().split("/")]
        for n in images:
            stem = Path(n).stem
            lp = label_map.get(stem)
            if lp is None:
                continue
            raw = z.read(lp).decode("utf-8", errors="replace")
            labels: list[tuple[int, float, float, float, float]] = []
            from common import parse_yolo_line
            for line in raw.splitlines():
                parsed = parse_yolo_line(line)
                if not parsed:
                    continue
                cls, cx, cy, w, h = parsed
                box = clean_box(cx, cy, w, h)
                if box is None:
                    continue
                cls = 0 if cls in CLICK_BAG_IDS else (1 if cls == 5 and w * h >= PILE_AREA else 2)
                labels.append((cls, *box))
            # Images with no objects are intentional hard negatives.
            primary = (max(Counter(l[0] for l in labels).items(), key=lambda kv: kv[1])[0]
                       if labels else "bg")
            if st.add(z.read(n), labels, primary, "click"):
                kept += 1
    log("waste", f"CLICK Trash staged {kept} images")
    st.mark_done("click")


def stage_domestic(st: Stager) -> None:
    if st.is_done("domestic"):
        log("waste", "Domestic trash already staged")
        return
    root = RAW / "domestic_trash"
    xmls = sorted(root.rglob("*.xml"))
    if not xmls:
        log("waste", "Domestic trash VOC data missing - skipped")
        return
    kept = 0
    for xp in xmls:
        ip = root / "images" / f"{xp.stem}.jpg"
        if not ip.exists():
            candidates = list(root.rglob(f"{xp.stem}.jpg"))
            if not candidates:
                continue
            ip = candidates[0]
        _, _, boxes = parse_voc_xml(xp)
        labels = []
        for _, cx, cy, w, h in boxes:
            box = clean_box(cx, cy, w, h)
            if box is not None:
                labels.append((1, *box))  # domestic garbage heap -> waste_pile
        if labels and st.add(ip.read_bytes(), labels, 1, "domestic_trash"):
            kept += 1
    log("waste", f"Domestic trash staged {kept} images")
    st.mark_done("domestic")


def stage_hard_negatives(st: Stager, target: int) -> None:
    if st.is_done("negatives"):
        log("waste", "Hard negatives already staged")
        return
    root = RAW / "indian_vehicles"
    imgs = [p for p in root.rglob("*.jpg") if "images" in p.parts[-2].lower()]
    if not imgs:
        imgs = list(root.rglob("*.jpg"))
    # Indian road/commuter frames from the plate set are also clean street scenes.
    plate_imgs = sorted((DATASETS / "indian_plates" / "images" / "train").glob("*.jpg"))
    imgs.extend(plate_imgs)
    if not imgs:
        log("waste", "Indian vehicle scenes missing - no hard negatives")
        return
    random.Random(SEED).shuffle(imgs)
    kept = 0
    for ip in imgs:
        if kept >= target:
            break
        if st.add(ip.read_bytes(), [], "bg", "hard_negative"):
            kept += 1
    log("waste", f"hard negatives staged {kept}/{target}")
    st.mark_done("negatives")


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    st = Stager()
    stage_taco(st)
    stage_click(st)
    stage_domestic(st)
    positives = sum(1 for r in st.records if r["primary"] != "bg")
    stage_hard_negatives(st, target=round(positives * 0.12))

    splits = stratified_split(st.records, lambda r: r["primary"])
    for split, records in splits.items():
        for r in records:
            stem = r["stem"]
            shutil.copy2(STAGE / f"{stem}.jpg", OUT / "images" / split / f"{stem}.jpg")
            shutil.copy2(STAGE / f"{stem}.txt", OUT / "labels" / split / f"{stem}.txt")

    (OUT / "data.yaml").write_text(
        f"# CivicSweep AI - waste detector\n"
        f"path: {OUT.as_posix()}\n"
        f"train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: 3\nnames: {WASTE_NAMES}\n", encoding="utf-8")

    summary = {s: {"images": len(rs), "sources": dict(Counter(r["source"] for r in rs))}
               for s, rs in splits.items()}
    (OUT / "curation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.rmtree(STAGE, ignore_errors=True)
    log("waste", f"built {sum(len(v) for v in splits.values())} images -> {OUT}")
    for split, rs in splits.items():
        log("waste", f"  {split}: {len(rs)} images, {sum(r['n_boxes'] for r in rs)} boxes")


if __name__ == "__main__":
    main()
