#!/usr/bin/env python3
"""Curate the single-class Indian number-plate detector dataset (YOLO format).

Primary source: vinod2006/Anpr_V1 (1,842 Indian road/vehicle images, YOLO labels).
Supplement: Dataclusterlabspvtltd/indian-number-plates-dataset (VOC plates).
Both are remapped to class 0 = number_plate and split 80/15/5.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from common import (DATASETS, RAW, PLATE_NAMES, clean_box, dhash, is_duplicate,
                    log, parse_voc_xml, parse_yolo_line, random_split,
                    save_resized_image, write_yolo_labels)

OUT = DATASETS / "indian_plates"
STAGE = RAW / "_staged_plates"
PREFIX = "plate"


class Stager:
    def __init__(self):
        STAGE.mkdir(parents=True, exist_ok=True)
        self.records: list[dict] = []
        self.seen: list[int] = []
        self.n = 0

    def add(self, data: bytes, labels, source: str) -> bool:
        # Keep images without a usable box out of a detection-only dataset.
        if not labels:
            return False
        h = dhash(data)
        if is_duplicate(h, self.seen):
            return False
        self.n += 1
        stem = f"{PREFIX}_{self.n:05d}"
        img = STAGE / f"{stem}.jpg"
        if save_resized_image(data, img) is None:
            img.unlink(missing_ok=True)
            self.n -= 1
            return False
        write_yolo_labels([(0, *b) for b in labels], STAGE / f"{stem}.txt")
        if h is not None:
            self.seen.append(h)
        self.records.append({"stem": stem, "source": source, "n_boxes": len(labels)})
        return True


def stage_anpr(st: Stager) -> None:
    zp = RAW / "anpr" / "dataset.zip"
    if not zp.exists():
        log("plate", "ANPR dataset.zip missing - skipped")
        return
    kept = 0
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        label_map = {Path(n).stem: n for n in names
                     if n.lower().endswith(".txt") and "/labels/" in n.replace("\\", "/")}
        imgs = [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))
                and "/images/" in n.replace("\\", "/")]
        for n in imgs:
            lp = label_map.get(Path(n).stem)
            if lp is None:
                continue
            boxes = []
            for line in z.read(lp).decode("utf-8", errors="replace").splitlines():
                parsed = parse_yolo_line(line)
                if parsed is None:
                    continue
                _, cx, cy, w, h = parsed
                box = clean_box(cx, cy, w, h)
                if box is not None:
                    boxes.append(box)
            if st.add(z.read(n), boxes, "anpr_v1"):
                kept += 1
    log("plate", f"ANPR staged {kept} images")


def stage_voc_plates(st: Stager) -> None:
    root = RAW / "indian_number_plates"
    xmls = sorted(root.rglob("*.xml"))
    if not xmls:
        log("plate", "VOC plate supplement missing - skipped")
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
        cleaned = [b for _, cx, cy, w, h in boxes if (b := clean_box(cx, cy, w, h))]
        if st.add(ip.read_bytes(), cleaned, "datacluster_voc"):
            kept += 1
    log("plate", f"VOC plate supplement staged {kept} images")


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    st = Stager()
    stage_anpr(st)
    stage_voc_plates(st)

    splits = random_split(st.records)
    for split, records in splits.items():
        for r in records:
            stem = r["stem"]
            shutil.copy2(STAGE / f"{stem}.jpg", OUT / "images" / split / f"{stem}.jpg")
            shutil.copy2(STAGE / f"{stem}.txt", OUT / "labels" / split / f"{stem}.txt")

    (OUT / "data.yaml").write_text(
        f"# CivicSweep AI - Indian number-plate detector\n"
        f"path: {OUT.as_posix()}\n"
        f"train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: 1\nnames: {PLATE_NAMES}\n", encoding="utf-8")

    summary = {s: {"images": len(rs), "sources": dict(Counter(r["source"] for r in rs))}
               for s, rs in splits.items()}
    (OUT / "curation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.rmtree(STAGE, ignore_errors=True)
    log("plate", f"built {sum(len(v) for v in splits.values())} images -> {OUT}")
    for split, rs in splits.items():
        log("plate", f"  {split}: {len(rs)} images, {sum(r['n_boxes'] for r in rs)} boxes")


if __name__ == "__main__":
    main()
