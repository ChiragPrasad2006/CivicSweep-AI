#!/usr/bin/env python3
"""One-off rebalance: raise waste_dataset hard-negative share to ~12%.

The main curate_waste_dataset.py already uses Indian road frames from the plate
dataset as a negative source; this script brings an existing build in line with
that behaviour without re-running the multi-gigabyte source staging.
"""
from __future__ import annotations

import json
import random
import shutil
from collections import Counter
from pathlib import Path

from common import DATASETS, SEED, WASTE_NAMES, stratified_split, parse_yolo_line, write_yolo_labels

ROOT = DATASETS / "waste_detection"
NEW = DATASETS / "_waste_rebalance"
PLATES = DATASETS / "indian_plates" / "images" / "train"


def labels_of(path: Path):
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        p = parse_yolo_line(line)
        if p:
            out.append(p)
    return out


def main() -> None:
    records = []
    for split in ("train", "val", "test"):
        img_dir = ROOT / "images" / split
        for ip in sorted(img_dir.glob("*.jpg")):
            labs = labels_of(ROOT / "labels" / split / f"{ip.stem}.txt")
            primary = (max(Counter(l[0] for l in labs).items(), key=lambda kv: kv[1])[0]
                       if labs else "bg")
            records.append({"ip": ip, "labels": labs, "primary": str(primary)})

    positives = sum(r["primary"] != "bg" for r in records)
    target = round(positives * 0.12)
    have = sum(r["primary"] == "bg" for r in records)
    need = max(0, target - have)
    plate_files = sorted(PLATES.glob("*.jpg"))
    random.Random(SEED).shuffle(plate_files)
    for p in plate_files[:need]:
        records.append({"ip": p, "labels": [], "primary": "bg"})

    splits = stratified_split(records, lambda r: r["primary"])
    for split, rs in splits.items():
        (NEW / "images" / split).mkdir(parents=True, exist_ok=True)
        (NEW / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(rs):
            stem = f"waste_bal_{split}_{i:05d}"
            shutil.copy2(r["ip"], NEW / "images" / split / f"{stem}.jpg")
            write_yolo_labels(r["labels"], NEW / "labels" / split / f"{stem}.txt")

    (NEW / "data.yaml").write_text(
        f"# CivicSweep AI - waste detector\npath: {(DATASETS / 'waste_detection').as_posix()}\n"
        f"train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: 3\nnames: {WASTE_NAMES}\n", encoding="utf-8")
    summary = {s: {"images": len(rs), "primary_classes": dict(Counter(r["primary"] for r in rs))}
               for s, rs in splits.items()}
    (NEW / "curation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    shutil.rmtree(ROOT)
    NEW.rename(ROOT)
    print(f"[rebalance] added {min(need, len(plate_files))} negatives; "
          f"background share {sum(r['primary'] == 'bg' for r in records) / len(records):.1%}")
    for s, rs in splits.items():
        print(f"[rebalance] {s}: {len(rs)} images")


if __name__ == "__main__":
    main()
