#!/usr/bin/env python3
"""Automated verification + visual sanity grids for both YOLO datasets."""
from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common import DATASETS, parse_yolo_line, render_grid

DATASETS_TO_CHECK = [
    (DATASETS / "waste_detection", ["garbage_bag", "waste_pile", "loose_litter"]),
    (DATASETS / "indian_plates", ["number_plate"]),
]
SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def verify(root: Path, names: list[str]) -> tuple[bool, dict]:
    errors: list[str] = []
    images_per_split: dict[str, int] = {}
    class_counts: Counter = Counter()
    areas: dict[int, list[float]] = defaultdict(list)
    backgrounds = 0
    total_images = 0
    train_samples = []

    for split in SPLITS:
        img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            errors.append(f"missing directory for {root.name}/{split}")
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        images_per_split[split] = len(imgs)
        total_images += len(imgs)
        for ip in imgs:
            lp = lbl_dir / f"{ip.stem}.txt"
            if not lp.exists():
                errors.append(f"missing label: {lp}")
                continue
            lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
            boxes = []
            for line_no, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                parsed = parse_yolo_line(line)
                if parsed is None:
                    errors.append(f"unparseable label {lp}:{line_no}: {line!r}")
                    continue
                cls, cx, cy, w, h = parsed
                if not 0 <= cls < len(names):
                    errors.append(f"class id {cls} out of range in {lp}:{line_no}")
                    continue
                if not all(math.isfinite(v) for v in (cx, cy, w, h)):
                    errors.append(f"NaN/inf coordinate in {lp}:{line_no}")
                    continue
                if not (0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                    errors.append(f"width/height out of range in {lp}:{line_no}: {w},{h}")
                    continue
                if cx - w / 2 < -0.001 or cx + w / 2 > 1.001 or \
                   cy - h / 2 < -0.001 or cy + h / 2 > 1.001:
                    errors.append(f"box outside image bounds in {lp}:{line_no}")
                    continue
                if w * h < 0.0008:
                    errors.append(f"microscopic box (area {w*h:.6f}) in {lp}:{line_no}")
                    continue
                boxes.append((cls, cx, cy, w, h))
                class_counts[names[cls]] += 1
                areas[cls].append(w * h)
            if not boxes:
                backgrounds += 1
            if split == "train":
                train_samples.append((ip, boxes))

    grid = root / "sanity_check.jpg"
    render_grid(train_samples, names, grid, cols=4, rows=4)

    print(f"\n{'=' * 68}")
    print(f"DATASET: {root.name}")
    print(f"{'=' * 68}")
    print(f"  images per split : " + " | ".join(f"{s}={images_per_split.get(s, 0)}" for s in SPLITS))
    print(f"  total images     : {total_images}")
    print(f"  background images: {backgrounds} ({100 * backgrounds / total_images:.1f}%)"
          if total_images else "  background images: n/a")
    print("  class instance counts / mean normalized box area:")
    for i, name in enumerate(names):
        mean = sum(areas[i]) / len(areas[i]) if areas[i] else 0.0
        print(f"    {i}: {name:<15} n={class_counts[name]:<6} mean_area={mean:.5f}")
    print(f"  sanity grid      : {grid}")
    print(f"  integrity errors : {len(errors)}")
    for e in errors[:12]:
        print(f"    ! {e}")
    if len(errors) > 12:
        print(f"    ... and {len(errors) - 12} more")
    ok = not errors and total_images > 0
    print(f"  RESULT           : {'PASS' if ok else 'FAIL'}")
    return ok, {"images": images_per_split, "classes": dict(class_counts),
                "background_pct": 100 * backgrounds / total_images if total_images else 0,
                "errors": len(errors)}


def main() -> int:
    all_ok = True
    for root, names in DATASETS_TO_CHECK:
        data_yaml = root / "data.yaml"
        if not data_yaml.exists():
            print(f"[verify] FAIL: missing {data_yaml}")
            all_ok = False
        else:
            text = data_yaml.read_text(encoding="utf-8")
            if "names:" not in text or all(n in text for n in names):
                print(f"[verify] config OK: {data_yaml}")
            else:
                print(f"[verify] FAIL: class names mismatch in {data_yaml}")
                all_ok = False
        ok, _ = verify(root, names)
        all_ok &= ok
    print("\nOVERALL:", "PASS - both datasets verified" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
