#!/usr/bin/env python3
"""Shared helpers for the CivicSweep-AI dataset curation scripts."""
from __future__ import annotations

import io
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
import numpy as np
import xml.etree.ElementTree as ET

WORKSPACE = Path(__file__).resolve().parents[2]
DATASETS = WORKSPACE / "datasets"
RAW = Path(os.environ.get("CIVICSWEEP_RAW_DIR", str(DATASETS / "raw"))).resolve()
SEED = 42
MAX_SIDE = 1280
MIN_AREA = 0.0008  # drop microscopic boxes (CCTV specks / cigarette butts)

WASTE_NAMES = ["garbage_bag", "waste_pile", "loose_litter"]
PLATE_NAMES = ["number_plate"]


def log(prefix: str, msg: str) -> None:
    print(f"[{prefix}] {msg}", flush=True)


def save_resized_image(image_bytes: bytes, dest: Path) -> tuple[int, int] | None:
    """Open, sanitize and resize an image; return saved (w, h) or None if corrupt."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            im.draft("RGB", (MAX_SIDE * 2, MAX_SIDE * 2))
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if w < 32 or h < 32:
                return None
            if max(w, h) > MAX_SIDE:
                scale = MAX_SIDE / max(w, h)
                im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                               Image.Resampling.LANCZOS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            im.save(dest, "JPEG", quality=85, optimize=False)
            return im.size
    except Exception:
        return None


def dhash(image_bytes: bytes) -> int | None:
    """64-bit difference hash for perceptual deduplication (no imagehash dep)."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            im.draft("L", (64, 64))
            g = ImageOps.grayscale(ImageOps.exif_transpose(im)).resize((9, 8), Image.Resampling.LANCZOS)
        a = np.asarray(g, dtype=np.int16)
        bits = (a[:, 1:] > a[:, :-1]).flatten()
        value = 0
        for b in bits:
            value = (value << 1) | int(b)
        return value
    except Exception:
        return None


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def is_duplicate(h: int | None, seen: list[int], max_dist: int = 4) -> bool:
    if h is None:
        return False
    return any(hamming(h, prev) <= max_dist for prev in seen)


def clean_box(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float] | None:
    """Clamp a YOLO box into [0,1]; return None if degenerate or too small."""
    if not all(math.isfinite(v) for v in (cx, cy, w, h)):
        return None
    if w <= 0 or h <= 0:
        return None
    x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
    x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
    if x2 <= x1 or y2 <= y1:
        return None
    nw, nh = x2 - x1, y2 - y1
    if nw * nh < MIN_AREA:
        return None
    return ((x1 + x2) / 2, (y1 + y2) / 2, nw, nh)


def parse_yolo_line(line: str) -> tuple[int, float, float, float, float] | None:
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cls = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
    except (ValueError, TypeError):
        return None
    return cls, cx, cy, w, h


def write_yolo_labels(labels: list[tuple[int, float, float, float, float]], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        for cls, cx, cy, w, h in labels:
            fh.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def parse_voc_xml(path: Path) -> tuple[int, int, list[tuple[str, float, float, float, float]]]:
    """Return (width, height, boxes) with boxes as (name, cx, cy, w, h) normalized."""
    root = ET.parse(path).getroot()
    size = root.find("size")
    iw = int(size.findtext("width", "0")) if size is not None else 0
    ih = int(size.findtext("height", "0")) if size is not None else 0
    boxes = []
    if iw <= 0 or ih <= 0:
        return iw, ih, boxes
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
            x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        boxes.append((name, (x1 + x2) / (2 * iw), (y1 + y2) / (2 * ih),
                      (x2 - x1) / iw, (y2 - y1) / ih))
    return iw, ih, boxes


def stratified_split(items: list[dict], key_fn, ratios=(0.80, 0.15, 0.05), seed: int = SEED):
    """Split items into train/val/test, stratifying by key_fn(item)."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        groups[str(key_fn(it))].append(it)
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for _, group in sorted(groups.items()):
        rng.shuffle(group)
        n = len(group)
        n_train = round(n * ratios[0])
        n_val = round(n * ratios[1])
        # keep at least one val/test sample when the class is large enough
        if n >= 20:
            n_train = min(n_train, n - 2)
            n_val = min(max(n_val, 1), n - n_train - 1)
        out["train"].extend(group[:n_train])
        out["val"].extend(group[n_train:n_train + n_val])
        out["test"].extend(group[n_train + n_val:])
    for split in out:
        rng.shuffle(out[split])
    return out


def random_split(items: list[dict], ratios=(0.80, 0.15, 0.05), seed: int = SEED):
    return stratified_split(items, lambda _: "all", ratios, seed)


def render_grid(samples: list[tuple[Path, list[tuple[int, float, float, float, float]]]],
                names: list[str], dest: Path, cols: int = 4, rows: int = 4,
                cell: tuple[int, int] = (260, 200), seed: int = SEED) -> None:
    """Render a cols x rows annotated grid of random samples."""
    rng = random.Random(seed)
    chosen = rng.sample(samples, min(cols * rows, len(samples))) if samples else []
    palette = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0"]
    grid = Image.new("RGB", (cell[0] * cols, cell[1] * rows), "#f2f2f2")
    draw = ImageDraw.Draw(grid)
    for k, (path, boxes) in enumerate(chosen):
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
        except Exception:
            continue
        im.thumbnail(cell)
        x, y = (k % cols) * cell[0], (k // cols) * cell[1]
        grid.paste(im, (x, y))
        for cls, cx, cy, w, h in boxes[:12]:
            color = palette[cls % len(palette)]
            bx1, by1 = x + (cx - w / 2) * im.width, y + (cy - h / 2) * im.height
            bx2, by2 = x + (cx + w / 2) * im.width, y + (cy + h / 2) * im.height
            draw.rectangle([bx1, by1, bx2, by2], outline=color, width=2)
            label = names[cls] if 0 <= cls < len(names) else str(cls)
            draw.rectangle([bx1, max(y, by1 - 13), bx1 + 8 * len(label) + 6, max(y, by1)],
                           fill=color)
            draw.text((bx1 + 3, max(y, by1 - 12)), label, fill="white")
        draw.text((x + 3, y + 3), path.stem[:26], fill="black")
    dest.parent.mkdir(parents=True, exist_ok=True)
    grid.save(dest, "JPEG", quality=90)
