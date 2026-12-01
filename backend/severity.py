"""Severity & homography ground-plane coverage engine.

Given an ROI quadrilateral (normalized [0, 1] or pixel coordinates) and detected
waste bounding boxes, projects the waste footprints onto a flat top-down
ground-plane canvas via a 4-point perspective transform and computes the union
coverage percentage. The weighted municipal priority formula is

    P = 0.35*A + 0.25*D + 0.20*E + 0.20*O

where A = accumulation (ground-plane coverage %), D = duration uncleaned,
E = environmental risk from zone metadata, O = public obstruction.
"""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from backend import config

# Class-specific density multipliers for estimated waste load (kg).
WASTE_CLASS_FACTORS: dict[str, float] = {
    "waste_pile": 1.5,
    "garbage_bag": 1.0,
    "loose_litter": 0.6,
}
DEFAULT_WASTE_CLASS_FACTOR = 1.0


def _as_pairs(polygon: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[float(p[0]), float(p[1])] for p in polygon]


def _looks_normalized(pairs: list[list[float]], frame_size: Optional[tuple[int, int]]) -> bool:
    """Normalized [0, 1] when every coordinate is within [0, 1] (and a frame is hinted)."""
    all_in_unit = all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in pairs)
    if frame_size is not None:
        return all_in_unit
    # Without a frame hint: treat values > 1 as pixels, else normalized.
    return all_in_unit


def _scale_polygon(pairs: list[list[float]], frame_size: Optional[tuple[int, int]]) -> np.ndarray:
    if frame_size is None:
        return np.array(pairs, dtype=np.float32)
    width, height = frame_size
    if _looks_normalized(pairs, frame_size):
        return np.array([[x * width, y * height] for x, y in pairs], dtype=np.float32)
    return np.array(pairs, dtype=np.float32)


def _rasterize_polygon(polygon_px: np.ndarray, size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    pts = np.round(polygon_px).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def compute_ground_plane_coverage(
    roi_polygon: Sequence[Sequence[float]],
    waste_boxes: Optional[Sequence[Sequence[float]]] = None,
    frame_size: Optional[tuple[int, int]] = None,
    canvas_size: int = config.CANVAS_SIZE,
) -> float:
    """Ground-plane coverage percentage A in [0, 100].

    A 4-point ROI quadrilateral is perspective-warped onto a flat
    ``canvas_size`` square canvas; waste box footprints are transformed with the
    same homography and their union area is measured against the canvas.

    Fallback (clean, no exceptions): when the ROI does not have exactly 4
    corners, a direct ROI-overlap area ratio is used instead.
    """
    pairs = _as_pairs(roi_polygon)
    if not pairs:
        return 0.0
    boxes = [list(map(float, b)) for b in (waste_boxes or [])]
    if not boxes:
        return 0.0

    roi_px = _scale_polygon(pairs, frame_size)

    # Fallback: ROI is not a quadrilateral -> direct ROI-overlap ratio.
    if len(pairs) != 4:
        poly_mask = _rasterize_polygon(roi_px, canvas_size)
        poly_area = float(poly_mask.sum())
        if poly_area <= 0.0:
            return 0.0
        boxes_mask = _rasterize_boxes(boxes, frame_size, roi_px, canvas_size)
        overlap = float(np.logical_and(poly_mask, boxes_mask).sum())
        return float(min(100.0, 100.0 * overlap / poly_area))

    # 4-point homography onto the flat ground-plane canvas.
    src = roi_px.astype(np.float32)
    dst = np.array(
        [[0, 0], [canvas_size - 1, 0], [canvas_size - 1, canvas_size - 1], [0, canvas_size - 1]],
        dtype=np.float32,
    )
    try:
        h_matrix = cv2.getPerspectiveTransform(src, dst)
    except cv2.error:
        return 0.0
    if not np.isfinite(h_matrix).all():
        return 0.0

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    for box in boxes:
        corners = np.array(
            [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
            dtype=np.float32,
        )
        if frame_size is not None and _looks_normalized(
            [[box[0], box[1]], [box[2], box[3]]],
            frame_size,
        ):
            # Box given in normalized coordinates.
            width, height = frame_size
            corners = np.array(
                [
                    [box[0] * width, box[1] * height],
                    [box[2] * width, box[1] * height],
                    [box[2] * width, box[3] * height],
                    [box[0] * width, box[3] * height],
                ],
                dtype=np.float32,
            )
        proj = cv2.perspectiveTransform(corners.reshape(1, 4, 2), h_matrix).reshape(4, 2)
        pts = np.round(proj).astype(np.int32)
        cv2.fillPoly(canvas, [pts], 1)
    covered = float(canvas.sum())
    return float(min(100.0, 100.0 * covered / float(canvas_size * canvas_size)))


def _rasterize_boxes(
    boxes: list[list[float]],
    frame_size: Optional[tuple[int, int]],
    roi_px: np.ndarray,
    canvas_size: int,
) -> np.ndarray:
    """Rasterize waste boxes on the ROI bounding grid (fallback path)."""
    mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    # Map image space onto the canvas by fitting the ROI bounding box.
    x_min, y_min = roi_px.min(axis=0)
    x_max, y_max = roi_px.max(axis=0)
    span_x = max(x_max - x_min, 1e-6)
    span_y = max(y_max - y_min, 1e-6)
    for box in boxes:
        x1, y1, x2, y2 = box
        if frame_size is not None and _looks_normalized(
            [[x1, y1], [x2, y2]], frame_size
        ):
            width, height = frame_size
            x1, x2 = x1 * width, x2 * width
            y1, y2 = y1 * height, y2 * height
        cx1 = int(round((x1 - x_min) / span_x * (canvas_size - 1)))
        cx2 = int(round((x2 - x_min) / span_x * (canvas_size - 1)))
        cy1 = int(round((y1 - y_min) / span_y * (canvas_size - 1)))
        cy2 = int(round((y2 - y_min) / span_y * (canvas_size - 1)))
        cx1, cx2 = sorted((max(0, cx1), min(canvas_size - 1, cx2)))
        cy1, cy2 = sorted((max(0, cy1), min(canvas_size - 1, cy2)))
        mask[cy1:cy2 + 1, cx1:cx2 + 1] = 1
    return mask


def duration_score(hours_uncleaned: float, saturation_h: float = config.DURATION_SATURATION_H) -> float:
    """D in [0, 100]: linear from 0 at detection to 100 at >= 12 h uncleaned."""
    hours = max(0.0, float(hours_uncleaned))
    return float(min(100.0, 100.0 * hours / float(saturation_h)))


def tier_for_score(score: float) -> str:
    """Severity tier: >= 75 critical, 45-74.9 medium, < 45 low."""
    if score >= config.TIER_CRITICAL_MIN:
        return "critical"
    if score >= config.TIER_MEDIUM_MIN:
        return "medium"
    return "low"


def compute_severity(
    accumulation_pct: float,
    hours_uncleaned: float,
    env_risk: float,
    obstruction: float,
) -> dict[str, object]:
    """Weighted priority formula P = 0.35A + 0.25D + 0.20E + 0.20O."""
    a = float(min(100.0, max(0.0, accumulation_pct)))
    d = duration_score(hours_uncleaned)
    e = float(min(100.0, max(0.0, env_risk)))
    o = float(min(100.0, max(0.0, obstruction)))
    score = (
        config.W_ACCUMULATION * a
        + config.W_DURATION * d
        + config.W_ENV_RISK * e
        + config.W_OBSTRUCTION * o
    )
    score = float(min(100.0, max(0.0, score)))
    return {"score": score, "tier": tier_for_score(score)}


def estimate_waste_kg(accumulation_pct: float, waste_class: str = "garbage_bag") -> float:
    """Estimated waste load in kg in [50, 1200] from coverage and waste class."""
    a = float(min(100.0, max(0.0, accumulation_pct)))
    factor = WASTE_CLASS_FACTORS.get(waste_class, DEFAULT_WASTE_CLASS_FACTOR)
    base = config.MIN_WASTE_KG + (config.MAX_WASTE_KG - config.MIN_WASTE_KG) * (a / 100.0)
    return float(min(config.MAX_WASTE_KG, max(config.MIN_WASTE_KG, base * factor)))


def estimate_obstruction(
    default_obstruction: float,
    waste_boxes: Optional[Sequence[Sequence[float]]],
    frame_size: Optional[tuple[int, int]] = None,
) -> float:
    """O in [0, 100]: zone default, boosted when waste encroaches the road lane.

    Waste detected in the lower part of the frame (near the road/kerb line)
    or in a wide footprint is treated as encroaching on the carriageway.
    """
    o = float(min(100.0, max(0.0, default_obstruction)))
    if not waste_boxes:
        return o
    encroaching = False
    for box in waste_boxes:
        x1, y1, x2, y2 = map(float, box)
        if frame_size is not None and _looks_normalized([[x1, y1], [x2, y2]], frame_size):
            height = frame_size[1]
            y1, y2 = y1 * height, y2 * height
            h = height
        else:
            h = frame_size[1] if frame_size is not None else max(y2, 1.0)
        center_y = (y1 + y2) / 2.0
        width_ratio = (x2 - x1) / max(frame_size[0] if frame_size is not None else max(x2, 1.0), 1e-6)
        if center_y >= 0.6 * h or width_ratio >= 0.4:
            encroaching = True
            break
    if encroaching:
        o = min(100.0, o + 15.0)
    return o
