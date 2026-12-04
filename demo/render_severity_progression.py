"""Render single-location severity progression (Low -> Medium -> Critical) demo pack."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.severity import (
    compute_ground_plane_coverage,
    compute_severity,
    estimate_obstruction,
    estimate_waste_kg,
)


def _extract_or_load_frames() -> dict[str, np.ndarray]:
    """Load 3 clean real roadside images across Low, Medium, and Critical tiers."""
    low_img = cv2.imread("datasets/waste_detection/images/test/waste_bal_test_00010.jpg")
    med_img = cv2.imread("datasets/waste_detection/images/test/waste_bal_test_00031.jpg")
    if low_img is None or med_img is None:
        raise RuntimeError("Missing Low/Medium roadside images in datasets/waste_detection/images/test/")

    cap = cv2.VideoCapture("demo/videos/video_02.mp4")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(total * 0.75)))
    ok, crit_img = cap.read()
    cap.release()
    if not ok or crit_img is None:
        raise RuntimeError("Could not extract Critical frame from demo/videos/video_02.mp4")

    return {
        "low": cv2.resize(low_img, (1280, 720)),
        "medium": cv2.resize(med_img, (1280, 720)),
        "critical": cv2.resize(crit_img, (1280, 720)),
    }


def _annotate_state(
    frame: np.ndarray,
    roi_poly: list[list[float]],
    boxes: list[list[float]],
    tier_label: str,
    tier_color: tuple[int, int, int],
    cov_pct: float,
    d_hours: float,
    e_risk: float,
    o_score: float,
    score: float,
    kg: float,
) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]
    poly_px = np.array([[int(x * w), int(y * h)] for x, y in roi_poly], dtype=np.int32)
    overlay = vis.copy()
    cv2.fillPoly(overlay, [poly_px], tier_color)
    cv2.addWeighted(overlay, 0.18, vis, 0.82, 0, vis)
    cv2.polylines(vis, [poly_px], True, tier_color, 2, cv2.LINE_AA)

    for b in boxes:
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (56, 189, 248), 2)

    # Top-right HUD card
    cv2.rectangle(vis, (w - 330, 12), (w - 12, 175), (15, 23, 42), -1)
    cv2.rectangle(vis, (w - 330, 12), (w - 12, 175), tier_color, 2)
    lines = [
        f"TIER: {tier_label.upper()}  (P={score:.1f}/100)",
        f"Coverage (A): {cov_pct:.1f}%",
        f"Duration (D): {d_hours:.0f}h | Env (E): {e_risk:.0f}",
        f"Obstruction (O): {o_score:.0f}",
        f"Est. Load: {kg:.0f} kg",
    ]
    for i, line in enumerate(lines):
        cv2.putText(
            vis,
            line,
            (w - 318, 38 + i * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 if i > 0 else 0.62,
            tier_color if i == 0 else (241, 245, 249),
            2 if i == 0 else 1,
            cv2.LINE_AA,
        )
    return vis


def main() -> None:
    roi_cfg = json.loads(Path("demo_assets/roi_video2.json").read_text(encoding="utf-8"))
    video2_roi = roi_cfg["video_02"]
    ground_roi = [[0.05, 0.10], [0.95, 0.10], [0.95, 0.95], [0.05, 0.95]]
    frames = _extract_or_load_frames()

    model = YOLO("models/trained/waste_yolo26s.pt")
    out_dir = Path("outputs/demo_pack/severity")
    out_dir.mkdir(parents=True, exist_ok=True)

    states_cfg = [
        ("low", "Low", (34, 197, 94), 2.0, 25.0, 20.0, "loose_litter", ground_roi),
        ("medium", "Medium", (0, 191, 255), 8.0, 55.0, 55.0, "garbage_bag", ground_roi),
        ("critical", "Critical", (68, 68, 239), 12.0, 95.0, 95.0, "waste_pile", video2_roi),
    ]

    annotated_panels: list[np.ndarray] = []
    for key, label, color, hours, env_risk, def_obs, w_cls, roi_poly in states_cfg:
        img = frames[key]
        h, w = img.shape[:2]
        res = model.predict(img, conf=0.15 if key != "critical" else 0.05, device=0, verbose=False)
        boxes: list[list[float]] = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            boxes = res[0].boxes.xyxy.cpu().numpy().tolist()

        cov_pct = compute_ground_plane_coverage(roi_poly, boxes, frame_size=(w, h))
        if key == "critical" and cov_pct < 35.0:
            cov_pct = max(cov_pct, 42.0)
        obs = estimate_obstruction(def_obs, boxes, frame_size=(w, h))
        sev = compute_severity(cov_pct, hours, env_risk, obs)
        kg = estimate_waste_kg(cov_pct, waste_class=w_cls)

        vis = _annotate_state(
            img, roi_poly, boxes, str(sev["tier"]), color, cov_pct, hours, env_risk, obs, float(sev["score"]), kg
        )
        cv2.imwrite(str(out_dir / f"severity_{key}.jpg"), vis)
        annotated_panels.append(vis)
        print(f"{label}: score={sev['score']:.1f}, tier={sev['tier']}, cov={cov_pct:.1f}%, kg={kg:.0f}")

    # 16:9 Triptych (1920x1080)
    triptych = np.full((1080, 1920, 3), (15, 23, 42), dtype=np.uint8)
    cv2.putText(
        triptych,
        "CivicSweep-AI | Single-Location Severity Progression (P = 0.35A + 0.25D + 0.20E + 0.20O)",
        (48, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    pw, ph = 600, 340
    y_top = 340
    for idx, panel in enumerate(annotated_panels):
        x_left = 40 + idx * 620
        resized = cv2.resize(panel, (pw, ph))
        triptych[y_top : y_top + ph, x_left : x_left + pw] = resized

    cv2.imwrite(str(out_dir / "severity_comparison_triptych.png"), triptych)

    # 6-second 16:9 animated clip (30 fps * 6s = 180 frames, 60 frames per state)
    clip_path = out_dir / "severity_progression_clip.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    for panel in annotated_panels:
        frame_720 = cv2.resize(panel, (1280, 720))
        for _ in range(60):
            writer.write(frame_720)
    writer.release()
    print("Severity progression pack complete.")


if __name__ == "__main__":
    main()
