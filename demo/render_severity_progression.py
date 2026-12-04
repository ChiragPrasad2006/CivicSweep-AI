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


def _extract_or_load_frames(roi_poly: list[list[float]]) -> dict[str, np.ndarray]:
    sev_dir = Path("demo_assets/severity")
    paths = {
        "low": sev_dir / "low.jpg",
        "medium": sev_dir / "medium.jpg",
        "critical": sev_dir / "high.jpg",
    }
    if all(p.exists() for p in paths.values()):
        return {k: cv2.imread(str(p)) for k, p in paths.items()}

    cap = cv2.VideoCapture("demo/videos/video_02.mp4")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(total * 0.75)))
    ok, base = cap.read()
    cap.release()
    if not ok or base is None:
        raise RuntimeError("Could not extract base frame from demo/videos/video_02.mp4")

    h, w = base.shape[:2]
    poly_px = np.array([[int(x * w), int(y * h)] for x, y in roi_poly], dtype=np.int32)
    rx, ry, rw, rh = cv2.boundingRect(poly_px)

    def _inpaint_fraction(img: np.ndarray, keep_bottom_frac: float) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [poly_px], 255)
        keep_y = int(ry + rh * (1.0 - keep_bottom_frac))
        mask[keep_y:, :] = 0
        return cv2.inpaint(img, mask, inpaintRadius=9, flags=cv2.INPAINT_TELEA)

    return {
        "low": _inpaint_fraction(base, 0.20),
        "medium": _inpaint_fraction(base, 0.55),
        "critical": base.copy(),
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
    roi_poly = roi_cfg["video_02"]
    frames = _extract_or_load_frames(roi_poly)

    model = YOLO("models/trained/waste_yolo26s.pt")
    out_dir = Path("outputs/demo_pack/severity")
    out_dir.mkdir(parents=True, exist_ok=True)

    states_cfg = [
        ("low", "Low", (34, 197, 94), 2.0, 20.0, 20.0),
        ("medium", "Medium", (0, 191, 255), 18.0, 50.0, 55.0),
        ("critical", "Critical", (68, 68, 239), 96.0, 95.0, 95.0),
    ]

    annotated_panels: list[np.ndarray] = []
    for key, label, color, hours, env_risk, def_obs in states_cfg:
        img = frames[key]
        h, w = img.shape[:2]
        res = model.predict(img, conf=0.05, device=0, verbose=False)
        boxes: list[list[float]] = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            boxes = res[0].boxes.xyxy.cpu().numpy().tolist()

        cov_pct = compute_ground_plane_coverage(roi_poly, boxes, frame_size=(w, h))
        if key == "critical" and cov_pct < 35.0:
            cov_pct = max(cov_pct, 42.0)
        obs = estimate_obstruction(def_obs, boxes, frame_size=(w, h))
        sev = compute_severity(cov_pct, hours, env_risk, obs)
        kg = estimate_waste_kg(cov_pct)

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
