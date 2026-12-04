"""Render Stage 1 (Pose + Waste + Vehicle + ByteTrack) and Stage 2 (Privacy + ANPR) demo pack."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.stage1.config import Stage1Config
from vision.stage1.pipeline import Stage1Pipeline
from vision.stage1.roi import NoDumpingROI
from vision.stage2.pipeline import Stage2Pipeline
from vision.stage2.plate_detector import PlateDetector
from vision.stage2.plate_ocr import PlateOCR


def _load_padded_frames(video_path: Path, pad_sec: float = 1.0) -> tuple[list[np.ndarray], float, tuple[int, int]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames in video: {video_path}")

    pad_count = max(1, int(round(fps * pad_sec)))
    padded = [frames[0].copy() for _ in range(pad_count)] + frames + [frames[-1].copy() for _ in range(pad_count)]
    h, w = frames[0].shape[:2]
    return padded, fps, (w, h)


def _write_video(frames: list[np.ndarray], out_path: Path, fps: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def run_stage1_for_video(
    video_path: Path,
    roi_poly: list[list[float]],
    out_realtime: Path,
    out_slowmo: Path | None = None,
    events_dir: Path = Path("outputs/demo_pack/stage1_events"),
) -> list[Path]:
    frames, fps, _ = _load_padded_frames(video_path, pad_sec=1.0)
    cfg = Stage1Config(
        device=0,
        waste_conf=0.15,
        default_fps=fps,
        output_events_dir=str(events_dir),
    )
    roi = NoDumpingROI(normalized_polygon=roi_poly, margin_px=cfg.roi_margin_px)
    pipeline = Stage1Pipeline(config=cfg, roi=roi, load_models=True)

    annotated_frames: list[np.ndarray] = []
    exported_dirs: list[Path] = []
    for idx, frame in enumerate(frames):
        ts = idx / fps
        res = pipeline.process_frame(
            frame_bgr=frame,
            frame_idx=idx,
            timestamp_sec=ts,
            annotate=True,
            fps_display=fps,
        )
        vis = res["annotated_frame"] if res["annotated_frame"] is not None else frame
        annotated_frames.append(vis)
        exported_dirs.extend(res["exported_dirs"])

    _write_video(annotated_frames, out_realtime, fps=fps)
    if out_slowmo is not None:
        _write_video(annotated_frames, out_slowmo, fps=max(1.0, fps * 0.5))

    return exported_dirs


def build_stage2_3frame_strip(event_dir: Path, out_path: Path) -> None:
    s2 = Stage2Pipeline()
    report = s2.process_event(event_dir)
    event_id = report.get("event_id", event_dir.name)
    masked_dir = Path(s2.config.output_incidents_dir) / event_id / "masked_keyframes"

    names = ["pre_throw.jpg", "mid_throw.jpg", "post_throw.jpg"]
    labels = ["PRE-THROW (DPDP Masked)", "MID-THROW (Offender Tracked)", "POST-THROW (Evidence)"]
    imgs: list[np.ndarray] = []
    for name, label in zip(names, labels):
        p = masked_dir / name
        if p.exists():
            img = cv2.imread(str(p))
        else:
            img = np.zeros((360, 640, 3), dtype=np.uint8)
        if img is None:
            img = np.zeros((360, 640, 3), dtype=np.uint8)
        img = cv2.resize(img, (640, 360))
        cv2.rectangle(img, (0, 0), (640, 34), (15, 23, 42), -1)
        cv2.putText(img, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 189, 248), 2, cv2.LINE_AA)
        imgs.append(img)

    strip = np.hstack(imgs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), strip)


def build_anpr_showcase(video_path: Path, out_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_indices = sorted(set([max(0, int(total * r)) for r in (0.15, 0.35, 0.55, 0.75, 0.85)]))

    detector = PlateDetector()
    ocr = PlateOCR()

    best_frame: np.ndarray | None = None
    best_crops: list[tuple[np.ndarray, np.ndarray, str, float]] = []

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        plates = detector.detect(frame)
        crops_for_frame: list[tuple[np.ndarray, np.ndarray, str, float]] = []
        vis = frame.copy()
        for p in plates:
            if isinstance(p, dict):
                x1, y1, x2, y2 = [int(v) for v in p["bbox"]]
                p_conf = float(p.get("conf", 0.0))
            elif hasattr(p, "bbox"):
                x1, y1, x2, y2 = [int(v) for v in p.bbox]
                p_conf = float(getattr(p, "conf", 0.0))
            elif isinstance(p[0], (tuple, list)):
                x1, y1, x2, y2 = [int(v) for v in p[0][:4]]
                p_conf = float(p[1]) if len(p) > 1 else 0.0
            else:
                x1, y1, x2, y2 = [int(v) for v in p[:4]]
                p_conf = float(p[4]) if len(p) > 4 else 0.0
            crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            if crop.size == 0:
                continue
            read_res = ocr.read(crop)
            text = str((read_res.get("text") if isinstance(read_res, dict) else getattr(read_res, "text", None)) or "UNREADABLE")
            conf = float((read_res.get("confidence") if isinstance(read_res, dict) else getattr(read_res, "confidence", None)) or p_conf)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (34, 197, 94), 3)
            cv2.putText(
                vis,
                f"{text} ({conf:.2f})",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (34, 197, 94),
                2,
                cv2.LINE_AA,
            )
            crops_for_frame.append((crop, vis, text, conf))
        if len(crops_for_frame) > len(best_crops):
            best_crops = crops_for_frame
            best_frame = vis

    cap.release()

    if best_frame is None:
        cap = cv2.VideoCapture(str(video_path))
        _, best_frame = cap.read()
        cap.release()

    # Compose 1280x720 dark-theme ANPR showcase
    canvas = np.full((720, 1280, 3), (15, 23, 42), dtype=np.uint8)
    cv2.putText(
        canvas,
        "CivicSweep-AI | Stage 2 Indian ANPR Showcase (YOLOv26n + PlateOCR)",
        (28, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )

    main_vis = cv2.resize(best_frame, (820, 462))
    canvas[70:532, 28:848] = main_vis

    y_off = 80
    for i, (crop, _, text, conf) in enumerate(best_crops[:3]):
        zoom = cv2.resize(crop, (360, 110), interpolation=cv2.INTER_CUBIC)
        canvas[y_off : y_off + 110, 880:1240] = zoom
        cv2.rectangle(canvas, (880, y_off), (1240, y_off + 110), (56, 189, 248), 2)
        cv2.putText(
            canvas,
            f"Plate #{i+1}: {text}  conf={conf:.2f}",
            (880, y_off + 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (74, 222, 128),
            2,
            cv2.LINE_AA,
        )
        y_off += 170

    if not best_crops:
        cv2.putText(
            canvas,
            "No plates detected in sampled frames",
            (880, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (248, 113, 113),
            2,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return {"plates_found": len(best_crops), "texts": [c[2] for c in best_crops]}


def main() -> None:
    roi_cfg = json.loads(Path("demo_assets/roi_video2.json").read_text(encoding="utf-8"))
    v2_path = Path("demo/videos/video_02.mp4")
    v1_path = Path("demo/videos/video_01.mp4")

    print("Running Stage 1 on video_02.mp4...")
    v2_events = run_stage1_for_video(
        video_path=v2_path,
        roi_poly=roi_cfg["video_02"],
        out_realtime=Path("outputs/demo_pack/clips/video2_stage1_realtime.mp4"),
        out_slowmo=Path("outputs/demo_pack/clips/video2_stage1_slowmo_05x.mp4"),
    )
    print(f"video_02 Stage 1 events exported: {v2_events}")

    print("Running Stage 1 on video_01.mp4...")
    v1_events = run_stage1_for_video(
        video_path=v1_path,
        roi_poly=roi_cfg["video_01"],
        out_realtime=Path("outputs/demo_pack/clips/video1_stage1_annotated.mp4"),
        out_slowmo=None,
    )
    print(f"video_01 Stage 1 events exported: {v1_events}")

    if v2_events:
        print("Running Stage 2 on video_02 event...")
        build_stage2_3frame_strip(v2_events[0], Path("outputs/demo_pack/stage2/3frame_strip_masked.jpg"))
    else:
        print("No Stage 1 event fired on video_02; skipping 3-frame strip.")

    print("Running ANPR showcase on video_02.mp4...")
    anpr_info = build_anpr_showcase(v2_path, Path("outputs/demo_pack/stage2/anpr_plate_showcase.jpg"))
    print(f"ANPR showcase result: {anpr_info}")


if __name__ == "__main__":
    main()
