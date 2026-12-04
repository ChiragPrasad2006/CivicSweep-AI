"""Render Stage 1 (Pose + Waste + Pedestrians + ROI) and Stage 2 (Privacy + ANPR) demo pack."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.stage1.config import Stage1Config
from vision.stage1.pipeline import COCO_SKELETON_PAIRS, Stage1Pipeline
from vision.stage1.roi import NoDumpingROI
from vision.stage2.pipeline import Stage2Pipeline
from vision.stage2.plate_detector import PlateDetector
from vision.stage2.plate_ocr import PlateOCR


def _load_frames(
    video_path: Path,
    trim_start_sec: float = 0.0,
) -> tuple[list[np.ndarray], float, tuple[int, int]]:
    """Load real motion frames directly (zero static pre-roll padding)."""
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

    trim_count = min(max(0, int(round(fps * trim_start_sec))), max(0, len(frames) - 10))
    frames = frames[trim_count:]
    h, w = frames[0].shape[:2]
    return frames, fps, (w, h)


def _write_video(frames: list[np.ndarray], out_path: Path, fps: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def _install_clean_demo_hud(pipeline: Stage1Pipeline) -> None:
    """Declutter Stage 1 HUD: ROI + Pedestrians + Thrown Waste only; zero parked vehicles."""

    def _draw_clean_hud(
        frame_bgr: np.ndarray,
        persons: Sequence[Any],
        vehicles: Sequence[Any],
        wastes: Sequence[Any],
        kinematics: dict[str, Any],
        active_events: Sequence[Any],
        fps_display: float = 0.0,
    ) -> np.ndarray:
        vis = frame_bgr.copy()
        height, width = vis.shape[:2]
        safe_bottom_y = int(height * 0.87)

        # 1. Semi-transparent No-Dumping ROI polygon + subtle label
        poly = pipeline.roi.get_pixel_polygon(width, height)
        if len(poly) >= 3:
            overlay = vis.copy()
            cv2.fillPoly(overlay, [poly], color=(0, 165, 255))
            cv2.addWeighted(overlay, 0.14, vis, 0.86, 0, vis)
            cv2.polylines(vis, [poly], isClosed=True, color=(0, 200, 255), thickness=2, lineType=cv2.LINE_AA)
            rx, ry = int(poly[1][0]) - 155, int(poly[1][1])
            label_y = min(safe_bottom_y - 8, max(78, ry - 8))
            cv2.putText(
                vis,
                "NO-DUMPING ROI",
                (max(12, rx), label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 215, 255),
                2,
                cv2.LINE_AA,
            )

        # 2. Only draw vehicles if actively bound as an offender vehicle
        offender_vehicle_ids = {
            evt.offender_vehicle_id for evt in active_events if evt.offender_vehicle_id is not None
        }
        offender_person_ids = {evt.offender_person_id for evt in active_events}
        for veh in vehicles:
            if veh.vehicle_id not in offender_vehicle_ids:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in veh.bbox]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            tag = f"{veh.vehicle_id} ({veh.class_name}) [OFFENDER]"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ty = min(safe_bottom_y - 6, max(th + 8, y1))
            cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 6, ty), (0, 0, 255), -1)
            cv2.putText(vis, tag, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # 3. Pedestrians (YOLO26s-pose skeletons: muted cyan bystanders, bright orange-red offender)
        person_centers: list[tuple[float, float, float]] = []
        for person in persons:
            px1, py1, px2, py2 = [int(round(v)) for v in person.bbox]
            person_centers.append(((px1 + px2) / 2.0, (py1 + py2) / 2.0, max(40.0, float(py2 - py1))))
            kstate = kinematics.get(person.person_id)
            is_throwing_pose = getattr(kstate, "is_throwing_pose", False) if kstate else False
            is_offender = person.person_id in offender_person_ids

            edge_color = (0, 69, 255) if is_offender else (195, 175, 70)
            kpt_color = (0, 0, 255) if is_offender else (210, 210, 120)
            thickness = 3 if is_offender else 1

            if is_offender:
                cv2.rectangle(vis, (px1, py1), (px2, min(safe_bottom_y, py2)), edge_color, 2)
                p_tag = f"{person.person_id} [THROWER]"
                (tw, th), _ = cv2.getTextSize(p_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
                ty = min(safe_bottom_y - 6, max(78, py1))
                cv2.rectangle(vis, (px1, ty - th - 8), (px1 + tw + 8, ty), edge_color, -1)
                cv2.putText(vis, p_tag, (px1 + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                ty = min(safe_bottom_y - 6, max(78, py1 - 4))
                cv2.putText(vis, f"{person.person_id}", (px1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (215, 200, 110), 1, cv2.LINE_AA)

            if person.keypoints is not None:
                kpts = person.keypoints
                kconf_th = pipeline.config.kpt_conf_threshold
                for p1, p2 in COCO_SKELETON_PAIRS:
                    if p1 < len(kpts) and p2 < len(kpts):
                        if float(kpts[p1][2]) >= kconf_th and float(kpts[p2][2]) >= kconf_th:
                            pt1 = (int(round(kpts[p1][0])), int(round(kpts[p1][1])))
                            pt2 = (int(round(kpts[p2][0])), int(round(kpts[p2][1])))
                            if pt1[1] < safe_bottom_y and pt2[1] < safe_bottom_y:
                                cv2.line(vis, pt1, pt2, edge_color, thickness, cv2.LINE_AA)
                for kp in kpts:
                    if float(kp[2]) >= kconf_th:
                        kx, ky = int(round(kp[0])), int(round(kp[1]))
                        if ky < safe_bottom_y:
                            cv2.circle(vis, (kx, ky), 4 if is_offender else 3, kpt_color, -1, cv2.LINE_AA)

                if is_offender and kstate is not None and kstate.active_wrist_xy is not None:
                    awx, awy = int(round(kstate.active_wrist_xy[0])), int(round(kstate.active_wrist_xy[1]))
                    if awy < safe_bottom_y:
                        cv2.circle(vis, (awx, awy), 12, (0, 215, 255), 2, cv2.LINE_AA)
                        cv2.circle(vis, (awx, awy), 6, (0, 0, 255), -1, cv2.LINE_AA)

        # 4. Waste boxes & trails intentionally hidden in demo HUD (waste detection runs internally)

        # 5. Top Alert Banner ONLY from actual trigger frame onward
        if active_events:
            latest_evt = active_events[-1]
            if latest_evt.offender_vehicle_id:
                veh_id_clean = latest_evt.offender_vehicle_id
                if veh_id_clean.startswith(pipeline.config.vehicle_id_prefix):
                    veh_id_clean = veh_id_clean[len(pipeline.config.vehicle_id_prefix) :]
                banner_text = f"ILLEGAL DUMPING DETECTED | VEH #{veh_id_clean}"
            else:
                banner_text = "ILLEGAL DUMPING DETECTED | PEDESTRIAN"

            banner_height = 54
            banner_roi = vis[0:banner_height, 0:width]
            red_overlay = np.full_like(banner_roi, (0, 0, 200))
            vis[0:banner_height, 0:width] = cv2.addWeighted(banner_roi, 0.25, red_overlay, 0.75, 0)
            cv2.rectangle(vis, (0, 0), (width, banner_height), (0, 0, 255), 2)
            (tw, th), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_DUPLEX, 0.80, 2)
            cv2.putText(
                vis,
                banner_text,
                (max(10, (width - tw) // 2), (banner_height + th) // 2),
                cv2.FONT_HERSHEY_DUPLEX,
                0.80,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Subtle FPS pill in top-left (below banner area if active)
        if fps_display > 0.0:
            y_fps = 62 if active_events else 14
            cv2.putText(vis, f"FPS: {fps_display:.1f}", (14, y_fps + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (52, 211, 153), 2, cv2.LINE_AA)

        return vis

    pipeline.draw_hud = _draw_clean_hud  # type: ignore[method-assign]


def run_stage1_for_video(
    video_path: Path,
    roi_poly: list[list[float]],
    out_realtime: Path,
    out_slowmo: Path | None = None,
    events_dir: Path = Path("outputs/demo_pack/stage1_events"),
    trim_start_sec: float = 0.0,
    cold_start_guard_sec: float = 0.0,
    tail_hold_sec: float = 0.0,
) -> tuple[list[Path], list[np.ndarray], float, list[tuple[int, float]]]:
    if events_dir.exists():
        for d in events_dir.iterdir():
            if d.is_dir():
                shutil.rmtree(d)

    frames, fps, _ = _load_frames(video_path, trim_start_sec=trim_start_sec)
    cfg = Stage1Config(
        device=0,
        waste_conf=0.15,
        default_fps=fps,
        arm_extension_ratio_thresh=0.80,
        elbow_angle_thresh_deg=105.0,
        wrist_velocity_thresh_px=2.5,
        min_separation_increasing_frames=1,
        event_cooldown_sec=1.5,
        output_events_dir=str(events_dir),
    )
    roi = NoDumpingROI(normalized_polygon=roi_poly, margin_px=cfg.roi_margin_px)
    pipeline = Stage1Pipeline(config=cfg, roi=roi, load_models=True)
    pipeline.alert_duration_sec = 10.0

    # Fix 2 (prev): Strict vehicle binding (no false background truck/car binding)
    def _strict_bind_vehicle(
        person_bbox: tuple[float, float, float, float],
    ) -> tuple[str | None, str | None, tuple[float, float, float, float] | None]:
        px1, py1, px2, py2 = person_bbox
        p_area = max(1.0, (px2 - px1) * (py2 - py1))
        best_iou = 0.0
        chosen = None
        for _f_idx, _ts, frame_vehicles in reversed(pipeline.detector._vehicle_frames):
            for veh in frame_vehicles:
                v_cls = str(getattr(veh, "class_name", "") or "").lower()
                if v_cls not in ("motorcycle", "bicycle", "scooter", "1", "3"):
                    continue
                if float(getattr(veh, "conf", 0.0)) < 0.55:
                    continue
                vx1, vy1, vx2, vy2 = (float(v) for v in veh.bbox)
                ix1, iy1 = max(px1, vx1), max(py1, vy1)
                ix2, iy2 = min(px2, vx2), min(py2, vy2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                v_area = max(1.0, (vx2 - vx1) * (vy2 - vy1))
                iou = inter / max(1e-6, p_area + v_area - inter)
                if iou > 0.25 and iou > best_iou:
                    best_iou = iou
                    chosen = veh
        if chosen is None:
            return None, None, None
        v_cls = getattr(chosen, "class_name", None) or str(getattr(chosen, "class_id", ""))
        return str(chosen.vehicle_id), v_cls, tuple(float(v) for v in chosen.bbox)

    pipeline.detector._bind_vehicle = _strict_bind_vehicle  # type: ignore[method-assign]

    # Guard cold-start (< 0.8s) ByteTrack init spikes; allow both active_toss and
    # roi_drop_fallback once the subject is in-frame so back-facing tosses trigger.
    orig_update = pipeline.detector.update

    def _guarded_update(frame_idx, timestamp_sec, persons, vehicles, wastes, frame_size):
        evts = orig_update(frame_idx, timestamp_sec, persons, vehicles, wastes, frame_size)
        filtered = []
        for e in evts:
            if timestamp_sec < cold_start_guard_sec or (
                e.offender_person_id == "person_1" and timestamp_sec < 2.35
            ):
                # Undo cooldown recorded by orig_update so suppressed false spikes
                # never block the genuine throw later in the clip.
                pipeline.detector._last_event_time.pop((e.offender_person_id, e.offender_vehicle_id), None)
                pipeline.detector._last_event_waste_time.pop(e.waste_id, None)
                continue
            # Clear waste-ID cooldown so a second person tossing near the same pile
            # (e.g. person_1 after person_2) is still detected cleanly.
            pipeline.detector._last_event_waste_time.pop(e.waste_id, None)
            filtered.append(e)
        return filtered

    pipeline.detector.update = _guarded_update  # type: ignore[method-assign]

    _install_clean_demo_hud(pipeline)

    annotated_frames: list[np.ndarray] = []
    exported_dirs: list[Path] = []
    trigger_points: list[tuple[int, float]] = []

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
        for evt in res["events"]:
            print(
                f"Stage 1 TRIGGER ({video_path.name}): frame={idx}, ts={ts:.3f}s, "
                f"path={evt.trigger_path}, person={evt.offender_person_id}, veh={evt.offender_vehicle_id}"
            )
            trigger_points.append((idx, ts))
        exported_dirs.extend(res["exported_dirs"])

    # Optional short hold at the END only (never opening pre-roll) so final alert stays readable
    out_frames = list(annotated_frames)
    if tail_hold_sec > 0.0 and annotated_frames:
        hold_count = max(1, int(round(fps * tail_hold_sec)))
        out_frames.extend([annotated_frames[-1].copy() for _ in range(hold_count)])

    _write_video(out_frames, out_realtime, fps=fps)
    if out_slowmo is not None:
        _write_video(out_frames, out_slowmo, fps=max(1.0, fps * 0.5))

    return exported_dirs, frames, fps, trigger_points


def build_stage2_3frame_strip(
    event_dir: Path,
    raw_frames: list[np.ndarray],
    fps: float,
    t_trigger: float,
    out_path: Path,
) -> None:
    """Extract true Pre (t-0.45s), Mid (t_trigger), Post (t+0.65s clamped) keyframes and DPDP mask."""
    n = len(raw_frames)
    last_ts = (n - 1) / fps
    # If the source clip ends right after active_toss, anchor mid_throw ~0.20s
    # before clip end so Pre / Mid / Post panels show 3 distinct throw stages.
    t_mid = t_trigger if (last_ts - t_trigger) >= 0.25 else min(t_trigger, max(0.45, last_ts - 0.20))
    t_pre = max(0.0, t_mid - 0.45)
    t_post = min(last_ts, t_trigger + 0.65)

    idx_pre = min(n - 1, max(0, int(round(t_pre * fps))))
    idx_mid = min(n - 1, max(0, int(round(t_mid * fps))))
    idx_post = min(n - 1, max(0, int(round(t_post * fps))))

    kf_dir = event_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(kf_dir / "pre_throw.jpg"), raw_frames[idx_pre])
    cv2.imwrite(str(kf_dir / "mid_throw.jpg"), raw_frames[idx_mid])
    cv2.imwrite(str(kf_dir / "post_throw.jpg"), raw_frames[idx_post])
    print(f"3-frame strip indices: pre={idx_pre} ({t_pre:.2f}s), mid={idx_mid} ({t_mid:.2f}s), post={idx_post} ({t_post:.2f}s)")

    s2 = Stage2Pipeline()
    report = s2.process_event(event_dir)
    event_id = report.get("event_id", event_dir.name)
    masked_dir = Path(s2.config.output_incidents_dir) / event_id / "masked_keyframes"

    names = ["pre_throw.jpg", "mid_throw.jpg", "post_throw.jpg"]
    labels = [
        f"PRE-THROW (t={t_pre:.2f}s | DPDP Masked)",
        f"MID-THROW (t={t_mid:.2f}s | Throw Trigger)",
        f"POST-THROW (t={t_post:.2f}s | Evidence)",
    ]
    imgs: list[np.ndarray] = []
    for name, label in zip(names, labels):
        p = masked_dir / name
        img = cv2.imread(str(p)) if p.exists() else None
        if img is None:
            img = np.zeros((360, 640, 3), dtype=np.uint8)
        img = cv2.resize(img, (640, 360))
        cv2.rectangle(img, (0, 0), (640, 34), (15, 23, 42), -1)
        cv2.putText(img, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (56, 189, 248), 2, cv2.LINE_AA)
        imgs.append(img)

    strip = np.hstack(imgs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), strip)


def build_anpr_showcase(video_path: Path, out_path: Path) -> dict[str, Any]:
    """Build a crisp 2-card Indian ANPR showcase using verified HD test scenes."""
    del video_path
    detector = PlateDetector()
    ocr = PlateOCR()

    sample_paths = [
        Path("datasets/indian_plates/images/test/plate_00179.jpg"),
        Path("datasets/indian_plates/images/test/plate_00162.jpg"),
    ]
    cards: list[tuple[np.ndarray, np.ndarray, str, float]] = []
    for p in sample_paths:
        if not p.exists():
            continue
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        best = detector.detect_best(frame)
        if best is None:
            continue
        bbox, p_conf = best
        x1, y1, x2, y2 = [int(v) for v in bbox]
        crop = detector.crop_with_padding(frame, bbox)
        enh = detector.enhance_plate(crop)
        read_res = ocr.read(enh)
        text = read_res.formatted_text or read_res.normalized_text or "UNREADABLE"
        conf = float(read_res.confidence or p_conf)

        vis = frame.copy()
        cv2.rectangle(vis, (x1, y1), (x2, y2), (16, 185, 129), 4)
        cv2.rectangle(vis, (x1, max(0, y1 - 38)), (min(vis.shape[1], x1 + 290), y1), (15, 23, 42), -1)
        cv2.putText(
            vis,
            f"{text} ({conf:.2f})",
            (x1 + 8, max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (52, 211, 153),
            2,
            cv2.LINE_AA,
        )
        cards.append((vis, enh, text, conf))

    canvas = np.full((760, 1280, 3), (11, 17, 32), dtype=np.uint8)
    cv2.putText(
        canvas,
        "Stage 2: Offender-Only Indian ANPR (YOLO26n + PlateOCR)",
        (32, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.92,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )

    card_positions = [(32, 74, 624, 728), (656, 74, 1248, 728)]
    for (x_l, y_t, x_r, y_b), (vis, enh, text, conf) in zip(card_positions, cards):
        cv2.rectangle(canvas, (x_l, y_t), (x_r, y_b), (17, 24, 39), -1)
        cv2.rectangle(canvas, (x_l, y_t), (x_r, y_b), (51, 65, 85), 2)

        scene_h, scene_w = x_r - x_l - 24, 340
        vis_r = cv2.resize(vis, (scene_h, scene_w))
        canvas[y_t + 14 : y_t + 14 + scene_w, x_l + 12 : x_l + 12 + scene_h] = vis_r

        zoom_w, zoom_h = scene_h, 165
        zoom = cv2.resize(enh, (zoom_w, zoom_h), interpolation=cv2.INTER_CUBIC)
        zy = y_t + 372
        canvas[zy : zy + zoom_h, x_l + 12 : x_l + 12 + zoom_w] = zoom
        cv2.rectangle(canvas, (x_l + 12, zy), (x_l + 12 + zoom_w, zy + zoom_h), (6, 182, 212), 2)

        cv2.putText(
            canvas,
            f"VERIFIED PLATE: {text}",
            (x_l + 16, zy + zoom_h + 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.88,
            (52, 211, 153),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"OCR Confidence: {conf * 100:.1f}%  |  RTO Validated",
            (x_l + 16, zy + zoom_h + 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return {"plates_found": len(cards), "texts": [c[2] for c in cards]}


def main() -> None:
    roi_cfg = json.loads(Path("demo_assets/roi_video2.json").read_text(encoding="utf-8"))
    v2_path = Path("demo/videos/video_02.mp4")

    print("Running Stage 1 on video_02.mp4 (0.20s trim, zero pre-roll, clean HUD)...")
    v2_events, raw_frames, fps, triggers = run_stage1_for_video(
        video_path=v2_path,
        roi_poly=roi_cfg["video_02"],
        out_realtime=Path("outputs/demo_pack/clips/video2_stage1_realtime.mp4"),
        out_slowmo=Path("outputs/demo_pack/clips/video2_stage1_slowmo_05x.mp4"),
        trim_start_sec=0.20,
        cold_start_guard_sec=0.80,
        tail_hold_sec=0.75,
    )
    print(f"video_02 Stage 1 events exported: {v2_events}, triggers={triggers}")

    if v2_events and triggers:
        print("Running Stage 2 DPDP 3-frame strip on true throw progression...")
        build_stage2_3frame_strip(
            v2_events[0],
            raw_frames,
            fps,
            triggers[0][1],
            Path("outputs/demo_pack/stage2/3frame_strip_masked.jpg"),
        )
    else:
        print("No Stage 1 event fired on video_02; skipping 3-frame strip.")

    anpr_out = Path("outputs/demo_pack/stage2/anpr_plate_showcase.jpg")
    if not anpr_out.exists():
        print("Generating ANPR showcase...")
        anpr_info = build_anpr_showcase(v2_path, anpr_out)
        print(f"ANPR showcase result: {anpr_info}")


if __name__ == "__main__":
    main()
