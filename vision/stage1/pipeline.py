"""Stage 1 illegal dumping detection pipeline.

Integrates multi-model tracking (pose, vehicle, waste), ROI spatial reasoning,
kinematics analysis, temporal event verification, ring-buffered video and crop
export, and visual HUD rendering.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import time
from typing import Any, Optional, Sequence, Union

import cv2
import numpy as np
import torch

from .config import Stage1Config
from .kinematics import PoseKinematicsAnalyzer
from .ring_buffer import RingBufferManager
from .roi import NoDumpingROI
from .schemas import (
    KinematicsState,
    ThrowingEvent,
    TrackedPerson,
    TrackedVehicle,
    TrackedWaste,
)
from .throwing_detector import ThrowingDetector

# COCO 17 keypoint skeletal connection pairs
COCO_SKELETON_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


class Stage1Pipeline:
    """End-to-end Stage 1 inference and detection pipeline."""

    def __init__(
        self,
        config: Optional[Stage1Config] = None,
        roi: Optional[NoDumpingROI] = None,
        load_models: bool = True,
    ) -> None:
        self.config = config if config is not None else Stage1Config()
        self.roi = (
            roi
            if roi is not None
            else NoDumpingROI(
                normalized_polygon=self.config.default_roi_polygon,
                margin_px=self.config.roi_margin_px,
            )
        )

        self.kinematics = PoseKinematicsAnalyzer(self.config)
        self.detector = ThrowingDetector(self.roi, self.config, self.kinematics)
        self.ring_buffer = RingBufferManager(
            fps=self.config.default_fps,
            duration_sec=self.config.buffer_duration_sec,
            max_vehicle_crops=self.config.max_vehicle_crops,
            crop_pad_ratio=self.config.vehicle_crop_pad_ratio,
            output_dir=self.config.output_events_dir,
        )

        # CUDA half precision flag
        self.use_half = bool(
            self.config.half
            and torch.cuda.is_available()
            and str(self.config.device).lower() != "cpu"
        )

        # Recent alert banner state: deque of (expire_timestamp_sec, ThrowingEvent)
        self.active_alerts: deque[tuple[float, ThrowingEvent]] = deque()
        self.alert_duration_sec: float = 3.0

        # Initialize Ultralytics YOLO models
        self.pose_model: Any = None
        self.vehicle_model: Any = None
        self.waste_model: Any = None

        if load_models:
            Path("models/baselines").mkdir(parents=True, exist_ok=True)
            Path("models/trained").mkdir(parents=True, exist_ok=True)
            from ultralytics import YOLO  # type: ignore[import-untyped]

            self.pose_model = YOLO(self.config.pose_model_path)
            self.vehicle_model = YOLO(self.config.vehicle_model_path)
            self.waste_model = YOLO(self.config.waste_model_path)

    # ------------------------------------------------------------------
    # Multi-model Detection and Tracking
    # ------------------------------------------------------------------

    def _detect_and_track(
        self, frame_bgr: np.ndarray
    ) -> tuple[list[TrackedPerson], list[TrackedVehicle], list[TrackedWaste]]:
        """Run 3 YOLO models with ByteTrack tracking and return structured detections."""
        if self.pose_model is None or self.vehicle_model is None or self.waste_model is None:
            return [], [], []

        persons: list[TrackedPerson] = []
        vehicles: list[TrackedVehicle] = []
        wastes: list[TrackedWaste] = []

        # 1. Pose tracking
        pose_res = self.pose_model.track(
            frame_bgr,
            conf=self.config.pose_conf,
            tracker=self.config.tracker_config,
            persist=True,
            device=self.config.device,
            half=self.use_half,
            imgsz=self.config.imgsz,
            verbose=False,
        )
        if pose_res and len(pose_res) > 0:
            p_res = pose_res[0]
            boxes = p_res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                id_arr = boxes.id.cpu().numpy() if boxes.id is not None else None
                kpts_arr = None
                if (
                    hasattr(p_res, "keypoints")
                    and p_res.keypoints is not None
                    and hasattr(p_res.keypoints, "data")
                    and p_res.keypoints.data is not None
                ):
                    kpts_arr = p_res.keypoints.data.cpu().numpy().astype(np.float32)

                for i in range(len(boxes)):
                    if id_arr is not None and i < len(id_arr) and not np.isnan(id_arr[i]):
                        person_id = f"{self.config.person_id_prefix}{int(id_arr[i])}"
                    else:
                        person_id = f"{self.config.person_id_prefix}fallback_{i}"

                    bbox = (
                        float(xyxy_arr[i][0]),
                        float(xyxy_arr[i][1]),
                        float(xyxy_arr[i][2]),
                        float(xyxy_arr[i][3]),
                    )
                    conf = float(conf_arr[i])
                    kpts = (
                        kpts_arr[i]
                        if kpts_arr is not None and i < len(kpts_arr)
                        else None
                    )
                    persons.append(
                        TrackedPerson(person_id=person_id, bbox=bbox, conf=conf, keypoints=kpts)
                    )

        # 2. Vehicle tracking
        veh_res = self.vehicle_model.track(
            frame_bgr,
            classes=list(self.config.vehicle_classes),
            conf=self.config.vehicle_conf,
            tracker=self.config.tracker_config,
            persist=True,
            device=self.config.device,
            half=self.use_half,
            imgsz=self.config.imgsz,
            verbose=False,
        )
        if veh_res and len(veh_res) > 0:
            v_res = veh_res[0]
            boxes = v_res.boxes
            names = getattr(self.vehicle_model, "names", {}) or {}
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                id_arr = boxes.id.cpu().numpy() if boxes.id is not None else None
                cls_arr = boxes.cls.cpu().numpy() if boxes.cls is not None else np.zeros(len(boxes))

                for i in range(len(boxes)):
                    cid = int(cls_arr[i])
                    cname = str(names.get(cid, str(cid)))
                    if id_arr is not None and i < len(id_arr) and not np.isnan(id_arr[i]):
                        vehicle_id = f"{self.config.vehicle_id_prefix}{int(id_arr[i])}"
                    else:
                        vehicle_id = f"{self.config.vehicle_id_prefix}fallback_{i}"

                    bbox = (
                        float(xyxy_arr[i][0]),
                        float(xyxy_arr[i][1]),
                        float(xyxy_arr[i][2]),
                        float(xyxy_arr[i][3]),
                    )
                    conf = float(conf_arr[i])
                    vehicles.append(
                        TrackedVehicle(
                            vehicle_id=vehicle_id,
                            class_id=cid,
                            class_name=cname,
                            bbox=bbox,
                            conf=conf,
                        )
                    )

        # 3. Waste tracking
        waste_res = self.waste_model.track(
            frame_bgr,
            conf=self.config.waste_conf,
            tracker=self.config.tracker_config,
            persist=True,
            device=self.config.device,
            half=self.use_half,
            imgsz=self.config.imgsz,
            verbose=False,
        )
        if waste_res and len(waste_res) > 0:
            w_res = waste_res[0]
            boxes = w_res.boxes
            names = getattr(self.waste_model, "names", {}) or {}
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                id_arr = boxes.id.cpu().numpy() if boxes.id is not None else None
                cls_arr = boxes.cls.cpu().numpy() if boxes.cls is not None else np.zeros(len(boxes))

                for i in range(len(boxes)):
                    cid = int(cls_arr[i])
                    cname = self.config.waste_class_names.get(cid, str(names.get(cid, str(cid))))
                    if id_arr is not None and i < len(id_arr) and not np.isnan(id_arr[i]):
                        waste_id = f"{self.config.waste_id_prefix}{int(id_arr[i])}"
                    else:
                        waste_id = f"{self.config.waste_id_prefix}fallback_{i}"

                    bbox = (
                        float(xyxy_arr[i][0]),
                        float(xyxy_arr[i][1]),
                        float(xyxy_arr[i][2]),
                        float(xyxy_arr[i][3]),
                    )
                    conf = float(conf_arr[i])
                    wastes.append(
                        TrackedWaste(
                            waste_id=waste_id,
                            class_id=cid,
                            class_name=cname,
                            bbox=bbox,
                            conf=conf,
                        )
                    )

        return persons, vehicles, wastes

    # ------------------------------------------------------------------
    # Frame Processing
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_sec: float,
        annotate: bool = False,
        fps_display: float = 0.0,
    ) -> dict[str, Any]:
        """Process a single video frame through detection, kinematics, detector and buffer."""
        height, width = frame_bgr.shape[:2]

        # 1. Detect and track all entities
        persons, vehicles, wastes = self._detect_and_track(frame_bgr)

        # 2. Push frame and detected vehicles into rolling ring buffer
        self.ring_buffer.push(frame_idx, timestamp_sec, frame_bgr, vehicles)

        # 3. Update throwing gesture detector
        events = self.detector.update(frame_idx, timestamp_sec, persons, vehicles, wastes, (width, height))

        # 4. Export artifacts for triggered events and record alerts
        exported_dirs: list[Path] = []
        for event in events:
            out_dir = self.ring_buffer.export_event(event)
            exported_dirs.append(out_dir)
            self.active_alerts.append((timestamp_sec + self.alert_duration_sec, event))

        # Clean up expired alerts
        self.active_alerts = deque(
            [(expire_ts, evt) for (expire_ts, evt) in self.active_alerts if expire_ts > timestamp_sec]
        )
        active_events = [evt for (_, evt) in self.active_alerts]

        kinematics = self.detector.get_last_kinematics()

        annotated_frame: Optional[np.ndarray] = None
        if annotate:
            annotated_frame = self.draw_hud(
                frame_bgr=
                frame_bgr,
                persons=persons,
                vehicles=vehicles,
                wastes=wastes,
                kinematics=kinematics,
                active_events=active_events,
                fps_display=fps_display,
            )

        return {
            "events": events,
            "exported_dirs": exported_dirs,
            "persons": persons,
            "vehicles": vehicles,
            "wastes": wastes,
            "kinematics": kinematics,
            "annotated_frame": annotated_frame,
        }

    # ------------------------------------------------------------------
    # HUD Rendering
    # ------------------------------------------------------------------

    def draw_hud(
        self,
        frame_bgr: np.ndarray,
        persons: Sequence[TrackedPerson],
        vehicles: Sequence[TrackedVehicle],
        wastes: Sequence[TrackedWaste],
        kinematics: dict[str, KinematicsState],
        active_events: Sequence[ThrowingEvent],
        fps_display: float = 0.0,
    ) -> np.ndarray:
        """Draw visual annotations, skeletons, vehicle boxes, waste trails and alert banner."""
        vis = frame_bgr.copy()
        height, width = vis.shape[:2]

        # 1. Semi-transparent ROI polygon overlay
        poly = self.roi.get_pixel_polygon(width, height)
        if len(poly) >= 3:
            overlay = vis.copy()
            cv2.fillPoly(overlay, [poly], color=(0, 165, 255))  # amber overlay
            cv2.addWeighted(overlay, 0.20, vis, 0.80, 0, vis)
            cv2.polylines(vis, [poly], isClosed=True, color=(0, 200, 255), thickness=2)
            rx, ry = poly[0]
            cv2.putText(
                vis,
                "NO-DUMPING ROI",
                (max(10, int(rx)), max(20, int(ry) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )

        # Identify active offender vehicle IDs
        offender_vehicle_ids = {
            evt.offender_vehicle_id for evt in active_events if evt.offender_vehicle_id is not None
        }

        # 2. Tracked vehicle boxes (Green = innocent, Red = bound offender)
        for veh in vehicles:
            is_offender = veh.vehicle_id in offender_vehicle_ids
            box_color = (0, 0, 255) if is_offender else (0, 220, 0)
            x1, y1, x2, y2 = [int(round(v)) for v in veh.bbox]
            cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
            tag = f"{veh.vehicle_id} ({veh.class_name}) {veh.conf:.2f}"
            if is_offender:
                tag += " [OFFENDER]"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(vis, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), box_color, -1)
            cv2.putText(
                vis,
                tag,
                (x1 + 2, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # 3. Pose skeletons & Keypoints
        for person in persons:
            kstate = kinematics.get(person.person_id)
            is_throwing = getattr(kstate, "is_throwing_pose", False) if kstate else False

            edge_color = (0, 69, 255) if is_throwing else (255, 255, 0)  # orange-red vs cyan
            kpt_color = (0, 0, 255) if is_throwing else (0, 255, 255)  # red vs yellow
            p_box_color = (0, 69, 255) if is_throwing else (220, 200, 0)

            px1, py1, px2, py2 = [int(round(v)) for v in person.bbox]
            cv2.rectangle(vis, (px1, py1), (px2, py2), p_box_color, 2 if is_throwing else 1)

            p_tag = f"{person.person_id} {person.conf:.2f}"
            if is_throwing:
                score = getattr(kstate, "pose_score", 0.0) if kstate else 0.0
                p_tag += f" [THROW {score:.2f}]"
            (tw, th), _ = cv2.getTextSize(p_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(vis, (px1, max(0, py1 - th - 6)), (px1 + tw + 4, max(th + 6, py1)), p_box_color, -1)
            cv2.putText(
                vis,
                p_tag,
                (px1 + 2, max(th + 2, py1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255) if is_throwing else (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

            if person.keypoints is not None:
                kpts = person.keypoints
                kconf_th = self.config.kpt_conf_threshold
                # Draw skeletal connection lines
                for p1, p2 in COCO_SKELETON_PAIRS:
                    if p1 < len(kpts) and p2 < len(kpts):
                        if float(kpts[p1][2]) >= kconf_th and float(kpts[p2][2]) >= kconf_th:
                            pt1 = (int(round(kpts[p1][0])), int(round(kpts[p1][1])))
                            pt2 = (int(round(kpts[p2][0])), int(round(kpts[p2][1])))
                            cv2.line(vis, pt1, pt2, edge_color, 2, cv2.LINE_AA)

                # Draw keypoint dots
                for kp in kpts:
                    if float(kp[2]) >= kconf_th:
                        kx, ky = int(round(kp[0])), int(round(kp[1]))
                        cv2.circle(vis, (kx, ky), 4, kpt_color, -1, cv2.LINE_AA)

                # Highlight active throwing wrist with pulsing circle
                if kstate is not None and kstate.active_wrist_xy is not None:
                    awx = int(round(kstate.active_wrist_xy[0]))
                    awy = int(round(kstate.active_wrist_xy[1]))
                    cv2.circle(vis, (awx, awy), 9, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.circle(vis, (awx, awy), 3, (0, 0, 255), -1, cv2.LINE_AA)

        # 4. Waste boxes & trajectory trails
        for waste in wastes:
            wx1, wy1, wx2, wy2 = [int(round(v)) for v in waste.bbox]
            w_color = (0, 140, 255)  # Orange
            cv2.rectangle(vis, (wx1, wy1), (wx2, wy2), w_color, 2)
            w_tag = f"{waste.waste_id} ({waste.class_name}) {waste.conf:.2f}"
            (tw, th), _ = cv2.getTextSize(w_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(vis, (wx1, max(0, wy1 - th - 6)), (wx1 + tw + 4, max(th + 6, wy1)), w_color, -1)
            cv2.putText(
                vis,
                w_tag,
                (wx1 + 2, max(th + 2, wy1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Trajectory trail
            trail = self.detector.get_waste_trail(waste.waste_id)
            if len(trail) > 1:
                for t_idx in range(1, len(trail)):
                    t1 = (int(round(trail[t_idx - 1][0])), int(round(trail[t_idx - 1][1])))
                    t2 = (int(round(trail[t_idx][0])), int(round(trail[t_idx][1])))
                    cv2.line(vis, t1, t2, (0, 140, 255), 2, cv2.LINE_AA)
                    cv2.circle(vis, t2, 3, (0, 0, 255), -1, cv2.LINE_AA)

        # 5. Live FPS readout
        if fps_display > 0.0:
            fps_text = f"FPS: {fps_display:.1f}"
            (tw, th), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(vis, (15, 15), (25 + tw, 25 + th + 6), (0, 0, 0), -1)
            cv2.putText(
                vis,
                fps_text,
                (20, 20 + th),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        # 6. Bold alert banner when illegal dumping event is active
        if active_events:
            latest_evt = active_events[-1]
            if latest_evt.offender_vehicle_id:
                veh_id_clean = latest_evt.offender_vehicle_id
                if veh_id_clean.startswith(self.config.vehicle_id_prefix):
                    veh_id_clean = veh_id_clean[len(self.config.vehicle_id_prefix):]
                banner_text = f"ILLEGAL DUMPING DETECTED | VEH #{veh_id_clean}"
            else:
                banner_text = "ILLEGAL DUMPING DETECTED | PEDESTRIAN"

            banner_height = 56
            banner_roi = vis[0:banner_height, 0:width]
            red_overlay = np.full_like(banner_roi, (0, 0, 200))
            vis[0:banner_height, 0:width] = cv2.addWeighted(banner_roi, 0.25, red_overlay, 0.75, 0)
            cv2.rectangle(vis, (0, 0), (width, banner_height), (0, 0, 255), 2)

            (tw, th), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_DUPLEX, 0.85, 2)
            tx = max(10, (width - tw) // 2)
            ty = (banner_height + th) // 2
            cv2.putText(
                vis,
                banner_text,
                (tx, ty),
                cv2.FONT_HERSHEY_DUPLEX,
                0.85,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return vis

    # ------------------------------------------------------------------
    # Full Video Processing
    # ------------------------------------------------------------------

    def run_video(
        self,
        source: Union[str, int],
        save_video: Optional[Union[str, Path]] = None,
        display: bool = False,
        max_frames: Optional[int] = None,
        camera_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Process a video source or camera stream, record timing and export results."""
        if camera_id is not None:
            self.config.camera_id = camera_id

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {source}")

        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = (
            float(raw_fps)
            if (raw_fps is not None and not np.isnan(raw_fps) and raw_fps > 0)
            else float(self.config.default_fps)
        )

        # Re-initialize ring_buffer if video FPS differs from config
        if abs(self.ring_buffer.fps - fps) > 1e-3:
            self.ring_buffer = RingBufferManager(
                fps=fps,
                duration_sec=self.config.buffer_duration_sec,
                max_vehicle_crops=self.config.max_vehicle_crops,
                crop_pad_ratio=self.config.vehicle_crop_pad_ratio,
                output_dir=self.ring_buffer.output_dir,
            )

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer: Optional[cv2.VideoWriter] = None
        if save_video is not None:
            save_path = Path(save_video)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(save_path), fourcc, fps, (width, height))

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        frames_processed = 0
        events_triggered = 0
        exported_event_dirs: list[str] = []
        event_json_paths: list[str] = []

        start_time = time.perf_counter()
        prev_frame_time = start_time
        fps_display = fps
        frame_idx = 0

        try:
            while True:
                if max_frames is not None and frames_processed >= max_frames:
                    break

                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                timestamp_sec = float(frame_idx) / fps

                # Smooth FPS calculation
                curr_time = time.perf_counter()
                dt = curr_time - prev_frame_time
                prev_frame_time = curr_time
                if dt > 0.0:
                    instant_fps = 1.0 / dt
                    fps_display = 0.9 * fps_display + 0.1 * instant_fps

                annotate = display or (save_video is not None)
                result = self.process_frame(
                    frame_bgr=frame,
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    annotate=annotate,
                    fps_display=fps_display,
                )

                frames_processed += 1
                frame_idx += 1

                if result["events"]:
                    events_triggered += len(result["events"])
                    for out_dir in result["exported_dirs"]:
                        d_str = str(out_dir)
                        if d_str not in exported_event_dirs:
                            exported_event_dirs.append(d_str)
                            event_json_paths.append(str(Path(out_dir) / "event.json"))

                annotated = result["annotated_frame"]
                if writer is not None and annotated is not None:
                    writer.write(annotated)

                if display and annotated is not None:
                    cv2.imshow("CivicSweep Stage 1 - Real-time Illegal Dumping Detection", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()

        total_time = time.perf_counter() - start_time
        avg_fps = (frames_processed / total_time) if total_time > 0.0 else 0.0
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if torch.cuda.is_available()
            else 0.0
        )

        return {
            "frames_processed": frames_processed,
            "elapsed_sec": round(total_time, 3),
            "avg_fps": round(avg_fps, 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "events_triggered": events_triggered,
            "exported_event_dirs": exported_event_dirs,
            "event_json_paths": event_json_paths,
        }
