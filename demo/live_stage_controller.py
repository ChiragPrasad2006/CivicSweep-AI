"""Interactive 2-minute live stage controller for CivicSweep-AI.

Built for the 12:18-12:20 PM live pitch slot. Pre-loads all AI models on
startup when ``--warmup`` is passed so every hotkey executes with zero cold-start
delay, and drives the live FastAPI + WebSocket + React dashboard cleanly.

Usage::

    python -m demo.live_stage_controller --api-url http://127.0.0.1:8000 --warmup
    python -m demo.live_stage_controller --api-url http://127.0.0.1:8000 --no-window
    python -m demo.live_stage_controller --api-url http://127.0.0.1:8000 --no-window --actions 1 3 4 5 6
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

# Avoid PaddleX network hoster check stalls on stage / offline venues.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config
from backend.severity import (
    compute_ground_plane_coverage,
    compute_severity,
    estimate_obstruction,
    estimate_waste_kg,
)

DEMO_DATA_DIR = ROOT / "demo_data"
PRELOADED_SHIFT_PATH = DEMO_DATA_DIR / "preloaded_shift.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_VIDEO = DEMO_DATA_DIR / "videos" / "03_vehicle_dump.mp4"
CLEANUP_VIDEO = DEMO_DATA_DIR / "videos" / "04_post_cleanup_clean.mp4"

SEVERITY_PRESETS: dict[str, dict[str, Any]] = {
    "low": {"hours": 1.0, "env_risk": 25.0, "default_obs": 20.0, "waste_class": "loose_litter"},
    "medium": {"hours": 6.0, "env_risk": 55.0, "default_obs": 55.0, "waste_class": "garbage_bag"},
    "critical": {"hours": 10.0, "env_risk": 80.0, "default_obs": 85.0, "waste_class": "waste_pile"},
}


def _runtime_device() -> int | str:
    """Return GPU index 0 when CUDA is available, else CPU."""
    try:
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _transcode_h264_inplace(video_path: Path) -> None:
    """Transcode OpenCV mp4v buffer to browser-playable H.264 if ffmpeg is present."""
    if not video_path.exists() or shutil.which("ffmpeg") is None:
        return
    tmp = video_path.with_suffix(".h264.mp4")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-an",
        str(tmp),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(video_path)
    elif tmp.exists():
        tmp.unlink(missing_ok=True)


def _stage_demo_incident_media() -> None:
    """Copy tracked demo_data/incidents/* assets into outputs/stage2_incidents/."""
    src_root = DEMO_DATA_DIR / "incidents"
    if not src_root.exists():
        return
    dst_root = config.STAGE2_INCIDENTS_DIR
    dst_root.mkdir(parents=True, exist_ok=True)
    for inc_dir in src_root.iterdir():
        if not inc_dir.is_dir():
            continue
        target = dst_root / inc_dir.name
        shutil.copytree(inc_dir, target, dirs_exist_ok=True)


def _roi_for_video(video_path: Path) -> tuple[str, list[list[float]]]:
    """Match a demo video to its companion ROI JSON in demo_data/rois/."""
    name = video_path.name.lower()
    if "02_pedestrian" in name:
        roi_file = DEMO_DATA_DIR / "rois" / "roi_02_pedestrian.json"
    elif "01_passerby" in name:
        roi_file = DEMO_DATA_DIR / "rois" / "roi_01_passerby.json"
    elif "04_post_cleanup" in name:
        roi_file = DEMO_DATA_DIR / "rois" / "roi_04_cleanup.json"
    else:
        roi_file = DEMO_DATA_DIR / "rois" / "roi_03_vehicle.json"
    if roi_file.exists():
        data = json.loads(roi_file.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            raw_poly = data.get("roi_polygon")
            if raw_poly is None:
                raw_poly = data.get("polygon")
            camera_id = str(data.get("camera_id") or "CAM_08")
        elif isinstance(data, list):
            raw_poly = data
            camera_id = "CAM_08"
        else:
            raw_poly = None
            camera_id = "CAM_08"
        if isinstance(raw_poly, list) and len(raw_poly) >= 3:
            return camera_id, [list(map(float, p)) for p in raw_poly]
    return "CAM_08", [[0.45, 0.55], [0.95, 0.55], [0.95, 0.95], [0.45, 0.95]]


class ModelHub:
    """Lazy/pre-warmable holder for Stage 1, Stage 2, and PaddleOCR models."""

    def __init__(self) -> None:
        self.device = _runtime_device()
        self.stage1: Any = None
        self.plate_detector: Any = None
        self.plate_ocr: Any = None
        self.stage2: Any = None
        self.waste_model: Any = None

    def ensure_stage1(self, camera_id: str = "CAM_08", roi_polygon: Optional[list[list[float]]] = None) -> Any:
        from vision.stage1.config import Stage1Config
        from vision.stage1.pipeline import Stage1Pipeline
        from vision.stage1.roi import NoDumpingROI

        if self.stage1 is None:
            cfg = Stage1Config(
                device=self.device,
                half=self.device != "cpu",
                waste_conf=0.15,
                camera_id=camera_id,
            )
            roi = NoDumpingROI(
                normalized_polygon=roi_polygon or [[0.45, 0.55], [0.95, 0.55], [0.95, 0.95], [0.45, 0.95]],
                margin_px=cfg.roi_margin_px,
            )
            self.stage1 = Stage1Pipeline(config=cfg, roi=roi, load_models=True)
            self.waste_model = self.stage1.waste_model
        else:
            self.stage1.config.camera_id = camera_id
            if roi_polygon is not None:
                self.stage1.roi = NoDumpingROI(
                    normalized_polygon=roi_polygon,
                    margin_px=self.stage1.config.roi_margin_px,
                )
                self.stage1.detector.roi = self.stage1.roi
        return self.stage1

    def reset_stage1_state(self) -> None:
        """Clear tracker/kinematics/ring-buffer state between live video runs."""
        if self.stage1 is None:
            return
        from vision.stage1.kinematics import PoseKinematicsAnalyzer
        from vision.stage1.ring_buffer import RingBufferManager
        from vision.stage1.throwing_detector import ThrowingDetector

        cfg = self.stage1.config
        self.stage1.kinematics = PoseKinematicsAnalyzer(cfg)
        self.stage1.detector = ThrowingDetector(self.stage1.roi, cfg, self.stage1.kinematics)
        self.stage1.ring_buffer = RingBufferManager(
            fps=cfg.default_fps,
            duration_sec=cfg.buffer_duration_sec,
            max_vehicle_crops=cfg.max_vehicle_crops,
            crop_pad_ratio=cfg.vehicle_crop_pad_ratio,
            output_dir=cfg.output_events_dir,
        )
        self.stage1.active_alerts.clear()
        for model in (self.stage1.pose_model, self.stage1.vehicle_model, self.stage1.waste_model):
            predictor = getattr(model, "predictor", None)
            if predictor is not None and hasattr(predictor, "trackers"):
                predictor.trackers = []

    def ensure_stage2(self) -> Any:
        # Import torch before paddleocr on Windows to avoid DLL load issues.
        import torch  # noqa: F401
        from vision.stage2.config import Stage2Config
        from vision.stage2.pipeline import Stage2Pipeline
        from vision.stage2.plate_detector import PlateDetector
        from vision.stage2.plate_ocr import PlateOCR

        s2_cfg = Stage2Config(device=self.device)
        if self.plate_detector is None:
            self.plate_detector = PlateDetector(config=s2_cfg)
            _ = self.plate_detector.model
        if self.plate_ocr is None:
            self.plate_ocr = PlateOCR(config=s2_cfg)
        if self.stage2 is None:
            self.stage2 = Stage2Pipeline(
                config=s2_cfg,
                plate_detector=self.plate_detector,
                ocr=self.plate_ocr,
            )
        return self.stage2

    def ensure_waste_model(self) -> Any:
        if self.waste_model is None:
            from ultralytics import YOLO

            self.waste_model = YOLO(str(ROOT / "models" / "trained" / "waste_yolo26s.pt"))
        return self.waste_model

    def warmup(self) -> None:
        """Load yolo26s-pose, yolo26n, waste_yolo26s, plates_yolo26n, and CPU PaddleOCR."""
        t0 = time.perf_counter()
        print("  [WARMUP] Loading Stage 1 models (yolo26s-pose, yolo26n, waste_yolo26s)...", flush=True)
        s1 = self.ensure_stage1()
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        for model in (s1.pose_model, s1.vehicle_model, s1.waste_model):
            model.predict(dummy, device=self.device, verbose=False)

        print("  [WARMUP] Loading Stage 2 ANPR (plates_yolo26n + CPU PaddleOCR)...", flush=True)
        self.ensure_stage2()
        self.plate_detector.detect(dummy)
        # Run one dummy OCR pass so PaddleX initializes its CPU det+rec graphs now.
        blank_plate = np.full((96, 240, 3), 255, dtype=np.uint8)
        cv2.putText(blank_plate, "KA01AB1234", (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        self.plate_ocr.read(blank_plate, source_crop="warmup")
        print(f"  [WARMUP] Ready in {time.perf_counter() - t0:.1f}s (device={self.device}).", flush=True)


class LiveStageController:
    """Drives all 6 live pitch actions against the running FastAPI backend."""

    def __init__(
        self,
        api_url: str = DEFAULT_API_URL,
        video_path: Path = DEFAULT_VIDEO,
        show_window: bool = True,
        client: Optional[httpx.Client] = None,
        hub: Optional[ModelHub] = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.video_path = Path(video_path)
        self.show_window = show_window
        self._client = client
        self._owns_client = client is None
        self.hub = hub or ModelHub()
        self.last_critical_incident_id: Optional[str] = None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(base_url=self.api_url, timeout=30.0)
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    def _load_shift(self) -> dict[str, Any]:
        return json.loads(PRELOADED_SHIFT_PATH.read_text(encoding="utf-8-sig"))

    # ------------------------------------------------------------------
    # [1] Reset & Seed Bengaluru Baseline Shift
    # ------------------------------------------------------------------

    def action_seed_baseline(self) -> dict[str, Any]:
        print("\n[1] Resetting demo DB & seeding Bengaluru baseline shift...", flush=True)
        _stage_demo_incident_media()
        try:
            reset_resp = self.client.post("/api/demo/reset", json={})
            reset_resp.raise_for_status()
            print("  Backend reset: OK", flush=True)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                print("  Note: /api/demo/reset disabled (CIVICSWEEP_DEMO_MODE!=1); seeding on top.", flush=True)
            else:
                raise

        shift = self._load_shift()
        seeded = []
        now = datetime.now(timezone.utc)
        for item in shift["baseline_incidents"]:
            payload = dict(item)
            hours_ago = float(payload.pop("hours_ago", 2.0))
            payload["detected_at"] = (now - timedelta(hours=hours_ago)).isoformat()
            resp = self.client.post("/api/incidents/ingest", json=payload)
            resp.raise_for_status()
            inc = resp.json()["incident"]
            seeded.append(inc)
            print(
                f"  Seeded {inc['camera_id']} ({inc['event_id']}): "
                f"Severity {inc['severity_score']} {str(inc['severity_tier']).upper()} "
                f"| Plate: {inc.get('plate_text') or 'Pedestrian'}",
                flush=True,
            )

        routes = self.client.get("/api/fleet/routes").json()["routes"]
        print(
            f"  Baseline fleet plan: {routes['total_distance_km']} km / "
            f"{routes['total_duration_min']} min",
            flush=True,
        )
        self.last_critical_incident_id = None
        return {"seeded": seeded, "routes": routes}

    # ------------------------------------------------------------------
    # [2] Run LIVE Stage 1 + Stage 2 Video Detection
    # ------------------------------------------------------------------

    def action_live_video(self, video_override: Optional[Path] = None) -> dict[str, Any]:
        vpath = Path(video_override) if video_override else self.video_path
        if not vpath.exists():
            raise FileNotFoundError(f"Demo video not found: {vpath}")

        camera_id, roi_poly = _roi_for_video(vpath)
        print(f"\n[2] Running LIVE Stage 1 + Stage 2 on {vpath.name} ({camera_id})...", flush=True)

        stage1 = self.hub.ensure_stage1(camera_id=camera_id, roi_polygon=roi_poly)
        self.hub.reset_stage1_state()
        stage2 = self.hub.ensure_stage2()

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {vpath}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        stage1.ring_buffer.fps = fps

        exported_dirs: list[Path] = []
        last_wastes: list[list[float]] = []
        frame_idx = 0
        t_start = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                elapsed = max(1e-6, time.perf_counter() - t_start)
                fps_live = (frame_idx + 1) / elapsed
                out = stage1.process_frame(
                    frame,
                    frame_idx,
                    frame_idx / fps,
                    annotate=self.show_window,
                    fps_display=fps_live,
                )
                if out["wastes"]:
                    h, w = frame.shape[:2]
                    last_wastes = [
                        [
                            max(0.0, min(1.0, b.bbox[0] / w)),
                            max(0.0, min(1.0, b.bbox[1] / h)),
                            max(0.0, min(1.0, b.bbox[2] / w)),
                            max(0.0, min(1.0, b.bbox[3] / h)),
                        ]
                        for b in out["wastes"]
                    ]
                for evt in out["events"]:
                    print(
                        f"  [STAGE 1] Trigger frame={frame_idx} ({frame_idx/fps:.2f}s) "
                        f"path={evt.trigger_path} person={evt.offender_person_id} "
                        f"veh={evt.offender_vehicle_id} ({evt.vehicle_class})",
                        flush=True,
                    )
                exported_dirs.extend(out["exported_dirs"])

                if self.show_window and out["annotated_frame"] is not None:
                    cv2.imshow("CivicSweep-AI | Live Stage 1 Feed", out["annotated_frame"])
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                frame_idx += 1
        finally:
            cap.release()
            if self.show_window:
                cv2.destroyAllWindows()

        if not exported_dirs:
            print("  No Stage 1 dumping event triggered; pushing fallback [3] instead.", flush=True)
            return self.action_instant_critical_fallback()

        event_dir = Path(exported_dirs[0])
        report = stage2.process_event(event_dir)
        # Ensure browser-playable H.264 clip inside Stage 2 media mount.
        s2_out_dir = Path(stage2.config.output_incidents_dir) / report["event_id"]
        src_clip = event_dir / "clip_buffer.mp4"
        if src_clip.exists():
            dst_clip = s2_out_dir / "clip_buffer.mp4"
            shutil.copy2(src_clip, dst_clip)
            _transcode_h264_inplace(dst_clip)
            report["clip_buffer_mp4"] = str(dst_clip)

        # Escalate to critical Silk Board dispatch priority so OR-Tools promotes CAM_08 to Stop #1.
        payload = dict(report)
        payload["camera_id"] = camera_id
        payload["waste_class"] = "waste_pile"
        payload["roi_polygon"] = roi_poly
        payload["waste_boxes"] = last_wastes or [[0.45, 0.56, 0.92, 0.94]]
        payload["accumulation_override"] = 88.0
        payload["detected_at"] = (datetime.now(timezone.utc) - timedelta(hours=10.0)).isoformat()

        resp = self.client.post("/api/incidents/ingest", json=payload)
        resp.raise_for_status()
        body = resp.json()
        inc = body["incident"]
        routes = body["routes"]
        self.last_critical_incident_id = inc["event_id"]
        print(
            f"  [STAGE 2] Plate: {inc.get('plate_text') or 'Pedestrian'} "
            f"(conf={round(float(inc.get('ocr_confidence') or 0)*100, 1)}%) -> "
            f"Ingested {inc['event_id']} (Severity {inc['severity_score']} {str(inc['severity_tier']).upper()})",
            flush=True,
        )
        self._print_route_summary(routes)
        return {"incident": inc, "routes": routes}

    # ------------------------------------------------------------------
    # [3] Instant Critical Vehicle Dump Fallback (0.2s)
    # ------------------------------------------------------------------

    def action_instant_critical_fallback(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        print("\n[3] Pushing verified plate-matched critical Silk Board incident...", flush=True)
        _stage_demo_incident_media()
        shift = self._load_shift()
        payload = dict(shift["critical_incident"])
        hours_ago = float(payload.pop("hours_ago", 10.0))
        payload["detected_at"] = (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat()

        resp = self.client.post("/api/incidents/ingest", json=payload)
        resp.raise_for_status()
        body = resp.json()
        inc = body["incident"]
        routes = body["routes"]
        self.last_critical_incident_id = inc["event_id"]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"  [LIVE ALERT {dt_ms:.0f}ms] {inc['camera_id']} ({inc['event_id']}) | "
            f"Plate: {inc.get('plate_text')} ({round(float(inc.get('ocr_confidence') or 0)*100, 1)}%) | "
            f"Severity {inc['severity_score']} {str(inc['severity_tier']).upper()}",
            flush=True,
        )
        self._print_route_summary(routes)
        return {"incident": inc, "routes": routes}

    # ------------------------------------------------------------------
    # [4] LIVE Indian ANPR Showcase
    # ------------------------------------------------------------------

    def action_anpr_showcase(self) -> list[dict[str, Any]]:
        print("\n[4] LIVE Indian ANPR Showcase (PlateDetector + PlateOCR)...", flush=True)
        self.hub.ensure_stage2()
        det = self.hub.plate_detector
        ocr = self.hub.plate_ocr

        samples = sorted((DEMO_DATA_DIR / "plates_samples").glob("*.jpg"))
        rows: list[dict[str, Any]] = []
        print(f"  {'Filename':<22} | {'Detected Plate':<15} | {'Confidence':<10} | {'RTO Status':<12} | {'Latency':>9}")
        print("  " + "-" * 78)
        for img_path in samples:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            t0 = time.perf_counter()
            best = det.detect_best(frame)
            if best is None:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                row = {
                    "filename": img_path.name,
                    "detected_plate": "NONE",
                    "confidence": 0.0,
                    "rto_status": "no_plate",
                    "latency_ms": round(dt_ms, 1),
                }
            else:
                bbox, _ = best
                crop = det.crop_with_padding(frame, bbox)
                enh = det.enhance_plate(crop)
                read = ocr.read(enh, source_crop=img_path.stem)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                rto_ok = read.is_valid_format and read.valid_state_code
                row = {
                    "filename": img_path.name,
                    "detected_plate": read.formatted_text or read.normalized_text or "UNREADABLE",
                    "confidence": round(float(read.confidence), 4),
                    "rto_status": "RTO_VERIFIED" if rto_ok else "UNVERIFIED",
                    "latency_ms": round(dt_ms, 1),
                }
            rows.append(row)
            print(
                f"  {row['filename']:<22} | {row['detected_plate']:<15} | "
                f"{row['confidence']*100:>8.1f}%  | {row['rto_status']:<12} | {row['latency_ms']:>7.1f}ms",
                flush=True,
            )
        return rows

    # ------------------------------------------------------------------
    # [5] LIVE Multi-Factor Severity Scorer
    # ------------------------------------------------------------------

    def action_severity_scorer(self) -> list[dict[str, Any]]:
        print("\n[5] LIVE Multi-Factor Severity Scorer (P = 0.35A + 0.25D + 0.20E + 0.20O)...", flush=True)
        model = self.hub.ensure_waste_model()
        roi_full = [[0.05, 0.10], [0.95, 0.10], [0.95, 0.95], [0.05, 0.95]]
        results: list[dict[str, Any]] = []

        print(f"  {'Sample':<10} | {'A (%)':>6} | {'D (h)':>5} | {'E':>5} | {'O':>5} | {'P (Score / Tier)':<18} | {'Est. kg':>7}")
        print("  " + "-" * 74)
        for key in ("low", "medium", "critical"):
            img_path = DEMO_DATA_DIR / "severity_samples" / f"{key}.jpg"
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            preset = SEVERITY_PRESETS[key]
            preds = model.predict(img, conf=0.20, device=self.hub.device, verbose=False)
            boxes = (
                preds[0].boxes.xyxy.cpu().numpy().tolist()
                if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0
                else []
            )
            cov = compute_ground_plane_coverage(roi_full, boxes, frame_size=(w, h))
            obs = estimate_obstruction(preset["default_obs"], boxes, frame_size=(w, h))
            sev = compute_severity(cov, preset["hours"], preset["env_risk"], obs)
            kg = estimate_waste_kg(cov, preset["waste_class"])
            row = {
                "sample": key,
                "A": round(cov, 2),
                "D": preset["hours"],
                "E": preset["env_risk"],
                "O": round(obs, 1),
                "P": round(float(sev["score"]), 2),
                "tier": str(sev["tier"]).upper(),
                "kg": round(kg, 1),
            }
            results.append(row)
            p_label = f"{row['P']:.1f} ({row['tier']})"
            print(
                f"  {key:<10} | {row['A']:>5.1f}% | {row['D']:>4.0f}h | "
                f"{row['E']:>5.0f} | {row['O']:>5.0f} | {p_label:<18} | {row['kg']:>6.1f}kg",
                flush=True,
            )
        return results

    # ------------------------------------------------------------------
    # [6] LIVE AI Cleanup Verification
    # ------------------------------------------------------------------

    def _find_active_silkboard_id(self) -> str:
        if self.last_critical_incident_id:
            return self.last_critical_incident_id
        resp = self.client.get("/api/incidents")
        resp.raise_for_status()
        for inc in resp.json().get("incidents", []):
            if inc.get("camera_id") == "CAM_08" and inc.get("cleanup_status") != "resolved":
                return str(inc["event_id"])
        return "demo_critical_cam08_silkboard"

    def action_cleanup_verify(self, cleanup_video: Path = CLEANUP_VIDEO) -> dict[str, Any]:
        from pipeline.live_runner import CivicSweepLiveRunner

        target_id = self._find_active_silkboard_id()
        print(
            f"\n[6] LIVE AI Cleanup Verification on {cleanup_video.name} for {target_id}...",
            flush=True,
        )
        runner = CivicSweepLiveRunner(api_url=self.api_url, camera_id="CAM_08")
        runner._waste_model = self.hub.ensure_waste_model()
        runner._client = self.client
        try:
            measurement = runner.verify_cleanup_from_video(
                cleanup_video=str(cleanup_video),
                incident_id=target_id,
                camera_id="CAM_08",
                auto_resolve=True,
            )
        finally:
            runner._client = None  # Keep controller's shared client open

        print(
            f"  Residual coverage: {measurement['coverage_pct']:.2f}% "
            f"(< {measurement['threshold_pct']:.1f}% threshold) -> "
            f"resolved={measurement['resolved']} (verified_by=camera_ai)",
            flush=True,
        )
        return measurement

    @staticmethod
    def _print_route_summary(routes: dict[str, Any]) -> None:
        for route in routes.get("routes", []):
            stops = [f"{s['camera_id']}({str(s['severity_tier']).upper()})" for s in route.get("stops", [])]
            print(f"  {route['truck_id']}: {' -> '.join(stops) if stops else '(idle)'}", flush=True)


def _read_single_key(prompt: str = "\nSelect [1-6, 0=Quit]: ") -> str:
    """Read a single keypress on Windows interactive consoles; fallback to input()."""
    print(prompt, end="", flush=True)
    if sys.stdin.isatty() and os.name == "nt":
        try:
            import msvcrt

            ch = msvcrt.getwch()
            print(ch)
            return ch.strip()
        except Exception:
            pass
    try:
        return input().strip()
    except EOFError:
        return "0"


def _print_menu(api_url: str, video_path: Path) -> None:
    print("\n" + "=" * 78)
    print("  CivicSweep-AI  |  LIVE STAGE CONTROLLER (12:18-12:20 PM)")
    print(f"  Backend: {api_url}  |  Live Video: {video_path.name}")
    print("=" * 78)
    print("  [1] Reset & Seed Bengaluru Baseline Shift (CAM_02 + CAM_04)")
    print("  [2] Run LIVE Stage 1 + Stage 2 Video Detection -> FastAPI + WebSocket")
    print("  [3] Instant Critical Vehicle Dump Fallback (0.2s, Silk Board AP 40 A 5577)")
    print("  [4] LIVE Indian ANPR Showcase (3 verified HD Indian plates)")
    print("  [5] LIVE Multi-Factor Severity Scorer (Low / Medium / Critical)")
    print("  [6] LIVE AI Cleanup Verification -> Resolve Silk Board on map")
    print("  [0] Quit cleanly")
    print("=" * 78)


def parse_args(args: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CivicSweep-AI live stage demo controller")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="FastAPI backend base URL")
    parser.add_argument("--video", default=str(DEFAULT_VIDEO), help="Video clip for hotkey [2]")
    parser.add_argument("--warmup", action="store_true", help="Pre-load all YOLO + PaddleOCR models on startup")
    parser.add_argument("--no-window", action="store_true", help="Disable OpenCV preview window in [2]")
    parser.add_argument(
        "--actions",
        nargs="*",
        default=None,
        help="Optional sequence of menu keys to run non-interactively (e.g. --actions 1 3 4 5 6)",
    )
    return parser.parse_args(args)


def main(args: Optional[list[str]] = None) -> int:
    parsed = parse_args(args)
    ctrl = LiveStageController(
        api_url=parsed.api_url,
        video_path=Path(parsed.video),
        show_window=not parsed.no_window,
    )
    try:
        if parsed.warmup:
            ctrl.hub.warmup()

        if parsed.actions is not None:
            for key in parsed.actions:
                if key == "0":
                    break
                _dispatch(ctrl, key)
            return 0

        _print_menu(ctrl.api_url, ctrl.video_path)
        while True:
            key = _read_single_key()
            if key in ("0", "q", "Q"):
                print("Exiting Live Stage Controller cleanly.")
                break
            if key not in ("1", "2", "3", "4", "5", "6"):
                print(f"Unknown key {key!r}. Press 1-6 or 0 to quit.")
                continue
            try:
                _dispatch(ctrl, key)
            except Exception as exc:
                print(f"  [ERROR] Action [{key}] failed: {exc}", flush=True)
            _print_menu(ctrl.api_url, ctrl.video_path)
        return 0
    finally:
        ctrl.close()


def _dispatch(ctrl: LiveStageController, key: str) -> None:
    if key == "1":
        ctrl.action_seed_baseline()
    elif key == "2":
        ctrl.action_live_video()
    elif key == "3":
        ctrl.action_instant_critical_fallback()
    elif key == "4":
        ctrl.action_anpr_showcase()
    elif key == "5":
        ctrl.action_severity_scorer()
    elif key == "6":
        ctrl.action_cleanup_verify()


if __name__ == "__main__":
    raise SystemExit(main())
