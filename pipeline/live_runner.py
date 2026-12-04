"""Phase 6 unified vision-to-backend bridge.

Chains the full CivicSweep-AI pipeline in one process:

    video frame
        -> Stage1Pipeline.process_frame()   (pose / vehicle / waste detection)
        -> outputs/stage1_events/<event_id>/ handoff package
        -> Stage2Pipeline.process_event()    (offender-only ANPR + DPDP masking)
        -> outputs/stage2_incidents/<event_id>/incident_report.json
        -> POST {api_url}/api/incidents/ingest  (httpx)

It also provides the automated cleanup verification pass: the waste detector
is re-run over post-cleanup frames and the residual ground-plane coverage is
fed back to the backend, which flips the incident to ``resolved`` when the
camera sees a clean zone.

CLI::

    python -m pipeline.live_runner --source <video> --camera-id CAM_08 \
        --api-url http://127.0.0.1:8000 --frame-stride 2

    python -m pipeline.live_runner --cleanup-video <video> \
        --incident-id <id> --camera-id CAM_08 --api-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from backend import config
from backend.severity import compute_ground_plane_coverage

logger = logging.getLogger("civicsweep.live_runner")

# Real-time speed guard: frames wider than this are downscaled once before
# Stage 1 inference so CPU preprocessing never bottlenecks the RTX GPU.
DEFAULT_MAX_FRAME_WIDTH = 1280

# Residual coverage under this percentage counts as "cleaned up".
CLEANUP_COVERAGE_THRESHOLD_PCT = 5.0

# Waste detector confidence used for the post-cleanup verification pass.
CLEANUP_WASTE_CONF = 0.20

WASTE_MODEL_PATH = "models/trained/waste_yolo26s.pt"


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def downscale_frame(frame: np.ndarray, max_width: int = DEFAULT_MAX_FRAME_WIDTH) -> np.ndarray:
    """Downscale ``frame`` so its width is at most ``max_width``.

    Aspect ratio is preserved. Frames already within the limit are returned
    untouched (no copy, no interpolation).
    """
    if frame is None or frame.size == 0:
        return frame
    height, width = frame.shape[:2]
    if max_width <= 0 or width <= max_width:
        return frame
    scale = float(max_width) / float(width)
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(frame, (int(max_width), new_h), interpolation=cv2.INTER_AREA)


def _format_plate(report: dict[str, Any]) -> str:
    """Human-readable plate summary for the console log line."""
    plate = report.get("plate_text")
    confidence = float(report.get("ocr_confidence") or 0.0)
    if not plate:
        return "no plate"
    return f"{plate} ({round(confidence * 100)}%)"


def _camera_roi(camera_id: str) -> list[list[float]]:
    """Normalized ROI polygon for a camera (falls back to the Stage 1 default)."""
    from backend.routing.seed_bengaluru import camera_by_id

    camera = camera_by_id(camera_id)
    if camera and camera.get("roi_polygon"):
        return [list(map(float, p)) for p in camera["roi_polygon"]]
    return [[0.10, 0.45], [0.88, 0.45], [0.88, 0.95], [0.10, 0.95]]


def _boxes_to_normalized(boxes: Sequence[Sequence[float]], width: int, height: int) -> list[list[float]]:
    """Convert pixel xyxy boxes to normalized [0, 1] coordinates."""
    out: list[list[float]] = []
    for box in boxes:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        out.append([
            max(0.0, min(1.0, x1 / max(width, 1))),
            max(0.0, min(1.0, y1 / max(height, 1))),
            max(0.0, min(1.0, x2 / max(width, 1))),
            max(0.0, min(1.0, y2 / max(height, 1))),
        ])
    return out


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------


@dataclass
class LiveRunnerResult:
    """Summary of one ``CivicSweepLiveRunner.run_source()`` pass."""

    frames_processed: int = 0
    events_detected: int = 0
    reports_built: int = 0
    incidents_ingested: int = 0
    errors: list[str] = field(default_factory=list)
    incidents: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames_processed": self.frames_processed,
            "events_detected": self.events_detected,
            "reports_built": self.reports_built,
            "incidents_ingested": self.incidents_ingested,
            "errors": list(self.errors),
            "incidents": list(self.incidents),
        }


class CivicSweepLiveRunner:
    """Stage 1 -> Stage 2 -> FastAPI bridge with AI cleanup verification.

    Args:
        api_url: Base URL of the running FastAPI backend.
        camera_id: Camera identifier attached to every ingested incident.
        frame_stride: Process every Nth video frame (2 for 30 FPS video).
        max_frame_width: Frames wider than this are downscaled before Stage 1.
        stage1: Optional pre-built ``Stage1Pipeline`` (tests inject a fake).
        stage2: Optional pre-built ``Stage2Pipeline`` (tests inject a fake).
        waste_model_path: Weights used by the cleanup verification pass.
        stage1_config / stage2_config: Optional config overrides.
    """

    def __init__(
        self,
        api_url: str = "http://127.0.0.1:8000",
        camera_id: str = "CAM_01",
        frame_stride: int = 1,
        max_frame_width: int = DEFAULT_MAX_FRAME_WIDTH,
        stage1: Optional[Any] = None,
        stage2: Optional[Any] = None,
        waste_model_path: str = WASTE_MODEL_PATH,
        stage1_config: Optional[Any] = None,
        stage2_config: Optional[Any] = None,
        stage1_output_dir: Optional[str] = None,
        stage2_output_dir: Optional[str] = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.camera_id = camera_id
        self.frame_stride = max(1, int(frame_stride))
        self.max_frame_width = int(max_frame_width)
        self.waste_model_path = waste_model_path
        self.timeout_s = float(timeout_s)
        # Optional isolation for rehearsals: keep generated events out of the
        # verified outputs/stage1_events + outputs/stage2_incidents folders.
        self.stage1_output_dir = stage1_output_dir
        self.stage2_output_dir = stage2_output_dir

        self._stage1 = stage1
        self._stage2 = stage2
        self._stage1_config = stage1_config
        self._stage2_config = stage2_config
        self._waste_model: Optional[Any] = None
        self._client: Optional[Any] = None

    # ------------------------------------------------------------------
    # Lazy collaborators
    # ------------------------------------------------------------------

    @property
    def stage1(self) -> Any:
        """The Stage 1 pipeline (lazily constructed with the YOLO models)."""
        if self._stage1 is None:
            from vision.stage1.config import Stage1Config
            from vision.stage1.pipeline import Stage1Pipeline

            if self._stage1_config is not None:
                config_obj = self._stage1_config
            else:
                config_obj = Stage1Config(camera_id=self.camera_id)
                if self.stage1_output_dir:
                    config_obj.output_events_dir = self.stage1_output_dir
            self._stage1 = Stage1Pipeline(config=config_obj, load_models=True)
        return self._stage1

    @property
    def stage2(self) -> Any:
        """The Stage 2 pipeline (lazily constructed)."""
        if self._stage2 is None:
            from vision.stage2.config import Stage2Config
            from vision.stage2.pipeline import Stage2Pipeline

            if self._stage2_config is not None:
                config_obj = self._stage2_config
            else:
                config_obj = Stage2Config()
                if self.stage2_output_dir:
                    config_obj.output_incidents_dir = self.stage2_output_dir
            self._stage2 = Stage2Pipeline(config=config_obj)
        return self._stage2

    @property
    def waste_model(self) -> Any:
        """The waste YOLO model used by the cleanup verification pass."""
        if self._waste_model is None:
            from ultralytics import YOLO  # type: ignore[import-untyped]

            self._waste_model = YOLO(self.waste_model_path)
        return self._waste_model

    @property
    def client(self) -> Any:
        """The shared ``httpx.Client`` used for backend calls."""
        if self._client is None:
            import httpx

            self._client = httpx.Client(base_url=self.api_url, timeout=self.timeout_s)
        return self._client

    def close(self) -> None:
        """Release the HTTP client."""
        if self._client is not None:
            try:
                self._client.close()
            except Exception:  # pragma: no cover - defensive
                pass
            self._client = None

    # ------------------------------------------------------------------
    # Backend calls
    # ------------------------------------------------------------------

    def ingest_report(
        self,
        report: dict[str, Any],
        camera_id: Optional[str] = None,
        roi_polygon: Optional[Sequence[Sequence[float]]] = None,
        waste_boxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> dict[str, Any]:
        """POST a Stage 2 incident report to ``/api/incidents/ingest``.

        The payload carries the report fields plus the camera id, the ROI
        polygon and the latest detected waste bounding boxes so the backend
        can compute homography ground-plane coverage.
        """
        camera = camera_id or self.camera_id
        payload: dict[str, Any] = dict(report)
        payload["camera_id"] = camera
        payload["roi_polygon"] = [list(map(float, p)) for p in (roi_polygon or _camera_roi(camera))]
        if waste_boxes is not None:
            payload["waste_boxes"] = [list(map(float, b)) for b in waste_boxes]

        response = self.client.post("/api/incidents/ingest", json=payload)
        response.raise_for_status()
        return response.json()

    def resolve_incident(
        self,
        incident_id: str,
        coverage_pct: float,
        verified_by: str = "camera_ai",
    ) -> dict[str, Any]:
        """POST the cleanup verification result to ``/api/incidents/{id}/resolve``."""
        response = self.client.post(
            f"/api/incidents/{incident_id}/resolve",
            json={
                "post_cleanup_coverage_pct": round(float(coverage_pct), 4),
                "verified_by": verified_by,
            },
        )
        response.raise_for_status()
        return response.json()

    # ------------------------------------------------------------------
    # Stage 1 -> Stage 2 -> backend handoff
    # ------------------------------------------------------------------

    def handle_event_dir(self, event_dir: Path, waste_boxes: Optional[list[list[float]]] = None) -> dict[str, Any]:
        """Run Stage 2 on a Stage 1 handoff directory and ingest the report.

        Args:
            event_dir: ``outputs/stage1_events/<event_id>/`` handoff directory.
            waste_boxes: Latest detected waste boxes (normalized xyxy).

        Returns:
            The backend ingest response.
        """
        event_dir = Path(event_dir)
        report = self.stage2.process_event(event_dir=event_dir)
        # The spec's contract is "POST the generated incident_report.json": read
        # the file Stage 2 just wrote (falling back to the in-memory report).
        report_root = Path(self.stage2_output_dir) if self.stage2_output_dir else config.STAGE2_INCIDENTS_DIR
        report_path = report_root / event_dir.name / "incident_report.json"
        if report_path.exists():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:  # pragma: no cover - defensive
                logger.warning("could not read %s (%s), using in-memory report", report_path, exc)

        roi = _camera_roi(self.camera_id)
        try:
            event_meta = json.loads((event_dir / "event.json").read_text(encoding="utf-8-sig"))
            raw_roi = event_meta.get("roi_polygon") or event_meta.get("polygon")
            if raw_roi:
                roi = [list(map(float, p)) for p in raw_roi]
        except (OSError, ValueError):
            pass

        result = self.ingest_report(
            report,
            camera_id=self.camera_id,
            roi_polygon=roi,
            waste_boxes=waste_boxes,
        )
        incident = result.get("incident", {})
        severity = float(incident.get("severity_score") or 0.0)
        tier = str(incident.get("severity_tier") or "unknown").upper()
        logger.info(
            "[%s] Stage 1 Trigger -> Stage 2 Plate: %s -> Ingested (Severity: %.1f %s)",
            self.camera_id,
            _format_plate(report),
            severity,
            tier,
        )
        return result

    def run_source(self, source: str) -> LiveRunnerResult:
        """Stream a video (or webcam index) through Stage 1 -> Stage 2 -> backend.

        Every frame is downscaled once (max width 1280) and every ``frame_stride``-th
        frame is processed. Whenever Stage 1 exports a throwing-event handoff
        directory, Stage 2 runs immediately and the resulting incident report is
        POSTed to the backend.
        """
        result = LiveRunnerResult()
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            result.errors.append(f"cannot open video source: {source}")
            return result

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        frame_idx = -1
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % self.frame_stride:
                    continue

                small = downscale_frame(frame, self.max_frame_width)
                timestamp = frame_idx / fps
                try:
                    stage1_out = self.stage1.process_frame(
                        small, frame_idx, timestamp, annotate=False
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    result.errors.append(f"stage1 failed on frame {frame_idx}: {exc}")
                    continue

                result.frames_processed += 1
                events = stage1_out.get("events") or []
                result.events_detected += len(events)
                exported_dirs = stage1_out.get("exported_dirs") or []
                if not exported_dirs:
                    continue

                height, width = small.shape[:2]
                waste_boxes = _boxes_to_normalized(
                    [w.bbox for w in (stage1_out.get("wastes") or [])], width, height
                )
                for event_dir in exported_dirs:
                    try:
                        self.handle_event_dir(Path(event_dir), waste_boxes=waste_boxes)
                        result.reports_built += 1
                        result.incidents_ingested += 1
                        result.incidents.append(Path(event_dir).name)
                    except Exception as exc:
                        result.errors.append(f"handoff failed for {event_dir}: {exc}")
        finally:
            capture.release()
        return result

    # ------------------------------------------------------------------
    # AI cleanup verification
    # ------------------------------------------------------------------

    def detect_waste_boxes(self, frame: np.ndarray) -> list[list[float]]:
        """Run the waste detector over one frame and return pixel xyxy boxes."""
        try:
            predictions = self.waste_model.predict(
                frame, conf=CLEANUP_WASTE_CONF, verbose=False
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("waste detection failed: %s", exc)
            return []

        boxes: list[list[float]] = []
        for prediction in predictions or []:
            raw = getattr(prediction, "boxes", None)
            if raw is None:
                continue
            xyxy = getattr(raw, "xyxy", None)
            if xyxy is None:
                continue
            try:
                values = xyxy.tolist()
            except AttributeError:  # pragma: no cover - defensive
                values = list(xyxy)
            for box in values:
                boxes.append([float(v) for v in box[:4]])
        return boxes

    def estimate_cleanup_coverage(
        self,
        cleanup_video: str,
        camera_id: Optional[str] = None,
        sample_every: int = 15,
        max_samples: int = 12,
    ) -> dict[str, Any]:
        """Measure residual ground-plane coverage over a post-cleanup video.

        The waste detector runs on sampled frames; only boxes whose centre falls
        inside the camera ROI polygon are counted. Ground-plane coverage is
        computed with the backend homography engine.
        """
        camera = camera_id or self.camera_id
        roi = _camera_roi(camera)
        capture = cv2.VideoCapture(cleanup_video)
        if not capture.isOpened():
            return {
                "camera_id": camera,
                "samples": 0,
                "coverage_pct": 0.0,
                "boxes_detected": 0,
                "error": f"cannot open cleanup video: {cleanup_video}",
            }

        coverages: list[float] = []
        boxes_detected = 0
        frame_idx = -1
        samples = 0
        try:
            while samples < max_samples:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % sample_every:
                    continue
                samples += 1
                height, width = frame.shape[:2]
                boxes = self.detect_waste_boxes(frame)
                inside = [b for b in boxes if _box_center_inside(b, roi, width, height)]
                boxes_detected += len(inside)
                coverages.append(
                    compute_ground_plane_coverage(
                        roi, inside, frame_size=(width, height)
                    )
                )
        finally:
            capture.release()

        mean_coverage = sum(coverages) / len(coverages) if coverages else 0.0
        return {
            "camera_id": camera,
            "samples": samples,
            "coverage_pct": round(float(mean_coverage), 4),
            "boxes_detected": boxes_detected,
            "roi_polygon": roi,
        }

    def verify_cleanup_from_video(
        self,
        cleanup_video: str,
        incident_id: str,
        camera_id: Optional[str] = None,
        auto_resolve: bool = True,
    ) -> dict[str, Any]:
        """Verify cleanup from video and resolve the incident when the zone is clean.

        If the mean residual ground-plane coverage is below 5.0 %, the incident
        is resolved through the backend with ``verified_by="camera_ai"``.
        """
        measurement = self.estimate_cleanup_coverage(cleanup_video, camera_id=camera_id)
        coverage = float(measurement.get("coverage_pct") or 0.0)
        samples = int(measurement.get("samples") or 0)
        measurement["incident_id"] = incident_id
        measurement["threshold_pct"] = CLEANUP_COVERAGE_THRESHOLD_PCT
        measurement["is_clean"] = samples > 0 and coverage < CLEANUP_COVERAGE_THRESHOLD_PCT
        measurement["resolved"] = False

        if measurement["is_clean"] and auto_resolve:
            result = self.resolve_incident(
                incident_id, coverage_pct=coverage, verified_by="camera_ai"
            )
            incident = result.get("incident", {})
            measurement["resolved"] = incident.get("cleanup_status") == "resolved"
            measurement["incident"] = incident
            logger.info(
                "[%s] AI Cleanup Verification -> %s resolved (coverage %.2f%%)",
                camera_id or self.camera_id,
                incident_id,
                coverage,
            )
        else:
            logger.info(
                "[%s] AI Cleanup Verification -> %s NOT clean (coverage %.2f%%)",
                camera_id or self.camera_id,
                incident_id,
                coverage,
            )
        return measurement


def _box_center_inside(
    box: Sequence[float], roi: Sequence[Sequence[float]], width: int, height: int
) -> bool:
    """True when the normalized box centre falls inside the normalized ROI."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    cx = (x1 + x2) / 2.0 / max(width, 1)
    cy = (y1 + y2) / 2.0 / max(height, 1)
    points = np.array(
        [[float(p[0]), float(p[1])] for p in roi], dtype=np.float32
    )
    if len(points) < 3:
        return False
    return bool(cv2.pointPolygonTest(points, (float(cx), float(cy)), False) >= 0)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def parse_args(args: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CivicSweep Stage 1 -> Stage 2 -> FastAPI live bridge"
    )
    parser.add_argument("--source", type=str, default=None, help="Video path or camera index")
    parser.add_argument("--camera-id", type=str, default="CAM_01", help="Camera identifier")
    parser.add_argument(
        "--api-url", type=str, default="http://127.0.0.1:8000", help="Backend base URL"
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Process every Nth frame (2 for 30 FPS video; default 1)",
    )
    parser.add_argument(
        "--max-frame-width",
        type=int,
        default=DEFAULT_MAX_FRAME_WIDTH,
        help="Downscale frames wider than this before Stage 1 (default 1280)",
    )
    parser.add_argument("--cleanup-video", type=str, default=None, help="Post-cleanup video")
    parser.add_argument("--incident-id", type=str, default=None, help="Incident to resolve")
    parser.add_argument(
        "--stage1-output-dir",
        type=str,
        default=None,
        help="Write Stage 1 handoff packages here (default outputs/stage1_events)",
    )
    parser.add_argument(
        "--stage2-output-dir",
        type=str,
        default=None,
        help="Write Stage 2 incident reports here (default outputs/stage2_incidents)",
    )
    parser.add_argument(
        "--no-auto-resolve",
        action="store_true",
        help="Measure cleanup coverage but never call the resolve endpoint",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    return parser.parse_args(args)


def main(args: Optional[list[str]] = None) -> int:
    parsed = parse_args(args)
    logging.basicConfig(
        level=logging.INFO if parsed.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    runner = CivicSweepLiveRunner(
        api_url=parsed.api_url,
        camera_id=parsed.camera_id,
        frame_stride=parsed.frame_stride,
        max_frame_width=parsed.max_frame_width,
        stage1_output_dir=parsed.stage1_output_dir,
        stage2_output_dir=parsed.stage2_output_dir,
    )
    try:
        if parsed.cleanup_video:
            if not parsed.incident_id:
                print("ERROR: --incident-id is required with --cleanup-video", file=sys.stderr)
                return 2
            measurement = runner.verify_cleanup_from_video(
                cleanup_video=parsed.cleanup_video,
                incident_id=parsed.incident_id,
                camera_id=parsed.camera_id,
                auto_resolve=not parsed.no_auto_resolve,
            )
            print(json.dumps(measurement, indent=2, default=str))
            return 0

        if not parsed.source:
            print("ERROR: --source is required (or use --cleanup-video)", file=sys.stderr)
            return 2

        started = time.perf_counter()
        result = runner.run_source(parsed.source)
        summary = result.to_dict()
        summary["elapsed_sec"] = round(time.perf_counter() - started, 2)
        summary["finished_at"] = _now_iso()
        print(json.dumps(summary, indent=2))
        return 1 if result.errors and not result.incidents_ingested else 0
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
