"""Stage 2 pipeline: offender-only ANPR, privacy masking and evidence bundle.

Consumes a Stage 1 event directory::

    outputs/stage1_events/<event_id>/
        event.json
        offender_vehicle_crops/
        keyframes/
        clip_buffer.mp4

and produces::

    outputs/stage2_incidents/<event_id>/
        incident_report.json
        plate_crops/<crop>_raw.jpg, <crop>_enhanced.jpg
        masked_keyframes/pre_throw.jpg, mid_throw.jpg, post_throw.jpg
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional, Union

import cv2

from .config import Stage2Config
from .privacy import PrivacyMasker, load_event_metadata, offender_region_from_event
from .schemas import (
    PLATE_STATUS_PEDESTRIAN,
    PLATE_STATUS_UNREADABLE,
    Stage2IncidentReport,
)
from .sharpness import select_sharpest_crops


class Stage2Pipeline:
    """End-to-end Stage 2 processor for a single Stage 1 event."""

    def __init__(
        self,
        config: Optional[Stage2Config] = None,
        plate_detector: Optional[Any] = None,
        ocr: Optional[Any] = None,
        masker: Optional[Any] = None,
    ) -> None:
        """Create the pipeline.

        Args:
            config: Stage 2 configuration. Defaults to ``Stage2Config()``.
            plate_detector: Optional pre-built plate detector.
            ocr: Optional pre-built OCR wrapper exposing ``read(image, source_crop)``.
            masker: Optional pre-built privacy masker.
        """
        self.config = config if config is not None else Stage2Config()
        self._plate_detector = plate_detector
        self._ocr = ocr
        self._masker = masker

    # ------------------------------------------------------------------
    # Lazy collaborators
    # ------------------------------------------------------------------

    @property
    def plate_detector(self) -> Any:
        """Return (and lazily build) the plate detector."""
        if self._plate_detector is None:
            from .plate_detector import PlateDetector

            self._plate_detector = PlateDetector(config=self.config)
        return self._plate_detector

    @property
    def ocr(self) -> Any:
        """Return (and lazily build) the OCR wrapper."""
        if self._ocr is None:
            from .plate_ocr import PlateOCR

            self._ocr = PlateOCR(config=self.config)
        return self._ocr

    @property
    def masker(self) -> Any:
        """Return (and lazily build) the privacy masker."""
        if self._masker is None:
            self._masker = PrivacyMasker(config=self.config, plate_detector=self._plate_detector)
        return self._masker

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    def process_event(self, event_dir: Union[str, Path]) -> dict[str, Any]:
        """Process one Stage 1 event and write the Stage 2 incident report.

        Args:
            event_dir: Stage 1 event directory containing ``event.json``.

        Returns:
            The incident report as a JSON-serialisable dictionary.
        """
        started = time.perf_counter()
        event_dir = Path(event_dir)
        event = load_event_metadata(event_dir)

        event_id = str(event.get("event_id") or event_dir.name)
        out_dir = Path(self.config.output_incidents_dir) / event_id
        plate_crops_dir = out_dir / "plate_crops"
        masked_dir = out_dir / "masked_keyframes"
        out_dir.mkdir(parents=True, exist_ok=True)
        plate_crops_dir.mkdir(parents=True, exist_ok=True)
        masked_dir.mkdir(parents=True, exist_ok=True)

        offender_vehicle_id = event.get("offender_vehicle_id")
        is_pedestrian = offender_vehicle_id is None

        selected_crops: list[str] = []
        raw_reads: list[dict[str, Any]] = []
        plate_text: Optional[str] = None
        plate_status = PLATE_STATUS_UNREADABLE
        ocr_confidence = 0.0
        best_plate_crop: Optional[str] = None

        if not is_pedestrian:
            selected_crops, raw_reads, plate_text, plate_status, ocr_confidence, best_plate_crop = (
                self._run_anpr(event_dir, plate_crops_dir)
            )
        else:
            plate_status = PLATE_STATUS_PEDESTRIAN

        # Privacy masking always runs, even for pedestrian events.
        masked_keyframes = self.masker.mask_event_keyframes(
            event_dir=event_dir,
            out_dir=masked_dir,
            offender_region=offender_region_from_event(event),
        )

        latency_ms = (time.perf_counter() - started) * 1000.0

        report = Stage2IncidentReport(
            event_id=event_id,
            camera_id=str(event.get("camera_id", "")),
            timestamp_sec=float(event.get("timestamp_sec", 0.0)),
            trigger_path=str(event.get("trigger_path", "")),
            offender_vehicle_id=offender_vehicle_id,
            vehicle_class=event.get("vehicle_class"),
            waste_class=str(event.get("waste_class", "")),
            stage1_confidence=float(event.get("confidence", 0.0)),
            plate_text=plate_text,
            plate_status=plate_status,
            ocr_confidence=round(float(ocr_confidence), 4),
            selected_crops=selected_crops,
            raw_reads=raw_reads,
            stage2_latency_ms=round(latency_ms, 2),
            masked_keyframes=masked_keyframes,
            best_plate_crop=best_plate_crop,
            clip_buffer_mp4=event.get("clip_buffer"),
            verification_status=self.config.verification_status,
            disclaimer=self.config.disclaimer,
        )

        report_path = out_dir / "incident_report.json"
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2)

        return report.to_dict()

    # ------------------------------------------------------------------
    # ANPR
    # ------------------------------------------------------------------

    def _run_anpr(
        self,
        event_dir: Path,
        plate_crops_dir: Path,
    ) -> tuple[list[str], list[dict[str, Any]], Optional[str], str, float, Optional[str]]:
        """Run plate detection + OCR over the sharpest offender vehicle crops.

        Returns:
            Tuple of (selected crop paths, raw reads, plate text, plate status,
            ocr confidence, best plate crop path).
        """
        from .plate_ocr import vote_reads
        from .schemas import OCRRead

        crops_dir = event_dir / "offender_vehicle_crops"
        sharp = select_sharpest_crops(
            crops_dir,
            top_k=self.config.top_k_crops,
            min_dim=self.config.min_crop_dim,
        )

        selected_crops: list[str] = [crop.path for crop in sharp]
        reads: list[OCRRead] = []
        raw_reads: list[dict[str, Any]] = []
        crop_paths: dict[str, dict[str, str]] = {}

        for sharp_crop in sharp:
            image = cv2.imread(sharp_crop.path, cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                continue
            crop_name = Path(sharp_crop.path).stem
            candidate = self.plate_detector.process_crop(
                image_bgr=image,
                crop_name=crop_name,
                out_dir=plate_crops_dir,
            )
            if candidate is None:
                raw_reads.append(
                    {
                        "source_crop": crop_name,
                        "raw_text": "",
                        "normalized_text": "",
                        "confidence": 0.0,
                        "status": "no_plate_detected",
                    }
                )
                continue

            crop_paths[crop_name] = {
                "raw": candidate.raw_crop_path,
                "enhanced": candidate.enhanced_crop_path,
            }

            read = self._read_plate(candidate, crop_name)
            if read is not None:
                reads.append(read)
            raw_reads.append(
                {
                    "source_crop": crop_name,
                    "raw_text": read.raw_text if read is not None else "",
                    "normalized_text": read.normalized_text if read is not None else "",
                    "confidence": round(float(read.confidence), 4) if read is not None else 0.0,
                    "is_valid_format": bool(read.is_valid_format) if read is not None else False,
                    "valid_state_code": bool(read.valid_state_code) if read is not None else False,
                    "plate_bbox": [float(v) for v in candidate.bbox],
                    "detector_conf": round(float(candidate.conf), 4),
                    "raw_crop_path": candidate.raw_crop_path,
                    "enhanced_crop_path": candidate.enhanced_crop_path,
                }
            )

        plate_text, confidence, status = vote_reads(reads)

        best_plate_crop: Optional[str] = None
        if plate_text is not None:
            for read in reads:
                if read.formatted_text == plate_text and read.source_crop in crop_paths:
                    best_plate_crop = crop_paths[read.source_crop]["enhanced"]
                    break

        return selected_crops, raw_reads, plate_text, status, confidence, best_plate_crop

    def _read_plate(self, candidate: Any, crop_name: str) -> Any:
        """OCR the enhanced plate crop, falling back to the raw crop when empty."""
        enhanced = cv2.imread(candidate.enhanced_crop_path, cv2.IMREAD_COLOR)
        if enhanced is not None and enhanced.size:
            read = self.ocr.read(enhanced, source_crop=crop_name)
            if read is not None and read.normalized_text:
                return read

        raw = cv2.imread(candidate.raw_crop_path, cv2.IMREAD_COLOR)
        if raw is not None and raw.size:
            return self.ocr.read(raw, source_crop=crop_name)
        return None
