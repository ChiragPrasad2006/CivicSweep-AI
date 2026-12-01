"""Dataclasses and status constants for the Stage 2 incident report."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

PLATE_STATUS_VERIFIED = "verified_format"
PLATE_STATUS_UNVERIFIED = "unverified_ocr"
PLATE_STATUS_UNREADABLE = "unreadable"
PLATE_STATUS_PEDESTRIAN = "pedestrian_no_vehicle"


@dataclass
class PlateCandidate:
    """A license plate detected inside an offender vehicle crop.

    Attributes:
        bbox: Plate bounding box (x1, y1, x2, y2) in source-crop pixels.
        conf: Detector confidence of the plate box.
        source_crop: Name of the vehicle crop the plate was found in.
        raw_crop_path: Path of the saved raw plate crop.
        enhanced_crop_path: Path of the saved enhanced plate crop.
    """

    bbox: tuple[float, float, float, float]
    conf: float
    source_crop: str
    raw_crop_path: str
    enhanced_crop_path: str


@dataclass
class OCRRead:
    """The result of reading one plate crop.

    Attributes:
        raw_text: Raw OCR string(s) as read, spaces kept.
        normalized_text: Uppercase alphanumeric plate text, e.g. "KA01MB1234".
        formatted_text: Human-readable plate text, e.g. "KA 01 MB 1234".
        confidence: Mean OCR confidence of the contributing lines.
        lines: Per-line raw text, ordered top-to-bottom.
        source_crop: Name of the vehicle crop this read came from.
        is_valid_format: True when the text matches a standard or BH plate regex.
        valid_state_code: True when the leading characters are a valid RTO code.
    """

    raw_text: str
    normalized_text: str
    formatted_text: str
    confidence: float
    lines: list[str]
    source_crop: str
    is_valid_format: bool
    valid_state_code: bool


@dataclass
class Stage2IncidentReport:
    """Structured evidence bundle for one illegal dumping incident.

    Attributes:
        event_id: Stage 1 event identifier.
        camera_id: Camera/sensor identifier.
        timestamp_sec: Event timestamp in seconds.
        trigger_path: Stage 1 trigger path ("active_toss" / "roi_drop_fallback").
        offender_vehicle_id: Offender vehicle id, None for pedestrian events.
        vehicle_class: Offender vehicle class name.
        waste_class: Detected waste class name.
        stage1_confidence: Stage 1 event confidence.
        plate_text: Formatted plate text, None when no plate was read.
        plate_status: One of the PLATE_STATUS_* constants.
        ocr_confidence: Consensus OCR confidence in [0, 1].
        selected_crops: Sharpest vehicle crop paths used for ANPR.
        raw_reads: Per-crop raw OCR diagnostics.
        stage2_latency_ms: Wall-clock processing time for the incident.
        masked_keyframes: Keyframe name to masked keyframe path.
        best_plate_crop: Path of the winning plate crop.
        clip_buffer_mp4: Path of the Stage 1 clip buffer.
        verification_status: Enforcement workflow state.
        disclaimer: Human-verification disclaimer.
    """

    event_id: str
    camera_id: str
    timestamp_sec: float
    trigger_path: str
    offender_vehicle_id: Optional[str]
    vehicle_class: Optional[str]
    waste_class: str
    stage1_confidence: float
    plate_text: Optional[str]
    plate_status: str
    ocr_confidence: float
    selected_crops: list[str] = field(default_factory=list)
    raw_reads: list[dict[str, Any]] = field(default_factory=list)
    stage2_latency_ms: float = 0.0
    masked_keyframes: dict[str, str] = field(default_factory=dict)
    best_plate_crop: Optional[str] = None
    clip_buffer_mp4: Optional[str] = None
    verification_status: str = "awaiting_verification"
    disclaimer: str = (
        "Suspected illegal dumping - requires human administrator verification "
        "prior to enforcement."
    )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-serialisable dictionary of the report."""
        return asdict(self)
