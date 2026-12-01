from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import numpy as np  # type: ignore[import-not-found]
else:
    try:
        import numpy as np
    except ImportError:
        np = Any


@dataclass
class TrackedPerson:
    person_id: str
    bbox: tuple[float, float, float, float]
    conf: float
    keypoints: Optional[np.ndarray] = None


@dataclass
class TrackedVehicle:
    vehicle_id: str
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    conf: float


@dataclass
class TrackedWaste:
    waste_id: str
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    conf: float


@dataclass
class KinematicsState:
    person_id: str
    is_throwing_pose: bool
    active_wrist_xy: Optional[tuple[float, float]]
    pose_score: float
    extension_ratio: float = 0.0
    elbow_angle_deg: float = 0.0
    wrist_velocity: float = 0.0
    active_arm: Optional[str] = None


@dataclass
class ThrowingEvent:
    event_id: str
    camera_id: str
    timestamp_sec: float
    trigger_frame_idx: int
    trigger_path: str
    confidence: float
    offender_person_id: str
    offender_vehicle_id: Optional[str]
    vehicle_class: Optional[str]
    waste_id: str
    waste_class: str
    roi_polygon: list[tuple[float, float]]
    person_bbox: Optional[tuple[float, float, float, float]] = None
    waste_bbox: Optional[tuple[float, float, float, float]] = None
    vehicle_bbox: Optional[tuple[float, float, float, float]] = None
    pose_score: float = 0.0
