"""Stage 1 throwing detector.

Detects illegal-dumping / throwing gestures from tracked persons, vehicles and
waste using two complementary trigger paths:

* **Path A (Active Toss - Primary)** - a throwing pose is observed, a waste
  object was first seen close to that person (or their active wrist) and the
  waste is subsequently separating from the person while falling or moving
  towards the no-dumping ROI.
* **Path B (Fast / Blurred Drop Fallback)** - a throwing pose is observed near
  the ROI and a *new* waste object shows up inside the ROI shortly after the
  pose trigger (covers fast/blurred throws where the trajectory is short).

The detector also binds the offender to a vehicle (scooter / motorcycle rider)
so that the downstream event exporter can cut vehicle crops.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .config import Stage1Config
from .kinematics import PoseKinematicsAnalyzer
from .roi import NoDumpingROI
from .schemas import (
    KinematicsState,
    ThrowingEvent,
    TrackedPerson,
    TrackedVehicle,
    TrackedWaste,
)

# Path identifiers reported in ThrowingEvent.trigger_path
TRIGGER_PATH_A = "active_toss"
TRIGGER_PATH_B = "roi_drop_fallback"


@dataclass
class _WasteSample:
    """One observation of a tracked waste object."""

    frame_idx: int
    timestamp_sec: float
    bbox: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    in_roi: bool
    dist_to_roi: float


@dataclass
class _WasteTrack:
    """Trajectory history for a single waste_id."""

    waste_id: str
    class_id: int = -1
    class_name: str = ""
    first_seen_ts: float = 0.0
    first_seen_frame_idx: int = 0
    first_seen_in_roi_ts: Optional[float] = None
    roi_presence_history: list[float] = field(default_factory=list)
    samples: deque[_WasteSample] = field(default_factory=lambda: deque(maxlen=120))
    # Trail of first-seen positions, used to check "waste started near person".
    first_center_xy: Optional[tuple[float, float]] = None
    first_seen_person_center_xy: Optional[tuple[float, float]] = None
    last_fired_frame_idx: int = -1

    @property
    def last_sample(self) -> Optional[_WasteSample]:
        return self.samples[-1] if self.samples else None


@dataclass
class _PersonSample:
    """Per-frame snapshot of a person used for distance traces."""

    frame_idx: int
    timestamp_sec: float
    center_xy: tuple[float, float]
    bbox_height: float
    wrist_xy: Optional[tuple[float, float]] = None


class ThrowingDetector:
    """Detects throwing gestures and emits :class:`ThrowingEvent` objects."""

    def __init__(
        self,
        roi: NoDumpingROI,
        config: Optional[Stage1Config] = None,
        kinematics: Optional[PoseKinematicsAnalyzer] = None,
    ) -> None:
        self.roi = roi
        self.config = config if config is not None else Stage1Config()
        self.kinematics = (
            kinematics if kinematics is not None else PoseKinematicsAnalyzer(self.config)
        )

        # Per-person history: recent samples (for distance traces / wrist pos).
        self._person_samples: dict[str, deque[_PersonSample]] = {}
        # Last kinematics state per person (HUD helper).
        self._last_kinematics: dict[str, KinematicsState] = {}
        # Person id -> most recent frame index we saw them on.
        self._person_last_frame: dict[str, int] = {}
        # Per-person recent timestamps where a throwing pose was observed.
        self._person_throw_pose_times: dict[str, deque[float]] = {}

        # Recent vehicle history: vehicle_id -> deque of (frame_idx, timestamp, bbox)
        self._vehicle_history: dict[str, deque[tuple[int, float, tuple[float, float, float, float]]]] = {}
        # Frame index -> vehicles seen on that frame (for lookback binding).
        self._vehicle_frames: deque[tuple[int, float, list[TrackedVehicle]]] = deque(
            maxlen=max(1, int(self.config.vehicle_bind_lookback_frames))
        )

        # Per waste_id trajectory history.
        self._waste_tracks: dict[str, _WasteTrack] = {}

        # Event cooldown bookkeeping.
        self._last_event_time: dict[tuple[str, Optional[str]], float] = {}
        self._last_event_waste_time: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        frame_idx: int,
        timestamp_sec: float,
        persons: Sequence[TrackedPerson],
        vehicles: Sequence[TrackedVehicle],
        wastes: Sequence[TrackedWaste],
        frame_size: tuple[int, int],
    ) -> list[ThrowingEvent]:
        """Process one frame and return any newly triggered throwing events."""

        width, height = int(frame_size[0]), int(frame_size[1])
        self.roi.set_frame_size(width, height)

        self._update_kinematics(frame_idx, timestamp_sec, persons)
        self._update_person_samples(frame_idx, timestamp_sec, persons)
        self._update_vehicle_history(frame_idx, timestamp_sec, vehicles)
        self._update_waste_tracks(frame_idx, timestamp_sec, wastes)

        events: list[ThrowingEvent] = []
        for person in persons:
            for waste in wastes:
                event = self._evaluate_paths(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    person=person,
                    waste=waste,
                    frame_size=(width, height),
                    already_fired_paths=set(),
                )
                if event is not None:
                    events.append(event)

        return events

    def get_waste_trail(self, waste_id: str) -> list[tuple[float, float]]:
        """Return the recorded center trajectory of ``waste_id`` (HUD helper)."""

        track = self._waste_tracks.get(waste_id)
        if track is None:
            return []
        return [(float(s.center_xy[0]), float(s.center_xy[1])) for s in track.samples]

    def get_last_kinematics(self) -> dict[str, KinematicsState]:
        """Return the latest kinematics state for every tracked person."""

        return dict(self._last_kinematics)

    # ------------------------------------------------------------------
    # Per-frame bookkeeping
    # ------------------------------------------------------------------

    def _update_kinematics(
        self,
        frame_idx: int,
        timestamp_sec: float,
        persons: Sequence[TrackedPerson],
    ) -> None:
        for person in persons:
            state = self.kinematics.update(person, frame_idx, timestamp_sec)
            self._last_kinematics[person.person_id] = state
            self._person_last_frame[person.person_id] = frame_idx
            if state is not None and getattr(state, "is_throwing_pose", False):
                times = self._person_throw_pose_times.setdefault(person.person_id, deque(maxlen=64))
                times.append(float(timestamp_sec))

    def _update_person_samples(
        self,
        frame_idx: int,
        timestamp_sec: float,
        persons: Sequence[TrackedPerson],
    ) -> None:
        for person in persons:
            x1, y1, x2, y2 = (float(v) for v in person.bbox)
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            height = max(1.0, y2 - y1)
            state = self._last_kinematics.get(person.person_id)
            wrist = getattr(state, "active_wrist_xy", None) if state is not None else None
            samples = self._person_samples.setdefault(person.person_id, deque(maxlen=120))
            samples.append(
                _PersonSample(
                    frame_idx=frame_idx,
                    timestamp_sec=float(timestamp_sec),
                    center_xy=center,
                    bbox_height=height,
                    wrist_xy=(float(wrist[0]), float(wrist[1])) if wrist is not None else None,
                )
            )

    def _update_vehicle_history(
        self,
        frame_idx: int,
        timestamp_sec: float,
        vehicles: Sequence[TrackedVehicle],
    ) -> None:
        self._vehicle_frames.append((frame_idx, float(timestamp_sec), list(vehicles)))
        for vehicle in vehicles:
            bbox = tuple(float(v) for v in vehicle.bbox)
            hist = self._vehicle_history.setdefault(
                vehicle.vehicle_id, deque(maxlen=max(1, int(self.config.vehicle_bind_lookback_frames)))
            )
            hist.append((frame_idx, float(timestamp_sec), bbox))  # type: ignore[arg-type]

    def _update_waste_tracks(
        self,
        frame_idx: int,
        timestamp_sec: float,
        wastes: Sequence[TrackedWaste],
    ) -> None:
        for waste in wastes:
            x1, y1, x2, y2 = (float(v) for v in waste.bbox)
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            in_roi = bool(
                self.roi.is_in_roi(center) or self.roi.box_intersects_roi((x1, y1, x2, y2), margin_px=0)
            )
            dist_to_roi = float(self.roi.distance_to_roi(center))

            track = self._waste_tracks.get(waste.waste_id)
            if track is None:
                track = _WasteTrack(
                    waste_id=waste.waste_id,
                    class_id=int(getattr(waste, "class_id", -1)),
                    class_name=str(getattr(waste, "class_name", "")),
                    first_seen_ts=float(timestamp_sec),
                    first_seen_frame_idx=frame_idx,
                    first_center_xy=center,
                )
                self._waste_tracks[waste.waste_id] = track
            else:
                track.class_id = int(getattr(waste, "class_id", track.class_id))
                track.class_name = str(getattr(waste, "class_name", track.class_name))

            if in_roi and track.first_seen_in_roi_ts is None:
                track.first_seen_in_roi_ts = float(timestamp_sec)
            if in_roi:
                track.roi_presence_history.append(float(timestamp_sec))

            track.samples.append(
                _WasteSample(
                    frame_idx=frame_idx,
                    timestamp_sec=float(timestamp_sec),
                    bbox=(x1, y1, x2, y2),
                    center_xy=center,
                    in_roi=in_roi,
                    dist_to_roi=dist_to_roi,
                )
            )

    # ------------------------------------------------------------------
    # Trigger paths
    # ------------------------------------------------------------------

    def _evaluate_paths(
        self,
        frame_idx: int,
        timestamp_sec: float,
        person: TrackedPerson,
        waste: TrackedWaste,
        frame_size: tuple[int, int],
        already_fired_paths: set[str],
    ) -> Optional[ThrowingEvent]:
        track = self._waste_tracks.get(waste.waste_id)
        if track is None:
            return None

        # --- Path A -----------------------------------------------------
        if TRIGGER_PATH_A not in already_fired_paths:
            event_a = self._check_path_a(frame_idx, timestamp_sec, person, waste, track, frame_size)
            if event_a is not None:
                return event_a

        # --- Path B -----------------------------------------------------
        if TRIGGER_PATH_B not in already_fired_paths:
            event_b = self._check_path_b(frame_idx, timestamp_sec, person, waste, track, frame_size)
            if event_b is not None:
                return event_b

        return None

    def _check_path_a(
        self,
        frame_idx: int,
        timestamp_sec: float,
        person: TrackedPerson,
        waste: TrackedWaste,
        track: _WasteTrack,
        frame_size: tuple[int, int],
    ) -> Optional[ThrowingEvent]:
        cfg = self.config

        pose_time = self._latest_throw_pose_time(person.person_id, timestamp_sec, cfg.path_a_pose_window_sec)
        if pose_time is None:
            return None

        px1, py1, px2, py2 = (float(v) for v in person.bbox)
        person_center = ((px1 + px2) / 2.0, (py1 + py2) / 2.0)
        person_height = max(1.0, py2 - py1)
        near_radius = cfg.waste_near_person_height_mult * person_height

        # The waste must have been first seen close to the person (or wrist).
        first_center = track.first_center_xy
        if first_center is None:
            return None
        p_samples = self._person_samples.get(person.person_id)
        first_person_center = (
            self._person_center_at(p_samples, track.first_seen_ts)
            if p_samples
            else None
        ) or track.first_seen_person_center_xy or person_center
        d_person = math.dist(first_center, first_person_center)

        d_wrist = float("inf")
        wrist = self._wrist_near_time(person.person_id, track.first_seen_ts)
        if wrist is not None:
            d_wrist = math.dist(first_center, wrist)

        if min(d_person, d_wrist) > near_radius:
            return None

        # Separation must increase over >= N consecutive frames.
        distance_trace = self._waste_person_distance_trace(person.person_id, track)
        if not self._separation_increasing(distance_trace):
            return None

        # ... while falling downwards or moving towards the ROI.
        moving_down = self._is_moving_downward(track)
        moving_to_roi = self._is_moving_towards_roi(track)
        if not (moving_down or moving_to_roi):
            return None

        return self._build_event(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            person=person,
            waste=waste,
            track=track,
            trigger_path=TRIGGER_PATH_A,
            pose_time=pose_time,
            frame_size=frame_size,
            confidence_base=0.9,
        )

    def _check_path_b(
        self,
        frame_idx: int,
        timestamp_sec: float,
        person: TrackedPerson,
        waste: TrackedWaste,
        track: _WasteTrack,
        frame_size: tuple[int, int],
    ) -> Optional[ThrowingEvent]:
        cfg = self.config

        pose_time = self._latest_throw_pose_time(person.person_id, timestamp_sec, cfg.path_b_pose_window_sec)
        if pose_time is None:
            return None

        px1, py1, px2, py2 = (float(v) for v in person.bbox)
        person_center = ((px1 + px2) / 2.0, (py1 + py2) / 2.0)
        person_height = max(1.0, py2 - py1)

        # Person must be passing near the ROI.
        near_roi = bool(self.roi.box_intersects_roi((px1, py1, px2, py2), margin_px=self.roi.margin_px))
        if not near_roi:
            dist = float(self.roi.distance_to_roi(person_center))
            near_roi = dist <= cfg.waste_near_person_height_mult * person_height
        if not near_roi:
            return None

        # Waste must be a *new* arrival in the ROI (not pre-existing static waste).
        if not self._is_new_in_roi(track, timestamp_sec, pose_time):
            return None

        # Waste must currently be inside the ROI polygon.
        sample = track.last_sample
        if sample is None:
            return None
        inside = bool(
            self.roi.is_in_roi(sample.center_xy)
            or self.roi.box_intersects_roi(sample.bbox, margin_px=0)
        )
        if not inside:
            return None

        return self._build_event(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            person=person,
            waste=waste,
            track=track,
            trigger_path=TRIGGER_PATH_B,
            pose_time=pose_time,
            frame_size=frame_size,
            confidence_base=0.75,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _latest_throw_pose_time(
        self, person_id: str, timestamp_sec: float, window_sec: float
    ) -> Optional[float]:
        """Most recent throwing-pose timestamp within ``window_sec`` of now."""

        times = self._person_throw_pose_times.get(person_id)
        if not times:
            return None
        best: Optional[float] = None
        for ts in reversed(times):
            dt = timestamp_sec - ts
            if dt < 0.0:
                continue
            if dt > window_sec:
                break
            best = ts
            break
        return best

    def _wrist_near_time(
        self, person_id: str, timestamp_sec: float
    ) -> Optional[tuple[float, float]]:
        """Active wrist position of the person closest to ``timestamp_sec``."""

        samples = self._person_samples.get(person_id)
        if not samples:
            return None
        best: Optional[_PersonSample] = None
        best_dt = float("inf")
        for sample in samples:
            dt = abs(sample.timestamp_sec - timestamp_sec)
            if dt < best_dt and sample.wrist_xy is not None:
                best = sample
                best_dt = dt
        return best.wrist_xy if best is not None else None

    def _waste_person_distance_trace(
        self, person_id: str, track: _WasteTrack
    ) -> list[float]:
        """Distance between waste center and person center over time."""

        person_samples = self._person_samples.get(person_id)
        if not person_samples:
            return []
        trace: list[float] = []
        for sample in track.samples:
            center = self._person_center_at(person_samples, sample.timestamp_sec)
            if center is None:
                continue
            trace.append(math.dist(sample.center_xy, center))
        return trace

    @staticmethod
    def _person_center_at(
        person_samples: Sequence[_PersonSample], timestamp_sec: float
    ) -> Optional[tuple[float, float]]:
        best: Optional[_PersonSample] = None
        best_dt = float("inf")
        for sample in person_samples:
            dt = abs(sample.timestamp_sec - timestamp_sec)
            if dt < best_dt:
                best = sample
                best_dt = dt
        return best.center_xy if best is not None else None

    def _separation_increasing(self, trace: Sequence[float]) -> bool:
        """True when the waste-person distance grows over consecutive frames."""

        need = max(2, int(self.config.min_separation_increasing_frames))
        if len(trace) < 3:
            return False
        recent = list(trace[-4:])
        increases = 0
        for i in range(len(recent) - 1, 0, -1):
            if recent[i] > recent[i -1]:
                increases += 1
            else:
                break
        if increases >= need:
            return True
        # Also accept a strictly increasing triple anywhere in the recent trace.
        for i in range(len(recent) - 3, -1, -1):
            if recent[i + 2] > recent[i + 1] > recent[i]:
                return True
        return False

    @staticmethod
    def _is_moving_downward(track: _WasteTrack) -> bool:
        samples = list(track.samples)
        if len(samples) < 2:
            return False
        overall_dy = samples[-1].center_xy[1] - samples[0].center_xy[1]
        if overall_dy > 0:
            return True
        consecutive = 0
        for i in range(len(samples) - 1, 0, -1):
            if samples[i].center_xy[1] > samples[i - 1].center_xy[1]:
                consecutive += 1
                if consecutive >= 1:
                    return True
            else:
                break
        return False

    @staticmethod
    def _is_moving_towards_roi(track: _WasteTrack) -> bool:
        samples = list(track.samples)
        if not samples:
            return False
        if samples[-1].in_roi:
            return True
        if len(samples) >= 2:
            if samples[-1].dist_to_roi < samples[0].dist_to_roi:
                return True
            for i in range(len(samples) - 1, 0, -1):
                if samples[i].dist_to_roi < samples[i - 1].dist_to_roi:
                    return True
        return False

    def _is_new_in_roi(
        self, track: _WasteTrack, timestamp_sec: float, pose_time: float
    ) -> bool:
        """A waste is 'new in ROI' when it only just arrived there.

        Requirements:
        * It was not present in the ROI during the window
          ``[timestamp_sec - path_b_roi_history_sec, first_seen_ts)``.
        * Its first appearance in the ROI (or its first sighting) happened at
          most ``path_b_pose_window_sec`` after the pose trigger.
        * It has not been sitting in the ROI for more than 2.0 s.
        """

        cfg = self.config
        history_window = cfg.path_b_roi_history_sec

        arrival_ts = track.first_seen_in_roi_ts
        if arrival_ts is None:
            arrival_ts = track.first_seen_ts

        # Reject waste that was already present in the ROI well before the pose/drop.
        if track.roi_presence_history:
            earliest_roi_ts = track.roi_presence_history[0]
            # Pre-existing waste seen in ROI before the pose trigger (outside a tiny sync tolerance)
            if earliest_roi_ts < pose_time - 0.15:
                return False
            # Static waste sitting in ROI longer than history_window
            if (timestamp_sec - earliest_roi_ts) > history_window:
                return False

        # Arrival must be within path_b_pose_window_sec of the pose trigger.
        if arrival_ts - pose_time > cfg.path_b_pose_window_sec:
            return False
        if pose_time - arrival_ts > 0.15:
            return False

        # Must be a newly appeared waste object (not pre-existing static waste).
        if timestamp_sec - arrival_ts > history_window:
            return False

        return True

    # ------------------------------------------------------------------
    # Vehicle binding
    # ------------------------------------------------------------------

    def _bind_vehicle(
        self, person_bbox: tuple[float, float, float, float]
    ) -> tuple[Optional[str], Optional[str], Optional[tuple[float, float, float, float]]]:
        """Bind the offender person to a vehicle.

        A vehicle matches when the person overlaps the *expanded* vehicle bbox
        (highest IoU > 0) **or** when the centroids are closer than
        ``0.8 * max(person_h, vehicle_h)``. Vehicles in the background are
        therefore never bound.
        """

        px1, py1, px2, py2 = person_bbox
        person_h = max(1.0, py2 - py1)
        person_cx = (px1 + px2) / 2.0
        person_cy = (py1 + py2) / 2.0

        # Candidate vehicles: current frame first, then recent frames (newest first).
        candidates: list[tuple[int, TrackedVehicle]] = []
        for f_idx, _ts, frame_vehicles in reversed(self._vehicle_frames):
            for vehicle in frame_vehicles:
                candidates.append((f_idx, vehicle))

        best_iou = 0.0
        best_iou_vehicle: Optional[TrackedVehicle] = None
        best_dist = float("inf")
        best_dist_vehicle: Optional[TrackedVehicle] = None

        for _f_idx, vehicle in candidates:
            vx1, vy1, vx2, vy2 = (float(v) for v in vehicle.bbox)
            vehicle_h = max(1.0, vy2 - vy1)
            vehicle_w = max(1.0, vx2 - vx1)

            ex1 = vx1 - self.config.vehicle_expand_x_ratio * vehicle_w
            ex2 = vx2 + self.config.vehicle_expand_x_ratio * vehicle_w
            ey1 = vy1 - self.config.vehicle_expand_down_ratio * vehicle_h
            ey2 = vy2 + self.config.vehicle_expand_down_ratio * vehicle_h

            iou = _iou((px1, py1, px2, py2), (ex1, ey1, ex2, ey2))
            if iou > best_iou:
                best_iou = iou
                best_iou_vehicle = vehicle

            vcx = (vx1 + vx2) / 2.0
            vcy = (vy1 + vy2) / 2.0
            dist = math.hypot(person_cx - vcx, person_cy - vcy)
            if dist < best_dist:
                best_dist = dist
                best_dist_vehicle = vehicle

        chosen: Optional[TrackedVehicle] = None
        if best_iou_vehicle is not None and best_iou > 0.0:
            chosen = best_iou_vehicle
        elif best_dist_vehicle is not None:
            vx1, vy1, vx2, vy2 = (float(v) for v in best_dist_vehicle.bbox)
            vehicle_h = max(1.0, vy2 - vy1)
            threshold = self.config.vehicle_centroid_dist_mult * max(person_h, vehicle_h)
            if best_dist <= threshold:
                chosen = best_dist_vehicle

        if chosen is None:
            return None, None, None

        vehicle_class = getattr(chosen, "class_name", None)
        if vehicle_class is None:
            class_id = getattr(chosen, "class_id", None)
            vehicle_class = str(class_id) if class_id is not None else None
        vehicle_bbox = tuple(float(v) for v in chosen.bbox)
        return str(chosen.vehicle_id), vehicle_class, vehicle_bbox  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Event construction
    # ------------------------------------------------------------------

    def _build_event(
        self,
        frame_idx: int,
        timestamp_sec: float,
        person: TrackedPerson,
        waste: TrackedWaste,
        track: _WasteTrack,
        trigger_path: str,
        pose_time: float,
        frame_size: tuple[int, int],
        confidence_base: float,
    ) -> Optional[ThrowingEvent]:
        vehicle_id, vehicle_class, vehicle_bbox = self._bind_vehicle(
            tuple(float(v) for v in person.bbox)
        )

        # Cooldown on (person_id, offender_vehicle_id).
        key = (person.person_id, vehicle_id)
        last = self._last_event_time.get(key)
        if last is not None and (timestamp_sec - last) < self.config.event_cooldown_sec:
            return None

        # Cooldown on the same waste_id.
        last_waste = self._last_event_waste_time.get(waste.waste_id)
        if last_waste is not None and (timestamp_sec - last_waste) < self.config.event_cooldown_sec:
            return None

        state = self._last_kinematics.get(person.person_id)
        pose_score = float(getattr(state, "pose_score", 0.0)) if state is not None else 0.0
        waste_conf = float(getattr(waste, "conf", 0.0))
        confidence = max(0.01, min(1.0, confidence_base * 0.6 + pose_score * 0.2 + waste_conf * 0.2))

        polygon = [
            (float(x), float(y)) for x, y in self.roi.get_polygon_points(*frame_size)
        ]

        event = ThrowingEvent(
            event_id=f"evt_{frame_idx}_{person.person_id}",
            camera_id=str(self.config.camera_id),
            timestamp_sec=float(timestamp_sec),
            trigger_frame_idx=int(frame_idx),
            trigger_path=trigger_path,
            confidence=confidence,
            offender_person_id=person.person_id,
            offender_vehicle_id=vehicle_id,
            vehicle_class=vehicle_class,
            waste_id=waste.waste_id,
            waste_class=str(getattr(waste, "class_name", "") or ""),
            roi_polygon=polygon,
            person_bbox=tuple(float(v) for v in person.bbox),
            waste_bbox=tuple(float(v) for v in waste.bbox),
            vehicle_bbox=vehicle_bbox,
            pose_score=pose_score,
        )

        self._last_event_time[key] = float(timestamp_sec)
        self._last_event_waste_time[waste.waste_id] = float(timestamp_sec)
        track.last_fired_frame_idx = frame_idx
        return event


def _iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Intersection-over-union of two xyxy boxes."""

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union
