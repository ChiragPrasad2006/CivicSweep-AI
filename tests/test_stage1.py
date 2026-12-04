"""Stage 1 illegal dumping detection unit and integration tests.

Covers:
1. ROI spatial reasoning (NoDumpingROI)
2. Pose kinematics analysis (PoseKinematicsAnalyzer)
3. Offender-vehicle spatial binding (ThrowingDetector)
4. Throwing event state machine (ThrowingDetector)
5. Ring buffer and Phase 3 handoff package export (RingBufferManager)
6. GPU multi-model VRAM / FPS smoke test (Stage1Pipeline)
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Optional

import cv2
import numpy as np
import pytest
import torch

from vision.stage1.config import Stage1Config
from vision.stage1.kinematics import PoseKinematicsAnalyzer
from vision.stage1.pipeline import Stage1Pipeline
from vision.stage1.ring_buffer import RingBufferManager
from vision.stage1.roi import NoDumpingROI
from vision.stage1.schemas import (
    KinematicsState,
    ThrowingEvent,
    TrackedPerson,
    TrackedVehicle,
    TrackedWaste,
)
from vision.stage1.throwing_detector import (
    TRIGGER_PATH_A,
    TRIGGER_PATH_B,
    ThrowingDetector,
)


def create_kpts(
    lw: Optional[tuple[float, float]] = None,
    rw: Optional[tuple[float, float]] = None,
    le: Optional[tuple[float, float]] = (280.0, 220.0),
    re: Optional[tuple[float, float]] = (360.0, 220.0),
    ls: Optional[tuple[float, float]] = (300.0, 200.0),
    rs: Optional[tuple[float, float]] = (340.0, 200.0),
    lh: Optional[tuple[float, float]] = (300.0, 350.0),
    rh: Optional[tuple[float, float]] = (340.0, 350.0),
    conf: float = 0.9,
) -> np.ndarray:
    """Helper to generate COCO-17 keypoints array (17, 3)."""
    kpts = np.zeros((17, 3), dtype=np.float32)
    mapping = {
        5: ls,   # left_shoulder
        6: rs,   # right_shoulder
        7: le,   # left_elbow
        8: re,   # right_elbow
        9: lw,   # left_wrist
        10: rw,  # right_wrist
        11: lh,  # left_hip
        12: rh,  # right_hip
    }
    for idx, pt in mapping.items():
        if pt is not None:
            kpts[idx] = [pt[0], pt[1], conf]
    return kpts


# =====================================================================
# 1. ROI Tests (NoDumpingROI)
# =====================================================================

class TestNoDumpingROI:
    """Test NoDumpingROI resolution scaling, point containment, and box intersection."""

    def test_normalized_polygon_scaling(self) -> None:
        poly = [(0.1, 0.2), (0.9, 0.2), (0.9, 0.8), (0.1, 0.8)]
        roi = NoDumpingROI(normalized_polygon=poly, margin_px=15.0)

        # Query before setting frame size must raise ValueError
        with pytest.raises(ValueError):
            roi.is_in_roi((100.0, 100.0))
        with pytest.raises(ValueError):
            roi.box_intersects_roi((10.0, 10.0, 50.0, 50.0))

        # Scale to frame resolution via get_pixel_polygon
        pixel_poly = roi.get_pixel_polygon(frame_width=1000, frame_height=1000)
        assert pixel_poly.shape == (4, 2)
        expected = np.array([[100, 200], [900, 200], [900, 800], [100, 800]], dtype=np.int32)
        np.testing.assert_array_equal(pixel_poly, expected)

        # Verify set_frame_size sets internal frame dimensions
        roi.set_frame_size(width=1000, height=1000)
        cached_poly = roi.get_pixel_polygon()
        np.testing.assert_array_equal(cached_poly, expected)

    def test_point_in_roi(self) -> None:
        poly = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
        roi = NoDumpingROI(normalized_polygon=poly, frame_size=(1000, 1000))

        # Inside center
        assert roi.is_in_roi((500.0, 500.0)) is True

        # On boundary
        assert roi.is_in_roi((200.0, 200.0)) is True

        # Outside
        assert roi.is_in_roi((100.0, 100.0)) is False
        assert roi.is_in_roi((900.0, 500.0)) is False

    def test_box_intersects_roi_with_margin_px(self) -> None:
        poly = [(0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7)]
        roi = NoDumpingROI(normalized_polygon=poly, margin_px=20.0, frame_size=(1000, 1000))
        # Pixel ROI is [300, 300] to [700, 700]

        # Box entirely inside
        assert roi.box_intersects_roi((400.0, 400.0, 600.0, 600.0)) is True

        # Box 10px outside right boundary (x1=710, y1=400, x2=750, y2=500)
        # Without margin (margin_px=0), no intersection
        assert roi.box_intersects_roi((710.0, 400.0, 750.0, 500.0), margin_px=0.0) is False
        # With default margin_px=20, box is within margin distance -> intersects!
        assert roi.box_intersects_roi((710.0, 400.0, 750.0, 500.0)) is True

        # Box far away even with margin
        assert roi.box_intersects_roi((800.0, 800.0, 900.0, 900.0), margin_px=20.0) is False

    def test_from_json_loading(self, tmp_path: Path) -> None:
        roi_data = {
            "roi_polygon": [[0.1, 0.5], [0.9, 0.5], [0.9, 0.95], [0.1, 0.95]],
            "margin_px": 25.0,
        }
        json_file = tmp_path / "roi_config.json"
        with open(json_file, "w", encoding="utf-8") as fh:
            json.dump(roi_data, fh)

        roi = NoDumpingROI.from_json(json_file, frame_size=(1920, 1080))
        assert roi.margin_px == 25.0
        assert len(roi.normalized_polygon) == 4
        assert roi.normalized_polygon[0] == (0.1, 0.5)
        assert roi.is_in_roi((960.0, 800.0)) is True
        assert roi.is_in_roi((100.0, 100.0)) is False

        # Non-existent file
        with pytest.raises(FileNotFoundError):
            NoDumpingROI.from_json(tmp_path / "non_existent.json")

    def test_from_json_bom_and_polygon_alias(self, tmp_path: Path) -> None:
        bom_file = tmp_path / "bom_polygon.json"
        payload = {"polygon": [[0.2, 0.4], [0.8, 0.4], [0.8, 0.9], [0.2, 0.9]]}
        bom_file.write_text(json.dumps(payload), encoding="utf-8-sig")

        roi = NoDumpingROI.from_json(bom_file, frame_size=(1000, 1000))
        assert len(roi.normalized_polygon) == 4
        assert roi.is_in_roi((500.0, 700.0)) is True


# =====================================================================
# 2. Kinematics Tests (PoseKinematicsAnalyzer)
# =====================================================================

class TestPoseKinematicsAnalyzer:
    """Test throwing pose kinematics detection and scooter-riding rejection."""

    def test_throwing_pose_extended_arm_with_visible_hips(self) -> None:
        analyzer = PoseKinematicsAnalyzer(Stage1Config())
        person_id = "P_thrower"
        bbox = (280.0, 150.0, 360.0, 400.0)

        # Frame 1: Arm near body at t=0.0
        kpts1 = create_kpts(
            rw=(340.0, 220.0),  # near shoulder
            re=(340.0, 210.0),
            ls=(300.0, 200.0),
            rs=(340.0, 200.0),
            lh=(300.0, 350.0),
            rh=(340.0, 350.0),
        )
        p1 = TrackedPerson(person_id=person_id, bbox=bbox, conf=0.9, keypoints=kpts1)
        state1 = analyzer.update(p1, frame_idx=0, timestamp_sec=0.0)
        assert state1.is_throwing_pose is False

        # Frame 2: Arm extended out laterally and fast wrist velocity at t=0.05
        # Torso len is 150px. Right shoulder at (340, 200), elbow at (420, 200), wrist at (550, 200)
        # Extension = 210 / 150 = 1.4 >= 1.05
        # Wrist velocity step distance = 210px >= 5.0
        kpts2 = create_kpts(
            rw=(550.0, 200.0),
            re=(420.0, 200.0),
            ls=(300.0, 200.0),
            rs=(340.0, 200.0),
            lh=(300.0, 350.0),
            rh=(340.0, 350.0),
        )
        p2 = TrackedPerson(person_id=person_id, bbox=bbox, conf=0.9, keypoints=kpts2)
        state2 = analyzer.update(p2, frame_idx=1, timestamp_sec=0.05)

        assert state2.is_throwing_pose is True
        assert state2.extension_ratio >= 1.05
        assert state2.wrist_velocity >= 5.0
        assert state2.active_wrist_xy is not None

    def test_throwing_pose_extended_arm_with_occluded_hips_fallback(self) -> None:
        analyzer = PoseKinematicsAnalyzer(Stage1Config())
        person_id = "P_occluded_hips"
        # bbox height is 400px. Fallback torso length = 0.45 * 400 = 180.0px
        bbox = (280.0, 100.0, 360.0, 500.0)

        # Frame 1: Hips occluded (conf=0.0 / not set)
        kpts1 = create_kpts(
            rw=(340.0, 200.0),
            re=(340.0, 200.0),
            ls=(300.0, 200.0),
            rs=(340.0, 200.0),
            lh=None,
            rh=None,
        )
        p1 = TrackedPerson(person_id=person_id, bbox=bbox, conf=0.9, keypoints=kpts1)
        analyzer.update(p1, frame_idx=0, timestamp_sec=0.0)

        # Frame 2: Wrist extended to (550, 200) -> distance to shoulder (340, 200) = 210px
        # Fallback torso length = 0.45 * 400.0 = 180.0px
        # Arm extension ratio = 210.0 / 180.0 = 1.167 >= 1.05 (threshold)
        # Elbow at (420, 200) -> straight arm (180 deg)
        # Wrist step distance = 210px >= 5.0
        kpts2 = create_kpts(
            rw=(550.0, 200.0),
            re=(420.0, 200.0),
            ls=(300.0, 200.0),
            rs=(340.0, 200.0),
            lh=None,
            rh=None,
        )
        p2 = TrackedPerson(person_id=person_id, bbox=bbox, conf=0.9, keypoints=kpts2)
        state2 = analyzer.update(p2, frame_idx=1, timestamp_sec=0.05)

        assert state2.is_throwing_pose is True
        assert state2.extension_ratio >= 1.05
        assert state2.wrist_velocity >= 5.0
        assert state2.active_wrist_xy is not None

    def test_scooter_riding_posture_stays_silent(self) -> None:
        analyzer = PoseKinematicsAnalyzer(Stage1Config())
        person_id = "P_commuter"
        bbox = (280.0, 150.0, 360.0, 400.0)

        # Commuter has hands tucked near handlebars (low extension, low velocity)
        for frame_idx, t in enumerate([0.0, 0.05, 0.10, 0.15]):
            # Wrists stay steady near handlebar level (320, 240)
            kpts = create_kpts(
                lw=(310.0, 240.0 + frame_idx * 0.5),
                rw=(330.0, 240.0 + frame_idx * 0.5),
                le=(300.0, 230.0),
                re=(340.0, 230.0),
                ls=(300.0, 200.0),
                rs=(340.0, 200.0),
                lh=(300.0, 350.0),
                rh=(340.0, 350.0),
            )
            p = TrackedPerson(person_id=person_id, bbox=bbox, conf=0.9, keypoints=kpts)
            state = analyzer.update(p, frame_idx=frame_idx, timestamp_sec=t)
            assert state.is_throwing_pose is False


# =====================================================================
# 3. Offender-Vehicle Binding Tests (ThrowingDetector)
# =====================================================================

class TestOffenderVehicleBinding:
    """Test associating the offender person with nearby/ridden vehicle."""

    def test_binds_nearby_overlapping_vehicle_and_ignores_background(self) -> None:
        roi = NoDumpingROI([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], frame_size=(1920, 1080))
        detector = ThrowingDetector(roi=roi, config=Stage1Config())

        # Person riding scooter
        person = TrackedPerson(person_id="P_rider", bbox=(200.0, 200.0, 280.0, 400.0), conf=0.9)
        # Scooter 1: overlapping with rider
        scooter_near = TrackedVehicle(
            vehicle_id="V_scooter_near",
            class_id=3,
            class_name="motorcycle",
            bbox=(190.0, 300.0, 300.0, 450.0),
            conf=0.88,
        )
        # Scooter 2: background vehicle down the road
        scooter_bg = TrackedVehicle(
            vehicle_id="V_scooter_far",
            class_id=3,
            class_name="motorcycle",
            bbox=(1200.0, 100.0, 1300.0, 200.0),
            conf=0.85,
        )

        detector.update(
            frame_idx=0,
            timestamp_sec=0.0,
            persons=[person],
            vehicles=[scooter_near, scooter_bg],
            wastes=[],
            frame_size=(1920, 1080),
        )

        vehicle_id, vehicle_class, vehicle_bbox = detector._bind_vehicle(person.bbox)
        assert vehicle_id == "V_scooter_near"
        assert vehicle_class == "motorcycle"
        assert vehicle_bbox is not None

    def test_pedestrian_dumping_sets_vehicle_none(self) -> None:
        roi = NoDumpingROI([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], frame_size=(1920, 1080))
        detector = ThrowingDetector(roi=roi, config=Stage1Config())

        # Pedestrian walking
        pedestrian = TrackedPerson(person_id="P_pedestrian", bbox=(200.0, 200.0, 280.0, 400.0), conf=0.9)
        # Far vehicle (not overlapping and centroid distance >> threshold)
        car_far = TrackedVehicle(
            vehicle_id="V_far_car",
            class_id=2,
            class_name="car",
            bbox=(1400.0, 500.0, 1600.0, 650.0),
            conf=0.92,
        )

        detector.update(
            frame_idx=0,
            timestamp_sec=0.0,
            persons=[pedestrian],
            vehicles=[car_far],
            wastes=[],
            frame_size=(1920, 1080),
        )

        vehicle_id, vehicle_class, vehicle_bbox = detector._bind_vehicle(pedestrian.bbox)
        assert vehicle_id is None
        assert vehicle_class is None
        assert vehicle_bbox is None


# =====================================================================
# 4. Throwing State Machine Tests (ThrowingDetector)
# =====================================================================

class TestThrowingStateMachine:
    """Test Path A (Active Toss) and Path B (ROI Drop Fallback) state machine."""

    def test_active_toss_trigger_path_a(self) -> None:
        # ROI in lower area
        roi = NoDumpingROI([(0.4, 0.4), (0.9, 0.4), (0.9, 0.9), (0.4, 0.9)], frame_size=(1000, 1000))
        detector = ThrowingDetector(roi=roi, config=Stage1Config())

        person_id = "P_tosser"
        waste_id = "W_bottle"
        person_bbox = (200.0, 200.0, 280.0, 400.0)  # center (240, 300), h=200

        # Frame 0 at t=0.0: Person with arm near shoulder, waste close to person
        kpts0 = create_kpts(rw=(270.0, 220.0), re=(260.0, 210.0), ls=(220.0, 200.0), rs=(260.0, 200.0))
        p0 = TrackedPerson(person_id=person_id, bbox=person_bbox, conf=0.9, keypoints=kpts0)
        w0 = TrackedWaste(waste_id=waste_id, class_id=2, class_name="bottle", bbox=(240.0, 310.0, 260.0, 330.0), conf=0.85)
        events0 = detector.update(0, 0.0, [p0], [], [w0], frame_size=(1000, 1000))
        assert len(events0) == 0

        # Frame 1 at t=0.1: Person throws (arm extended laterally with fast velocity), waste starts moving down
        kpts1 = create_kpts(rw=(480.0, 200.0), re=(370.0, 200.0), ls=(220.0, 200.0), rs=(260.0, 200.0))
        p1 = TrackedPerson(person_id=person_id, bbox=person_bbox, conf=0.9, keypoints=kpts1)
        w1 = TrackedWaste(waste_id=waste_id, class_id=2, class_name="bottle", bbox=(250.0, 370.0, 270.0, 390.0), conf=0.85)
        events1 = detector.update(1, 0.1, [p1], [], [w1], frame_size=(1000, 1000))
        assert len(events1) == 0

        # Frame 2 at t=0.2: Waste continues separating downward (>=2 consecutive increases in trace)
        p2 = TrackedPerson(person_id=person_id, bbox=person_bbox, conf=0.9, keypoints=kpts1)
        w2 = TrackedWaste(waste_id=waste_id, class_id=2, class_name="bottle", bbox=(260.0, 440.0, 280.0, 460.0), conf=0.85)
        events2 = detector.update(2, 0.2, [p2], [], [w2], frame_size=(1000, 1000))

        assert len(events2) == 1
        evt = events2[0]
        assert evt.trigger_path == TRIGGER_PATH_A
        assert evt.trigger_path == "active_toss"
        assert evt.offender_person_id == person_id
        assert evt.waste_class == "bottle"

    def test_roi_drop_fallback_trigger_path_b(self) -> None:
        # ROI covering [500, 500] to [900, 900]
        roi = NoDumpingROI([(0.5, 0.5), (0.9, 0.5), (0.9, 0.9), (0.5, 0.9)], frame_size=(1000, 1000))
        detector = ThrowingDetector(roi=roi, config=Stage1Config())

        person_id = "P_dropper"
        waste_id = "W_bag"
        # Person intersects / passes near ROI edge
        person_bbox = (460.0, 520.0, 540.0, 700.0)

        # Frame 0 at t=0.9: Arm tucked
        kpts0 = create_kpts(
            rw=(520.0, 540.0),
            ls=(480.0, 540.0),
            rs=(520.0, 540.0),
            lh=(480.0, 660.0),
            rh=(520.0, 660.0),
        )
        p0 = TrackedPerson(person_id=person_id, bbox=person_bbox, conf=0.9, keypoints=kpts0)
        detector.update(0, 0.9, [p0], [], [], frame_size=(1000, 1000))

        # Frame 1 at t=1.0: Person triggers throwing pose near ROI
        kpts1 = create_kpts(
            rw=(720.0, 540.0),
            re=(620.0, 540.0),
            ls=(480.0, 540.0),
            rs=(520.0, 540.0),
            lh=(480.0, 660.0),
            rh=(520.0, 660.0),
        )
        p1 = TrackedPerson(person_id=person_id, bbox=person_bbox, conf=0.9, keypoints=kpts1)
        detector.update(1, 1.0, [p1], [], [], frame_size=(1000, 1000))

        # Frame 2 at t=1.1: Waste appears inside the ROI within 1.5s window
        # Waste center at (600, 600) (inside ROI polygon)
        waste = TrackedWaste(waste_id=waste_id, class_id=0, class_name="garbage_bag", bbox=(580.0, 580.0, 620.0, 620.0), conf=0.88)
        events = detector.update(2, 1.1, [p1], [], [waste], frame_size=(1000, 1000))

        assert len(events) == 1
        evt = events[0]
        assert evt.trigger_path == TRIGGER_PATH_B
        assert evt.trigger_path == "roi_drop_fallback"
        assert evt.offender_person_id == person_id
        assert evt.waste_class == "garbage_bag"

    def test_silent_on_passerby_carrying_nothing(self) -> None:
        roi = NoDumpingROI([(0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7)], frame_size=(1000, 1000))
        detector = ThrowingDetector(roi=roi, config=Stage1Config())
        person = TrackedPerson(person_id="P_clean", bbox=(200.0, 200.0, 280.0, 400.0), conf=0.9)

        for frame_idx, t in enumerate([0.0, 0.1, 0.2, 0.3]):
            events = detector.update(frame_idx, t, [person], [], [], frame_size=(1000, 1000))
            assert len(events) == 0

    def test_silent_on_static_preexisting_waste_in_roi(self) -> None:
        # ROI covering [500, 500] to [900, 900]
        roi = NoDumpingROI([(0.5, 0.5), (0.9, 0.5), (0.9, 0.9), (0.5, 0.9)], frame_size=(1000, 1000))
        detector = ThrowingDetector(roi=roi, config=Stage1Config())

        waste = TrackedWaste(waste_id="W_static", class_id=0, class_name="garbage_bag", bbox=(600.0, 600.0, 640.0, 640.0), conf=0.9)

        # Static waste sits in ROI for > 2.0s
        detector.update(0, 0.0, [], [], [waste], frame_size=(1000, 1000))
        detector.update(10, 1.0, [], [], [waste], frame_size=(1000, 1000))
        detector.update(20, 2.2, [], [], [waste], frame_size=(1000, 1000))

        # Now at t=2.5 (>2.0s history), a commuter passes near ROI with a throwing pose
        commuter_bbox = (480.0, 520.0, 560.0, 700.0)
        # Frame 24: tucked
        kpts0 = create_kpts(rw=(540.0, 540.0), ls=(500.0, 530.0), rs=(540.0, 530.0))
        c0 = TrackedPerson(person_id="P_commuter", bbox=commuter_bbox, conf=0.9, keypoints=kpts0)
        detector.update(24, 2.4, [c0], [], [waste], frame_size=(1000, 1000))
        # Frame 25: pose trigger
        kpts1 = create_kpts(rw=(750.0, 530.0), re=(640.0, 530.0), ls=(500.0, 530.0), rs=(540.0, 530.0))
        c1 = TrackedPerson(person_id="P_commuter", bbox=commuter_bbox, conf=0.9, keypoints=kpts1)
        events = detector.update(25, 2.5, [c1], [], [waste], frame_size=(1000, 1000))

        assert len(events) == 0, "Pre-existing static waste in ROI must NOT trigger drop event!"

    def test_enforces_event_cooldown(self) -> None:
        roi = NoDumpingROI([(0.4, 0.4), (0.9, 0.4), (0.9, 0.9), (0.4, 0.9)], frame_size=(1000, 1000))
        cfg = Stage1Config(event_cooldown_sec=8.0)
        detector = ThrowingDetector(roi=roi, config=cfg)

        person_id = "P_repeat"
        p_bbox = (200.0, 200.0, 280.0, 400.0)

        # First throw at t=1.0 - 1.2
        kpts_tuck = create_kpts(rw=(270.0, 220.0), re=(260.0, 210.0), ls=(220.0, 200.0), rs=(260.0, 200.0))
        kpts_throw = create_kpts(rw=(480.0, 200.0), re=(370.0, 200.0), ls=(220.0, 200.0), rs=(260.0, 200.0))

        p0 = TrackedPerson(person_id=person_id, bbox=p_bbox, conf=0.9, keypoints=kpts_tuck)
        w1_0 = TrackedWaste(waste_id="W_1", class_id=1, class_name="litter", bbox=(240.0, 310.0, 260.0, 330.0), conf=0.85)
        detector.update(0, 1.0, [p0], [], [w1_0], frame_size=(1000, 1000))

        p1 = TrackedPerson(person_id=person_id, bbox=p_bbox, conf=0.9, keypoints=kpts_throw)
        w1_1 = TrackedWaste(waste_id="W_1", class_id=1, class_name="litter", bbox=(250.0, 370.0, 270.0, 390.0), conf=0.85)
        detector.update(1, 1.1, [p1], [], [w1_1], frame_size=(1000, 1000))

        w1_2 = TrackedWaste(waste_id="W_1", class_id=1, class_name="litter", bbox=(260.0, 440.0, 280.0, 460.0), conf=0.85)
        events1 = detector.update(2, 1.2, [p1], [], [w1_2], frame_size=(1000, 1000))
        assert len(events1) == 1, "First throw must fire!"

        # Second throw at t=4.0 - 4.2 (< 8.0s cooldown from t=1.2)
        p2_0 = TrackedPerson(person_id=person_id, bbox=p_bbox, conf=0.9, keypoints=kpts_tuck)
        w2_0 = TrackedWaste(waste_id="W_2", class_id=1, class_name="litter", bbox=(240.0, 310.0, 260.0, 330.0), conf=0.85)
        detector.update(30, 4.0, [p2_0], [], [w2_0], frame_size=(1000, 1000))

        p2_1 = TrackedPerson(person_id=person_id, bbox=p_bbox, conf=0.9, keypoints=kpts_throw)
        w2_1 = TrackedWaste(waste_id="W_2", class_id=1, class_name="litter", bbox=(250.0, 370.0, 270.0, 390.0), conf=0.85)
        detector.update(31, 4.1, [p2_1], [], [w2_1], frame_size=(1000, 1000))

        w2_2 = TrackedWaste(waste_id="W_2", class_id=1, class_name="litter", bbox=(260.0, 440.0, 280.0, 460.0), conf=0.85)
        events2 = detector.update(32, 4.2, [p2_1], [], [w2_2], frame_size=(1000, 1000))
        assert len(events2) == 0, "Second throw within 8.0s cooldown must be suppressed!"

        # Third throw at t=9.5 - 9.7 (> 8.0s cooldown from t=1.2)
        p3_0 = TrackedPerson(person_id=person_id, bbox=p_bbox, conf=0.9, keypoints=kpts_tuck)
        w3_0 = TrackedWaste(waste_id="W_3", class_id=1, class_name="litter", bbox=(240.0, 310.0, 260.0, 330.0), conf=0.85)
        detector.update(90, 9.5, [p3_0], [], [w3_0], frame_size=(1000, 1000))

        p3_1 = TrackedPerson(person_id=person_id, bbox=p_bbox, conf=0.9, keypoints=kpts_throw)
        w3_1 = TrackedWaste(waste_id="W_3", class_id=1, class_name="litter", bbox=(250.0, 370.0, 270.0, 390.0), conf=0.85)
        detector.update(91, 9.6, [p3_1], [], [w3_1], frame_size=(1000, 1000))

        w3_2 = TrackedWaste(waste_id="W_3", class_id=1, class_name="litter", bbox=(260.0, 440.0, 280.0, 460.0), conf=0.85)
        events3 = detector.update(92, 9.7, [p3_1], [], [w3_2], frame_size=(1000, 1000))
        assert len(events3) == 1, "Throw after 8.0s cooldown must fire!"


# =====================================================================
# 5. Ring Buffer & Phase 3 Handoff Package Export Tests
# =====================================================================

class TestRingBufferAndHandoffExport:
    """Test rolling frame buffer cap and complete handoff package export."""

    def test_ring_buffer_caps_deque_at_duration(self) -> None:
        fps = 30.0
        duration_sec = 3.0
        expected_cap = int(fps * duration_sec)  # 90
        buffer = RingBufferManager(fps=fps, duration_sec=duration_sec)

        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        # Push 120 frames
        for i in range(120):
            buffer.push(i, float(i) / fps, dummy_frame, [])

        assert len(buffer.frames) == expected_cap
        # Oldest frame should be 30, newest 119
        assert buffer.frames[0][0] == 30
        assert buffer.frames[-1][0] == 119

    def test_export_event_vehicle_offender_complete_package(self, tmp_path: Path) -> None:
        fps = 30.0
        buffer = RingBufferManager(fps=fps, duration_sec=3.0, output_dir=tmp_path)

        # Push 30 frames with a vehicle
        vehicle_id = "V_scooter_42"
        v_bbox = (10.0, 10.0, 50.0, 50.0)
        vehicle = TrackedVehicle(vehicle_id=vehicle_id, class_id=3, class_name="motorcycle", bbox=v_bbox, conf=0.9)

        for i in range(30):
            img = np.full((120, 120, 3), fill_value=i * 5, dtype=np.uint8)
            buffer.push(i, float(i) / fps, img, [vehicle])

        event = ThrowingEvent(
            event_id="evt_test_001",
            camera_id="cam_main",
            timestamp_sec=1.0,
            trigger_frame_idx=29,
            trigger_path="active_toss",
            confidence=0.95,
            offender_person_id="P_1",
            offender_vehicle_id=vehicle_id,
            vehicle_class="motorcycle",
            waste_id="W_001",
            waste_class="bottle",
            roi_polygon=[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)],
            waste_bbox=(30.0, 30.0, 40.0, 40.0),
            person_bbox=(10.0, 10.0, 50.0, 80.0),
            vehicle_bbox=v_bbox,
        )

        event_dir = buffer.export_event(event, output_dir=tmp_path)
        assert event_dir.is_dir()
        assert event_dir.name == "evt_test_001"

        # 1. Verify event.json keys
        event_json_path = event_dir / "event.json"
        assert event_json_path.is_file()
        with open(event_json_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)

        required_keys = [
            "event_id",
            "camera_id",
            "timestamp_sec",
            "trigger_frame_idx",
            "trigger_path",
            "confidence",
            "offender_person_id",
            "offender_vehicle_id",
            "vehicle_class",
            "waste_class",
            "roi_polygon",
            "keyframes",
            "offender_vehicle_crops",
            "clip_buffer",
        ]
        for k in required_keys:
            assert k in meta, f"Missing required key in event.json: {k}"

        # 2. Keyframes directory and files
        keyframes_dir = event_dir / "keyframes"
        assert keyframes_dir.is_dir()
        for kf_name in ["pre_throw.jpg", "mid_throw.jpg", "post_throw.jpg"]:
            kf_file = keyframes_dir / kf_name
            assert kf_file.is_file()
            assert kf_file.stat().st_size > 0

        # 3. Offender vehicle crops (<= 15 crops)
        crops_dir = event_dir / "offender_vehicle_crops"
        assert crops_dir.is_dir()
        crop_files = list(crops_dir.glob("*.jpg"))
        assert 0 < len(crop_files) <= 15
        assert len(meta["offender_vehicle_crops"]) == len(crop_files)

        # 4. Clip buffer video readable by cv2
        clip_path = event_dir / "clip_buffer.mp4"
        assert clip_path.is_file()
        cap = cv2.VideoCapture(str(clip_path))
        assert cap.isOpened(), "clip_buffer.mp4 should be readable by cv2.VideoCapture"
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert count == 30
        cap.release()

    def test_export_event_pedestrian_empty_crops(self, tmp_path: Path) -> None:
        fps = 30.0
        buffer = RingBufferManager(fps=fps, duration_sec=3.0, output_dir=tmp_path)

        for i in range(10):
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            buffer.push(i, float(i) / fps, img, [])

        event = ThrowingEvent(
            event_id="evt_pedestrian_002",
            camera_id="cam_main",
            timestamp_sec=0.3,
            trigger_frame_idx=9,
            trigger_path="roi_drop_fallback",
            confidence=0.8,
            offender_person_id="P_ped",
            offender_vehicle_id=None,
            vehicle_class=None,
            waste_id="W_002",
            waste_class="garbage_bag",
            roi_polygon=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        )

        event_dir = buffer.export_event(event, output_dir=tmp_path)
        crops_dir = event_dir / "offender_vehicle_crops"
        assert crops_dir.is_dir()
        assert len(list(crops_dir.iterdir())) == 0, "Pedestrian dumping must have empty vehicle crops dir"


# =====================================================================
# 6. GPU Multi-Model VRAM / FPS Smoke Test
# =====================================================================

@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for multi-model smoke test")
def test_gpu_multi_model_vram_and_fps_smoke(tmp_path: Path) -> None:
    """Run 60 frames through all 3 YOLO models on CUDA device 0 with half=True."""
    video_path = tmp_path / "smoke_input_60f.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 640))

    # Generate 60 synthetic frames
    for f_idx in range(60):
        frame = np.full((640, 640, 3), fill_value=(f_idx * 4) % 256, dtype=np.uint8)
        # Draw simulated background shape
        cv2.rectangle(frame, (100, 100), (300, 300), (50, 100, 150), -1)
        writer.write(frame)
    writer.release()

    config = Stage1Config(
        device=0,
        half=True,
        imgsz=640,
        output_events_dir=str(tmp_path / "events"),
    )

    torch.cuda.reset_peak_memory_stats()
    pipeline = Stage1Pipeline(config=config, load_models=True)

    try:
        result = pipeline.run_video(source=str(video_path))

        assert result["frames_processed"] == 60
        assert result["avg_fps"] > 0.0
        assert result["peak_vram_mb"] < 4096.0, f"Peak VRAM exceeded 4096MB: {result['peak_vram_mb']}MB"
    finally:
        if video_path.exists():
            video_path.unlink()
        events_dir = tmp_path / "events"
        if events_dir.exists():
            shutil.rmtree(events_dir, ignore_errors=True)
