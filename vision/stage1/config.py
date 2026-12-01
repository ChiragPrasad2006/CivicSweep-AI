from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union


@dataclass
class Stage1Config:
    pose_model_path: str = "models/baselines/yolo26s-pose.pt"
    vehicle_model_path: str = "models/baselines/yolo26n.pt"
    waste_model_path: str = "models/trained/waste_yolo26s.pt"
    device: Union[int, str] = 0
    half: bool = True
    tracker_config: str = "bytetrack.yaml"
    imgsz: int = 640
    pose_conf: float = 0.35
    vehicle_conf: float = 0.35
    vehicle_classes: tuple[int, ...] = (1, 2, 3, 5, 7)
    waste_conf: float = 0.15
    waste_class_names: dict[int, str] = field(
        default_factory=lambda: {0: "garbage_bag", 1: "waste_pile", 2: "loose_litter"}
    )
    person_id_prefix: str = "person_"
    vehicle_id_prefix: str = "veh_"
    waste_id_prefix: str = "waste_"
    kpt_left_shoulder: int = 5
    kpt_right_shoulder: int = 6
    kpt_left_elbow: int = 7
    kpt_right_elbow: int = 8
    kpt_left_wrist: int = 9
    kpt_right_wrist: int = 10
    kpt_left_hip: int = 11
    kpt_right_hip: int = 12
    kpt_conf_threshold: float = 0.30
    default_roi_polygon: list[tuple[float, float]] = field(
        default_factory=lambda: [
            (0.02, 0.55),
            (0.45, 0.55),
            (0.45, 0.98),
            (0.02, 0.98),
        ]
    )
    roi_margin_px: float = 25.0
    kinematics_window_size: int = 20
    velocity_window_size: int = 5
    torso_fallback_ratio: float = 0.45
    arm_extension_ratio_thresh: float = 1.05
    elbow_angle_thresh_deg: float = 125.0
    wrist_velocity_thresh_px: float = 5.0
    path_a_pose_window_sec: float = 1.0
    path_b_pose_window_sec: float = 1.5
    path_b_roi_history_sec: float = 2.0
    waste_near_person_height_mult: float = 1.5
    min_separation_increasing_frames: int = 2
    vehicle_bind_lookback_frames: int = 10
    vehicle_expand_x_ratio: float = 0.15
    vehicle_expand_down_ratio: float = 0.15
    vehicle_centroid_dist_mult: float = 0.8
    event_cooldown_sec: float = 8.0
    buffer_duration_sec: float = 3.0
    default_fps: float = 30.0
    max_vehicle_crops: int = 15
    vehicle_crop_pad_ratio: float = 0.10
    output_events_dir: str = "outputs/stage1_events"
    camera_id: str = "CAM_01"
