from __future__ import annotations

from collections import deque
import math
from typing import Optional

import numpy as np

from .config import Stage1Config
from .schemas import KinematicsState, TrackedPerson


class PoseKinematicsAnalyzer:
    """
    Analyzes human pose kinematics to detect throwing and dumping gestures.
    Uses COCO 17 keypoints tracking shoulder, elbow, wrist, and hip kinematics.
    """

    def __init__(self, config: Optional[Stage1Config] = None) -> None:
        self.config = config if config is not None else Stage1Config()
        # Sliding window per person: deque of (frame_idx, timestamp_sec, KinematicsState)
        self._history: dict[str, deque[tuple[int, float, KinematicsState]]] = {}
        # Per-person wrist xy history per arm: {'left': deque, 'right': deque}
        self._wrist_history: dict[str, dict[str, deque[tuple[float, float]]]] = {}

    def _record_state(
        self, person_id: str, frame_idx: int, timestamp_sec: float, state: KinematicsState
    ) -> None:
        if person_id not in self._history:
            self._history[person_id] = deque(maxlen=self.config.kinematics_window_size)
        self._history[person_id].append((frame_idx, timestamp_sec, state))

    def update(
        self,
        person: TrackedPerson,
        frame_idx: int = 0,
        timestamp_sec: Optional[float] = None,
    ) -> KinematicsState:
        if timestamp_sec is None:
            timestamp_sec = float(frame_idx) / float(self.config.default_fps)

        person_id = person.person_id
        conf_thresh = self.config.kpt_conf_threshold

        # Ensure wrist history deque exists
        if person_id not in self._wrist_history:
            self._wrist_history[person_id] = {
                "left": deque(maxlen=self.config.velocity_window_size),
                "right": deque(maxlen=self.config.velocity_window_size),
            }

        kpts = person.keypoints
        if kpts is None or len(kpts) < 13:
            state = KinematicsState(
                person_id=person_id,
                is_throwing_pose=False,
                active_wrist_xy=None,
                pose_score=0.0,
                extension_ratio=0.0,
                elbow_angle_deg=0.0,
                wrist_velocity=0.0,
                active_arm=None,
            )
            self._record_state(person_id, frame_idx, timestamp_sec, state)
            return state

        # Keypoint indices
        s_l, s_r = self.config.kpt_left_shoulder, self.config.kpt_right_shoulder
        e_l, e_r = self.config.kpt_left_elbow, self.config.kpt_right_elbow
        w_l, w_r = self.config.kpt_left_wrist, self.config.kpt_right_wrist
        h_l, h_r = self.config.kpt_left_hip, self.config.kpt_right_hip

        # Check shoulder visibility
        s_l_vis = float(kpts[s_l][2]) >= conf_thresh
        s_r_vis = float(kpts[s_r][2]) >= conf_thresh

        # If no shoulders visible, cannot evaluate arms
        if not s_l_vis and not s_r_vis:
            state = KinematicsState(
                person_id=person_id,
                is_throwing_pose=False,
                active_wrist_xy=None,
                pose_score=0.0,
                extension_ratio=0.0,
                elbow_angle_deg=0.0,
                wrist_velocity=0.0,
                active_arm=None,
            )
            self._record_state(person_id, frame_idx, timestamp_sec, state)
            return state

        shoulder_pts: list[tuple[float, float]] = []
        if s_l_vis:
            shoulder_pts.append((float(kpts[s_l][0]), float(kpts[s_l][1])))
        if s_r_vis:
            shoulder_pts.append((float(kpts[s_r][0]), float(kpts[s_r][1])))

        shoulder_mid = (
            sum(p[0] for p in shoulder_pts) / len(shoulder_pts),
            sum(p[1] for p in shoulder_pts) / len(shoulder_pts),
        )

        # Check hip visibility
        h_l_vis = float(kpts[h_l][2]) >= conf_thresh
        h_r_vis = float(kpts[h_r][2]) >= conf_thresh

        bbox_h = max(1.0, float(person.bbox[3]) - float(person.bbox[1]))
        bbox_w = max(1.0, float(person.bbox[2]) - float(person.bbox[0]))
        cx = (float(person.bbox[0]) + float(person.bbox[2])) / 2.0

        hip_pts: list[tuple[float, float]] = []
        if h_l_vis:
            hip_pts.append((float(kpts[h_l][0]), float(kpts[h_l][1])))
        if h_r_vis:
            hip_pts.append((float(kpts[h_r][0]), float(kpts[h_r][1])))

        if len(hip_pts) == 0:
            # Hips occluded -> fallback to 0.45 * person_bbox_height
            torso_len = self.config.torso_fallback_ratio * bbox_h
            torso_x_min = cx - 0.25 * bbox_w
            torso_x_max = cx + 0.25 * bbox_w
        else:
            hip_mid = (
                sum(p[0] for p in hip_pts) / len(hip_pts),
                sum(p[1] for p in hip_pts) / len(hip_pts),
            )
            torso_len = math.hypot(shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1])
            all_torso_x = [p[0] for p in shoulder_pts] + [p[0] for p in hip_pts]
            torso_x_min = min(all_torso_x)
            torso_x_max = max(all_torso_x)
            if torso_x_max <= torso_x_min:
                torso_x_min = cx - 0.25 * bbox_w
                torso_x_max = cx + 0.25 * bbox_w

        torso_len = max(torso_len, 1.0)

        # Evaluate arms
        arms_spec = [
            ("left", s_l, e_l, w_l, s_l_vis),
            ("right", s_r, e_r, w_r, s_r_vis),
        ]

        evaluated_arms: list[dict] = []

        for arm_name, s_idx, e_idx, w_idx, s_vis in arms_spec:
            w_vis = float(kpts[w_idx][2]) >= conf_thresh
            if not (s_vis and w_vis):
                continue

            sx, sy = float(kpts[s_idx][0]), float(kpts[s_idx][1])
            wx, wy = float(kpts[w_idx][0]), float(kpts[w_idx][1])

            # Track wrist xy history
            w_hist = self._wrist_history[person_id][arm_name]
            w_hist.append((wx, wy))

            if len(w_hist) >= 2:
                step_distances = [
                    math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    for p1, p2 in zip(list(w_hist)[:-1], list(w_hist)[1:])
                ]
                wrist_velocity = sum(step_distances) / len(step_distances)
            else:
                wrist_velocity = 0.0

            # Arm extension ratio
            dist_sw = math.hypot(wx - sx, wy - sy)
            extension_ratio = dist_sw / torso_len
            is_extended = extension_ratio >= self.config.arm_extension_ratio_thresh

            # Arm straightness
            e_vis = float(kpts[e_idx][2]) >= conf_thresh
            elbow_angle_deg = 0.0
            is_elbow_straight = False
            if e_vis:
                ex, ey = float(kpts[e_idx][0]), float(kpts[e_idx][1])
                v_es = (sx - ex, sy - ey)
                v_ew = (wx - ex, wy - ey)
                norm_es = math.hypot(v_es[0], v_es[1])
                norm_ew = math.hypot(v_ew[0], v_ew[1])
                if norm_es > 1e-6 and norm_ew > 1e-6:
                    dot = v_es[0] * v_ew[0] + v_es[1] * v_ew[1]
                    cos_angle = max(-1.0, min(1.0, dot / (norm_es * norm_ew)))
                    elbow_angle_deg = math.degrees(math.acos(cos_angle))
                    is_elbow_straight = (
                        elbow_angle_deg >= self.config.elbow_angle_thresh_deg
                    )

            wrist_outside = (wx < torso_x_min) or (wx > torso_x_max)
            arm_straight_or_outside = is_elbow_straight or wrist_outside

            # Velocity threshold check
            vel_triggered = wrist_velocity >= self.config.wrist_velocity_thresh_px

            is_throwing = is_extended and arm_straight_or_outside and vel_triggered

            # Compute pose_score in [0.0, 1.0]
            s_ext = min(
                1.0, max(0.0, extension_ratio / (self.config.arm_extension_ratio_thresh * 1.25))
            )
            if arm_straight_or_outside:
                s_straight = max(0.7, min(1.0, elbow_angle_deg / 180.0)) if e_vis else 0.85
            else:
                s_straight = max(0.0, min(0.6, elbow_angle_deg / 180.0))
            s_vel = min(
                1.0, max(0.0, wrist_velocity / (self.config.wrist_velocity_thresh_px * 2.0))
            )

            raw_score = 0.4 * s_ext + 0.3 * s_straight + 0.3 * s_vel
            if is_throwing:
                pose_score = 0.5 + 0.5 * raw_score
            else:
                pose_score = 0.45 * raw_score
            pose_score = max(0.0, min(1.0, round(pose_score, 4)))

            evaluated_arms.append({
                "arm": arm_name,
                "is_throwing": is_throwing,
                "wrist_xy": (wx, wy),
                "pose_score": pose_score,
                "extension_ratio": extension_ratio,
                "elbow_angle_deg": elbow_angle_deg,
                "wrist_velocity": wrist_velocity,
            })

        if not evaluated_arms:
            state = KinematicsState(
                person_id=person_id,
                is_throwing_pose=False,
                active_wrist_xy=None,
                pose_score=0.0,
                extension_ratio=0.0,
                elbow_angle_deg=0.0,
                wrist_velocity=0.0,
                active_arm=None,
            )
        else:
            throwing_arms = [a for a in evaluated_arms if a["is_throwing"]]
            if throwing_arms:
                best = max(throwing_arms, key=lambda a: (a["pose_score"], a["extension_ratio"]))
            else:
                best = max(evaluated_arms, key=lambda a: (a["pose_score"], a["extension_ratio"]))

            state = KinematicsState(
                person_id=person_id,
                is_throwing_pose=best["is_throwing"],
                active_wrist_xy=best["wrist_xy"],
                pose_score=best["pose_score"],
                extension_ratio=round(best["extension_ratio"], 4),
                elbow_angle_deg=round(best["elbow_angle_deg"], 2),
                wrist_velocity=round(best["wrist_velocity"], 2),
                active_arm=best["arm"],
            )

        self._record_state(person_id, frame_idx, timestamp_sec, state)
        return state

    def get_latest(self, person_id: str) -> Optional[KinematicsState]:
        if person_id in self._history and len(self._history[person_id]) > 0:
            return self._history[person_id][-1][2]
        return None

    def get_window(self, person_id: str) -> list[tuple[int, float, KinematicsState]]:
        if person_id in self._history:
            return list(self._history[person_id])
        return []

    def had_throwing_pose_within(
        self, person_id: str, current_timestamp_sec: float, window_sec: float
    ) -> Optional[tuple[float, KinematicsState]]:
        if person_id not in self._history:
            return None
        for _f_idx, ts, state in reversed(self._history[person_id]):
            dt = current_timestamp_sec - ts
            if 0.0 <= dt <= window_sec and state.is_throwing_pose:
                return (ts, state)
        return None
