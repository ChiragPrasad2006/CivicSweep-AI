from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Union

import cv2
import numpy as np

from .config import Stage1Config


class NoDumpingROI:
    """
    Manages Region of Interest (ROI) for illegal dumping detection.
    Coordinates are stored as normalized polygon vertices in [0.0, 1.0].
    """

    def __init__(
        self,
        normalized_polygon: Optional[Sequence[tuple[float, float]]] = None,
        margin_px: float = 25.0,
        frame_size: Optional[tuple[int, int]] = None,
    ) -> None:
        if normalized_polygon is None:
            normalized_polygon = Stage1Config().default_roi_polygon

        if len(normalized_polygon) < 3:
            raise ValueError(f"ROI polygon must contain at least 3 points, got {len(normalized_polygon)}")

        validated_poly: list[tuple[float, float]] = []
        for pt in normalized_polygon:
            if len(pt) < 2:
                raise ValueError(f"Invalid polygon coordinate pair: {pt}")
            x, y = float(pt[0]), float(pt[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"Normalized polygon coordinate ({x}, {y}) out of range [0.0, 1.0]")
            validated_poly.append((x, y))

        self.normalized_polygon: list[tuple[float, float]] = validated_poly
        self.margin_px: float = float(margin_px)
        self.frame_size: Optional[tuple[int, int]] = (
            (int(frame_size[0]), int(frame_size[1])) if frame_size is not None else None
        )

    @classmethod
    def from_json(
        cls,
        json_path: Union[str, Path],
        margin_px: float = 25.0,
        frame_size: Optional[tuple[int, int]] = None,
    ) -> NoDumpingROI:
        path = Path(json_path)
        with path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)

        if isinstance(data, dict):
            if "polygon" in data and data["polygon"] is not None:
                raw_poly = data["polygon"]
            elif "roi_polygon" in data and data["roi_polygon"] is not None:
                raw_poly = data["roi_polygon"]
            else:
                raise ValueError(
                    f"JSON dict in {path} must contain 'polygon' or 'roi_polygon' key"
                )
        elif isinstance(data, list):
            raw_poly = data
        else:
            raise ValueError(f"Invalid JSON data in {path}: expected dict or list")

        if not isinstance(raw_poly, list):
            raise ValueError(f"ROI polygon in {path} must be a list of [x, y] points")

        coords = [(float(pt[0]), float(pt[1])) for pt in raw_poly]
        return cls(normalized_polygon=coords, margin_px=margin_px, frame_size=frame_size)

    def set_frame_size(self, width: int, height: int) -> None:
        self.frame_size = (int(width), int(height))

    def get_pixel_polygon(
        self, frame_width: Optional[int] = None, frame_height: Optional[int] = None
    ) -> np.ndarray:
        if frame_width is not None and frame_height is not None:
            w, h = frame_width, frame_height
        elif frame_width is not None or frame_height is not None:
            if self.frame_size is not None:
                w = frame_width if frame_width is not None else self.frame_size[0]
                h = frame_height if frame_height is not None else self.frame_size[1]
            else:
                raise ValueError("Frame size has not been completely specified or set.")
        elif self.frame_size is not None:
            w, h = self.frame_size
        else:
            raise ValueError("Frame size has not been set and was not provided.")

        pixel_coords = [
            [int(round(x * w)), int(round(y * h))] for x, y in self.normalized_polygon
        ]
        return np.array(pixel_coords, dtype=np.int32)

    def get_polygon_points(
        self, frame_width: Optional[int] = None, frame_height: Optional[int] = None
    ) -> list[tuple[int, int]]:
        pixel_poly = self.get_pixel_polygon(frame_width=frame_width, frame_height=frame_height)
        return [(int(pt[0]), int(pt[1])) for pt in pixel_poly]

    def is_in_roi(
        self,
        point: tuple[float, float],
        frame_size: Optional[tuple[int, int]] = None,
        margin_px: float = 0.0,
    ) -> bool:
        w = frame_size[0] if frame_size is not None else None
        h = frame_size[1] if frame_size is not None else None
        poly = self.get_pixel_polygon(frame_width=w, frame_height=h)
        dist = cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), True)
        return bool(dist >= -float(margin_px))

    def box_intersects_roi(
        self,
        bbox: tuple[float, float, float, float],
        margin_px: Optional[float] = None,
        frame_size: Optional[tuple[int, int]] = None,
    ) -> bool:
        m = self.margin_px if margin_px is None else float(margin_px)
        w = frame_size[0] if frame_size is not None else None
        h = frame_size[1] if frame_size is not None else None
        poly = self.get_pixel_polygon(frame_width=w, frame_height=h)

        x1, y1, x2, y2 = bbox
        x_min, x_max = (x1, x2) if x1 <= x2 else (x2, x1)
        y_min, y_max = (y1, y2) if y1 <= y2 else (y2, y1)

        x_mid = (x_min + x_max) / 2.0
        y_mid = (y_min + y_max) / 2.0

        # Check 9 bbox sample points: corners, edge midpoints, and center
        sample_points = [
            (x_min, y_min),
            (x_max, y_min),
            (x_min, y_max),
            (x_max, y_max),
            (x_mid, y_min),
            (x_mid, y_max),
            (x_min, y_mid),
            (x_max, y_mid),
            (x_mid, y_mid),
        ]
        for pt in sample_points:
            if cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), True) >= -m:
                return True

        # Check if any polygon vertex falls inside the margin-expanded bbox
        exp_x1 = x_min - m
        exp_y1 = y_min - m
        exp_x2 = x_max + m
        exp_y2 = y_max + m

        for vx, vy in poly:
            if exp_x1 <= vx <= exp_x2 and exp_y1 <= vy <= exp_y2:
                return True

        return False

    def distance_to_roi(
        self, point: tuple[float, float], frame_size: Optional[tuple[int, int]] = None
    ) -> float:
        w = frame_size[0] if frame_size is not None else None
        h = frame_size[1] if frame_size is not None else None
        poly = self.get_pixel_polygon(frame_width=w, frame_height=h)
        dist = cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), True)
        if dist >= 0.0:
            return 0.0
        return float(-dist)
