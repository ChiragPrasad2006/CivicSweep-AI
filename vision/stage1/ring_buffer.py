"""Stage 1 ring buffer and event exporter.

Maintains a rolling window of recent BGR frames plus per-vehicle bounding box
history. When a throwing event fires, the buffer can be exported to disk:

    <output_dir>/<event_id>/
        keyframes/pre_throw.jpg, mid_throw.jpg, post_throw.jpg
        offender_vehicle_crops/crop_XXXX.jpg
        clip_buffer.mp4
        event.json
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Optional, Sequence, Union

import cv2
import numpy as np

from .schemas import ThrowingEvent, TrackedVehicle


class RingBufferManager:
    """Rolling frame buffer with per-event export to disk."""

    def __init__(
        self,
        fps: float = 30.0,
        duration_sec: float = 3.0,
        max_vehicle_crops: int = 15,
        crop_pad_ratio: float = 0.10,
        output_dir: Union[str, Path] = "outputs/stage1_events",
    ) -> None:
        self.fps = float(fps)
        self.duration_sec = float(duration_sec)
        self.max_vehicle_crops = int(max_vehicle_crops)
        self.crop_pad_ratio = float(crop_pad_ratio)
        self.output_dir = Path(output_dir)

        maxlen = max(1, int(self.fps * self.duration_sec))
        # (frame_idx, timestamp_sec, frame_bgr)
        self.frames: deque[tuple[int, float, np.ndarray]] = deque(maxlen=maxlen)
        # vehicle_id -> deque of (frame_idx, timestamp_sec, bbox_xyxy)
        self.vehicle_history: dict[
            str, deque[tuple[int, float, tuple[float, float, float, float]]]
        ] = {}

    # ------------------------------------------------------------------
    # Buffering
    # ------------------------------------------------------------------

    def push(
        self,
        frame_idx: int,
        timestamp_sec: float,
        frame_bgr: np.ndarray,
        vehicles: Sequence[TrackedVehicle],
    ) -> None:
        """Append a frame (copied) and the vehicles seen on it to the buffer."""

        self.frames.append((int(frame_idx), float(timestamp_sec), np.array(frame_bgr, copy=True)))

        for vehicle in vehicles:
            bbox = tuple(float(v) for v in vehicle.bbox)
            hist = self.vehicle_history.setdefault(
                vehicle.vehicle_id, deque(maxlen=max(1, int(self.fps * self.duration_sec)))
            )
            hist.append((int(frame_idx), float(timestamp_sec), bbox))  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_event(
        self, event: ThrowingEvent, output_dir: Optional[Union[str, Path]] = None
    ) -> Path:
        """Export keyframes, vehicle crops, clip and metadata for ``event``."""

        base_dir = Path(output_dir) if output_dir is not None else self.output_dir
        event_dir = base_dir / str(event.event_id)
        keyframes_dir = event_dir / "keyframes"
        crops_dir = event_dir / "offender_vehicle_crops"
        keyframes_dir.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)

        frames = list(self.frames)

        keyframe_paths = self._export_keyframes(frames, keyframes_dir)
        crop_entries = self._export_vehicle_crops(event, frames, crops_dir)
        clip_path = self._export_clip(frames, event_dir)

        metadata = {
            "event_id": event.event_id,
            "camera_id": event.camera_id,
            "timestamp_sec": event.timestamp_sec,
            "trigger_frame_idx": event.trigger_frame_idx,
            "trigger_path": event.trigger_path,
            "confidence": event.confidence,
            "offender_person_id": event.offender_person_id,
            "offender_vehicle_id": event.offender_vehicle_id,
            "vehicle_class": event.vehicle_class,
            "waste_class": event.waste_class,
            "roi_polygon": [[float(x), float(y)] for x, y in event.roi_polygon],
            "keyframes": keyframe_paths,
            "offender_vehicle_crops": crop_entries,
            "clip_buffer": clip_path,
        }
        with (event_dir / "event.json").open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)

        return event_dir

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _export_keyframes(
        self, frames: Sequence[tuple[int, float, np.ndarray]], keyframes_dir: Path
    ) -> dict[str, str]:
        """Write pre/mid/post throw keyframes from the buffered frames."""

        result: dict[str, str] = {}
        if not frames:
            return result

        mid_idx = len(frames) // 2
        picks = {
            "pre_throw": frames[0],
            "mid_throw": frames[mid_idx],
            "post_throw": frames[-1],
        }
        for name, (_frame_idx, _ts, image) in picks.items():
            path = keyframes_dir / f"{name}.jpg"
            if cv2.imwrite(str(path), image):
                result[name] = str(path)
        return result

    def _export_vehicle_crops(
        self,
        event: ThrowingEvent,
        frames: Sequence[tuple[int, float, np.ndarray]],
        crops_dir: Path,
    ) -> list[dict]:
        """Cut evenly spaced crops of the offender vehicle out of the buffer."""

        entries: list[dict] = []
        vehicle_id = event.offender_vehicle_id
        if vehicle_id is None:
            return entries

        hist = self.vehicle_history.get(vehicle_id)
        if not hist:
            return entries

        by_frame: dict[int, tuple[int, float, tuple[float, float, float, float]]] = {
            item[0]: item for item in hist
        }
        available = [(f_idx, ts, img) for (f_idx, ts, img) in frames if f_idx in by_frame]
        if not available:
            return entries

        # Evenly spaced selection.
        count = min(self.max_vehicle_crops, len(available))
        if count <= 0:
            return entries
        if count == len(available):
            selected = list(available)
        else:
            indices = np.linspace(0, len(available) - 1, count).round().astype(int)
            selected = [available[int(i)] for i in indices]

        for f_idx, ts, image in selected:
            bbox = by_frame[f_idx][2]
            crop = self._crop_with_padding(image, bbox)
            if crop is None or crop.size == 0:
                continue
            path = crops_dir / f"crop_{int(f_idx):06d}.jpg"
            if not cv2.imwrite(str(path), crop):
                continue
            entries.append(
                {
                    "path": str(path),
                    "frame_idx": int(f_idx),
                    "timestamp_sec": float(ts),
                    "bbox": [float(v) for v in bbox],
                }
            )
        return entries

    def _crop_with_padding(
        self,
        image: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> Optional[np.ndarray]:
        """Crop ``bbox`` with padding, clamped to the image bounds."""

        if image is None or image.size == 0:
            return None
        img_h, img_w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x = (x2 - x1) * self.crop_pad_ratio
        pad_y = (y2 - y1) * self.crop_pad_ratio

        cx1 = int(max(0, np.floor(x1 - pad_x)))
        cy1 = int(max(0, np.floor(y1 - pad_y)))
        cx2 = int(min(img_w, np.ceil(x2 + pad_x)))
        cy2 = int(min(img_h, np.ceil(y2 + pad_y)))

        if cx2 <= cx1:
            cx1 = int(max(0, min(img_w - 1, np.floor(x1))))
            cx2 = int(min(img_w, cx1 + 1))
        if cy2 <= cy1:
            cy1 = int(max(0, min(img_h - 1, np.floor(y1))))
            cy2 = int(min(img_h, cy1 + 1))

        return image[cy1:cy2, cx1:cx2].copy()

    def _export_clip(
        self, frames: Sequence[tuple[int, float, np.ndarray]], event_dir: Path
    ) -> str:
        """Write the buffered frames to ``clip_buffer.mp4``."""

        clip_path = event_dir / "clip_buffer.mp4"
        if not frames:
            return str(clip_path)

        height, width = frames[0][2].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(clip_path), fourcc, self.fps, (width, height))
        try:
            for _f_idx, _ts, image in frames:
                if image.shape[0] != height or image.shape[1] != width:
                    image = cv2.resize(image, (width, height))
                writer.write(image)
        finally:
            writer.release()
        return str(clip_path)
