"""Stage 2 privacy masking for keyframes.

Applies DPDP-aligned redaction to Stage 1 keyframes before they are attached to
an incident report:

* license plates of unrelated vehicles in the background are strongly blurred,
  while the offending vehicle's plate stays legible for municipal verification;
* faces of non-offender people are blurred (top region of each person box).

The masking is deterministic and lightweight (YOLO on GPU, no OCR), targeting
well under 150 ms per incident.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import cv2
import numpy as np

from .config import Stage2Config

# YOLO class id for "person" in the COCO models shipped with this repo.
PERSON_CLASS_ID = 0

# File extensions that count as keyframes.
KEYFRAME_NAMES: tuple[str, ...] = ("pre_throw", "mid_throw", "post_throw")

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _odd(value: int) -> int:
    """Return the next odd integer >= 3 (OpenCV requires odd kernel sizes)."""
    v = max(3, int(value))
    return v if v % 2 == 1 else v + 1


def _overlaps(
    box_a: Sequence[float], box_b: Sequence[float], min_ratio: float = 0.0
) -> bool:
    """Return True when two xyxy boxes overlap by more than ``min_ratio``.

    ``min_ratio`` is the fraction of the smaller box area that must be covered.
    """
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return False
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    smaller = min(area_a, area_b)
    if smaller <= 0.0:
        return True
    return (inter / smaller) > float(min_ratio)


def _union_box(
    boxes: Sequence[Sequence[float]],
) -> Optional[tuple[float, float, float, float]]:
    """Return the union (x1, y1, x2, y2) of the given boxes, or None when empty."""
    if not boxes:
        return None
    x1 = min(float(b[0]) for b in boxes)
    y1 = min(float(b[1]) for b in boxes)
    x2 = max(float(b[2]) for b in boxes)
    y2 = max(float(b[3]) for b in boxes)
    return (x1, y1, x2, y2)


def _gaussian_blur_region(image: np.ndarray, box: Sequence[float], strength: float) -> None:
    """Strongly blur the given xyxy region in-place."""
    height, width = image.shape[:2]
    x1 = int(max(0, min(width, round(float(box[0])))))
    y1 = int(max(0, min(height, round(float(box[1])))))
    x2 = int(max(0, min(width, round(float(box[2])))))
    y2 = int(max(0, min(height, round(float(box[3])))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    region = image[y1:y2, x1:x2]
    k = _odd(min(region.shape[0], region.shape[1]) * float(strength))
    if k < 3:
        return
    blurred = cv2.GaussianBlur(region, (k, k), 0)
    image[y1:y2, x1:x2] = blurred


class PrivacyMasker:
    """Blur unrelated plates and bystander faces in Stage 1 keyframes."""

    def __init__(
        self,
        config: Optional[Stage2Config] = None,
        plate_detector: Optional[Any] = None,
        person_detector: Optional[Any] = None,
    ) -> None:
        """Create the masker.

        Args:
            config: Stage 2 configuration. Defaults to ``Stage2Config()``.
            plate_detector: Optional pre-built object exposing
                ``detect(image) -> list[(bbox, conf)]``. When None a
                :class:`~vision.stage2.plate_detector.PlateDetector` is created
                lazily on first use.
            person_detector: Optional pre-built ultralytics model used for
                person detection. When None the model at
                ``config.person_model_path`` is loaded lazily on first use.
        """
        self.config = config if config is not None else Stage2Config()
        self._plate_detector = plate_detector
        self._person_detector = person_detector
        self._person_model_loaded = person_detector is not None

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    @property
    def plate_detector(self) -> Any:
        """Return (and lazily build) the plate detector."""
        if self._plate_detector is None:
            from .plate_detector import PlateDetector

            self._plate_detector = PlateDetector(config=self.config)
        return self._plate_detector

    def _get_person_model(self) -> Any:
        """Return (and lazily load) the person detection model."""
        if not self._person_model_loaded:
            from ultralytics import YOLO  # type: ignore[import-untyped]

            self._person_detector = YOLO(self.config.person_model_path)
            self._person_model_loaded = True
        return self._person_detector

    # ------------------------------------------------------------------
    # Detection helpers
    # ------------------------------------------------------------------

    def detect_person_boxes(
        self, image: np.ndarray
    ) -> list[tuple[float, float, float, float]]:
        """Return person bounding boxes (xyxy) detected in ``image``."""
        return self.detect_person_boxes_batch([image])[0]

    def detect_person_boxes_batch(
        self, images: Sequence[np.ndarray]
    ) -> list[list[tuple[float, float, float, float]]]:
        """Detect persons across a batch of images with a single model call.

        Args:
            images: Sequence of BGR images (invalid/empty entries are skipped).

        Returns:
            One person-box list per valid input image, in input order.
        """
        valid_indices = [
            idx
            for idx, image in enumerate(images)
            if image is not None and getattr(image, "size", 0) > 0
        ]
        if not valid_indices:
            return [[] for _ in images]

        model = self._get_person_model()
        if model is None:
            return [[] for _ in images]

        usable = [images[idx] for idx in valid_indices]
        results = model.predict(
            usable,
            classes=[PERSON_CLASS_ID],
            conf=0.25,
            imgsz=self.config.imgsz,
            device=self.config.device,
            verbose=False,
        )
        batch: list[list[tuple[float, float, float, float]]] = [[] for _ in images]
        for idx, res in zip(valid_indices, results or []):
            boxes: list[tuple[float, float, float, float]] = []
            bxs = getattr(res, "boxes", None)
            if bxs is not None and len(bxs) > 0:
                xyxy = bxs.xyxy.cpu().numpy()
                for row in xyxy:
                    boxes.append((float(row[0]), float(row[1]), float(row[2]), float(row[3])))
            batch[idx] = boxes

        return batch

    @staticmethod
    def face_region(
        person_box: Sequence[float], face_ratio: float = 0.25
    ) -> tuple[float, float, float, float]:
        """Return the top ``face_ratio`` slice of a person box (the face region)."""
        x1, y1, x2, y2 = (float(v) for v in person_box)
        height = max(0.0, y2 - y1)
        return (x1, y1, x2, y1 + height * float(face_ratio))

    # ------------------------------------------------------------------
    # Masking
    # ------------------------------------------------------------------

    def mask_keyframe(
        self,
        image: np.ndarray,
        offender_region: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Return a masked copy of ``image``.

        Args:
            image: BGR keyframe.
            offender_region: xyxy box of the offending vehicle in frame
                coordinates. Plates inside this box are kept unblurred.
        """
        masked_images, _stats = self._mask_images([image], [offender_region])
        return masked_images[0]

    def _mask_images(
        self,
        images: Sequence[Optional[np.ndarray]],
        offender_regions: Sequence[Optional[Sequence[float]]],
    ) -> tuple[list[Optional[np.ndarray]], list[dict[str, int]]]:
        """Mask a batch of keyframes with two batched model calls.

        Returns:
            Masked images (input order) and per-image blur statistics.
        """
        masked_images: list[Optional[np.ndarray]] = [None] * len(images)
        stats: list[dict[str, int]] = [
            {"plates_blurred": 0, "faces_blurred": 0} for _ in images
        ]
        strength = float(self.config.blur_kernel_ratio)

        valid = [
            i
            for i, image in enumerate(images)
            if image is not None and getattr(image, "size", 0) > 0
        ]
        if not valid:
            return masked_images, stats

        for i in valid:
            masked_images[i] = np.array(images[i], copy=True)

        # 1. Unrelated background plates (one batched detector call).
        valid_images = [images[i] for i in valid]
        try:
            detector = self.plate_detector
            if hasattr(detector, "detect_batch"):
                plate_batch = detector.detect_batch(valid_images)
            else:  # duck-typed single-image detectors (tests, custom models)
                plate_batch = [detector.detect(image) for image in valid_images]
        except Exception:  # pragma: no cover - detector failures must not break the event
            plate_batch = [[] for _ in valid_images]

        for pos, i in enumerate(valid):
            offender_region = offender_regions[i] if i < len(offender_regions) else None
            masked = masked_images[i]
            assert masked is not None
            for bbox, _conf in plate_batch[pos] or []:
                if offender_region is not None and _overlaps(bbox, offender_region, 0.20):
                    continue  # offending vehicle plate stays legible
                _gaussian_blur_region(masked, bbox, strength)
                stats[i]["plates_blurred"] += 1

        # 2. Faces of non-offender people (one batched detector call).
        try:
            person_batch = self.detect_person_boxes_batch(valid_images)
        except Exception:  # pragma: no cover
            person_batch = [[] for _ in valid_images]

        for pos, i in enumerate(valid):
            offender_region = offender_regions[i] if i < len(offender_regions) else None
            masked = masked_images[i]
            assert masked is not None
            for pbox in person_batch[pos] or []:
                if offender_region is not None and _overlaps(pbox, offender_region, 0.20):
                    continue  # offender is not anonymised
                _gaussian_blur_region(
                    masked, self.face_region(pbox, self.config.face_region_ratio), strength
                )
                stats[i]["faces_blurred"] += 1

        return masked_images, stats

    def mask_event_keyframes(
        self,
        event_dir: Union[str, Path],
        out_dir: Union[str, Path],
        offender_region: Optional[Sequence[float]] = None,
    ) -> dict[str, str]:
        """Mask every keyframe of a Stage 1 event.

        Args:
            event_dir: Stage 1 event directory (contains ``keyframes/``).
            out_dir: Destination directory for the masked keyframes.
            offender_region: xyxy box of the offending vehicle in frame
                coordinates, in the same coordinate space as the keyframes.

        Returns:
            Mapping of keyframe name to written file path.
        """
        event_dir = Path(event_dir)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        keyframes_dir = event_dir / "keyframes"
        written: dict[str, str] = {}
        if not keyframes_dir.is_dir():
            return written

        names: list[str] = []
        images: list[np.ndarray] = []
        for name in KEYFRAME_NAMES:
            src = keyframes_dir / f"{name}.jpg"
            if not src.is_file():
                continue
            image = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                continue
            names.append(name)
            images.append(image)

        masked_images, _stats = self._mask_images(images, [offender_region] * len(images))
        for name, masked in zip(names, masked_images):
            if masked is None:
                continue
            dst = out_dir / f"{name}.jpg"
            if cv2.imwrite(str(dst), masked):
                written[name] = str(dst)
        return written


def offender_region_from_event(event: dict[str, Any]) -> Optional[tuple[float, float, float, float]]:
    """Derive the offending vehicle's approximate region from Stage 1 metadata.

    Uses ``offender_vehicle_crops[*].bbox`` (frame coordinates) when present.
    Returns None for pedestrian events or when the metadata carries no boxes.
    """
    crops = event.get("offender_vehicle_crops") or []
    boxes = [c.get("bbox") for c in crops if isinstance(c, dict) and c.get("bbox")]
    boxes = [b for b in boxes if isinstance(b, (list, tuple)) and len(b) == 4]
    return _union_box(boxes) if boxes else None


def load_event_metadata(event_dir: Union[str, Path]) -> dict[str, Any]:
    """Read ``event.json`` from a Stage 1 event directory."""
    event_path = Path(event_dir) / "event.json"
    if not event_path.is_file():
        raise FileNotFoundError(f"Stage 1 event metadata not found: {event_path}")
    with event_path.open("r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def list_keyframes(event_dir: Union[str, Path]) -> list[Path]:
    """List keyframe image files of a Stage 1 event directory."""
    keyframes_dir = Path(event_dir) / "keyframes"
    if not keyframes_dir.is_dir():
        return []
    return sorted(p for p in keyframes_dir.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
