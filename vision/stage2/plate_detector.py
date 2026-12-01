"""License-plate localisation and small-plate enhancement for Stage 2.

A YOLO number-plate detector is run on each of the sharpest offender vehicle
crops. The best box per crop is extracted with padding so edge characters are
never clipped, and small plates are upscaled + contrast enhanced before OCR.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Union

import cv2
import numpy as np

from .config import Stage2Config
from .schemas import PlateCandidate


class PlateDetector:
    """Number-plate detector over offender vehicle crops."""

    def __init__(
        self,
        config: Optional[Stage2Config] = None,
        model_path: Optional[str] = None,
    ) -> None:
        """Create the detector.

        Args:
            config: Stage 2 configuration. Defaults to ``Stage2Config()``.
            model_path: Explicit plate weights path. Defaults to
                ``config.plate_model_path`` (with ``alt_plate_model_path`` as
                fallback when the primary weights are missing).
        """
        self.config = config if config is not None else Stage2Config()
        self.model_path = str(model_path) if model_path is not None else self.config.plate_model_path
        self._model: Any = None

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    @property
    def model(self) -> Any:
        """Return the lazily loaded ultralytics YOLO plate model."""
        if self._model is None:
            from ultralytics import YOLO  # type: ignore[import-untyped]

            path = Path(self.model_path)
            if not path.is_file() and Path(self.config.alt_plate_model_path).is_file():
                path = Path(self.config.alt_plate_model_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Plate model weights not found: tried '{self.model_path}' and "
                    f"'{self.config.alt_plate_model_path}'"
                )
            self._model = YOLO(str(path))
        return self._model

    def _plate_class_ids(self) -> Optional[list[int]]:
        """Class ids whose name contains 'plate'; None when none is named so."""
        names = getattr(self.model, "names", None) or {}
        plate_ids = [int(cid) for cid, name in names.items() if "plate" in str(name).lower()]
        return plate_ids or None

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, image_bgr: np.ndarray) -> list[tuple[tuple[float, float, float, float], float]]:
        """Detect all plates in ``image_bgr``.

        Args:
            image_bgr: BGR image.

        Returns:
            Detections as ``(bbox_xyxy, conf)``, sorted by confidence descending.
        """
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return []
        return self.detect_batch([image_bgr])[0]

    def detect_batch(
        self, images_bgr: Sequence[np.ndarray]
    ) -> list[list[tuple[tuple[float, float, float, float], float]]]:
        """Detect plates in a batch of images with a single model call.

        Args:
            images_bgr: Sequence of BGR images (invalid/empty entries are
                skipped).

        Returns:
            One detection list (``(bbox_xyxy, conf)`` sorted by confidence
            descending) per valid input image, in input order.
        """
        valid_indices = [
            idx
            for idx, image in enumerate(images_bgr)
            if image is not None and getattr(image, "size", 0) > 0
        ]
        if not valid_indices:
            return [[] for _ in images_bgr]

        usable = [images_bgr[idx] for idx in valid_indices]
        classes = self._plate_class_ids()
        results = self.model.predict(
            usable,
            classes=classes,
            conf=self.config.plate_conf,
            imgsz=self.config.imgsz,
            device=self.config.device,
            verbose=False,
        )

        batch: list[list[tuple[tuple[float, float, float, float], float]]] = [
            [] for _ in images_bgr
        ]
        for idx, res in zip(valid_indices, results or []):
            detections: list[tuple[tuple[float, float, float, float], float]] = []
            boxes = getattr(res, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                for row, conf in zip(xyxy, confs):
                    detections.append(
                        ((float(row[0]), float(row[1]), float(row[2]), float(row[3])), float(conf))
                    )
            detections.sort(key=lambda d: (-d[1], d[0]))
            batch[idx] = detections

        return batch

    def detect_best(
        self, image_bgr: np.ndarray
    ) -> Optional[tuple[tuple[float, float, float, float], float]]:
        """Return the highest-confidence plate detection, or None."""
        detections = self.detect(image_bgr)
        return detections[0] if detections else None

    # ------------------------------------------------------------------
    # Crop extraction and enhancement
    # ------------------------------------------------------------------

    def crop_with_padding(
        self,
        image_bgr: np.ndarray,
        bbox: tuple[float, float, float, float],
        pad_ratio: Optional[float] = None,
    ) -> np.ndarray:
        """Crop ``bbox`` with padding, clamped to the image bounds.

        Args:
            image_bgr: BGR source image.
            bbox: xyxy box to crop.
            pad_ratio: Padding as a ratio of box width/height; defaults to
                ``config.plate_bbox_pad_ratio``.

        Returns:
            The padded crop as a contiguous array.
        """
        height, width = image_bgr.shape[:2]
        ratio = float(pad_ratio) if pad_ratio is not None else float(self.config.plate_bbox_pad_ratio)
        x1, y1, x2, y2 = (float(v) for v in bbox)
        pad_x = (x2 - x1) * ratio
        pad_y = (y2 - y1) * ratio

        cx1 = int(max(0, np.floor(x1 - pad_x)))
        cy1 = int(max(0, np.floor(y1 - pad_y)))
        cx2 = int(min(width, np.ceil(x2 + pad_x)))
        cy2 = int(min(height, np.ceil(y2 + pad_y)))
        return np.ascontiguousarray(image_bgr[cy1:cy2, cx1:cx2])

    @staticmethod
    def enhance_plate(
        plate_bgr: np.ndarray, config: Optional[Stage2Config] = None
    ) -> np.ndarray:
        """Upscale and contrast-enhance a small plate crop for OCR.

        Args:
            plate_bgr: Raw plate crop (BGR).
            config: Optional configuration providing the height thresholds.

        Returns:
            Enhanced BGR uint8 image. Plates shorter than ``ocr_min_height``
            are upscaled to ``ocr_target_height`` with cubic interpolation,
            then CLAHE is applied on the L channel and a slight unsharp mask
            sharpens two-wheeler characters.
        """
        cfg = config if config is not None else Stage2Config()
        plate = plate_bgr if plate_bgr is not None else np.empty((0, 0, 3), dtype=np.uint8)
        if plate.size == 0:
            return plate

        height, width = plate.shape[:2]
        if height < cfg.ocr_min_height:
            scale = float(cfg.ocr_target_height) / float(max(1, height))
            plate = cv2.resize(
                plate,
                (max(1, int(round(width * scale))), int(cfg.ocr_target_height)),
                interpolation=cv2.INTER_CUBIC,
            )

        lab = cv2.cvtColor(plate, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        enhanced = cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2BGR)

        blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.5)
        return cv2.addWeighted(enhanced, 1.6, blurred, -0.6, 0)

    def process_crop(
        self,
        image_bgr: np.ndarray,
        crop_name: str,
        out_dir: Union[str, Path],
    ) -> Optional[PlateCandidate]:
        """Detect the best plate in a vehicle crop and save raw + enhanced plate crops.

        Args:
            image_bgr: BGR vehicle crop.
            crop_name: Stem used for the saved files (e.g. ``"crop_000002"``).
            out_dir: Directory receiving ``{crop_name}_raw.jpg`` and
                ``{crop_name}_enhanced.jpg``.

        Returns:
            A :class:`PlateCandidate`, or None when no plate is detected or the
            input is empty.
        """
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return None

        best = self.detect_best(image_bgr)
        if best is None:
            return None
        bbox, conf = best

        raw = self.crop_with_padding(image_bgr, bbox)
        if raw is None or raw.size == 0:
            return None

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        raw_path = out_dir / f"{crop_name}_raw.jpg"
        if not cv2.imwrite(str(raw_path), raw):
            return None

        enhanced = self.enhance_plate(raw, self.config)
        enhanced_path = out_dir / f"{crop_name}_enhanced.jpg"
        if not cv2.imwrite(str(enhanced_path), enhanced):
            return None

        return PlateCandidate(
            bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            conf=float(conf),
            source_crop=str(crop_name),
            raw_crop_path=str(raw_path),
            enhanced_crop_path=str(enhanced_path),
        )
