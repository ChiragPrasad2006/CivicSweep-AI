"""Stage 2 configuration: model paths, crop selection, OCR and blur settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union


@dataclass
class Stage2Config:
    """Configuration for the Stage 2 offender-only ANPR pipeline.

    Attributes:
        plate_model_path: YOLO weights used for license-plate detection.
        alt_plate_model_path: Fallback plate detector weights (1-line swap).
        person_model_path: COCO YOLO weights used for person/face detection.
        output_incidents_dir: Root directory for per-event Stage 2 artifacts.
        device: Ultralytics inference device (GPU index or "cpu").
        imgsz: YOLO inference image size.
        plate_conf: Minimum confidence for a plate detection.
        top_k_crops: Number of sharpest vehicle crops to process.
        min_crop_dim: Minimum width/height (px) for a crop to be usable.
        plate_bbox_pad_ratio: Padding added around a plate bbox, as a ratio.
        ocr_min_height: Plate crop height below which upscaling is applied (px).
        ocr_target_height: Target height after upscaling (px).
        ocr_lang: PaddleOCR language model.
        ocr_device: Device for PaddleOCR ("cpu" keeps VRAM free for YOLO).
        ocr_max_line_gap_ratio: Row-clustering gap tolerance for multi-line plates.
        blur_kernel_ratio: Gaussian kernel size as a fraction of the region size.
        face_region_ratio: Top slice of a person box treated as the face region.
        verification_status: Default enforcement verification state.
        disclaimer: Human-verification disclaimer carried into every report.
    """

    plate_model_path: str = "models/trained/plates_yolo26n.pt"
    alt_plate_model_path: str = (
        "models/baselines/ishaqinu_yolo26n_license_plate_detection/alpr_26n.pt"
    )
    person_model_path: str = "models/baselines/yolo26n.pt"
    output_incidents_dir: str = "outputs/stage2_incidents"
    device: Union[int, str] = 0
    imgsz: int = 640
    plate_conf: float = 0.20
    top_k_crops: int = 3
    min_crop_dim: int = 40
    plate_bbox_pad_ratio: float = 0.08
    ocr_min_height: int = 64
    ocr_target_height: int = 96
    ocr_lang: str = "en"
    ocr_device: str = "cpu"
    ocr_max_line_gap_ratio: float = 0.5
    blur_kernel_ratio: float = 0.35
    face_region_ratio: float = 0.25
    verification_status: str = "awaiting_verification"
    disclaimer: str = (
        "Suspected illegal dumping - requires human administrator verification "
        "prior to enforcement."
    )
