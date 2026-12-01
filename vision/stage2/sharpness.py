"""Sharpness scoring and top-K crop selection for Stage 2 ANPR.

The offending vehicle is tracked over many frames, so only the sharpest crops
carry readable plate characters. Selection uses the variance of the Laplacian
of the grayscale image, a standard focus measure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

# Image extensions treated as candidate vehicle crops.
IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class SharpCrop:
    """A vehicle crop with its sharpness score.

    Attributes:
        path: Path of the crop image.
        score: Laplacian variance of the crop.
        width: Crop width in pixels.
        height: Crop height in pixels.
    """

    path: str
    score: float
    width: int
    height: int


def laplacian_variance(image_bgr: Optional[np.ndarray]) -> float:
    """Return the grayscale Laplacian variance of ``image_bgr``.

    Args:
        image_bgr: BGR image, or None.

    Returns:
        The variance of the Laplacian response; 0.0 for empty or invalid input.
    """
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        return 0.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_usable_crop(image_bgr: Optional[np.ndarray], min_dim: int = 40) -> bool:
    """Return True when the crop is readable and at least ``min_dim`` pixels wide/high.

    Args:
        image_bgr: BGR image, or None.
        min_dim: Minimum width and height in pixels.
    """
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        return False
    height, width = image_bgr.shape[:2]
    return int(width) >= int(min_dim) and int(height) >= int(min_dim)


def select_sharpest_crops(
    crop_dir: Union[str, Path],
    top_k: int = 3,
    min_dim: int = 40,
) -> list[SharpCrop]:
    """Select the ``top_k`` sharpest usable crops from ``crop_dir``.

    Args:
        crop_dir: Directory holding the Stage 1 offender vehicle crops.
        top_k: Maximum number of crops to return.
        min_dim: Minimum width/height (px) for a crop to be considered.

    Returns:
        Crops sorted by sharpness score descending (ties broken by path). An empty
        list is returned when the directory is missing or holds no usable crop.
    """
    directory = Path(crop_dir)
    if not directory.is_dir():
        return []

    candidates: list[SharpCrop] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if not is_usable_crop(image, min_dim=min_dim):
            continue
        height, width = image.shape[:2]
        candidates.append(
            SharpCrop(
                path=str(path),
                score=laplacian_variance(image),
                width=int(width),
                height=int(height),
            )
        )

    candidates.sort(key=lambda c: (-c.score, c.path))
    return candidates[: max(0, int(top_k))]
