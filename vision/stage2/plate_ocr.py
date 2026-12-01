"""Indian license-plate OCR, normalisation and multi-crop consensus.

PaddleOCR runs on CPU over the enhanced plate crops only, keeping GPU VRAM
free for the YOLO models. Standard (1-line) and scooter (2-line stacked)
plates are handled with row clustering, positional character correction and
consensus voting across the top crops.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median
from typing import Any, Optional, Sequence

import numpy as np

from .config import Stage2Config
from .schemas import (
    PLATE_STATUS_UNREADABLE,
    PLATE_STATUS_UNVERIFIED,
    PLATE_STATUS_VERIFIED,
    OCRRead,
)

# Official Indian RTO state / UT codes (incl. legacy series still on the road).
STATE_CODE_VALUES = (
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ",
    "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP",
    "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TG", "TN", "TR", "TS",
    "UA", "UK", "UP", "WB",
)
INDIAN_STATE_CODES = frozenset(STATE_CODE_VALUES)

STANDARD_PLATE_RE = re.compile(r"^([A-Z]{2})([0-9]{2})([A-Z]{1,2})([0-9]{4})$")
BH_PLATE_RE = re.compile(r"^([0-9]{2})(BH)([0-9]{4})([A-Z]{1,2})$")

# Position-aware character fixes (applied only to plates of length 9 or 10).
LETTER_FIX = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "4": "A", "6": "G"}
DIGIT_FIX = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}

# Valid plate lengths for positional correction (standard + BH series).
_CORRECTABLE_LENGTHS = (9, 10)


@dataclass
class OCRLine:
    """One recognised text line inside a plate crop.

    Attributes:
        text: Recognised string.
        confidence: Recognition confidence in [0, 1].
        box: Line bounding box (x1, y1, x2, y2) in crop pixels.
    """

    text: str
    confidence: float
    box: tuple[float, float, float, float]


# ----------------------------------------------------------------------
# Engine wrapper
# ----------------------------------------------------------------------


class PlateOCR:
    """PaddleOCR wrapper (CPU) returning structured plate lines."""

    def __init__(self, config: Optional[Stage2Config] = None) -> None:
        """Create the wrapper.

        Args:
            config: Stage 2 configuration. Defaults to ``Stage2Config()``.
        """
        self.config = config if config is not None else Stage2Config()
        self._engine: Any = None

    def _ensure_engine(self) -> Any:
        """Lazily build the PaddleOCR engine (CPU, no MKLDNN).

        The ``enable_mkldnn=False`` workaround avoids a Paddle 3.x oneDNN
        crash (``ConvertPirAttribute2RuntimeAttribute not support``) seen on
        Windows CPU builds.
        """
        if self._engine is not None:
            return self._engine

        # torch must load before paddle on this machine (DLL ordering).
        try:
            import torch  # noqa: F401
        except ImportError:  # pragma: no cover - torch ships with the venv
            pass

        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:  # pragma: no cover - guarded install
            raise RuntimeError(
                "paddleocr is not installed; run: pip install paddlepaddle paddleocr"
            ) from exc

        common = dict(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang=self.config.ocr_lang,
        )
        attempts = [
            {**common, "enable_mkldnn": False},  # PaddleOCR 3.x, oneDNN disabled
            dict(common),  # PaddleOCR 3.x, defaults
            dict(use_angle_cls=True, lang=self.config.ocr_lang, show_log=False),  # 2.x
        ]
        last_error: Optional[Exception] = None
        for kwargs in attempts:
            try:
                self._engine = PaddleOCR(**kwargs)
                break
            except (TypeError, ValueError) as exc:
                last_error = exc
        if self._engine is None:
            raise RuntimeError(f"Could not construct PaddleOCR: {last_error}")
        return self._engine

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def read_lines(self, image_bgr: np.ndarray) -> list[OCRLine]:
        """Run OCR on a plate crop and return the recognised lines.

        Args:
            image_bgr: BGR plate crop.

        Returns:
            Lines ordered top-to-bottom; empty for blank input or no text.
        """
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return []

        engine = self._ensure_engine()
        if hasattr(engine, "predict"):
            lines: list[OCRLine] = []
            try:
                results = engine.predict(image_bgr)
            except NotImplementedError as exc:
                raise RuntimeError(
                    "PaddleOCR CPU inference failed (oneDNN/PIR bug). Install a "
                    "paddlepaddle CPU build without MKLDNN or pass "
                    "enable_mkldnn=False."
                ) from exc
            for item in results or []:
                lines.extend(self._lines_from_item(item))
            return lines

        # PaddleOCR 2.x fallback API.
        payload = engine.ocr(image_bgr, cls=True)
        return self._lines_from_2x(payload)

    def read(self, image_bgr: np.ndarray, source_crop: str = "") -> OCRRead:
        """Read one plate crop into an :class:`OCRRead`.

        Args:
            image_bgr: BGR plate crop.
            source_crop: Name of the vehicle crop this plate came from.

        Returns:
            The structured read (empty text when nothing was recognised).
        """
        lines = self.read_lines(image_bgr)
        lines = sorted(lines, key=lambda l: ((l.box[1] + l.box[3]) / 2.0, l.box[0]))
        texts = [line.text for line in lines]
        joined = join_plate_lines(lines) if lines else ""
        normalized = correct_positional(normalize_plate(joined))
        confidence = (
            sum(line.confidence for line in lines) / len(lines) if lines else 0.0
        )

        return OCRRead(
            raw_text=joined,
            normalized_text=normalized,
            formatted_text=format_plate(normalized) if normalized else "",
            confidence=float(confidence),
            lines=texts,
            source_crop=str(source_crop),
            is_valid_format=is_valid_format(normalized),
            valid_state_code=has_valid_state_code(normalized),
        )

    # ------------------------------------------------------------------
    # Result parsing (3.x and 2.x shapes)
    # ------------------------------------------------------------------

    @staticmethod
    def _to_py(value: Any) -> Any:
        """Convert paddle/numpy containers to plain Python values."""
        if value is None:
            return None
        if hasattr(value, "tolist"):
            try:
                return value.tolist()
            except Exception:  # pragma: no cover - defensive
                return None
        if isinstance(value, (list, tuple)):
            return list(value)
        return None

    def _lines_from_item(self, item: Any) -> list[OCRLine]:
        """Extract OCRLine entries from one PaddleOCR 3.x result item."""
        if item is None:
            return []

        def fetch(key: str) -> Any:
            try:
                return self._to_py(item.get(key))
            except Exception:
                return self._to_py(getattr(item, key, None))

        texts = fetch("rec_texts")
        if texts is None:
            return []
        scores = fetch("rec_scores") or []
        polys = fetch("rec_polys")
        boxes = fetch("rec_boxes")

        lines: list[OCRLine] = []
        for idx, text in enumerate(texts):
            score = float(scores[idx]) if idx < len(scores) else 0.0
            box: Optional[tuple[float, float, float, float]] = None
            if polys is not None and idx < len(polys):
                box = _xyxy_from_poly(polys[idx])
            if box is None and boxes is not None and idx < len(boxes):
                box = _xyxy_from_poly(boxes[idx])
            if box is None:
                box = (0.0, 0.0, 0.0, 0.0)
            lines.append(OCRLine(text=str(text), confidence=score, box=box))
        return lines

    def _lines_from_2x(self, payload: Any) -> list[OCRLine]:
        """Extract OCRLine entries from a PaddleOCR 2.x ``ocr()`` result."""
        if not payload:
            return []
        entries = payload
        if entries and isinstance(entries[0], list) and entries[0] and isinstance(entries[0][0], list):
            entries = entries[0]

        lines: list[OCRLine] = []
        for entry in entries or []:
            try:
                raw_box, text_score = entry[0], entry[1]
                text, score = text_score[0], float(text_score[1])
            except Exception:
                continue
            box = _xyxy_from_poly(raw_box) or (0.0, 0.0, 0.0, 0.0)
            lines.append(OCRLine(text=str(text), confidence=score, box=box))
        return lines


# ----------------------------------------------------------------------
# Line grouping / joining
# ----------------------------------------------------------------------


def group_lines_by_row(
    lines: Sequence[OCRLine], max_gap_ratio: float = 0.5
) -> list[list[OCRLine]]:
    """Cluster OCR lines into stacked rows (scooter plates).

    Args:
        lines: Recognised lines.
        max_gap_ratio: Max y-center gap, as a ratio of the median line height,
            for two consecutive lines to share a row.

    Returns:
        Rows ordered top-to-bottom, each row ordered left-to-right.
    """
    if not lines:
        return []

    heights = [max(1.0, float(line.box[3]) - float(line.box[1])) for line in lines]
    tolerance = float(max_gap_ratio) * float(median(heights))

    rows: list[list[OCRLine]] = []
    for line in sorted(lines, key=lambda l: (float(l.box[1] + l.box[3]) / 2.0, float(l.box[0]))):
        y_center = float(line.box[1] + line.box[3]) / 2.0
        if rows:
            previous = rows[-1][-1]
            prev_center = float(previous.box[1] + previous.box[3]) / 2.0
            if abs(y_center - prev_center) <= tolerance:
                rows[-1].append(line)
                continue
        rows.append([line])

    for row in rows:
        row.sort(key=lambda l: float(l.box[0]))
    return rows


def join_plate_lines(lines: Sequence[Any]) -> str:
    """Join per-line plate text into a single string.

    Args:
        lines: Plain strings or :class:`OCRLine` items.

    Returns:
        Row texts joined top-to-bottom with single spaces, e.g.
        ``["KA 01", "AB 1234"]`` -> ``"KA 01 AB 1234"``.
    """
    if not lines:
        return ""

    if all(isinstance(line, str) for line in lines):
        return " ".join(str(t).strip() for t in lines if str(t).strip())

    rows = group_lines_by_row(list(lines))
    parts = [" ".join(line.text.strip() for line in row if line.text.strip()) for row in rows]
    return " ".join(part for part in parts if part)


# ----------------------------------------------------------------------
# Normalisation / validation
# ----------------------------------------------------------------------


def normalize_plate(raw: str) -> str:
    """Normalise raw plate text.

    Args:
        raw: Raw OCR string(s).

    Returns:
        Uppercase alphanumeric text with spaces, hyphens, dots, slashes and
        the ``IND`` prefix removed, e.g. ``"ka-01 ab.1234"`` -> ``"KA01AB1234"``.
    """
    text = str(raw or "").upper()
    text = re.sub(r"\bIND\b", " ", text)
    text = re.sub(r"[^A-Z0-9]", "", text)
    if text.startswith("IND") and len(text) >= 12:
        text = text[3:]
    return text


def correct_positional(text: str) -> str:
    """Apply position-aware character correction to a normalised plate.

    Only applied for the valid Indian plate lengths (9 and 10 characters):
    digits misread at letter positions become letters, and letters misread at
    digit positions become digits.

    Args:
        text: Normalised plate text.

    Returns:
        Corrected text, e.g. ``"KA01M8I234"`` -> ``"KA01MB1234"``.
    """
    text = str(text or "").upper()
    if len(text) not in _CORRECTABLE_LENGTHS:
        return text

    # BH series plates stack their layout differently (12 BH 1234 AB).
    if text[2:4] == "BH" and text[:2].isdigit():
        letter_positions = {2, 3} | set(range(8, len(text)))
        digit_positions = {i for i in range(len(text)) if i not in letter_positions}
    else:
        # Fixed sections: 2 state letters + 2 district digits + 4 serial digits.
        series_len = len(text) - 8
        letter_positions = {0, 1} | set(range(4, 4 + series_len))
        digit_positions = {i for i in range(len(text)) if i not in letter_positions}

    out: list[str] = []
    for idx, char in enumerate(text):
        if idx in letter_positions and char in LETTER_FIX:
            out.append(LETTER_FIX[char])
        elif idx in digit_positions and char in DIGIT_FIX:
            out.append(DIGIT_FIX[char])
        else:
            out.append(char)
    return "".join(out)


def is_valid_format(text: str) -> bool:
    """Return True when ``text`` matches a standard or BH plate format."""
    text = str(text or "").upper()
    return bool(STANDARD_PLATE_RE.match(text) or BH_PLATE_RE.match(text))


def has_valid_state_code(text: str) -> bool:
    """Return True when the leading characters are a valid Indian RTO code."""
    text = str(text or "").upper()
    return text[:2] in INDIAN_STATE_CODES


def format_plate(text: str) -> str:
    """Format a normalised plate for display, e.g. ``"KA01AB1234"`` -> ``"KA 01 AB 1234"``.

    Nine-character plates format as ``"JH 04 C 7104"``; BH plates keep their
    digit-letter layout (``"12BH1234AB"`` -> ``"12 BH 1234 AB"``).
    """
    text = str(text or "").upper()
    match = STANDARD_PLATE_RE.match(text)
    if match:
        return " ".join(match.groups())
    match = BH_PLATE_RE.match(text)
    if match:
        return " ".join(match.groups())
    return text


# ----------------------------------------------------------------------
# Consensus voting
# ----------------------------------------------------------------------


def vote_reads(reads: Sequence[OCRRead]) -> tuple[Optional[str], float, str]:
    """Vote across multiple plate crops to pick the most reliable plate text.

    Votes are grouped by normalised text and weighted by OCR confidence, with
    a state-code bonus (x1.2); groups matching a regex-valid format are
    preferred over raw reads (x1.5).

    Args:
        reads: Per-crop OCR reads.

    Returns:
        ``(plate_text, confidence, status)`` where ``plate_text`` is the
        formatted winner (None when nothing usable was read), ``confidence``
        is the winner's max read confidence clamped to [0, 1], and ``status``
        is ``verified_format`` (regex + state code valid), ``unverified_ocr``
        (some text but not fully verified) or ``unreadable``.
    """
    usable = [
        read
        for read in reads
        if read is not None and read.normalized_text and float(read.confidence) > 0.0
    ]
    if not usable:
        return None, 0.0, PLATE_STATUS_UNREADABLE

    groups: dict[str, list[OCRRead]] = {}
    for read in usable:
        groups.setdefault(read.normalized_text, []).append(read)

    def group_metrics(text: str, group: list[OCRRead]) -> tuple[float, float]:
        score = sum(
            float(read.confidence) * (1.2 if read.valid_state_code else 1.0)
            for read in group
        )
        if is_valid_format(text):
            score *= 1.5
        max_conf = max(float(read.confidence) for read in group)
        return score, max_conf

    ranked = sorted(
        groups.items(),
        key=lambda kv: (-group_metrics(kv[0], kv[1])[0], -group_metrics(kv[0], kv[1])[1], kv[0]),
    )
    winner_text, winner_group = ranked[0]
    winner_conf = min(1.0, group_metrics(winner_text, winner_group)[1])

    if is_valid_format(winner_text) and has_valid_state_code(winner_text):
        status: str = PLATE_STATUS_VERIFIED
    else:
        status = PLATE_STATUS_UNVERIFIED

    return format_plate(winner_text), winner_conf, status


def _xyxy_from_poly(poly: Any) -> Optional[tuple[float, float, float, float]]:
    """Convert a polygon or xyxy box to an (x1, y1, x2, y2) tuple."""
    if poly is None:
        return None
    values = PlateOCR._to_py(poly)
    if values is None:
        return None
    try:
        flat = [float(v) for v in np.asarray(values, dtype=float).ravel()]
    except Exception:
        return None
    if len(flat) == 4:
        x1, y1, x2, y2 = flat
    elif len(flat) == 8:
        xs = flat[0::2]
        ys = flat[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
    else:
        return None
    return (x1, y1, x2, y2)
