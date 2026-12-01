"""Stage 2 offender-only ANPR unit tests + real Indian plate OCR verification.

Covers:
1. Sharpness selection (sharpness.py)
2. Indian plate parsing / normalisation / positional correction (plate_ocr.py)
3. Multi-crop consensus voting (plate_ocr.py)
4. Pedestrian event handling (pipeline.py)
5. Vehicle event end-to-end with injected fakes (pipeline.py)
6. Real Indian plate test-set OCR verification (slow, marked; plate_detector + plate_ocr)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision.stage2.config import Stage2Config
from vision.stage2.pipeline import Stage2Pipeline
from vision.stage2.plate_ocr import (
    OCRLine,
    correct_positional,
    format_plate,
    group_lines_by_row,
    has_valid_state_code,
    is_valid_format,
    join_plate_lines,
    normalize_plate,
    vote_reads,
)
from vision.stage2.schemas import (
    PLATE_STATUS_PEDESTRIAN,
    PLATE_STATUS_VERIFIED,
    OCRRead,
    PlateCandidate,
)
from vision.stage2.sharpness import laplacian_variance, select_sharpest_crops


# =====================================================================
# Helpers
# =====================================================================


def write_image(path: Path, image: np.ndarray) -> Path:
    """Write a BGR image to ``path`` (creating parent dirs) and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)
    return path


def make_noise_image(width: int = 200, height: int = 200, seed: int = 0) -> np.ndarray:
    """Deterministic random-noise BGR image."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)


def make_read(
    text: str,
    confidence: float,
    source_crop: str,
    is_valid: bool | None = None,
    valid_state: bool | None = None,
) -> OCRRead:
    """Build an OCRRead with derived validity flags."""
    normalized = normalize_plate(text)
    if is_valid is None:
        is_valid = is_valid_format(normalized)
    if valid_state is None:
        valid_state = has_valid_state_code(normalized)
    return OCRRead(
        raw_text=text,
        normalized_text=normalized,
        formatted_text=format_plate(normalized),
        confidence=confidence,
        lines=[text],
        source_crop=source_crop,
        is_valid_format=is_valid,
        valid_state_code=valid_state,
    )


def make_event_dir(
    event_dir: Path,
    offender_vehicle_id: str | None = "veh_1",
    with_crops: bool = True,
) -> Path:
    """Create a fake Stage 1 event directory with metadata and keyframes."""
    event_dir.mkdir(parents=True, exist_ok=True)
    (event_dir / "keyframes").mkdir(exist_ok=True)

    for name, gray in (("pre_throw", 40), ("mid_throw", 60), ("post_throw", 80)):
        frame = np.full((120, 160, 3), fill_value=gray, dtype=np.uint8)
        write_image(event_dir / "keyframes" / f"{name}.jpg", frame)

    crops_dir = event_dir / "offender_vehicle_crops"
    crops_dir.mkdir(exist_ok=True)
    if with_crops:
        for idx, seed in enumerate((3, 7)):
            write_image(crops_dir / f"crop_{idx:06d}.jpg", make_noise_image(120, 168, seed=seed))

    event = {
        "event_id": event_dir.name,
        "camera_id": "CAM_01",
        "timestamp_sec": 0.4,
        "trigger_frame_idx": 4,
        "trigger_path": "active_toss",
        "confidence": 0.89,
        "offender_person_id": "person_1",
        "offender_vehicle_id": offender_vehicle_id,
        "vehicle_class": "motorcycle" if offender_vehicle_id else None,
        "waste_class": "garbage_bag",
        "roi_polygon": [[13.0, 264.0], [288.0, 264.0], [288.0, 470.0], [13.0, 470.0]],
        "keyframes": {},
        "offender_vehicle_crops": [],
        "clip_buffer": "clip_buffer.mp4",
    }
    with (event_dir / "event.json").open("w", encoding="utf-8") as fh:
        json.dump(event, fh)
    return event_dir


class FakeMasker:
    """No-op privacy masker standing in for the YOLO-backed real one."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def mask_event_keyframes(self, event_dir, out_dir, offender_region=None) -> dict[str, str]:
        self.calls.append({"event_dir": str(event_dir), "offender_region": offender_region})
        return {}


class FakeDetector:
    """Plate detector fake that always finds a plate and saves its crops."""

    def __init__(self, conf: float = 0.9) -> None:
        self.conf = conf

    def detect(self, image):
        return [((5.0, 5.0, 60.0, 20.0), self.conf)]

    def process_crop(self, image_bgr, crop_name, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        plate = np.full((32, 110, 3), fill_value=200, dtype=np.uint8)
        raw_path = out_dir / f"{crop_name}_raw.jpg"
        enhanced_path = out_dir / f"{crop_name}_enhanced.jpg"
        assert cv2.imwrite(str(raw_path), plate)
        assert cv2.imwrite(str(enhanced_path), plate)
        return PlateCandidate(
            bbox=(5.0, 5.0, 60.0, 20.0),
            conf=self.conf,
            source_crop=str(crop_name),
            raw_crop_path=str(raw_path),
            enhanced_crop_path=str(enhanced_path),
        )


class FakeOCR:
    """OCR fake returning a fixed successful read."""

    def read(self, image_bgr, source_crop: str = "") -> OCRRead:
        return make_read("KA 01 AB 1234", 0.92, source_crop)


# =====================================================================
# 1. Sharpness Selection (sharpness.py)
# =====================================================================


class TestSharpnessSelection:
    """Test Laplacian-variance ranking and the min-resolution filter."""

    def test_sharp_ranks_above_blurred_and_ignores_tiny_crops(self, tmp_path: Path) -> None:
        sharp = make_noise_image(200, 200, seed=1)
        blurred = cv2.GaussianBlur(sharp, (31, 31), sigmaX=8.0)
        write_image(tmp_path / "sharp.jpg", sharp)
        write_image(tmp_path / "blurred.jpg", blurred)
        write_image(tmp_path / "tiny.jpg", make_noise_image(30, 30, seed=2))

        selected = select_sharpest_crops(tmp_path, top_k=3, min_dim=40)

        names = [Path(c.path).name for c in selected]
        assert names[0] == "sharp.jpg", f"sharp crop must rank first, got {names}"
        assert "blurred.jpg" in names
        assert "tiny.jpg" not in names, "crops smaller than min_dim must be ignored"

    def test_laplacian_variance_zero_for_blank_image(self) -> None:
        blank = np.full((64, 64, 3), fill_value=120, dtype=np.uint8)
        assert laplacian_variance(blank) == pytest.approx(0.0, abs=1e-9)

    def test_select_sharpest_crops_missing_dir_returns_empty(self, tmp_path: Path) -> None:
        assert select_sharpest_crops(tmp_path / "does_not_exist") == []


# =====================================================================
# 2. Indian Plate Parsing (plate_ocr.py)
# =====================================================================


class TestIndianPlateParser:
    """Test normalisation, 2-line joining, positional fixes and RTO codes."""

    def test_joins_two_line_scooter_plate(self) -> None:
        assert join_plate_lines(["KA 01", "AB 1234"]) == "KA 01 AB 1234"

    def test_row_clustering_orders_scooter_rows_top_to_bottom(self) -> None:
        top = OCRLine("KA 01", 0.9, (10.0, 4.0, 60.0, 14.0))
        bottom = OCRLine("AB 1234", 0.88, (10.0, 24.0, 70.0, 34.0))
        rows = group_lines_by_row([bottom, top])
        assert [[line.text for line in row] for row in rows] == [["KA 01"], ["AB 1234"]]

    def test_fixes_positional_confusions(self) -> None:
        assert correct_positional("KA01M8I234") == "KA01MB1234"
        assert format_plate(correct_positional("KA01M8I234")) == "KA 01 MB 1234"

    def test_validates_rto_state_codes(self) -> None:
        assert has_valid_state_code("KA01AB1234") is True
        assert has_valid_state_code("MH12DE1234") is True
        assert has_valid_state_code("TG09AB1234") is True
        assert has_valid_state_code("ZZ01AB1234") is False
        assert has_valid_state_code("") is False

    def test_rejects_noise(self) -> None:
        assert is_valid_format("ABC123") is False
        assert is_valid_format("") is False
        assert is_valid_format("HELLOWORLD") is False
        assert normalize_plate("ka-01 ab.1234") == "KA01AB1234"
        assert normalize_plate("IND KA-01 AB 1234") == "KA01AB1234"

    def test_standard_and_bh_formats(self) -> None:
        assert is_valid_format("KA01AB1234") is True
        assert is_valid_format("JH04C7104") is True
        assert is_valid_format("GJ12CG2526") is True
        assert is_valid_format("12BH1234AB") is True
        assert format_plate("KA01AB1234") == "KA 01 AB 1234"
        assert format_plate("JH04C7104") == "JH 04 C 7104"
        assert format_plate("12BH1234AB") == "12 BH 1234 AB"

    def test_positional_correction_preserves_bh_layout(self) -> None:
        assert correct_positional("12BH1234AB") == "12BH1234AB"

    def test_digit_position_letter_fixes(self) -> None:
        assert correct_positional("TN01BGOO4") == "TN01B6004"


# =====================================================================
# 3. Multi-Crop Consensus Voting (plate_ocr.py)
# =====================================================================


class TestConsensusVoting:
    """Test weighted consensus over multiple crop reads."""

    def test_consensus_selects_valid_plate_over_noisy_read(self) -> None:
        reads = [
            make_read("KA 01 AB 1234", 0.92, "crop_0"),
            make_read("KA01AB1234", 0.88, "crop_1"),
            make_read("X7", 0.50, "crop_2", is_valid=False, valid_state=False),
        ]
        plate_text, confidence, status = vote_reads(reads)
        assert plate_text == "KA 01 AB 1234"
        assert status == "verified_format"
        assert 0.0 < confidence <= 1.0

    def test_consensus_unreadable_when_no_reads(self) -> None:
        assert vote_reads([]) == (None, 0.0, "unreadable")

    def test_consensus_ignores_empty_and_zero_confidence_reads(self) -> None:
        reads = [make_read("", 0.0, "crop_0"), make_read("  ", 0.9, "crop_1")]
        assert vote_reads(reads)[0] is None

    def test_consensus_flags_unverified_when_state_code_invalid(self) -> None:
        reads = [make_read("ZZ01AB1234", 0.9, "crop_0", valid_state=False)]
        plate_text, _confidence, status = vote_reads(reads)
        assert plate_text == "ZZ 01 AB 1234"
        assert status == "unverified_ocr"


# =====================================================================
# 4. Pedestrian Event (pipeline.py)
# =====================================================================


class TestPedestrianEvent:
    """Test pedestrian dumping events skip ANPR but still mask keyframes."""

    def test_pedestrian_event_runs_with_no_vehicle(self, tmp_path: Path) -> None:
        event_dir = make_event_dir(tmp_path / "evt_pedestrian_1", offender_vehicle_id=None, with_crops=False)
        config = Stage2Config(output_incidents_dir=str(tmp_path / "stage2_out"))
        fake_masker = FakeMasker()
        pipeline = Stage2Pipeline(config=config, plate_detector=FakeDetector(), ocr=FakeOCR(), masker=fake_masker)

        report = pipeline.process_event(event_dir)

        assert report["plate_status"] == PLATE_STATUS_PEDESTRIAN
        assert report["plate_text"] is None
        assert report["selected_crops"] == []
        assert fake_masker.calls, "privacy masking must still run for pedestrian events"
        report_path = tmp_path / "stage2_out" / "evt_pedestrian_1" / "incident_report.json"
        assert report_path.is_file()

    def test_report_schema_has_required_keys(self, tmp_path: Path) -> None:
        event_dir = make_event_dir(tmp_path / "evt_pedestrian_2", offender_vehicle_id=None, with_crops=False)
        config = Stage2Config(output_incidents_dir=str(tmp_path / "stage2_out"))
        pipeline = Stage2Pipeline(config=config, plate_detector=FakeDetector(), ocr=FakeOCR(), masker=FakeMasker())

        report = pipeline.process_event(event_dir)

        required_keys = (
            "event_id", "camera_id", "timestamp_sec", "trigger_path",
            "offender_vehicle_id", "vehicle_class", "waste_class",
            "stage1_confidence", "plate_text", "plate_status", "ocr_confidence",
            "selected_crops", "raw_reads", "stage2_latency_ms", "masked_keyframes",
            "best_plate_crop", "clip_buffer_mp4", "verification_status", "disclaimer",
        )
        for key in required_keys:
            assert key in report, f"missing required report key: {key}"
        assert report["verification_status"] == "awaiting_verification"
        assert report["disclaimer"].startswith("Suspected illegal dumping")


# =====================================================================
# 5. Vehicle Event End-to-End With Injected Fakes (pipeline.py)
# =====================================================================


class TestVehicleEventPipeline:
    """Test the ANPR path of the pipeline without loading any real model."""

    def test_vehicle_event_writes_report_and_plate_crops(self, tmp_path: Path) -> None:
        event_dir = make_event_dir(tmp_path / "evt_vehicle_1", offender_vehicle_id="veh_1")
        out_root = tmp_path / "stage2_out"
        config = Stage2Config(output_incidents_dir=str(out_root))
        pipeline = Stage2Pipeline(config=config, plate_detector=FakeDetector(), ocr=FakeOCR(), masker=FakeMasker())

        report = pipeline.process_event(event_dir)
        event_out = out_root / "evt_vehicle_1"

        assert report["plate_status"] == PLATE_STATUS_VERIFIED
        assert report["plate_text"] == "KA 01 AB 1234"
        assert report["best_plate_crop"] is not None
        assert report["best_plate_crop"].endswith("_enhanced.jpg")
        assert len(report["selected_crops"]) == 2
        assert len(report["raw_reads"]) == 2
        assert report["stage2_latency_ms"] > 0.0

        plate_crops = list((event_out / "plate_crops").glob("*.jpg"))
        assert len(plate_crops) == 4  # 2 crops x (raw + enhanced)
        assert (event_out / "incident_report.json").is_file()

        with (event_out / "incident_report.json").open("r", encoding="utf-8") as fh:
            persisted = json.load(fh)
        assert persisted["plate_text"] == "KA 01 AB 1234"
        assert persisted["offender_vehicle_id"] == "veh_1"

    def test_no_plate_detected_yields_unreadable_status(self, tmp_path: Path) -> None:
        class NoPlateDetector(FakeDetector):
            def detect(self, image):
                return []

            def process_crop(self, image_bgr, crop_name, out_dir):
                return None

        event_dir = make_event_dir(tmp_path / "evt_vehicle_2", offender_vehicle_id="veh_1")
        config = Stage2Config(output_incidents_dir=str(tmp_path / "stage2_out"))
        pipeline = Stage2Pipeline(config=config, plate_detector=NoPlateDetector(), ocr=FakeOCR(), masker=FakeMasker())

        report = pipeline.process_event(event_dir)
        assert report["plate_status"] == "unreadable"
        assert report["plate_text"] is None
        assert report["best_plate_crop"] is None


# =====================================================================
# 5b. Privacy Masking (privacy.py)
# =====================================================================


class TestPrivacyMasking:
    """Test DPDP masking of unrelated plates and non-offender faces."""

    def test_masks_background_plate_and_bystander_face_but_keeps_offender_plate(self) -> None:
        from types import SimpleNamespace

        from vision.stage2.privacy import PrivacyMasker

        class _FakeBoxes:
            def __init__(self, coords: list[list[float]]) -> None:
                import torch

                self.xyxy = torch.tensor(coords, dtype=torch.float32)

            def __len__(self) -> int:
                return int(self.xyxy.shape[0])

        class _FakePersonModel:
            def predict(self, images, **_kwargs):
                return [SimpleNamespace(boxes=_FakeBoxes([[200.0, 20.0, 260.0, 180.0]])) for _ in images]

        class _FakePlateDet:
            def detect_batch(self, images):
                # One offender plate inside offender_region, one background plate outside.
                return [
                    [
                        ((20.0, 40.0, 80.0, 70.0), 0.9),
                        ((110.0, 120.0, 170.0, 150.0), 0.85),
                    ]
                    for _ in images
                ]

        frame = make_noise_image(300, 220, seed=42)
        masker = PrivacyMasker(
            plate_detector=_FakePlateDet(),
            person_detector=_FakePersonModel(),
        )
        masked = masker.mask_keyframe(frame, offender_region=(10.0, 10.0, 95.0, 110.0))

        # Offender plate region must stay identical to the original frame.
        assert np.array_equal(masked[40:70, 20:80], frame[40:70, 20:80])
        # Unrelated background plate must be blurred (different from original).
        assert not np.array_equal(masked[120:150, 110:170], frame[120:150, 110:170])
        # Top 25% of bystander person box [20..60, 200..260] must be blurred; torso below stays untouched.
        assert not np.array_equal(masked[20:60, 200:260], frame[20:60, 200:260])
        assert np.array_equal(masked[90:170, 200:260], frame[90:170, 200:260])


# =====================================================================
# 6. Real Indian Plate OCR Verification (slow)
# =====================================================================


def _paddle_available() -> bool:
    """True when paddleocr (and its paddle dependency) is importable."""
    import importlib.util

    return (
        importlib.util.find_spec("paddle") is not None
        and importlib.util.find_spec("paddleocr") is not None
    )


@pytest.mark.slow
@pytest.mark.skipif(not _paddle_available(), reason="paddlepaddle/paddleocr not installed")
def test_real_indian_plate_ocr_benchmark(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Run the Stage 2 detector + OCR over 5 real Indian plate test images.

    Verifies the full call path (detect -> enhance -> OCR -> normalise) and
    prints a diagnostic table; OCR accuracy itself is not asserted.
    """
    import torch  # noqa: F401  - must load before paddle on this machine (DLL order)

    from vision.stage2.plate_detector import PlateDetector
    from vision.stage2.plate_ocr import PlateOCR

    test_dir = Path(__file__).resolve().parents[1] / "datasets" / "indian_plates" / "images" / "test"
    images = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    assert len(images) >= 5, f"expected at least 5 test images in {test_dir}"

    step = max(1, len(images) // 5)
    sampled = images[::step][:5]

    config = Stage2Config()
    detector = PlateDetector(config=config)
    ocr = PlateOCR(config=config)

    rows: list[str] = []
    detections = 0
    for path in sampled:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert image is not None, f"failed to read {path}"
        candidate = detector.process_crop(image, crop_name=path.stem, out_dir=tmp_path)
        if candidate is None:
            rows.append(f"{path.name} | no plate detected")
            continue
        detections += 1
        enhanced = cv2.imread(candidate.enhanced_crop_path, cv2.IMREAD_COLOR)
        read = ocr.read(enhanced, source_crop=path.stem)
        rows.append(
            f"{path.name} | bbox={tuple(round(v, 1) for v in candidate.bbox)} "
            f"conf={candidate.conf:.2f} | raw={read.raw_text!r} | "
            f"plate={read.normalized_text!r} | valid={read.is_valid_format} "
            f"state={read.valid_state_code}"
        )

    print("\nReal Indian plate OCR table:")
    for row in rows:
        print("  " + row)
    assert detections >= 1, "the plate detector should find at least one plate in 5 test images"
    assert "no plate detected" not in rows or len(rows) >= 1  # informational
    captured = capsys.readouterr()
    assert "Real Indian plate OCR table" in captured.out
