"""Phase 6 integration tests: live bridge, demo scenario, charts, offline mode.

Covers:
1. ``CivicSweepLiveRunner`` Stage 1 -> Stage 2 -> FastAPI handoff (fake models).
2. ``verify_cleanup_from_video`` resolving an incident on a clean frame.
3. ``demo.run_demo_scenario`` executing all five beats against a live app.
4. ``CIVICSWEEP_OFFLINE=1`` keeping routing fully functional without network.
5. ``demo.generate_pitch_charts`` producing valid, non-empty PNGs.
6. The guarded ``POST /api/demo/reset`` endpoint.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REAL_REPORT = ROOT / "outputs" / "stage2_incidents" / "evt_4_person_1" / "incident_report.json"


# =====================================================================
# Helpers
# =====================================================================


def png_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) straight from the PNG IHDR chunk."""
    with path.open("rb") as fh:
        header = fh.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"{path} is not a PNG file")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


@pytest.fixture()
def live_backend(tmp_path):
    """Start a real uvicorn server with an isolated temp DB; yield its base URL."""
    import socket
    import threading
    import time

    import httpx
    import uvicorn

    from backend.app import create_app

    db_path = tmp_path / "phase6_demo.db"
    app = create_app(db_path=str(db_path), allow_network=False)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(128)

    config = uvicorn.Config(app, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            if httpx.get(f"{base_url}/api/health", timeout=2.0).status_code == 200:
                break
        except Exception:
            time.sleep(0.2)
    else:  # pragma: no cover - startup failure
        raise RuntimeError("live backend did not start")

    yield base_url

    server.should_exit = True
    thread.join(timeout=10)
    try:
        sock.close()
    except OSError:
        pass


class FakeStage1:
    """Minimal Stage 1 stand-in that exports one handoff directory."""

    def __init__(self, event_dir: Path) -> None:
        self.event_dir = event_dir
        self.calls = 0

    def process_frame(self, frame, frame_idx, timestamp_sec, annotate=False, fps_display=0.0):
        self.calls += 1
        exported = [self.event_dir] if frame_idx == 0 else []
        return {
            "events": [],
            "exported_dirs": exported,
            "persons": [],
            "vehicles": [],
            "wastes": [],
            "kinematics": {},
            "annotated_frame": None,
        }


class FakeStage2:
    """Minimal Stage 2 stand-in that writes a real incident_report.json."""

    def __init__(self, output_dir: Path, report: dict[str, Any]) -> None:
        self.output_dir = output_dir
        self.report = report
        self.processed: list[Path] = []

    def process_event(self, event_dir) -> dict[str, Any]:
        event_dir = Path(event_dir)
        self.processed.append(event_dir)
        out_dir = self.output_dir / event_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "incident_report.json").write_text(
            json.dumps(self.report, indent=2), encoding="utf-8"
        )
        return self.report


def make_event_dir(tmp_path: Path, event_id: str = "evt_phase6_test") -> Path:
    """Create a Stage 1 handoff directory with an event.json."""
    event_dir = tmp_path / "stage1_events" / event_id
    (event_dir / "keyframes").mkdir(parents=True, exist_ok=True)
    frame = np.full((120, 160, 3), 64, dtype=np.uint8)
    cv2.imwrite(str(event_dir / "keyframes" / "pre_throw.jpg"), frame)
    (event_dir / "event.json").write_text(
        json.dumps(
            {
                "event_id": event_id,
                "camera_id": "CAM_08",
                "timestamp_sec": 0.4,
                "trigger_frame_idx": 4,
                "trigger_path": "active_toss",
                "confidence": 0.92,
                "offender_person_id": "person_1",
                "offender_vehicle_id": "veh_1",
                "vehicle_class": "motorcycle",
                "waste_class": "waste_pile",
                "roi_polygon": [[10.0, 50.0], [150.0, 50.0], [150.0, 118.0], [10.0, 118.0]],
                "keyframes": {},
                "offender_vehicle_crops": [],
                "clip_buffer": "clip_buffer.mp4",
            }
        ),
        encoding="utf-8",
    )
    return event_dir


def make_report() -> dict[str, Any]:
    return {
        "event_id": "evt_phase6_test",
        "camera_id": "CAM_08",
        "timestamp_sec": 0.4,
        "trigger_path": "active_toss",
        "offender_vehicle_id": "veh_1",
        "vehicle_class": "motorcycle",
        "waste_class": "waste_pile",
        "stage1_confidence": 0.92,
        "plate_text": "KA 01 AB 1234",
        "plate_status": "verified_format",
        "ocr_confidence": 0.92,
        "selected_crops": [],
        "raw_reads": [],
        "stage2_latency_ms": 12.5,
        "masked_keyframes": {},
        "best_plate_crop": None,
        "clip_buffer_mp4": None,
        "verification_status": "awaiting_verification",
    }


def write_video(path: Path, frames: int = 30, size: tuple[int, int] = (160, 120)) -> Path:
    """Write a small deterministic MP4 clip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size)
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), 40 + i, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


# =====================================================================
# 1. Live runner: Stage 1 -> Stage 2 -> FastAPI ingest
# =====================================================================


def test_live_runner_ingests_event_through_stage2(live_backend, tmp_path):
    """A Stage 1 export triggers Stage 2 and a real backend ingest."""
    import httpx

    from pipeline.live_runner import CivicSweepLiveRunner

    event_dir = make_event_dir(tmp_path)
    stage1 = FakeStage1(event_dir)
    stage2 = FakeStage2(tmp_path / "stage2_incidents", make_report())

    runner = CivicSweepLiveRunner(
        api_url=live_backend,
        camera_id="CAM_08",
        stage1=stage1,
        stage2=stage2,
        # Point the runner at the isolated folder so it POSTs the incident
        # report Stage 2 actually wrote to disk.
        stage2_output_dir=str(tmp_path / "stage2_incidents"),
    )
    try:
        result = runner.handle_event_dir(event_dir)
    finally:
        runner.close()

    assert stage2.processed == [event_dir]
    # The payload came from the on-disk incident_report.json.
    on_disk = json.loads(
        (tmp_path / "stage2_incidents" / "evt_phase6_test" / "incident_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert on_disk["plate_text"] == "KA 01 AB 1234"
    incident = result["incident"]
    assert incident["camera_id"] == "CAM_08"
    assert incident["event_id"] == "evt_phase6_test"
    assert incident["plate_text"] == "KA 01 AB 1234"
    assert incident["severity_tier"] in ("low", "medium", "critical")

    # The incident is really persisted in the backend.
    fetched = httpx.get(
        f"{live_backend}/api/incidents/evt_phase6_test", timeout=10.0
    )
    assert fetched.status_code == 200
    assert fetched.json()["incident"]["camera_id"] == "CAM_08"


def test_live_runner_downscales_frames_and_honours_stride(tmp_path):
    """Oversized frames are downscaled to max width 1280 once, stride is honoured."""
    from pipeline.live_runner import CivicSweepLiveRunner, downscale_frame

    wide = np.zeros((720, 1920, 3), dtype=np.uint8)
    small = downscale_frame(wide, 1280)
    assert small.shape[1] == 1280
    assert small.shape[0] == 480  # aspect ratio preserved
    # A frame that already fits is returned untouched (same object).
    narrow = np.zeros((480, 640, 3), dtype=np.uint8)
    assert downscale_frame(narrow, 1280) is narrow

    class CountingStage1:
        def __init__(self):
            self.widths = []

        def process_frame(self, frame, frame_idx, timestamp_sec, annotate=False, fps_display=0.0):
            self.widths.append(frame.shape[1])
            return {"events": [], "exported_dirs": [], "wastes": []}

    stage1 = CountingStage1()
    runner = CivicSweepLiveRunner(api_url="http://127.0.0.1:1", stage1=stage1, frame_stride=2)
    video = write_video(tmp_path / "wide.mp4", frames=10, size=(1920, 1080))
    try:
        runner.run_source(str(video))
    finally:
        runner.close()
    assert stage1.widths, "no frames were processed"
    assert all(w <= 1280 for w in stage1.widths)
    assert len(stage1.widths) == 5  # stride 2 over 10 frames


def test_live_runner_uses_isolated_output_dirs(tmp_path, monkeypatch):
    """--stage1-output-dir / --stage2-output-dir keep rehearsals out of outputs/."""
    from vision.stage1 import pipeline as stage1_pipeline
    from vision.stage2 import pipeline as stage2_pipeline

    from pipeline.live_runner import CivicSweepLiveRunner

    captured: dict[str, Any] = {}

    class FakeStage1Pipeline:
        def __init__(self, config=None, load_models=False):
            captured["stage1"] = config

    class FakeStage2Pipeline:
        def __init__(self, config=None):
            captured["stage2"] = config

    monkeypatch.setattr(stage1_pipeline, "Stage1Pipeline", FakeStage1Pipeline)
    monkeypatch.setattr(stage2_pipeline, "Stage2Pipeline", FakeStage2Pipeline)

    runner = CivicSweepLiveRunner(
        api_url="http://127.0.0.1:1",
        stage1_output_dir=str(tmp_path / "s1"),
        stage2_output_dir=str(tmp_path / "s2"),
    )
    try:
        assert runner.stage1 is not None
        assert runner.stage2 is not None
    finally:
        runner.close()

    assert captured["stage1"].output_events_dir == str(tmp_path / "s1")
    assert captured["stage2"].output_incidents_dir == str(tmp_path / "s2")
    assert captured["stage1"].camera_id == "CAM_01"


# =====================================================================
# 2. AI cleanup verification
# =====================================================================


def test_verify_cleanup_from_video_resolves_clean_incident(live_backend, tmp_path):
    """A clean post-cleanup frame resolves the incident via camera_ai."""
    import httpx

    from pipeline.live_runner import CivicSweepLiveRunner

    # Create the incident first.
    response = httpx.post(
        f"{live_backend}/api/incidents/ingest",
        json={
            "event_id": "evt_cleanup_test",
            "camera_id": "CAM_08",
            "trigger_path": "active_toss",
            "waste_class": "waste_pile",
            "stage1_confidence": 0.9,
            "waste_boxes": [[0.12, 0.50, 0.86, 0.94]],
        },
        timeout=15.0,
    )
    assert response.status_code == 200

    clean_video = write_video(tmp_path / "cleanup.mp4", frames=20)

    runner = CivicSweepLiveRunner(
        api_url=live_backend,
        camera_id="CAM_08",
        waste_model_path="models/trained/waste_yolo26s.pt",
    )
    # No waste is present in the synthetic clip -> zero detections.
    runner.detect_waste_boxes = lambda frame: []  # type: ignore[assignment]
    try:
        measurement = runner.verify_cleanup_from_video(
            cleanup_video=str(clean_video),
            incident_id="evt_cleanup_test",
            camera_id="CAM_08",
        )
    finally:
        runner.close()

    assert measurement["is_clean"] is True
    assert measurement["coverage_pct"] == 0.0
    assert measurement["resolved"] is True
    assert measurement["incident"]["cleanup_status"] == "resolved"
    assert measurement["incident"]["verified_by"] == "camera_ai"

    fetched = httpx.get(
        f"{live_backend}/api/incidents/evt_cleanup_test", timeout=10.0
    ).json()["incident"]
    assert fetched["cleanup_status"] == "resolved"
    assert fetched["post_cleanup_coverage_pct"] == pytest.approx(0.0)


def test_verify_cleanup_does_not_resolve_when_waste_remains(live_backend, tmp_path):
    """Residual waste above the 5 % threshold keeps the incident queued."""
    import httpx

    from pipeline.live_runner import CivicSweepLiveRunner

    httpx.post(
        f"{live_backend}/api/incidents/ingest",
        json={
            "event_id": "evt_dirty_test",
            "camera_id": "CAM_08",
            "trigger_path": "active_toss",
            "waste_class": "waste_pile",
            "stage1_confidence": 0.9,
            "waste_boxes": [[0.12, 0.50, 0.86, 0.94]],
        },
        timeout=15.0,
    )
    video = write_video(tmp_path / "dirty.mp4", frames=20)

    runner = CivicSweepLiveRunner(api_url=live_backend, camera_id="CAM_08")
    # A big box inside the CAM_08 ROI -> large ground-plane coverage.
    runner.detect_waste_boxes = lambda frame: [[10.0, 50.0, 150.0, 118.0]]  # type: ignore[assignment]
    try:
        measurement = runner.verify_cleanup_from_video(
            cleanup_video=str(video),
            incident_id="evt_dirty_test",
            camera_id="CAM_08",
        )
    finally:
        runner.close()

    assert measurement["coverage_pct"] > 5.0
    assert measurement["is_clean"] is False
    assert measurement["resolved"] is False
    fetched = httpx.get(
        f"{live_backend}/api/incidents/evt_dirty_test", timeout=10.0
    ).json()["incident"]
    assert fetched["cleanup_status"] == "queued"


# =====================================================================
# 3. Demo scenario: all five beats against a live app
# =====================================================================


def test_demo_scenario_rehearsal_fast_runs_all_five_beats(live_backend):
    """--mode rehearsal --fast completes every beat with the expected effects."""
    from demo.run_demo_scenario import DemoScenario

    scenario = DemoScenario(api_url=live_backend, mode="rehearsal", fast=True)
    try:
        results = scenario.run()
    finally:
        scenario.close()

    beats = {r.beat: r for r in results}
    assert set(beats) == {
        "setup",
        "passerby",
        "dumping",
        "rerouting",
        "verification",
        "cleanup",
    }
    for name, result in beats.items():
        assert result.ok, f"beat {name} failed: {result.detail}"

    # Beat 2 escalated to CRITICAL.
    critical = beats["dumping"].data["incident"]
    assert critical["severity_tier"] == "critical"
    assert float(critical["severity_score"]) >= 75.0

    # The dashboard received the live WebSocket events (toast + route updates).
    assert scenario.observer is not None, "the live dashboard socket did not connect"
    seen = scenario.observer.types()
    assert "incident_created" in seen
    assert "route_updated" in seen
    assert "incident_resolved" in seen

    # Beat 3 promoted the critical incident to the front of its truck's route.
    rerouting = beats["rerouting"].data
    assert rerouting["after"], "no stops in the rerouted plan"
    assert rerouting["after"][0] == "evt_4_person_1"
    assert rerouting["before"] != rerouting["after"]

    # Beat 4 recorded the human decision.
    assert beats["verification"].data["incident"]["verification_status"] == "verified"

    # Beat 5 resolved it through camera_ai and removed it from the fleet plan.
    cleanup = beats["cleanup"].data
    assert cleanup["coverage_pct"] == 0.0
    assert cleanup["incident"]["cleanup_status"] == "resolved"
    assert cleanup["incident"]["verified_by"] == "camera_ai"
    remaining = [
        stop["incident_id"]
        for route in cleanup["routes"].get("routes", [])
        for stop in route.get("stops", [])
    ]
    assert "evt_4_person_1" not in remaining


def test_demo_scenario_cli_module_runs(live_backend):
    """The module entry point (`python -m demo.run_demo_scenario`) works."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "demo.run_demo_scenario",
            "--mode",
            "rehearsal",
            "--fast",
            "--api-url",
            live_backend,
            "--json",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = completed.stdout.split("---JSON---", 1)[1]
    results = json.loads(payload)
    assert len(results) == 6
    assert all(r["ok"] for r in results)


# =====================================================================
# 4. Offline mode
# =====================================================================


def test_offline_flag_keeps_routing_fully_functional(monkeypatch):
    """CIVICSWEEP_OFFLINE=1 routes 100 % without any network call."""
    import backend.routing.osrm_client as osrm_module
    from backend.routing.osrm_client import OSRMClient
    from backend.routing.seed_bengaluru import DEPOT, TRUCKS, camera_by_id
    from backend.routing.vrp_solver import IncidentStop, solve_cvrp

    monkeypatch.setenv("CIVICSWEEP_OFFLINE", "1")

    def explode(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("network access attempted while offline")

    monkeypatch.setattr(osrm_module.urllib.request, "urlopen", explode)

    client = OSRMClient(allow_network=True)
    assert client.allow_network is False

    locations = [(DEPOT["lat"], DEPOT["lon"])] + [
        (camera_by_id(f"CAM_{i:02d}")["lat"], camera_by_id(f"CAM_{i:02d}")["lon"])
        for i in range(1, 9)
    ]
    matrix = client.matrix(locations)
    assert len(matrix["durations_min"]) == 9
    assert client.last_source in ("cache", "haversine_fallback")

    stops = [
        IncidentStop(
            incident_id="offline_crit",
            camera_id="CAM_08",
            location_name="Silk Board Junction",
            lat=camera_by_id("CAM_08")["lat"],
            lon=camera_by_id("CAM_08")["lon"],
            severity_score=90.0,
            severity_tier="critical",
            estimated_waste_kg=800.0,
        ),
        IncidentStop(
            incident_id="offline_low",
            camera_id="CAM_04",
            location_name="Koramangala 80ft Road",
            lat=camera_by_id("CAM_04")["lat"],
            lon=camera_by_id("CAM_04")["lon"],
            severity_score=25.0,
            severity_tier="low",
            estimated_waste_kg=300.0,
        ),
    ]
    result = solve_cvrp(stops, TRUCKS, DEPOT, client=client, time_limit_s=1.0)
    visited = [s["incident_id"] for r in result["routes"] for s in r["stops"]]
    assert "offline_crit" in visited
    assert result["deferred"] == []


def test_offline_app_serves_routes_without_network(monkeypatch, tmp_path):
    """The FastAPI app routes correctly with CIVICSWEEP_OFFLINE=1."""
    import backend.routing.osrm_client as osrm_module
    from fastapi.testclient import TestClient

    from backend.app import create_app

    monkeypatch.setenv("CIVICSWEEP_OFFLINE", "1")

    def explode(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("network access attempted while offline")

    monkeypatch.setattr(osrm_module.urllib.request, "urlopen", explode)

    app = create_app(db_path=str(tmp_path / "offline.db"), allow_network=True)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        response = client.post(
            "/api/incidents/ingest",
            json={
                "event_id": "offline_incident",
                "camera_id": "CAM_08",
                "trigger_path": "active_toss",
                "waste_class": "waste_pile",
                "stage1_confidence": 0.9,
                "waste_boxes": [[0.12, 0.50, 0.86, 0.94]],
            },
        )
        assert response.status_code == 200
        routes = client.get("/api/fleet/routes").json()["routes"]
        visited = [
            stop["incident_id"] for route in routes["routes"] for stop in route["stops"]
        ]
        assert "offline_incident" in visited


# =====================================================================
# 5. Pitch charts
# =====================================================================


def test_pitch_chart_generator_produces_valid_pngs(tmp_path):
    """Both pitch charts are generated, non-empty and readable as PNGs."""
    from demo.generate_pitch_charts import generate_all

    paths = generate_all(output_dir=tmp_path / "charts")

    for key in ("routing_comparison", "system_latency_architecture"):
        path = paths[key]
        assert path.exists(), f"{key} was not generated"
        assert path.stat().st_size > 5_000, f"{key} is suspiciously small"
        width, height = png_dimensions(path)
        assert width >= 1500 and height >= 900, f"{key} is not high resolution"

    # The routing chart is rendered from the real benchmark numbers.
    from demo.generate_pitch_charts import load_benchmark

    benchmark = load_benchmark()
    assert benchmark["dynamic_total_distance_km"] < benchmark["fixed_total_distance_km"]
    assert benchmark["dynamic_critical_within_60min_pct"] >= benchmark[
        "fixed_critical_within_60min_pct"
    ]


def test_pitch_charts_exist_in_outputs():
    """The committed pitch-deck charts are present and non-empty."""
    from demo.generate_pitch_charts import LATENCY_CHART, ROUTING_CHART

    for path in (ROUTING_CHART, LATENCY_CHART):
        assert path.exists(), f"{path} missing - run `python -m demo.generate_pitch_charts`"
        assert path.stat().st_size > 5_000
        png_dimensions(path)


# =====================================================================
# 6. Demo reset endpoint (guarded)
# =====================================================================


def test_demo_reset_requires_demo_mode(tmp_path):
    """Without CIVICSWEEP_DEMO_MODE the reset endpoint is invisible (404)."""
    from fastapi.testclient import TestClient

    from backend.app import create_app

    app = create_app(db_path=str(tmp_path / "noguard.db"), allow_network=False)
    with TestClient(app) as client:
        client.post(
            "/api/incidents/ingest",
            json={
                "event_id": "guard_incident",
                "camera_id": "CAM_02",
                "trigger_path": "active_toss",
                "stage1_confidence": 0.8,
            },
        )
        assert client.post("/api/demo/reset").status_code == 404
        assert client.get("/api/incidents").json()["count"] == 1


def test_demo_reset_wipes_and_reseeds_when_enabled(monkeypatch, tmp_path):
    """With CIVICSWEEP_DEMO_MODE=1 the reset endpoint clears incidents."""
    from fastapi.testclient import TestClient

    from backend.app import create_app

    monkeypatch.setenv("CIVICSWEEP_DEMO_MODE", "1")
    app = create_app(db_path=str(tmp_path / "guard.db"), allow_network=False)
    with TestClient(app) as client:
        client.post(
            "/api/incidents/ingest",
            json={
                "event_id": "reset_incident",
                "camera_id": "CAM_02",
                "trigger_path": "active_toss",
                "stage1_confidence": 0.8,
            },
        )
        assert client.get("/api/incidents").json()["count"] == 1

        response = client.post("/api/demo/reset")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "reset"
        assert body["db"]["incidents"] == 0
        assert body["db"]["cameras"] == 8
        assert body["db"]["trucks"] == 2
        assert client.get("/api/incidents").json()["count"] == 0


# =====================================================================
# 7. Demo assets
# =====================================================================


def test_verified_stage2_report_is_available():
    """The rehearsal mode depends on the verified Stage 2 asset."""
    assert REAL_REPORT.exists(), f"missing verified report: {REAL_REPORT}"
    payload = json.loads(REAL_REPORT.read_text(encoding="utf-8-sig"))
    assert payload["event_id"]
    assert "plate_status" in payload


def test_live_controller_roi_loading_bom_and_polygon_alias(tmp_path, monkeypatch):
    """_roi_for_video handles UTF-8 BOM files and 'polygon' or 'roi_polygon' keys."""
    from demo import live_stage_controller as lsc

    rois_dir = tmp_path / "rois"
    rois_dir.mkdir(parents=True)
    bom_roi = rois_dir / "roi_03_vehicle.json"
    bom_roi.write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps(
            {
                "camera_id": "CAM_08",
                "polygon": [[0.1, 0.5], [0.9, 0.5], [0.9, 0.9], [0.1, 0.9]],
            }
        ).encode("utf-8")
    )
    monkeypatch.setattr(lsc, "DEMO_DATA_DIR", tmp_path)
    cam_id, poly = lsc._roi_for_video(Path("03_vehicle_dump.mp4"))
    assert cam_id == "CAM_08"
    assert len(poly) == 4
    assert poly[0] == [0.1, 0.5]


def test_verify_cleanup_unopened_video_never_resolves(live_backend, tmp_path):
    """A missing/corrupt cleanup video (0 sampled frames) must not resolve an incident."""
    import httpx
    from pipeline.live_runner import CivicSweepLiveRunner

    httpx.post(
        f"{live_backend}/api/incidents/ingest",
        json={
            "event_id": "evt_missing_cleanup_vid",
            "camera_id": "CAM_08",
            "trigger_path": "active_toss",
            "waste_class": "waste_pile",
            "stage1_confidence": 0.9,
            "waste_boxes": [[0.12, 0.50, 0.86, 0.94]],
        },
        timeout=15.0,
    )
    runner = CivicSweepLiveRunner(api_url=live_backend, camera_id="CAM_08")
    try:
        measurement = runner.verify_cleanup_from_video(
            cleanup_video=str(tmp_path / "does_not_exist.mp4"),
            incident_id="evt_missing_cleanup_vid",
            camera_id="CAM_08",
        )
    finally:
        runner.close()

    assert measurement["samples"] == 0
    assert measurement["is_clean"] is False
    assert measurement["resolved"] is False
