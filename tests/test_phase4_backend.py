"""Phase 4 backend tests: severity engine, seed data, OSRM fallback, OR-Tools CVRP,
SQLite repositories, FastAPI REST + WebSocket app, and fixed-vs-dynamic routing benchmark.

All network-touching components are exercised in offline mode so the suite is
deterministic and passes with zero connectivity.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REAL_REPORT = ROOT / "outputs" / "stage2_incidents" / "evt_4_person_1" / "incident_report.json"


# =====================================================================
# Helpers
# =====================================================================


def make_stop(incident_id, lat, lon, tier="medium", kg=300.0, score=60.0,
              camera_id="CAM_01", name="Test Zone"):
    from backend.routing.vrp_solver import IncidentStop

    return IncidentStop(
        incident_id=incident_id,
        camera_id=camera_id,
        location_name=name,
        lat=lat,
        lon=lon,
        severity_score=score,
        severity_tier=tier,
        estimated_waste_kg=kg,
    )


def offline_osrm():
    from backend.routing.osrm_client import OSRMClient

    return OSRMClient(allow_network=False)


def depot():
    from backend.routing.seed_bengaluru import DEPOT

    return DEPOT


# =====================================================================
# 1. Severity & homography coverage engine
# =====================================================================


def test_ground_plane_coverage_full_and_partial():
    from backend.severity import compute_ground_plane_coverage

    roi = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    frame = (1000, 1000)
    # Box exactly covering the ROI -> ~100 % of the ground-plane canvas.
    full = compute_ground_plane_coverage(roi, [[200, 200, 800, 800]], frame_size=frame)
    assert full == pytest.approx(100.0, abs=1.5)
    # Left half of the ROI -> ~50 %.
    half = compute_ground_plane_coverage(roi, [[200, 200, 500, 800]], frame_size=frame)
    assert half == pytest.approx(50.0, abs=2.0)
    assert half < full


def test_ground_plane_coverage_pixel_and_normalized_equivalent():
    from backend.severity import compute_ground_plane_coverage

    roi_px = [[200, 200], [800, 200], [800, 800], [200, 800]]
    roi_norm = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    frame = (1000, 1000)
    a = compute_ground_plane_coverage(roi_px, [[300, 300, 700, 700]], frame_size=frame)
    b = compute_ground_plane_coverage(roi_norm, [[300, 300, 700, 700]], frame_size=frame)
    assert a == pytest.approx(b, abs=2.0)
    # Pixel coords with no frame_size hint must still work (values > 1 -> pixels).
    c = compute_ground_plane_coverage(roi_px, [[300, 300, 700, 700]], frame_size=None)
    assert 0.0 <= c <= 100.0


def test_ground_plane_coverage_fallback_three_corner_roi():
    from backend.severity import compute_ground_plane_coverage

    # Degenerate (non-4-corner) ROI -> direct ROI-overlap ratio fallback, no crash.
    tri = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    cov = compute_ground_plane_coverage(tri, [[0, 0, 100, 100]], frame_size=(200, 200))
    assert cov == pytest.approx(50.0, abs=2.0)


def test_ground_plane_coverage_no_boxes_returns_zero():
    from backend.severity import compute_ground_plane_coverage

    roi = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    assert compute_ground_plane_coverage(roi, None, frame_size=(1000, 1000)) == 0.0
    assert compute_ground_plane_coverage(roi, [], frame_size=(1000, 1000)) == 0.0


def test_ground_plane_coverage_pixel_box_at_origin():
    from backend.severity import compute_ground_plane_coverage

    roi_px = [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]
    cov = compute_ground_plane_coverage(roi_px, [[0, 0, 500, 1000]], frame_size=(1000, 1000))
    assert cov == pytest.approx(50.0, abs=2.0)


def test_duration_score_linear_clamped():
    from backend.severity import duration_score

    assert duration_score(0.0) == pytest.approx(0.0)
    assert duration_score(6.0) == pytest.approx(50.0)
    assert duration_score(12.0) == pytest.approx(100.0)
    assert duration_score(48.0) == pytest.approx(100.0)


def test_severity_formula_and_tiers():
    from backend.severity import compute_severity, tier_for_score

    res = compute_severity(accumulation_pct=80.0, hours_uncleaned=6.0,
                           env_risk=90.0, obstruction=70.0)
    assert res["score"] == pytest.approx(72.5)
    assert res["tier"] == "medium"
    # Boundary checks.
    assert tier_for_score(75.0) == "critical"
    assert tier_for_score(74.9) == "medium"
    assert tier_for_score(45.0) == "medium"
    assert tier_for_score(44.9) == "low"
    crit = compute_severity(100.0, 12.0, 100.0, 100.0)
    assert crit["tier"] == "critical"
    low = compute_severity(10.0, 0.0, 20.0, 20.0)
    assert low["tier"] == "low"


def test_waste_kg_bounds_and_monotonic():
    from backend.severity import estimate_waste_kg

    assert estimate_waste_kg(0.0) >= 50.0
    heavy = estimate_waste_kg(100.0, "waste_pile")
    assert 50.0 <= heavy <= 1200.0
    vals = [estimate_waste_kg(a) for a in range(0, 101, 10)]
    assert vals == sorted(vals)
    assert heavy >= estimate_waste_kg(100.0, "loose_litter")


# =====================================================================
# 2. Bengaluru seed data + offline cache
# =====================================================================


def test_seed_data_counts_and_fields():
    from backend.routing.seed_bengaluru import CAMERAS, DEPOT, TRUCKS

    assert len(CAMERAS) == 8
    assert [c["camera_id"] for c in CAMERAS] == [f"CAM_{i:02d}" for i in range(1, 9)]
    for cam in CAMERAS:
        for key in ("camera_id", "name", "lat", "lon", "zone_type",
                    "default_env_risk", "default_obstruction", "roi_polygon"):
            assert key in cam
        assert 0.0 < cam["lat"] < 14.0 and 77.0 < cam["lon"] < 78.0
    assert DEPOT["lat"] == pytest.approx(12.9767)
    assert DEPOT["lon"] == pytest.approx(77.5713)
    assert len(TRUCKS) == 2
    assert {t["truck_id"] for t in TRUCKS} == {"TRUCK-01", "TRUCK-02"}
    assert all(t["capacity_kg"] == 2500 for t in TRUCKS)


def test_osrm_cache_build_offline(tmp_path):
    from backend.routing.seed_bengaluru import get_or_build_cache

    cache_path = tmp_path / "bengaluru_osrm_cache.json"
    cache = get_or_build_cache(cache_path=cache_path, allow_network=False)
    assert cache_path.exists()
    assert len(cache["location_ids"]) == 9  # depot + 8 cameras
    n = 9
    assert len(cache["duration_matrix_min"]) == n
    assert all(len(row) == n for row in cache["duration_matrix_min"])
    assert all(v >= 0.0 for row in cache["distance_matrix_km"] for v in row)
    assert cache["source"] == "haversine_fallback"
    # Reload returns the persisted cache without rebuilding.
    cache2 = get_or_build_cache(cache_path=cache_path, allow_network=False)
    assert cache2["duration_matrix_min"] == cache["duration_matrix_min"]


# =====================================================================
# 3. OSRM client offline fallback
# =====================================================================


def test_osrm_client_offline_matrix_and_geometry():
    from backend.routing.osrm_client import haversine_km, travel_time_min
    from backend.routing.seed_bengaluru import CAMERAS, DEPOT

    client = offline_osrm()
    locs = [(DEPOT["lat"], DEPOT["lon"])] + [(c["lat"], c["lon"]) for c in CAMERAS]
    mat = client.matrix(locs)
    assert len(mat["durations_min"]) == 9 and len(mat["distances_km"]) == 9
    # Off-diagonal entries strictly positive; diagonal (self-distance) is 0.
    assert all(v >= 0.0 for row in mat["durations_min"] for v in row)
    assert all(v > 0.0 for i, row in enumerate(mat["durations_min"])
               for j, v in enumerate(row) if i != j)
    assert all(v >= 0.0 for row in mat["distances_km"] for v in row)

    a, b = locs[0], locs[1]
    geom = client.route_geometry(a, b)
    assert len(geom) >= 2
    assert geom[0] == pytest.approx(list(a), abs=1e-4)
    assert geom[-1] == pytest.approx(list(b), abs=1e-4)

    # Fallback duration formula: road_factor * haversine / speed.
    d_km = haversine_km(*a, *b)
    assert travel_time_min(d_km) == pytest.approx(d_km * 1.35 / 25.0 * 60.0)


# =====================================================================
# 4. OR-Tools CVRP solver
# =====================================================================


def test_vrp_zero_incidents_idle_trucks():
    from backend.routing.vrp_solver import solve_cvrp
    from backend.routing.seed_bengaluru import TRUCKS

    res = solve_cvrp([], TRUCKS, depot(), client=offline_osrm(), time_limit_s=0.5)
    assert len(res["routes"]) == 2
    assert all(len(r["stops"]) == 0 for r in res["routes"])
    assert res["deferred"] == []
    assert res["total_distance_km"] == pytest.approx(0.0, abs=1e-6)


def test_vrp_single_incident():
    from backend.routing.vrp_solver import solve_cvrp
    from backend.routing.seed_bengaluru import TRUCKS

    stops = [make_stop("inc_1", 12.9634, 77.5761, tier="critical", kg=500)]
    res = solve_cvrp(stops, TRUCKS, depot(), client=offline_osrm(), time_limit_s=1.0)
    visited = [s["incident_id"] for r in res["routes"] for s in r["stops"]]
    assert visited == ["inc_1"]
    assert res["deferred"] == []
    stop = res["routes"][0]["stops"][0] if res["routes"][0]["stops"] else res["routes"][1]["stops"][0]
    for key in ("incident_id", "camera_id", "location_name", "severity_score",
                "severity_tier", "eta_min", "load_kg"):
        assert key in stop
    assert stop["eta_min"] >= 0.0


def test_vrp_respects_truck_capacity():
    from backend.routing.vrp_solver import solve_cvrp
    from backend.routing.seed_bengaluru import TRUCKS

    spots = [(12.9634, 77.5761), (12.9719, 77.6412), (12.9352, 77.6245), (12.9250, 77.5938)]
    stops = [make_stop(f"inc_{i}", lat, lon, tier="medium", kg=1200.0)
             for i, (lat, lon) in enumerate(spots, start=1)]
    res = solve_cvrp(stops, TRUCKS, depot(), client=offline_osrm(), time_limit_s=2.0)
    visited = [s["incident_id"] for r in res["routes"] for s in r["stops"]]
    assert sorted(visited) == ["inc_1", "inc_2", "inc_3", "inc_4"]
    assert res["deferred"] == []
    for route in res["routes"]:
        assert route["load_kg"] <= 2500.0 + 1e-6
        if route["stops"]:
            assert route["utilization_pct"] == pytest.approx(
                route["load_kg"] / 2500.0 * 100.0, abs=0.5)


def test_vrp_prioritizes_critical_under_capacity_pressure():
    from backend.routing.vrp_solver import solve_cvrp
    from backend.routing.seed_bengaluru import TRUCKS

    spots = [(12.9634, 77.5761), (12.9856, 77.6068), (12.9719, 77.6412),
             (12.9352, 77.6245), (12.9250, 77.5938), (13.0358, 77.5970)]
    # 2 critical + 4 low, total demand 6 x 900 = 5400 kg > 5000 kg fleet capacity.
    stops = []
    for i, (lat, lon) in enumerate(spots, start=1):
        tier = "critical" if i <= 2 else "low"
        stops.append(make_stop(f"inc_{i}", lat, lon, tier=tier, kg=900.0,
                               score=90.0 if tier == "critical" else 20.0))
    res = solve_cvrp(stops, TRUCKS, depot(), client=offline_osrm(), time_limit_s=2.0)
    visited = {s["incident_id"]: s for r in res["routes"] for s in r["stops"]}
    assert "inc_1" in visited and "inc_2" in visited  # criticals never skipped
    assert len(res["deferred"]) >= 1
    deferred_tiers = {s.severity_tier for s in stops if s.incident_id in set(res["deferred"])}
    assert deferred_tiers == {"low"}


def test_vrp_defers_low_when_demand_exceeds_fleet():
    from backend.routing.vrp_solver import solve_cvrp
    from backend.routing.seed_bengaluru import TRUCKS

    spots = [(12.9634, 77.5761), (12.9719, 77.6412), (12.9352, 77.6245),
             (12.9250, 77.5938), (12.9856, 77.6068), (13.0358, 77.5970), (12.9166, 77.6229)]
    # 1 critical + 4 medium + 2 low, 7 x 800 = 5600 kg > 5000 kg fleet.
    tiers = ["critical", "medium", "medium", "medium", "medium", "low", "low"]
    stops = [make_stop(f"inc_{i}", lat, lon, tier=t, kg=800.0)
             for i, ((lat, lon), t) in enumerate(zip(spots, tiers), start=1)]
    res = solve_cvrp(stops, TRUCKS, depot(), client=offline_osrm(), time_limit_s=2.0)
    assert len(res["deferred"]) >= 1
    deferred_tiers = {s.severity_tier for s in stops if s.incident_id in set(res["deferred"])}
    assert "critical" not in deferred_tiers
    assert deferred_tiers == {"low"}


def test_vrp_critical_visited_first():
    from backend.routing.vrp_solver import solve_cvrp
    from backend.routing.seed_bengaluru import DEPOT, TRUCKS

    # Critical east of the depot, low stop north of it: nearest-neighbour
    # would grab the low stop first (10.7 min vs 23.7 min direct), but that
    # detour delays the critical stop beyond its priority deadline, so the
    # priority cost must flip the order.
    low = (DEPOT["lat"] + 0.03, DEPOT["lon"])
    crit = (DEPOT["lat"], DEPOT["lon"] + 0.06)
    stops = [
        make_stop("inc_low", *low, tier="low", kg=200.0, score=20.0),
        make_stop("inc_crit", *crit, tier="critical", kg=200.0, score=95.0),
    ]
    res = solve_cvrp(stops, TRUCKS, depot(), client=offline_osrm(), time_limit_s=2.0)
    ordered = [s for r in res["routes"] for s in r["stops"]]
    assert ordered[0]["incident_id"] == "inc_crit"


def test_vrp_far_critical_stops_never_dropped():
    from backend.routing.vrp_solver import TruckSpec, solve_cvrp
    from backend.routing.seed_bengaluru import DEPOT

    # Single truck serving two far-apart critical stops; the second will arrive
    # well past its 30-min soft deadline, yet neither may be dropped.
    single_truck = [TruckSpec("TRUCK-01", "BBMP 01", 2500.0, DEPOT["lat"], DEPOT["lon"])]
    stops = [
        make_stop("crit_east", 12.9698, 77.7499, tier="critical", kg=500.0, score=90.0),
        make_stop("crit_north", 13.0358, 77.5970, tier="critical", kg=500.0, score=90.0),
    ]
    res = solve_cvrp(stops, single_truck, depot(), client=offline_osrm(), time_limit_s=2.0)
    assert res["deferred"] == []
    visited = {s["incident_id"] for r in res["routes"] for s in r["stops"]}
    assert visited == {"crit_east", "crit_north"}


# =====================================================================
# 5. SQLite database repositories
# =====================================================================


def test_db_init_and_incident_crud(tmp_path):
    import backend.db as db

    db_path = tmp_path / "unit.db"
    db.init_db(str(db_path))
    assert len(db.list_cameras(str(db_path))) == 8
    assert len(db.list_trucks(str(db_path))) == 2

    record = {
        "event_id": "evt_unit_1",
        "camera_id": "CAM_03",
        "trigger_path": "active_toss",
        "waste_class": "garbage_bag",
        "stage1_confidence": 0.9,
        "severity_score": 71.2,
        "severity_tier": "medium",
        "estimated_waste_kg": 420.0,
    }
    db.insert_incident(record, db_path=str(db_path))
    inc = db.get_incident("evt_unit_1", db_path=str(db_path))
    assert inc["severity_tier"] == "medium"
    assert inc["cleanup_status"] == "queued"

    assert len(db.list_incidents(cleanup_status="queued", db_path=str(db_path))) == 1
    assert len(db.list_incidents(severity_tier="critical", db_path=str(db_path))) == 0

    db.update_verification("evt_unit_1", "verified", corrected_plate="KA01MB1234",
                           db_path=str(db_path))
    inc = db.get_incident("evt_unit_1", db_path=str(db_path))
    assert inc["verification_status"] == "verified"
    assert inc["corrected_plate"] == "KA01MB1234"

    db.update_cleanup("evt_unit_1", "resolved", post_cleanup_coverage_pct=4.0,
                      verified_by="admin", db_path=str(db_path))
    inc = db.get_incident("evt_unit_1", db_path=str(db_path))
    assert inc["cleanup_status"] == "resolved"
    assert inc["post_cleanup_coverage_pct"] == pytest.approx(4.0)

    db.save_route_run(routes_json={"routes": []}, total_distance_km=12.5,
                      total_duration_min=40.0, deferred_json=[], db_path=str(db_path))
    run = db.latest_route_run(str(db_path))
    assert run is not None
    assert run["total_distance_km"] == pytest.approx(12.5)


# =====================================================================
# 6. FastAPI application (REST + WS)
# =====================================================================


@pytest.fixture()
def client(tmp_path):
    from backend.app import create_app
    from fastapi.testclient import TestClient

    app = create_app(db_path=str(tmp_path / "api.db"), allow_network=False)
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_cameras(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["db"]["cameras"] == 8
    assert body["db"]["trucks"] == 2

    r = client.get("/api/cameras")
    assert r.status_code == 200
    cams = r.json()["cameras"]
    assert len(cams) == 8
    assert all("lat" in c and "lon" in c and "zone_type" in c for c in cams)


@pytest.mark.skipif(not REAL_REPORT.exists(), reason="real Stage 2 report not present")
def test_ingest_real_report_media_and_routes(client):
    r = client.post("/api/incidents/ingest", json={"report_path": str(REAL_REPORT)})
    assert r.status_code == 200, r.text
    body = r.json()
    inc = body["incident"]
    assert inc["event_id"] == "evt_4_person_1"
    assert inc["camera_id"] == "CAM_01"
    assert 0.0 <= inc["severity_score"] <= 100.0
    assert inc["severity_tier"] in ("low", "medium", "critical")
    assert 50.0 <= inc["estimated_waste_kg"] <= 1200.0
    assert inc["cleanup_status"] == "queued"

    # Routes were recalculated automatically and include the new stop.
    visited = [s["incident_id"] for rt in body["routes"]["routes"] for s in rt["stops"]]
    assert "evt_4_person_1" in visited

    # Incident detail exposes fetchable media URLs.
    r = client.get("/api/incidents/evt_4_person_1")
    assert r.status_code == 200
    detail = r.json()["incident"]
    media = detail["media_urls"]["masked_keyframes"]
    assert len(media) == 3
    first_url = next(iter(media.values()))
    assert first_url.startswith("/media/incidents/evt_4_person_1/")
    img = client.get(first_url)
    assert img.status_code == 200
    assert img.headers["content-type"].startswith("image/")


def test_verify_approve_and_reject_semantics(client):
    # Approve with a corrected plate.
    r = client.post("/api/incidents/ingest", json={
        "event_id": "evt_test_a", "camera_id": "CAM_03",
        "trigger_path": "active_toss", "waste_class": "garbage_bag",
        "stage1_confidence": 0.9, "plate_text": None, "plate_status": "unreadable",
        "ocr_confidence": 0.0, "waste_boxes": [[0.3, 0.4, 0.7, 0.9]],
    })
    assert r.status_code == 200, r.text
    r = client.post("/api/incidents/evt_test_a/verify",
                    json={"action": "approve", "corrected_plate": "KA05MJ4321",
                          "notes": "plate read by admin"})
    assert r.status_code == 200, r.text
    inc = r.json()["incident"]
    assert inc["verification_status"] == "verified"
    assert inc["corrected_plate"] == "KA05MJ4321"

    # Reject without dismiss_cleanup: enforcement plate rejected but garbage stays queued.
    client.post("/api/incidents/ingest", json={
        "event_id": "evt_test_b", "camera_id": "CAM_04",
        "trigger_path": "roi_drop_fallback", "waste_class": "garbage_bag",
        "stage1_confidence": 0.8, "waste_boxes": [[0.3, 0.4, 0.7, 0.9]],
    })
    r = client.post("/api/incidents/evt_test_b/verify", json={"action": "reject"})
    assert r.status_code == 200
    inc = r.json()["incident"]
    assert inc["verification_status"] == "rejected"
    assert inc["cleanup_status"] == "queued"

    # Reject with dismiss_cleanup: incident removed from the cleanup queue.
    client.post("/api/incidents/ingest", json={
        "event_id": "evt_test_c", "camera_id": "CAM_04",
        "trigger_path": "active_toss", "waste_class": "loose_litter",
        "stage1_confidence": 0.7, "waste_boxes": [[0.3, 0.4, 0.7, 0.9]],
    })
    r = client.post("/api/incidents/evt_test_c/verify",
                    json={"action": "reject", "dismiss_cleanup": True})
    assert r.status_code == 200
    assert r.json()["incident"]["cleanup_status"] == "resolved"


def test_resolve_recalculates_routes(client):
    client.post("/api/incidents/ingest", json={
        "event_id": "evt_test_r", "camera_id": "CAM_06",
        "trigger_path": "active_toss", "waste_class": "waste_pile",
        "stage1_confidence": 0.85, "waste_boxes": [[0.3, 0.4, 0.7, 0.9]],
    })
    r = client.post("/api/incidents/evt_test_r/resolve",
                    json={"post_cleanup_coverage_pct": 3.0, "verified_by": "camera_ai"})
    assert r.status_code == 200, r.text
    inc = r.json()["incident"]
    assert inc["cleanup_status"] == "resolved"
    assert inc["post_cleanup_coverage_pct"] == pytest.approx(3.0)
    visited = [s["incident_id"] for rt in r.json()["routes"]["routes"] for s in rt["stops"]]
    assert "evt_test_r" not in visited


def test_filters_and_analytics(client):
    from datetime import datetime, timedelta, timezone

    # 12 h uncleaned -> duration score 100 -> full-ROI pile reaches critical.
    stale = (datetime.now(timezone.utc) - timedelta(hours=12)).isoformat()
    client.post("/api/incidents/ingest", json={
        "event_id": "evt_big", "camera_id": "CAM_01",
        "trigger_path": "active_toss", "waste_class": "waste_pile",
        "stage1_confidence": 0.95, "waste_boxes": [[0.1, 0.3, 0.9, 0.95]],
        "detected_at": stale,
    })
    client.post("/api/incidents/ingest", json={
        "event_id": "evt_small", "camera_id": "CAM_06",
        "trigger_path": "roi_drop_fallback", "waste_class": "loose_litter",
        "stage1_confidence": 0.7, "waste_boxes": [[0.45, 0.6, 0.55, 0.7]],
    })
    r = client.get("/api/incidents", params={"severity_tier": "critical"})
    assert r.status_code == 200
    assert r.json()["count"] == 1
    assert r.json()["incidents"][0]["event_id"] == "evt_big"

    r = client.get("/api/analytics/summary")
    assert r.status_code == 200
    body = r.json()
    for key in ("active_incidents", "critical_incidents", "resolved_incidents",
                "verification_queue", "dynamic_total_distance_km",
                "fixed_baseline_distance_km", "distance_saved_pct",
                "fuel_saved_litres"):
        assert key in body
    assert body["active_incidents"] == 2
    assert body["critical_incidents"] == 1


def test_fleet_routes_and_optimize(client):
    client.post("/api/incidents/ingest", json={
        "event_id": "evt_fleet", "camera_id": "CAM_07",
        "trigger_path": "active_toss", "waste_class": "waste_pile",
        "stage1_confidence": 0.9, "waste_boxes": [[0.2, 0.4, 0.8, 0.9]],
    })
    r = client.get("/api/fleet/routes")
    assert r.status_code == 200
    assert "routes" in r.json()
    r = client.post("/api/fleet/optimize")
    assert r.status_code == 200
    body = r.json()
    visited = [s["incident_id"] for rt in body["routes"]["routes"] for s in rt["stops"]]
    assert "evt_fleet" in visited


def test_ingest_unknown_camera_rejected(client):
    r = client.post("/api/incidents/ingest", json={
        "event_id": "evt_bad", "camera_id": "CAM_99", "stage1_confidence": 0.9,
    })
    assert r.status_code == 422


def test_websocket_broadcasts(client):
    with client.websocket_connect("/ws/live") as ws:
        client.post("/api/incidents/ingest", json={
            "event_id": "evt_ws_1", "camera_id": "CAM_02",
            "trigger_path": "active_toss", "waste_class": "garbage_bag",
            "stage1_confidence": 0.88, "waste_boxes": [[0.3, 0.4, 0.7, 0.9]],
        })
        evt1 = ws.receive_json()
        assert evt1["type"] == "incident_created"
        assert evt1["data"]["event_id"] == "evt_ws_1"
        evt2 = ws.receive_json()
        assert evt2["type"] == "route_updated"

        client.post("/api/incidents/evt_ws_1/resolve",
                    json={"post_cleanup_coverage_pct": 2.0, "verified_by": "admin"})
        evt3 = ws.receive_json()
        assert evt3["type"] == "incident_resolved"
        evt4 = ws.receive_json()
        assert evt4["type"] == "route_updated"


# =====================================================================
# 7. Fixed vs dynamic routing benchmark
# =====================================================================


def test_benchmark_generates_outputs(tmp_path):
    from backend.benchmark_routing import run_benchmark

    out_json = tmp_path / "bench.json"
    out_md = tmp_path / "bench.md"
    result = run_benchmark(allow_network=False, output_json=out_json, output_md=out_md)
    assert out_json.exists() and out_md.exists()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    for key in ("fixed_total_distance_km", "dynamic_total_distance_km",
                "distance_reduction_pct", "fixed_fuel_litres", "dynamic_fuel_litres",
                "fuel_saved_pct", "fixed_avg_critical_clear_min",
                "dynamic_avg_critical_clear_min", "critical_time_saved_pct",
                "unnecessary_stops_avoided", "fixed_critical_within_60min_pct",
                "dynamic_critical_within_60min_pct"):
        assert key in saved
    assert saved["fixed_total_distance_km"] > saved["dynamic_total_distance_km"] > 0
    assert saved["unnecessary_stops_avoided"] >= 3  # 3 clean zones skipped
    # The pitch story: dynamic dispatch clears criticals faster and meets the
    # 60-min SLA at least as often as the fixed sweep.
    assert saved["dynamic_avg_critical_clear_min"] < saved["fixed_avg_critical_clear_min"]
    assert saved["critical_time_saved_pct"] > 0
    assert saved["dynamic_critical_within_60min_pct"] >= saved["fixed_critical_within_60min_pct"]
    md = out_md.read_text(encoding="utf-8")
    assert "CivicSweep" in md and "%" in md


def test_analytics_benchmark_endpoint(client):
    r = client.get("/api/analytics/benchmark")
    assert r.status_code == 200
    body = r.json()
    assert "fixed_total_distance_km" in body
    assert "dynamic_total_distance_km" in body
    assert "critical_time_saved_pct" in body


def test_ingest_rejects_path_traversal(client):
    for bad in ("../../etc/passwd", "../README.md", "backend/config.py", "/etc/hosts"):
        r = client.post("/api/incidents/ingest", json={"report_path": bad})
        assert r.status_code == 400, f"expected 400 for {bad!r}, got {r.status_code}: {r.text}"


def test_media_serves_demo_data_incidents_fallback(client):
    from backend.app import _media_url_for_event

    assert (
        _media_url_for_event(
            "demo_critical_cam08_silkboard",
            "demo_data/incidents/demo_critical_cam08_silkboard/clip_buffer.mp4",
        )
        == "/media/incidents/demo_critical_cam08_silkboard/clip_buffer.mp4"
    )
    assert (
        _media_url_for_event(
            "demo_critical_cam08_silkboard",
            "demo_data/incidents/demo_critical_cam08_silkboard/../../secret.txt",
        )
        is None
    )

    clip = client.get("/media/incidents/demo_critical_cam08_silkboard/clip_buffer.mp4")
    assert clip.status_code == 200
    img = client.get(
        "/media/incidents/demo_baseline_cam02_whitefield/plate_crops/AP_31_TE_0962_enhanced.jpg"
    )
    assert img.status_code == 200
    assert img.headers["content-type"].startswith("image/")
