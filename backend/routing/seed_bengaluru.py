"""Bengaluru municipal seed data: depot, 8 CCTV / collection zones, 2 cleaning
trucks, and the offline OSRM matrix + polyline cache.

The cache is generated on first run: it uses the public OSRM table service when
reachable and falls back cleanly to a road-factor Haversine matrix (1.35 *
haversine, 25 km/h urban speed) when offline. The system works 100 % offline.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from backend import config
from backend.routing.osrm_client import haversine_km, travel_time_min

DEPOT: dict = {
    "depot_id": "DEPOT_BBMP_CENTRAL",
    "name": "BBMP Central Yard, Majestic",
    "lat": 12.9767,
    "lon": 77.5713,
}

CAMERAS: list[dict] = [
    {
        "camera_id": "CAM_01",
        "name": "KR Market / Market Road",
        "lat": 12.9634,
        "lon": 77.5761,
        "zone_type": "market",
        "default_env_risk": 95.0,
        "default_obstruction": 70.0,
        "roi_polygon": [[0.10, 0.45], [0.90, 0.45], [0.90, 0.95], [0.10, 0.95]],
    },
    {
        "camera_id": "CAM_02",
        "name": "Whitefield Main Road",
        "lat": 12.9698,
        "lon": 77.7499,
        "zone_type": "commercial",
        "default_env_risk": 55.0,
        "default_obstruction": 55.0,
        "roi_polygon": [[0.08, 0.50], [0.85, 0.50], [0.85, 0.95], [0.08, 0.95]],
    },
    {
        "camera_id": "CAM_03",
        "name": "Indiranagar 100ft Road",
        "lat": 12.9719,
        "lon": 77.6412,
        "zone_type": "commercial",
        "default_env_risk": 60.0,
        "default_obstruction": 60.0,
        "roi_polygon": [[0.10, 0.48], [0.88, 0.48], [0.88, 0.95], [0.10, 0.95]],
    },
    {
        "camera_id": "CAM_04",
        "name": "Koramangala 80ft Road",
        "lat": 12.9352,
        "lon": 77.6245,
        "zone_type": "residential",
        "default_env_risk": 45.0,
        "default_obstruction": 45.0,
        "roi_polygon": [[0.10, 0.52], [0.85, 0.52], [0.85, 0.96], [0.10, 0.96]],
    },
    {
        "camera_id": "CAM_05",
        "name": "Shivajinagar Bus Stand",
        "lat": 12.9856,
        "lon": 77.6068,
        "zone_type": "transit_hub",
        "default_env_risk": 85.0,
        "default_obstruction": 75.0,
        "roi_polygon": [[0.08, 0.45], [0.92, 0.45], [0.92, 0.95], [0.08, 0.95]],
    },
    {
        "camera_id": "CAM_06",
        "name": "Jayanagar 4th Block",
        "lat": 12.9250,
        "lon": 77.5938,
        "zone_type": "residential",
        "default_env_risk": 45.0,
        "default_obstruction": 40.0,
        "roi_polygon": [[0.12, 0.50], [0.86, 0.50], [0.86, 0.95], [0.12, 0.95]],
    },
    {
        "camera_id": "CAM_07",
        "name": "Hebbal Junction (lake drain)",
        "lat": 13.0358,
        "lon": 77.5970,
        "zone_type": "lake_drain",
        "default_env_risk": 90.0,
        "default_obstruction": 65.0,
        "roi_polygon": [[0.08, 0.48], [0.90, 0.48], [0.90, 0.95], [0.08, 0.95]],
    },
    {
        "camera_id": "CAM_08",
        "name": "Silk Board Junction",
        "lat": 12.9166,
        "lon": 77.6229,
        "zone_type": "high_traffic_junction",
        "default_env_risk": 80.0,
        "default_obstruction": 90.0,
        "roi_polygon": [[0.10, 0.45], [0.88, 0.45], [0.88, 0.95], [0.10, 0.95]],
    },
]

TRUCKS: list[dict] = [
    {
        "truck_id": "TRUCK-01",
        "name": "BBMP Compactor 01",
        "capacity_kg": config.TRUCK_CAPACITY_KG,
        "status": "idle",
        "lat": DEPOT["lat"],
        "lon": DEPOT["lon"],
    },
    {
        "truck_id": "TRUCK-02",
        "name": "BBMP Compactor 02",
        "capacity_kg": config.TRUCK_CAPACITY_KG,
        "status": "idle",
        "lat": DEPOT["lat"],
        "lon": DEPOT["lon"],
    },
]

DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "bengaluru_osrm_cache.json"


def all_locations() -> list[dict]:
    """Depot first, then the 8 camera zones (matches the cache matrix order)."""
    return [{"id": DEPOT["depot_id"], "name": DEPOT["name"], "lat": DEPOT["lat"], "lon": DEPOT["lon"]}] + [
        {"id": c["camera_id"], "name": c["name"], "lat": c["lat"], "lon": c["lon"]}
        for c in CAMERAS
    ]


def camera_by_id(camera_id: str) -> Optional[dict]:
    return next((c for c in CAMERAS if c["camera_id"] == camera_id), None)


def get_or_build_cache(
    cache_path: Optional[Path] = None,
    force_refresh: bool = False,
    allow_network: bool = True,
) -> dict:
    """Return the Bengaluru travel-time cache, building it if missing.

    Tries the public OSRM table service first; falls back cleanly to a
    road-factor Haversine matrix when offline. The persisted JSON is reused on
    subsequent calls unless ``force_refresh`` is set.
    """
    path = Path(cache_path) if cache_path is not None else DEFAULT_CACHE_PATH
    if not force_refresh:
        cached = _load_cache(path)
        if cached is not None:
            return cached

    locations = all_locations()
    coords = [(loc["lat"], loc["lon"]) for loc in locations]
    n = len(coords)

    durations: Optional[list[list[float]]] = None
    distances: Optional[list[list[float]]] = None
    source = "haversine_fallback"
    if allow_network and not config.CIVICSWEEP_OFFLINE:
        durations, distances = _osrm_table(coords)
        if durations is not None:
            source = "osrm"

    if durations is None or distances is None:
        durations = [[0.0] * n for _ in range(n)]
        distances = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d = haversine_km(*coords[i], *coords[j])
                distances[i][j] = d * config.ROAD_FACTOR
                durations[i][j] = travel_time_min(d)

    cache = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "location_ids": [loc["id"] for loc in locations],
        "locations": locations,
        "duration_matrix_min": durations,
        "distance_matrix_km": distances,
        "road_factor": config.ROAD_FACTOR,
        "urban_speed_kmh": config.URBAN_SPEED_KMH,
        "polylines": {},
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(cache, fh, indent=2)
    except OSError:
        pass  # cache persistence is best-effort; the matrix is still returned
    return cache


def _load_cache(path: Path) -> Optional[dict]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            cache = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(cache, dict) or "duration_matrix_min" not in cache:
        return None
    return cache


def _osrm_table(coords):
    """Query the public OSRM table service; return (durations_min, distances_km) or (None, None)."""
    import urllib.request

    param = ";".join(f"{lon},{lat}" for lat, lon in coords)
    url = f"{config.OSRM_BASE_URL.rstrip('/')}/table/v1/driving/{param}?annotations=duration,distance"
    try:
        with urllib.request.urlopen(url, timeout=config.OSRM_TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None, None
    if data.get("code") != "Ok":
        return None, None
    durations = data.get("durations")
    distances = data.get("distances")
    if not durations or not distances or len(durations) != len(coords):
        return None, None
    return (
        [[(d or 0.0) / 60.0 for d in row] for row in durations],
        [[(d or 0.0) / 1000.0 for d in row] for row in distances],
    )
