"""OSRM table/route client with a local cached Bengaluru matrix and a
road-factor Haversine fallback. Every network path is wrapped so the system
never crashes offline: any failure degrades to cached or computed fallbacks.
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

from backend import config


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def travel_time_min(
    distance_km: float,
    speed_kmh: float = config.URBAN_SPEED_KMH,
    road_factor: float = config.ROAD_FACTOR,
) -> float:
    """Fallback travel time for a straight-line distance over urban roads."""
    road_km = distance_km * road_factor
    return (road_km / speed_kmh) * 60.0 if speed_kmh > 0 else float("inf")


def _coords_param(locations: Sequence[tuple[float, float]]) -> str:
    return ";".join(f"{lon},{lat}" for lat, lon in locations)


class OSRMClient:
    """Public OSRM client that degrades cleanly: network -> local cache -> Haversine.

    Args:
        base_url: OSRM server root (public demo by default).
        timeout_s: Per-request timeout in seconds.
        allow_network: When False the client is fully offline (cache/fallback only).
        cache: Optional preloaded cache dict with ``duration_matrix_min`` /
            ``distance_matrix_km`` / ``polylines`` keys.
    """

    def __init__(
        self,
        base_url: str = config.OSRM_BASE_URL,
        timeout_s: float = config.OSRM_TIMEOUT_S,
        allow_network: bool = True,
        cache: Optional[dict] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        # CIVICSWEEP_OFFLINE=1 pins the client to the local cache/Haversine
        # fallback so route optimization never waits on the network.
        self.allow_network = allow_network and not config.offline_enabled()
        if cache is None:
            default_cache = Path(__file__).resolve().parent.parent / "data" / "bengaluru_osrm_cache.json"
            self.cache = load_cache_file(default_cache)
        else:
            self.cache = cache
        self.last_source = "fallback"

    # ------------------------------------------------------------------
    # Matrix
    # ------------------------------------------------------------------
    def matrix(self, locations: Sequence[tuple[float, float]]) -> dict[str, list[list[float]]]:
        """Duration (min) and distance (km) matrices for the given locations."""
        n = len(locations)
        if self.allow_network:
            result = self._osrm_table(locations)
            if result is not None:
                self.last_source = "osrm"
                return result
        cached = self._cached_matrix(locations)
        if cached is not None:
            self.last_source = "cache"
            return cached
        self.last_source = "haversine_fallback"
        return self._haversine_matrix(locations)

    def _osrm_table(self, locations) -> Optional[dict]:
        url = f"{self.base_url}/table/v1/driving/{_coords_param(locations)}?annotations=duration,distance"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            return None
        if data.get("code") != "Ok":
            return None
        durations = data.get("durations")
        distances = data.get("distances")
        if not durations or not distances or len(durations) != len(locations):
            return None
        return {
            "durations_min": [
                [(d if d is not None else float("inf")) / 60.0 for d in row]
                for row in durations
            ],
            "distances_km": [
                [(d if d is not None else float("inf")) / 1000.0 for d in row]
                for row in distances
            ],
        }

    def _cached_matrix(self, locations) -> Optional[dict]:
        cache_ids = self.cache.get("location_ids")
        cache_locs = self.cache.get("locations") or []
        if not cache_ids or len(cache_locs) != len(cache_ids):
            return None
        index: dict[tuple[float, float], int] = {}
        for i, loc in enumerate(cache_locs):
            index[(round(float(loc["lat"]), 5), round(float(loc["lon"]), 5))] = i
        wanted = [(round(float(lat), 5), round(float(lon), 5)) for lat, lon in locations]
        if any(w not in index for w in wanted):
            return None
        order = [index[w] for w in wanted]
        dur = self.cache.get("duration_matrix_min") or []
        dist = self.cache.get("distance_matrix_km") or []
        if len(dur) < len(cache_locs) or len(dist) < len(cache_locs):
            return None
        return {
            "durations_min": [[dur[i][j] for j in order] for i in order],
            "distances_km": [[dist[i][j] for j in order] for i in order],
        }

    def _haversine_matrix(self, locations) -> dict:
        n = len(locations)
        dist = [[0.0] * n for _ in range(n)]
        dur = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d = haversine_km(*locations[i], *locations[j])
                dist[i][j] = d * config.ROAD_FACTOR
                dur[i][j] = travel_time_min(d)
        return {"durations_min": dur, "distances_km": dist}

    # ------------------------------------------------------------------
    # Route geometry
    # ------------------------------------------------------------------
    def route_geometry(self, a: tuple[float, float], b: tuple[float, float]) -> list[list[float]]:
        """Road polyline [[lat, lon], ...] between two points (fallback: straight line)."""
        key = None
        cached = self.cache.get("polylines") or {}
        # Look up a cached geometry for this unordered pair against seed locations.
        index = {
            (round(float(loc["lat"]), 5), round(float(loc["lon"]), 5)): i
            for i, loc in enumerate(self.cache.get("locations") or [])
        }
        ia, ib = index.get((round(a[0], 5), round(a[1], 5))), index.get((round(b[0], 5), round(b[1], 5)))
        if ia is not None and ib is not None:
            key = f"{min(ia, ib)}-{max(ia, ib)}"
            poly = cached.get(key)
            if poly:
                pts = [list(p) for p in (reversed(poly) if ia > ib else poly)]
                start = [float(a[0]), float(a[1])]
                end = [float(b[0]), float(b[1])]
                if not pts or abs(pts[0][0] - start[0]) > 1e-5 or abs(pts[0][1] - start[1]) > 1e-5:
                    pts.insert(0, start)
                if abs(pts[-1][0] - end[0]) > 1e-5 or abs(pts[-1][1] - end[1]) > 1e-5:
                    pts.append(end)
                return pts
        if self.allow_network:
            poly = self._osrm_route(a, b)
            if poly is not None:
                self.last_source = "osrm"
                return poly
        self.last_source = "haversine_fallback"
        return self._straight_line(a, b)

    def _osrm_route(self, a, b) -> Optional[list[list[float]]]:
        url = (
            f"{self.base_url}/route/v1/driving/{_coords_param([a, b])}"
            "?overview=full&geometries=geojson"
        )
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            return None
        if data.get("code") != "Ok" or not data.get("routes"):
            return None
        coords = data["routes"][0].get("geometry", {}).get("coordinates") or []
        if len(coords) < 2:
            return None
        return [[c[1], c[0]] for c in coords]  # GeoJSON [lon, lat] -> [lat, lon]

    @staticmethod
    def _straight_line(a, b) -> list[list[float]]:
        return [
            [float(a[0]), float(a[1])],
            [(float(a[0]) + float(b[0])) / 2.0, (float(a[1]) + float(b[1])) / 2.0],
            [float(b[0]), float(b[1])],
        ]


def load_cache_file(cache_path: Path) -> dict:
    """Load a persisted OSRM cache JSON if it exists, else return {}."""
    try:
        with Path(cache_path).open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}
