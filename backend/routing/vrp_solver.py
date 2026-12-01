"""Google OR-Tools dynamic CVRP solver with capacity constraints and
severity-priority dispatch, plus the fixed municipal route baseline.

Key mechanisms:
- Capacity dimension enforces truck.capacity_kg (no truck overload).
- Disjunction penalties scaled by severity: critical incidents carry a
  near-infinite drop penalty (never skipped); low-priority incidents are
  cheap to defer when fleet capacity is tight.
- A time dimension with soft upper bounds per tier pushes critical stops to
  be visited ahead of medium/low stops instead of pure nearest-neighbour.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Optional, Protocol, Sequence

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from backend import config
from backend.routing.osrm_client import (
    OSRMClient,
    haversine_km,
    travel_time_min,
)

# Time is scaled to 0.1-minute integer units for the solver.
TIME_SCALE = 10

# Disjunction drop penalties (0.1-min units). Critical is effectively infinite
# and strictly exceeds any possible soft-deadline late penalty.
DISJUNCTION_PENALTY = {
    "critical": 10**11,
    "medium": 20_000,
    "low": 2_000,
}

# Soft arrival-time deadlines (minutes) and violation cost per minute over.
PRIORITY_DEADLINE_MIN = {"critical": 30.0, "medium": 150.0, "low": 480.0}
PRIORITY_LATE_COST_PER_MIN = {"critical": 10_000, "medium": 500.0, "low": 50.0}


class MatrixClient(Protocol):
    """Minimal surface used from OSRMClient."""

    last_source: str

    def matrix(self, locations) -> dict: ...

    def route_geometry(self, a, b) -> list: ...


@dataclass
class IncidentStop:
    """One active uncleaned incident offered to the CVRP as a delivery node."""

    incident_id: str
    camera_id: str
    location_name: str
    lat: float
    lon: float
    severity_score: float
    severity_tier: str
    estimated_waste_kg: float


@dataclass
class TruckSpec:
    truck_id: str
    name: str
    capacity_kg: float
    start_lat: float
    start_lon: float


def _tier(value: str) -> str:
    return value if value in DISJUNCTION_PENALTY else "low"


def _truck_dict(truck: Any, fallback_index: int) -> dict:
    """Normalize a TruckSpec dataclass or seed dict into a plain dict."""
    if truck is None:
        return {
            "truck_id": f"TRUCK-{fallback_index + 1}",
            "name": f"Truck {fallback_index + 1}",
            "capacity_kg": config.TRUCK_CAPACITY_KG,
        }
    if isinstance(truck, dict):
        return {
            "truck_id": truck.get("truck_id", f"TRUCK-{fallback_index + 1}"),
            "name": truck.get("name", truck.get("truck_id", f"Truck {fallback_index + 1}")),
            "capacity_kg": float(truck.get("capacity_kg", config.TRUCK_CAPACITY_KG)),
        }
    if is_dataclass(truck):
        data = asdict(truck)
        return {
            "truck_id": data.get("truck_id", f"TRUCK-{fallback_index + 1}"),
            "name": data.get("name", data.get("truck_id", f"Truck {fallback_index + 1}")),
            "capacity_kg": float(data.get("capacity_kg", config.TRUCK_CAPACITY_KG)),
        }
    raise TypeError(f"Unsupported truck specification: {type(truck)!r}")


def solve_cvrp(
    stops: Sequence[IncidentStop],
    trucks: Sequence[Any],
    depot: dict,
    client: Optional[MatrixClient] = None,
    time_limit_s: float = 2.0,
) -> dict:
    """Solve the dynamic CVRP and return per-truck routes + deferred incidents.

    Returns a dict with ``routes`` (per-truck ordered stop lists including
    ETA, cumulative load, distance, duration, utilization % and road polyline),
    ``deferred`` (skipped incident ids), and fleet totals.
    """
    if client is None:
        client = OSRMClient(allow_network=False)

    fleet = [_truck_dict(t, i) for i, t in enumerate(trucks)] or [
        _truck_dict(None, i) for i in range(config.NUM_TRUCKS)
    ]
    n_trucks = len(fleet)
    n_stops = len(stops)
    depot_lat = float(depot["lat"])
    depot_lon = float(depot["lon"])
    locations = [(depot_lat, depot_lon)] + [(float(s.lat), float(s.lon)) for s in stops]

    def empty_route(idx: int) -> dict:
        truck = fleet[idx]
        return {
            "truck_id": truck["truck_id"],
            "truck_name": truck["name"],
            "stops": [],
            "distance_km": 0.0,
            "duration_min": 0.0,
            "load_kg": 0.0,
            "utilization_pct": 0.0,
            "polyline": [[depot_lat, depot_lon]],
        }

    if n_stops == 0:
        return {
            "routes": [empty_route(i) for i in range(n_trucks)],
            "deferred": [],
            "total_distance_km": 0.0,
            "total_duration_min": 0.0,
            "unassigned_count": 0,
            "solver_source": getattr(client, "last_source", "fallback"),
        }

    mat = client.matrix(locations)
    durations = mat["durations_min"]
    distances = mat["distances_km"]

    manager = pywrapcp.RoutingIndexManager(n_stops + 1, n_trucks, 0)
    routing = pywrapcp.RoutingModel(manager)

    def time_cb(from_index, to_index):
        f = manager.IndexToNode(from_index)
        t = manager.IndexToNode(to_index)
        return int(round(durations[f][t] * TIME_SCALE))

    transit_idx = routing.RegisterTransitCallback(time_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_idx)

    horizon = int(max(8 * 60, sum(sum(row) for row in durations)) * TIME_SCALE) + TIME_SCALE
    routing.AddDimension(transit_idx, 0, horizon, True, "Time")
    time_dim = routing.GetDimensionOrDie("Time")

    def demand_cb(from_index):
        node = manager.IndexToNode(from_index)
        return int(round(stops[node - 1].estimated_waste_kg)) if node > 0 else 0

    demand_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    capacities = [int(round(t["capacity_kg"])) for t in fleet]
    routing.AddDimensionWithVehicleCapacity(demand_idx, 0, capacities, True, "Capacity")
    capacity_dim = routing.GetDimensionOrDie("Capacity")

    # Severity-scaled disjunctions: critical never dropped, low deferrable.
    for node in range(1, n_stops + 1):
        index = manager.NodeToIndex(node)
        penalty = DISJUNCTION_PENALTY[_tier(stops[node - 1].severity_tier)]
        routing.AddDisjunction([index], penalty)

    # Priority dispatch: soft arrival deadlines weighted by tier. Critical
    # deadlines adapt to the direct depot->stop travel time so that visiting
    # any other stop first (a detour) is penalized, forcing critical stops to
    # the front of the route instead of pure nearest-neighbour ordering.
    for node in range(1, n_stops + 1):
        index = manager.NodeToIndex(node)
        tier = _tier(stops[node - 1].severity_tier)
        base_deadline = PRIORITY_DEADLINE_MIN[tier]
        if tier == "critical":
            direct_eta = durations[0][node]
            base_deadline = max(base_deadline, 1.35 * direct_eta)
        deadline = int(base_deadline * TIME_SCALE)
        cost = int(PRIORITY_LATE_COST_PER_MIN[tier] * TIME_SCALE)
        time_dim.SetCumulVarSoftUpperBound(index, deadline, cost)

    search = pywrapcp.DefaultRoutingSearchParameters()
    search.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search.time_limit.FromMilliseconds(max(200, int(time_limit_s * 1000)))

    solution = routing.SolveWithParameters(search)
    if solution is None:
        # Defensive fallback: all stops deferred rather than crashing.
        return {
            "routes": [empty_route(i) for i in range(n_trucks)],
            "deferred": [s.incident_id for s in stops],
            "total_distance_km": 0.0,
            "total_duration_min": 0.0,
            "unassigned_count": n_stops,
            "solver_source": getattr(client, "last_source", "fallback"),
        }

    routes: list[dict] = []
    assigned: set[int] = set()
    for veh in range(n_trucks):
        truck = fleet[veh]
        route_stops: list[dict] = []
        legs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        prev_loc = (depot_lat, depot_lon)
        distance_km = 0.0
        index = routing.Start(veh)
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            if node > 0:
                stop = stops[node - 1]
                cur_loc = (float(stop.lat), float(stop.lon))
                legs.append((prev_loc, cur_loc))
                arrival_min = solution.Value(time_dim.CumulVar(index)) / TIME_SCALE
                load_kg = solution.Value(capacity_dim.CumulVar(index))
                route_stops.append(
                    {
                        "incident_id": stop.incident_id,
                        "camera_id": stop.camera_id,
                        "location_name": stop.location_name,
                        "severity_score": round(float(stop.severity_score), 2),
                        "severity_tier": stop.severity_tier,
                        "eta_min": round(float(arrival_min), 2),
                        "load_kg": round(float(load_kg), 1),
                    }
                )
                assigned.add(node)
                prev_loc = cur_loc
            index = solution.Value(routing.NextVar(index))
        # Close the loop back to the depot.
        legs.append((prev_loc, (depot_lat, depot_lon)))

        duration_min = solution.Value(time_dim.CumulVar(routing.End(veh))) / TIME_SCALE
        for a, b in legs:
            if a in locations and b in locations:
                distance_km += distances[locations.index(a)][locations.index(b)]
            else:
                d = haversine_km(a[0], a[1], b[0], b[1]) * config.ROAD_FACTOR
                distance_km += d
                duration_min += travel_time_min(d)

        capacity_kg = float(truck["capacity_kg"])
        load_kg = route_stops[-1]["load_kg"] if route_stops else 0.0
        polyline = [[depot_lat, depot_lon]]
        for a, b in legs:
            polyline.extend(client.route_geometry(a, b)[1:])
        routes.append(
            {
                "truck_id": truck["truck_id"],
                "truck_name": truck["name"],
                "stops": route_stops,
                "distance_km": round(distance_km, 3),
                "duration_min": round(duration_min, 2),
                "load_kg": round(load_kg, 1),
                "utilization_pct": round(100.0 * load_kg / capacity_kg, 2) if capacity_kg > 0 else 0.0,
                "polyline": polyline,
            }
        )

    deferred = [stops[node - 1].incident_id for node in range(1, n_stops + 1) if node not in assigned]
    return {
        "routes": routes,
        "deferred": deferred,
        "total_distance_km": round(sum(r["distance_km"] for r in routes), 3),
        "total_duration_min": round(sum(r["duration_min"] for r in routes), 2),
        "unassigned_count": len(deferred),
        "solver_source": getattr(client, "last_source", "fallback"),
    }


def fixed_baseline_routes(
    stops: Sequence[IncidentStop],
    trucks: Sequence[Any],
    depot: dict,
    client: Optional[MatrixClient] = None,
) -> dict:
    """Fixed municipal route baseline: visit ALL stops in a fixed geographic
    loop (sorted by camera id), partitioned round-robin across trucks,
    regardless of severity or capacity.
    """
    if client is None:
        client = OSRMClient(allow_network=False)
    fleet = [_truck_dict(t, i) for i, t in enumerate(trucks)] or [
        _truck_dict(None, i) for i in range(config.NUM_TRUCKS)
    ]
    n_trucks = len(fleet)
    depot_lat, depot_lon = float(depot["lat"]), float(depot["lon"])
    ordered = sorted(stops, key=lambda s: s.camera_id)
    locations = [(depot_lat, depot_lon)] + [(float(s.lat), float(s.lon)) for s in ordered]
    mat = client.matrix(locations)
    distances = mat["distances_km"]

    routes: list[dict] = []
    for veh in range(n_trucks):
        truck = fleet[veh]
        part = ordered[veh::n_trucks]
        route_stops: list[dict] = []
        eta = 0.0
        load = 0.0
        prev = (depot_lat, depot_lon)
        distance_km = 0.0
        polyline = [[depot_lat, depot_lon]]
        for stop in part:
            cur = (float(stop.lat), float(stop.lon))
            ia = locations.index(prev)
            ib = locations.index(cur)
            leg_km = distances[ia][ib]
            leg_min = mat["durations_min"][ia][ib]
            eta += leg_min
            load += float(stop.estimated_waste_kg)
            distance_km += leg_km
            route_stops.append(
                {
                    "incident_id": stop.incident_id,
                    "camera_id": stop.camera_id,
                    "location_name": stop.location_name,
                    "severity_score": round(float(stop.severity_score), 2),
                    "severity_tier": stop.severity_tier,
                    "eta_min": round(eta, 2),
                    "load_kg": round(load, 1),
                }
            )
            polyline.extend(client.route_geometry(prev, cur)[1:])
            prev = cur
        if part:
            ib = locations.index((depot_lat, depot_lon))
            ia = locations.index(prev)
            distance_km += distances[ia][ib]
            eta += mat["durations_min"][ia][ib]
            polyline.extend(client.route_geometry(prev, (depot_lat, depot_lon))[1:])
        capacity_kg = float(truck["capacity_kg"])
        routes.append(
            {
                "truck_id": truck["truck_id"],
                "truck_name": truck["name"],
                "stops": route_stops,
                "distance_km": round(distance_km, 3),
                "duration_min": round(eta, 2),
                "load_kg": round(load, 1),
                "utilization_pct": round(100.0 * load / capacity_kg, 2) if capacity_kg > 0 else 0.0,
                "polyline": polyline,
            }
        )

    return {
        "routes": routes,
        "deferred": [],
        "total_distance_km": round(sum(r["distance_km"] for r in routes), 3),
        "total_duration_min": round(sum(r["duration_min"] for r in routes), 2),
        "unassigned_count": 0,
        "solver_source": "fixed_baseline",
    }
