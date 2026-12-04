"""FastAPI application: REST + WebSocket + static media mount for Stage 2 evidence.

Turns Stage 2 incident reports into severity-scored municipal tasks, triggers
automatic OR-Tools CVRP route recalculations, and streams live events over
``/ws/live``.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend import config, db
from backend.routing.osrm_client import OSRMClient
from backend.routing.seed_bengaluru import DEPOT, TRUCKS, camera_by_id
from backend.routing.vrp_solver import IncidentStop, fixed_baseline_routes, solve_cvrp
from backend.schemas import (
    AnalyticsOut,
    HealthOut,
    IngestOut,
    IngestRequest,
    IncidentDetailOut,
    IncidentListOut,
    ResolveOut,
    ResolveRequest,
    RoutesOut,
    VerifyOut,
    VerifyRequest,
)
from backend.severity import compute_ground_plane_coverage, compute_severity, estimate_waste_kg, estimate_obstruction
from backend.ws_manager import ConnectionManager

logger = logging.getLogger(__name__)

SERVICE_NAME = "CivicSweep-AI Backend"
STARTED_AT = datetime.now(timezone.utc)


def _normalize_media_rel_path(path: str) -> str:
    """Report asset paths use OS separators; normalize to forward slashes."""
    return str(path).replace("\\", "/")


def _media_url_for_event(event_id: str, rel_path: str) -> Optional[str]:
    """URL under /media/incidents when the asset lives inside a known incident dir."""
    rel = _normalize_media_rel_path(rel_path)
    for marker in (f"stage2_incidents/{event_id}/", f"demo_data/incidents/{event_id}/"):
        idx = rel.find(marker)
        if idx >= 0:
            suffix = rel[idx + len(marker):].lstrip("/")
            if suffix and ".." not in Path(suffix).parts:
                return f"/media/incidents/{event_id}/{suffix}"
    return None


class _MultiDirStaticFiles(StaticFiles):
    """Serve incident media from outputs/stage2_incidents with demo_data fallback."""

    def __init__(self, directories: list[Path]) -> None:
        super().__init__(directory=str(directories[0]))
        self.all_directories = [str(d) for d in directories]


def _incident_media_urls(incident: dict[str, Any]) -> dict[str, Any]:
    event_id = incident["event_id"]
    keyframes = {
        name: url
        for name, path in (incident.get("masked_keyframes") or {}).items()
        if (url := _media_url_for_event(event_id, path)) is not None
    }
    clip_url = None
    clip_path = incident.get("clip_buffer_mp4")
    if clip_path:
        clip_url = _media_url_for_event(event_id, clip_path)
    best_plate_url = None
    best_plate_path = incident.get("best_plate_crop")
    if best_plate_path:
        best_plate_url = _media_url_for_event(event_id, best_plate_path)
    return {
        "masked_keyframes": keyframes,
        "clip": clip_url,
        "best_plate_crop": best_plate_url,
        "plate_crops_dir": f"/media/incidents/{event_id}/plate_crops/" if keyframes or clip_url or best_plate_url else None,
    }


def _with_media_urls(incident: dict[str, Any]) -> dict[str, Any]:
    incident = dict(incident)
    incident["media_urls"] = _incident_media_urls(incident)
    return incident


def _parse_detected_at(raw: Optional[str]) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _hours_since(detected_at: datetime) -> float:
    delta = datetime.now(timezone.utc) - detected_at
    return max(0.0, delta.total_seconds() / 3600.0)


def create_app(
    db_path: Optional[str] = None,
    allow_network: bool = True,
    trigger: str = "auto",
) -> FastAPI:
    """Build the CivicSweep backend app (isolated db + offline mode for tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.db_path = db.init_db(db_path)
        # CIVICSWEEP_OFFLINE=1 forces the OSRM client onto the local cache so
        # unstable hackathon Wi-Fi can never stall route optimization.
        app.state.osrm = OSRMClient(
            allow_network=allow_network and not config.offline_enabled()
        )
        logger.info("CivicSweep backend ready (db=%s)", app.state.db_path)
        yield

    app = FastAPI(title=SERVICE_NAME, version="0.4.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    ws_manager = ConnectionManager()
    app.state.ws_manager = ws_manager

    media_dir = config.STAGE2_INCIDENTS_DIR
    media_dir.mkdir(parents=True, exist_ok=True)
    demo_media_dir = config.ROOT_DIR / "demo_data" / "incidents"
    media_dirs = [media_dir]
    if demo_media_dir.is_dir():
        media_dirs.append(demo_media_dir)
    app.mount("/media/incidents", _MultiDirStaticFiles(media_dirs), name="incidents_media")

    # ------------------------------------------------------------------
    # Routing helpers
    # ------------------------------------------------------------------

    def _db_path() -> str:
        return getattr(app.state, "db_path", db.init_db(db_path))

    def _incident_to_stop(incident: dict[str, Any]) -> IncidentStop:
        camera = camera_by_id(incident.get("camera_id") or "")
        lat = camera["lat"] if camera else DEPOT["lat"]
        lon = camera["lon"] if camera else DEPOT["lon"]
        return IncidentStop(
            incident_id=incident["event_id"],
            camera_id=incident.get("camera_id") or "UNKNOWN",
            location_name=camera["name"] if camera else (incident.get("camera_id") or "Unknown"),
            lat=float(lat),
            lon=float(lon),
            severity_score=float(incident.get("severity_score") or 0.0),
            severity_tier=incident.get("severity_tier") or "low",
            estimated_waste_kg=float(incident.get("estimated_waste_kg") or 0.0),
        )

    def _recalculate_routes(trigger_reason: str) -> dict[str, Any]:
        """Fresh OR-Tools CVRP across active incidents, persisted as a route run."""
        incidents = db.active_incidents(_db_path())
        stops = [_incident_to_stop(inc) for inc in incidents]
        result = solve_cvrp(stops, TRUCKS, DEPOT, client=app.state.osrm, time_limit_s=2.0)
        db.save_route_run(
            routes_json=result,
            total_distance_km=result["total_distance_km"],
            total_duration_min=result["total_duration_min"],
            deferred_json=result["deferred"],
            trigger=trigger_reason,
            db_path=_db_path(),
        )
        db.update_truck_after_routing(result["routes"], db_path=_db_path())
        return result

    # ------------------------------------------------------------------
    # REST endpoints
    # ------------------------------------------------------------------

    @app.get("/api/health", response_model=HealthOut)
    def health() -> dict[str, Any]:
        counts = db.db_counts(_db_path())
        active = len(db.active_incidents(_db_path()))
        return {
            "status": "ok",
            "service": SERVICE_NAME,
            "db": counts,
            "active_incidents": active,
            "ws_clients": ws_manager.connection_count,
        }

    @app.get("/api/cameras")
    def cameras() -> dict[str, Any]:
        return {"cameras": db.list_cameras(_db_path())}

    @app.post("/api/incidents/ingest", response_model=IngestOut)
    async def ingest_incident(request: IngestRequest) -> dict[str, Any]:
        payload = request.report_payload()
        report: dict[str, Any] = {}
        if request.report_path:
            raw_path = Path(request.report_path)
            root_dir = config.ROOT_DIR.resolve()
            allowed_roots = (
                config.OUTPUTS_DIR.resolve(),
                (root_dir / "demo_data").resolve(),
            )
            candidate = raw_path if raw_path.is_absolute() else (root_dir / raw_path)
            try:
                resolved = candidate.resolve()
            except OSError as exc:
                raise HTTPException(status_code=400, detail=f"invalid report_path: {exc}") from exc
            if not any(resolved.is_relative_to(base) for base in allowed_roots):
                raise HTTPException(
                    status_code=400,
                    detail="invalid report_path: must resolve inside outputs/ or demo_data/",
                )
            if resolved.suffix.lower() != ".json":
                raise HTTPException(status_code=400, detail="invalid report_path: must be a .json file")
            if not resolved.is_file():
                raise HTTPException(status_code=404, detail=f"report_path not found: {request.report_path}")
            try:
                report = json.loads(resolved.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"invalid report JSON: {exc}") from exc

        merged: dict[str, Any] = {**report, **payload}
        event_id = merged.get("event_id")
        if not event_id:
            raise HTTPException(status_code=422, detail="event_id is required (directly or via report_path)")

        camera_id = merged.get("camera_id")
        camera = camera_by_id(camera_id or "")
        if camera is None:
            raise HTTPException(status_code=422, detail=f"unknown camera_id: {camera_id!r}")

        waste_boxes = request.waste_boxes
        if waste_boxes is None and merged.get("waste_boxes"):
            waste_boxes = merged["waste_boxes"]

        accumulation = request.accumulation_override
        if accumulation is None:
            if waste_boxes:
                accumulation = compute_ground_plane_coverage(
                    camera["roi_polygon"], waste_boxes, frame_size=None
                )
            else:
                # No boxes and no override: heuristic from Stage 1 confidence.
                confidence = float(merged.get("stage1_confidence") or 0.0)
                accumulation = min(100.0, 30.0 + 50.0 * confidence)

        detected_at = _parse_detected_at(request.detected_at or merged.get("detected_at"))
        hours = _hours_since(detected_at)
        obstruction = estimate_obstruction(camera["default_obstruction"], waste_boxes)
        severity = compute_severity(
            accumulation_pct=float(accumulation),
            hours_uncleaned=hours,
            env_risk=float(camera["default_env_risk"]),
            obstruction=obstruction,
        )
        waste_kg = estimate_waste_kg(float(accumulation), merged.get("waste_class") or "garbage_bag")

        record = {
            "event_id": str(event_id),
            "camera_id": camera_id,
            "trigger_path": merged.get("trigger_path"),
            "offender_vehicle_id": merged.get("offender_vehicle_id"),
            "vehicle_class": merged.get("vehicle_class"),
            "waste_class": merged.get("waste_class"),
            "stage1_confidence": merged.get("stage1_confidence"),
            "plate_text": merged.get("plate_text"),
            "plate_status": merged.get("plate_status"),
            "ocr_confidence": merged.get("ocr_confidence"),
            "accumulation_pct": round(float(accumulation), 2),
            "duration_hours": round(hours, 4),
            "env_risk": camera["default_env_risk"],
            "obstruction": obstruction,
            "severity_score": round(severity["score"], 2),
            "severity_tier": severity["tier"],
            "estimated_waste_kg": round(waste_kg, 1),
            "verification_status": merged.get("verification_status", "awaiting_verification"),
            "cleanup_status": merged.get("cleanup_status", "queued"),
            "masked_keyframes": merged.get("masked_keyframes") or {},
            "selected_crops": merged.get("selected_crops") or [],
            "clip_buffer_mp4": merged.get("clip_buffer_mp4"),
            "best_plate_crop": merged.get("best_plate_crop"),
            "report": merged,
            "detected_at": detected_at.isoformat(),
        }
        db.insert_incident(record, db_path=_db_path())
        incident = db.get_incident(str(event_id), db_path=_db_path()) or {}

        routes = _recalculate_routes(trigger)
        await ws_manager.broadcast_safe("incident_created", _with_media_urls(dict(incident)))
        await ws_manager.broadcast_safe("route_updated", routes)
        return {"incident": _with_media_urls(dict(incident)), "routes": routes}

    @app.get("/api/incidents", response_model=IncidentListOut)
    def list_incidents(
        verification_status: Optional[str] = None,
        cleanup_status: Optional[str] = None,
        severity_tier: Optional[str] = None,
    ) -> dict[str, Any]:
        items = db.list_incidents(
            verification_status=verification_status,
            cleanup_status=cleanup_status,
            severity_tier=severity_tier,
            db_path=_db_path(),
        )
        return {"incidents": [_with_media_urls(item) for item in items], "count": len(items)}

    @app.get("/api/incidents/{incident_id}", response_model=IncidentDetailOut)
    def incident_detail(incident_id: str) -> dict[str, Any]:
        incident = db.get_incident(incident_id, db_path=_db_path())
        if incident is None:
            raise HTTPException(status_code=404, detail=f"incident not found: {incident_id}")
        return {"incident": _with_media_urls(incident)}

    @app.post("/api/incidents/{incident_id}/verify", response_model=VerifyOut)
    async def verify_incident(incident_id: str, body: VerifyRequest) -> dict[str, Any]:
        incident = db.get_incident(incident_id, db_path=_db_path())
        if incident is None:
            raise HTTPException(status_code=404, detail=f"incident not found: {incident_id}")

        new_status = "verified" if body.action == "approve" else "rejected"
        updated = db.update_verification(
            incident_id,
            new_status,
            corrected_plate=body.corrected_plate,
            notes=body.notes,
            db_path=_db_path(),
        )
        # A rejected enforcement plate keeps the genuine garbage queued unless
        # the caller explicitly dismisses the cleanup task.
        cleanup_changed = False
        if body.action == "reject" and body.dismiss_cleanup:
            updated = db.update_cleanup(incident_id, "resolved", verified_by="admin", db_path=_db_path())
            cleanup_changed = True

        await ws_manager.broadcast_safe("incident_verified", _with_media_urls(dict(updated or {})))
        routes: Optional[dict[str, Any]] = None
        if cleanup_changed:
            routes = _recalculate_routes(trigger)
            await ws_manager.broadcast_safe("route_updated", routes)
        return {"incident": _with_media_urls(dict(updated or {}))}

    @app.post("/api/incidents/{incident_id}/resolve", response_model=ResolveOut)
    async def resolve_incident(incident_id: str, body: ResolveRequest) -> dict[str, Any]:
        incident = db.get_incident(incident_id, db_path=_db_path())
        if incident is None:
            raise HTTPException(status_code=404, detail=f"incident not found: {incident_id}")
        updated = db.update_cleanup(
            incident_id,
            "resolved",
            post_cleanup_coverage_pct=body.post_cleanup_coverage_pct,
            verified_by=body.verified_by,
            db_path=_db_path(),
        )
        routes = _recalculate_routes(trigger)
        await ws_manager.broadcast_safe("incident_resolved", _with_media_urls(dict(updated or {})))
        await ws_manager.broadcast_safe("route_updated", routes)
        return {"incident": _with_media_urls(dict(updated or {})), "routes": routes}

    @app.get("/api/fleet/routes", response_model=RoutesOut)
    def fleet_routes() -> dict[str, Any]:
        run = db.latest_route_run(_db_path())
        if run is None:
            raise HTTPException(status_code=404, detail="no route run yet")
        return {"routes": run["routes_json"]}

    @app.post("/api/fleet/optimize", response_model=RoutesOut)
    async def force_optimize() -> dict[str, Any]:
        routes = _recalculate_routes("manual")
        await ws_manager.broadcast_safe("route_updated", routes)
        return {"routes": routes}

    @app.get("/api/analytics/summary", response_model=AnalyticsOut)
    def analytics_summary() -> dict[str, Any]:
        path = _db_path()
        incidents = db.list_incidents(db_path=path)
        active = [i for i in incidents if i["cleanup_status"] in ("queued", "assigned")]
        resolved = [i for i in incidents if i["cleanup_status"] == "resolved"]
        critical = [i for i in active if i["severity_tier"] == "critical"]
        verification_queue = [i for i in incidents if i["verification_status"] == "awaiting_verification"]

        stops = [_incident_to_stop(i) for i in active]
        dynamic = solve_cvrp(stops, TRUCKS, DEPOT, client=app.state.osrm, time_limit_s=2.0)
        fixed = fixed_baseline_routes(stops, TRUCKS, DEPOT, client=app.state.osrm)

        dyn_km = dynamic["total_distance_km"]
        fix_km = fixed["total_distance_km"]
        saved_pct = 100.0 * (fix_km - dyn_km) / fix_km if fix_km > 0 else 0.0
        dyn_fuel = dyn_km / config.FUEL_KM_PER_L
        fix_fuel = fix_km / config.FUEL_KM_PER_L
        return {
            "active_incidents": len(active),
            "critical_incidents": len(critical),
            "resolved_incidents": len(resolved),
            "verification_queue": len(verification_queue),
            "dynamic_total_distance_km": round(dyn_km, 3),
            "fixed_baseline_distance_km": round(fix_km, 3),
            "distance_saved_pct": round(saved_pct, 2),
            "dynamic_fuel_litres": round(dyn_fuel, 2),
            "fixed_fuel_litres": round(fix_fuel, 2),
            "fuel_saved_litres": round(fix_fuel - dyn_fuel, 2),
            "fuel_saved_pct": round(100.0 * (fix_fuel - dyn_fuel) / fix_fuel, 2) if fix_fuel > 0 else 0.0,
        }

    @app.get("/api/analytics/benchmark")
    def analytics_benchmark() -> dict[str, Any]:
        bench_path = config.OUTPUTS_DIR / "phase4_routing_benchmark.json"
        if not bench_path.exists():
            raise HTTPException(status_code=404, detail="benchmark report not generated yet")
        return json.loads(bench_path.read_text(encoding="utf-8-sig"))

    @app.post("/api/demo/reset")
    async def demo_reset() -> dict[str, Any]:
        """Wipe + reseed the demo database so a rehearsal starts clean.

        Guarded behind ``CIVICSWEEP_DEMO_MODE=1``; returns 404 otherwise so the
        endpoint is invisible in normal (non-demo) deployments.
        """
        if not config.demo_mode_enabled():
            raise HTTPException(
                status_code=404,
                detail="demo mode is disabled (set CIVICSWEEP_DEMO_MODE=1)",
            )
        counts = db.reset_demo_state(_db_path())
        routes = _recalculate_routes("demo_reset")
        await ws_manager.broadcast_safe("route_updated", routes)
        return {"status": "reset", "db": counts, "routes": routes}

    # ------------------------------------------------------------------
    # WebSocket
    # ------------------------------------------------------------------

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await ws_manager.connect(websocket)
        try:
            while True:
                # Keep the socket alive; ignore any client pings/msgs.
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await ws_manager.disconnect(websocket)

    return app


app = create_app()
