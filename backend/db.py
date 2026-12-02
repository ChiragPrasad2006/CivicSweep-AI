"""SQLite persistence for CivicSweep-AI (WAL mode) with clean repository
helpers for cameras, incidents, trucks and route runs.

The database path defaults to ``outputs/civicsweep.db`` and can be overridden
with the ``CIVICSWEEP_DB_PATH`` environment variable (used for isolated tests).
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from backend import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    camera_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    zone_type TEXT NOT NULL,
    default_env_risk REAL NOT NULL,
    default_obstruction REAL NOT NULL,
    roi_polygon TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT UNIQUE NOT NULL,
    camera_id TEXT,
    trigger_path TEXT,
    offender_vehicle_id TEXT,
    vehicle_class TEXT,
    waste_class TEXT,
    stage1_confidence REAL,
    plate_text TEXT,
    plate_status TEXT,
    ocr_confidence REAL,
    accumulation_pct REAL,
    duration_hours REAL,
    env_risk REAL,
    obstruction REAL,
    severity_score REAL,
    severity_tier TEXT,
    estimated_waste_kg REAL,
    verification_status TEXT NOT NULL DEFAULT 'awaiting_verification',
    cleanup_status TEXT NOT NULL DEFAULT 'queued',
    corrected_plate TEXT,
    verify_notes TEXT,
    verified_by TEXT,
    post_cleanup_coverage_pct REAL,
    masked_keyframes_json TEXT,
    selected_crops_json TEXT,
    clip_buffer_mp4 TEXT,
    best_plate_crop TEXT,
    report_json TEXT,
    detected_at TEXT,
    resolved_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trucks (
    truck_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    capacity_kg REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'idle',
    current_lat REAL,
    current_lon REAL,
    assigned_route_json TEXT
);

CREATE TABLE IF NOT EXISTS route_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    trigger TEXT NOT NULL DEFAULT 'manual',
    routes_json TEXT NOT NULL,
    deferred_json TEXT NOT NULL,
    total_distance_km REAL NOT NULL,
    total_duration_min REAL NOT NULL
);
"""


def resolve_db_path(db_path: Optional[str] = None) -> str:
    if db_path:
        return str(db_path)
    env = os.environ.get("CIVICSWEEP_DB_PATH")
    if env:
        return env
    return str(config.DB_PATH)


def get_conn(db_path: Optional[str] = None) -> sqlite3.Connection:
    conn = sqlite3.connect(resolve_db_path(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: Optional[str] = None) -> str:
    """Create the schema and seed cameras + trucks (idempotent). Returns the db path."""
    from backend.routing.seed_bengaluru import CAMERAS, TRUCKS

    path = resolve_db_path(db_path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = get_conn(path)
    try:
        conn.executescript(_SCHEMA)
        for cam in CAMERAS:
            conn.execute(
                """INSERT INTO cameras (camera_id, name, lat, lon, zone_type,
                     default_env_risk, default_obstruction, roi_polygon)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(camera_id) DO UPDATE SET
                     name=excluded.name, lat=excluded.lat, lon=excluded.lon,
                     zone_type=excluded.zone_type,
                     default_env_risk=excluded.default_env_risk,
                     default_obstruction=excluded.default_obstruction,
                     roi_polygon=excluded.roi_polygon""",
                (
                    cam["camera_id"], cam["name"], cam["lat"], cam["lon"],
                    cam["zone_type"], cam["default_env_risk"],
                    cam["default_obstruction"], json.dumps(cam["roi_polygon"]),
                ),
            )
        for truck in TRUCKS:
            conn.execute(
                """INSERT INTO trucks (truck_id, name, capacity_kg, status, current_lat, current_lon)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(truck_id) DO UPDATE SET
                     name=excluded.name, capacity_kg=excluded.capacity_kg""",
                (
                    truck["truck_id"], truck["name"], truck["capacity_kg"],
                    truck["status"], truck["lat"], truck["lon"],
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return path


# ----------------------------------------------------------------------
# Cameras & trucks
# ----------------------------------------------------------------------


def list_cameras(db_path: Optional[str] = None) -> list[dict[str, Any]]:
    conn = get_conn(db_path)
    try:
        rows = conn.execute("SELECT * FROM cameras ORDER BY camera_id").fetchall()
        return [dict(r) | {"roi_polygon": json.loads(r["roi_polygon"])} for r in rows]
    finally:
        conn.close()


def list_trucks(db_path: Optional[str] = None) -> list[dict[str, Any]]:
    conn = get_conn(db_path)
    try:
        rows = conn.execute("SELECT * FROM trucks ORDER BY truck_id").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["assigned_route_json"] = json.loads(r["assigned_route_json"]) if r["assigned_route_json"] else None
            out.append(item)
        return out
    finally:
        conn.close()


def update_truck_after_routing(routes: list[dict], db_path: Optional[str] = None) -> None:
    """Persist per-truck route assignment and status after an optimization run."""
    conn = get_conn(db_path)
    try:
        for route in routes:
            stops = route.get("stops") or []
            last = stops[-1] if stops else None
            conn.execute(
                """UPDATE trucks SET status=?, assigned_route_json=? WHERE truck_id=?""",
                (
                    "en_route" if stops else "idle",
                    json.dumps(route),
                    route["truck_id"],
                ),
            )
            if last is not None:
                cam = conn.execute(
                    "SELECT lat, lon FROM cameras WHERE camera_id=?", (last["camera_id"],)
                ).fetchone()
                if cam:
                    conn.execute(
                        "UPDATE trucks SET current_lat=?, current_lon=? WHERE truck_id=?",
                        (cam["lat"], cam["lon"], route["truck_id"]),
                    )
        conn.commit()
    finally:
        conn.close()


# ----------------------------------------------------------------------
# Incidents
# ----------------------------------------------------------------------


def insert_incident(record: dict[str, Any], db_path: Optional[str] = None) -> int:
    """Insert or update an incident by event_id. Returns the row id."""
    conn = get_conn(db_path)
    try:
        cur = conn.execute(
            """INSERT INTO incidents (
                 event_id, camera_id, trigger_path, offender_vehicle_id, vehicle_class,
                 waste_class, stage1_confidence, plate_text, plate_status, ocr_confidence,
                 accumulation_pct, duration_hours, env_risk, obstruction,
                 severity_score, severity_tier, estimated_waste_kg,
                 verification_status, cleanup_status, corrected_plate,
                 masked_keyframes_json, selected_crops_json, clip_buffer_mp4,
                 best_plate_crop, report_json, detected_at, created_at
               ) VALUES (
                 :event_id, :camera_id, :trigger_path, :offender_vehicle_id, :vehicle_class,
                 :waste_class, :stage1_confidence, :plate_text, :plate_status, :ocr_confidence,
                 :accumulation_pct, :duration_hours, :env_risk, :obstruction,
                 :severity_score, :severity_tier, :estimated_waste_kg,
                 :verification_status, :cleanup_status, :corrected_plate,
                 :masked_keyframes_json, :selected_crops_json, :clip_buffer_mp4,
                 :best_plate_crop, :report_json, :detected_at, :created_at
               )
               ON CONFLICT(event_id) DO UPDATE SET
                 camera_id=excluded.camera_id,
                 trigger_path=excluded.trigger_path,
                 offender_vehicle_id=excluded.offender_vehicle_id,
                 vehicle_class=excluded.vehicle_class,
                 waste_class=excluded.waste_class,
                 stage1_confidence=excluded.stage1_confidence,
                 plate_text=excluded.plate_text,
                 plate_status=excluded.plate_status,
                 ocr_confidence=excluded.ocr_confidence,
                 accumulation_pct=excluded.accumulation_pct,
                 duration_hours=excluded.duration_hours,
                 env_risk=excluded.env_risk,
                 obstruction=excluded.obstruction,
                 severity_score=excluded.severity_score,
                 severity_tier=excluded.severity_tier,
                 estimated_waste_kg=excluded.estimated_waste_kg,
                 verification_status=excluded.verification_status,
                 cleanup_status=excluded.cleanup_status,
                 masked_keyframes_json=excluded.masked_keyframes_json,
                 selected_crops_json=excluded.selected_crops_json,
                 clip_buffer_mp4=excluded.clip_buffer_mp4,
                 best_plate_crop=excluded.best_plate_crop,
                 report_json=excluded.report_json,
                 detected_at=excluded.detected_at
            """,
            {
                "event_id": record["event_id"],
                "camera_id": record.get("camera_id"),
                "trigger_path": record.get("trigger_path"),
                "offender_vehicle_id": record.get("offender_vehicle_id"),
                "vehicle_class": record.get("vehicle_class"),
                "waste_class": record.get("waste_class"),
                "stage1_confidence": record.get("stage1_confidence"),
                "plate_text": record.get("plate_text"),
                "plate_status": record.get("plate_status"),
                "ocr_confidence": record.get("ocr_confidence"),
                "accumulation_pct": record.get("accumulation_pct"),
                "duration_hours": record.get("duration_hours"),
                "env_risk": record.get("env_risk"),
                "obstruction": record.get("obstruction"),
                "severity_score": record.get("severity_score"),
                "severity_tier": record.get("severity_tier"),
                "estimated_waste_kg": record.get("estimated_waste_kg"),
                "verification_status": record.get("verification_status", "awaiting_verification"),
                "cleanup_status": record.get("cleanup_status", "queued"),
                "corrected_plate": record.get("corrected_plate"),
                "masked_keyframes_json": json.dumps(record.get("masked_keyframes") or {}),
                "selected_crops_json": json.dumps(record.get("selected_crops") or []),
                "clip_buffer_mp4": record.get("clip_buffer_mp4"),
                "best_plate_crop": record.get("best_plate_crop"),
                "report_json": json.dumps(record.get("report") or record),
                "detected_at": record.get("detected_at") or _now(),
                "created_at": _now(),
            },
        )
        conn.commit()
        row_id = int(cur.lastrowid or 0)
    finally:
        conn.close()
    return row_id


def _row_to_incident(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["masked_keyframes"] = json.loads(item.pop("masked_keyframes_json") or "{}")
    item["selected_crops"] = json.loads(item.pop("selected_crops_json") or "[]")
    item.pop("report_json", None)
    return item


def get_incident(event_id: str, db_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    conn = get_conn(db_path)
    try:
        row = conn.execute("SELECT * FROM incidents WHERE event_id=?", (event_id,)).fetchone()
        return _row_to_incident(row) if row else None
    finally:
        conn.close()


def list_incidents(
    verification_status: Optional[str] = None,
    cleanup_status: Optional[str] = None,
    severity_tier: Optional[str] = None,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    query = "SELECT * FROM incidents"
    clauses, params = [], []
    if verification_status:
        clauses.append("verification_status=?")
        params.append(verification_status)
    if cleanup_status:
        clauses.append("cleanup_status=?")
        params.append(cleanup_status)
    if severity_tier:
        clauses.append("severity_tier=?")
        params.append(severity_tier)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC"
    conn = get_conn(db_path)
    try:
        rows = conn.execute(query, params).fetchall()
        return [_row_to_incident(r) for r in rows]
    finally:
        conn.close()


def active_incidents(db_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Uncleaned incidents eligible for routing (cleanup queued or assigned)."""
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM incidents WHERE cleanup_status IN ('queued', 'assigned') "
            "ORDER BY severity_score DESC"
        ).fetchall()
        return [_row_to_incident(r) for r in rows]
    finally:
        conn.close()


def update_verification(
    event_id: str,
    verification_status: str,
    corrected_plate: Optional[str] = None,
    notes: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    conn = get_conn(db_path)
    try:
        conn.execute(
            """UPDATE incidents SET verification_status=?,
                 corrected_plate=COALESCE(?, corrected_plate),
                 verify_notes=COALESCE(?, verify_notes)
               WHERE event_id=?""",
            (verification_status, corrected_plate, notes, event_id),
        )
        if corrected_plate:
            conn.execute(
                "UPDATE incidents SET plate_text=? WHERE event_id=?", (corrected_plate, event_id)
            )
        conn.commit()
    finally:
        conn.close()
    return get_incident(event_id, db_path)


def update_cleanup(
    event_id: str,
    cleanup_status: str,
    post_cleanup_coverage_pct: Optional[float] = None,
    verified_by: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    conn = get_conn(db_path)
    try:
        conn.execute(
            """UPDATE incidents SET cleanup_status=?,
                 post_cleanup_coverage_pct=COALESCE(?, post_cleanup_coverage_pct),
                 verified_by=COALESCE(?, verified_by),
                 resolved_at=CASE WHEN ?='resolved' THEN ? ELSE resolved_at END
               WHERE event_id=?""",
            (cleanup_status, post_cleanup_coverage_pct, verified_by, cleanup_status, _now(), event_id),
        )
        conn.commit()
    finally:
        conn.close()
    return get_incident(event_id, db_path)


def db_counts(db_path: Optional[str] = None) -> dict[str, int]:
    conn = get_conn(db_path)
    try:
        counts = {}
        for table in ("cameras", "incidents", "trucks", "route_runs"):
            counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return counts
    finally:
        conn.close()


def reset_demo_state(db_path: Optional[str] = None) -> dict[str, int]:
    """Wipe incidents + route runs and reseed cameras/trucks (rehearsal reset).

    Used by the guarded ``POST /api/demo/reset`` endpoint so a demo can be
    replayed from a clean, deterministic state.
    """
    path = resolve_db_path(db_path)
    init_db(path)
    from backend.routing.seed_bengaluru import DEPOT

    conn = get_conn(path)
    try:
        conn.execute("DELETE FROM incidents")
        conn.execute("DELETE FROM route_runs")
        conn.execute(
            "UPDATE trucks SET status='idle', assigned_route_json=NULL, "
            "current_lat=?, current_lon=?",
            (DEPOT["lat"], DEPOT["lon"]),
        )
        conn.commit()
    finally:
        conn.close()
    return db_counts(path)


# ----------------------------------------------------------------------
# Route runs
# ----------------------------------------------------------------------


def save_route_run(
    routes_json: dict[str, Any],
    total_distance_km: float,
    total_duration_min: float,
    deferred_json: list[str],
    trigger: str = "auto",
    db_path: Optional[str] = None,
) -> int:
    conn = get_conn(db_path)
    try:
        cur = conn.execute(
            """INSERT INTO route_runs (created_at, trigger, routes_json, deferred_json,
                                       total_distance_km, total_duration_min)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                _now(),
                trigger,
                json.dumps(routes_json),
                json.dumps(deferred_json),
                float(total_distance_km),
                float(total_duration_min),
            ),
        )
        conn.commit()
        row_id = int(cur.lastrowid or 0)
    finally:
        conn.close()
    return row_id


def latest_route_run(db_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    conn = get_conn(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM route_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["routes_json"] = json.loads(item["routes_json"])
        item["deferred_json"] = json.loads(item["deferred_json"])
        return item
    finally:
        conn.close()
