"""Pydantic v2 request/response models for the CivicSweep-AI backend API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class IngestRequest(BaseModel):
    """Incident ingest: a full Stage 2 report payload, or a report_path reference.

    ``report_path`` points at an ``incident_report.json`` (relative to the repo
    root or absolute). Extra keys (event_id, camera_id, plate_text, ...) are
    accepted and merged as report fields. ``waste_boxes`` and
    ``accumulation_override`` refine the severity computation.
    """

    model_config = ConfigDict(extra="allow")

    report_path: Optional[str] = None
    waste_boxes: Optional[list[list[float]]] = None
    accumulation_override: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    detected_at: Optional[str] = None

    def report_payload(self) -> dict[str, Any]:
        """Merge extra fields with the explicitly-typed overrides (typed wins)."""
        payload: dict[str, Any] = dict(self.model_extra or {})
        overrides = self.model_dump(exclude_none=True, exclude={"report_path"})
        payload.update(overrides)
        return payload


class VerifyRequest(BaseModel):
    action: str  # "approve" | "reject"
    corrected_plate: Optional[str] = None
    notes: Optional[str] = None
    dismiss_cleanup: bool = False

    @field_validator("action")
    @classmethod
    def _validate_action(cls, value: str) -> str:
        if value not in ("approve", "reject"):
            raise ValueError("action must be 'approve' or 'reject'")
        return value


class ResolveRequest(BaseModel):
    post_cleanup_coverage_pct: float = Field(ge=0.0, le=100.0)
    verified_by: str = "camera_ai"  # "camera_ai" | "admin"


class HealthOut(BaseModel):
    status: str
    service: str
    db: dict[str, int]
    active_incidents: int
    ws_clients: int


class CameraOut(BaseModel):
    camera_id: str
    name: str
    lat: float
    lon: float
    zone_type: str
    default_env_risk: float
    default_obstruction: float
    roi_polygon: list


class IncidentListOut(BaseModel):
    incidents: list[dict[str, Any]]
    count: int


class IncidentDetailOut(BaseModel):
    incident: dict[str, Any]


class IngestOut(BaseModel):
    incident: dict[str, Any]
    routes: dict[str, Any]


class VerifyOut(BaseModel):
    incident: dict[str, Any]


class ResolveOut(BaseModel):
    incident: dict[str, Any]
    routes: dict[str, Any]


class RoutesOut(BaseModel):
    routes: dict[str, Any]


class AnalyticsOut(BaseModel):
    active_incidents: int
    critical_incidents: int
    resolved_incidents: int
    verification_queue: int
    dynamic_total_distance_km: float
    fixed_baseline_distance_km: float
    distance_saved_pct: float
    dynamic_fuel_litres: float
    fixed_fuel_litres: float
    fuel_saved_litres: float
    fuel_saved_pct: float
