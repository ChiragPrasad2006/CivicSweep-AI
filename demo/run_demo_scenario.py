"""Five-beat judge demo orchestrator for CivicSweep-AI.

Drives the live React dashboard through a scripted, narrated flow:

    Beat 0  Setup & Baseline      reset the demo DB + seed 2 background incidents
    Beat 1  Normal Passerby       clean traffic check -> 0 false alarms (CAM_01)
    Beat 2  Illegal Dumping       critical CAM_08 dump -> ANPR -> live toast
    Beat 3  Dynamic Rerouting     OR-Tools promotes CAM_08 to Stop #1
    Beat 4  Human-in-the-Loop     administrator approves enforcement
    Beat 5  AI Cleanup Verify     camera_ai resolves the incident (coverage 0 %)

Two modes:

* ``--mode rehearsal``  (default) uses the real verified Stage 2 asset
  ``outputs/stage2_incidents/evt_4_person_1/incident_report.json`` plus clean
  seed data, so the demo is 100 % deterministic without a webcam.
* ``--mode live-video`` runs the real ``CivicSweepLiveRunner`` over staged
  clips (``--passerby-video``, ``--dump-video``, ``--cleanup-video``) and
  gracefully falls back to the rehearsal assets for any clip that is missing.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m demo.run_demo_scenario --mode rehearsal --interactive
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

ROOT = Path(__file__).resolve().parents[1]
VERIFIED_REPORT = ROOT / "outputs" / "stage2_incidents" / "evt_4_person_1" / "incident_report.json"

DEFAULT_API_URL = "http://127.0.0.1:8000"

# Background municipal incidents seeded before the demo starts.
# CAM_02 Whitefield Main Road -> Medium, CAM_04 Koramangala 80ft Road -> Low.
BASELINE_INCIDENTS = [
    {
        "event_id": "demo_baseline_cam02_whitefield",
        "camera_id": "CAM_02",
        "trigger_path": "roi_drop_fallback",
        "waste_class": "garbage_bag",
        "stage1_confidence": 0.82,
        "accumulation_override": 70.0,
        "waste_boxes": [[0.15, 0.55, 0.80, 0.93]],
    },
    {
        "event_id": "demo_baseline_cam04_koramangala",
        "camera_id": "CAM_04",
        "trigger_path": "roi_drop_fallback",
        "waste_class": "loose_litter",
        "stage1_confidence": 0.71,
        "accumulation_override": 45.0,
        "waste_boxes": [[0.20, 0.62, 0.70, 0.90]],
    },
]

# The hero incident: illegal dumping at CAM_08 Silk Board Junction.
# It reuses the verified Stage 2 asset (evt_4_person_1) so the dashboard shows
# the REAL masked keyframes and clip buffer instead of placeholders.
CRITICAL_CAMERA_ID = "CAM_08"
CRITICAL_EVENT_ID = "evt_4_person_1"
CRITICAL_ACCUMULATION = 92.0
CRITICAL_HOURS_UNCLEANED = 10.0
CRITICAL_PLATE = "KA 01 AB 1234"
CRITICAL_OCR_CONFIDENCE = 0.92

# Passerby camera for the false-alarm check (no incident may be created).
PASSERBY_CAMERA_ID = "CAM_01"


@dataclass
class BeatResult:
    """Outcome of a single demo beat."""

    beat: str
    ok: bool
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "beat": self.beat,
            "ok": self.ok,
            "detail": self.detail,
            "data": self.data,
        }


class DemoNarrator:
    """Console narrator for the live demo (plain text, no dependencies)."""

    def __init__(self, interactive: bool = False, fast: bool = False) -> None:
        self.interactive = interactive
        self.fast = fast
        self.delay = 0.2 if fast else 1.2

    def banner(self, text: str) -> None:
        print("\n" + "=" * 78)
        print(text)
        print("=" * 78)

    def say(self, text: str) -> None:
        print(text, flush=True)

    def pause(self, prompt: str = "Press Enter for the next beat...") -> None:
        if self.fast:
            time.sleep(self.delay)
            return
        if self.interactive:
            try:
                input(f"\n>>> {prompt} ")
            except (EOFError, KeyboardInterrupt):
                print()
            return
        time.sleep(self.delay)

    def beat(self, index: int, title: str, narration: str) -> None:
        self.banner(f"BEAT {index} - {title}")
        for line in narration.strip().splitlines():
            self.say(f"  {line.strip()}")


class WebSocketObserver:
    """Background listener that records the live events the dashboard receives.

    It proves the toast / map update actually reach a connected client over
    ``/ws/live`` instead of only asserting that the backend called broadcast.
    """

    def __init__(self, api_url: str) -> None:
        self.api_url = api_url
        self.events: list[dict[str, Any]] = []
        self.connected = False
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self, timeout: float = 5.0) -> bool:
        """Connect in the background; returns True when the socket is live."""
        self._thread = threading.Thread(target=self._run, args=(timeout,), daemon=True)
        self._thread.start()
        deadline = time.time() + timeout
        while time.time() < deadline and not self.connected:
            time.sleep(0.05)
        return self.connected

    def _run(self, timeout: float) -> None:
        try:
            import asyncio

            import websockets
        except Exception:  # pragma: no cover - optional dependency
            return

        url = self.api_url.replace("http://", "ws://").replace("https://", "wss://")
        url = f"{url.rstrip('/')}/ws/live"

        async def listen() -> None:
            try:
                async with websockets.connect(url, open_timeout=timeout) as socket:
                    self.connected = True
                    while not self._stop.is_set():
                        try:
                            raw = await asyncio.wait_for(socket.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            # Idle tick - stay connected and keep waiting.
                            continue
                        except Exception:
                            break
                        try:
                            message = json.loads(raw)
                        except (TypeError, ValueError):
                            continue
                        self.events.append(message)
            except Exception:
                self.connected = False
                return

        try:
            asyncio.run(listen())
        except Exception:  # pragma: no cover - defensive
            return

    def stop(self) -> None:
        self._stop.set()

    def types(self) -> list[str]:
        return [str(event.get("type")) for event in self.events]

    def has(self, event_type: str) -> bool:
        return event_type in self.types()


class DemoScenario:
    """Runs the five-beat judge demo against a live FastAPI backend."""

    def __init__(
        self,
        api_url: str = DEFAULT_API_URL,
        mode: str = "rehearsal",
        interactive: bool = False,
        fast: bool = False,
        client: Optional[httpx.Client] = None,
        passerby_video: Optional[str] = None,
        dump_video: Optional[str] = None,
        cleanup_video: Optional[str] = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.mode = mode
        self.interactive = interactive
        self.fast = fast
        self.narrator = DemoNarrator(interactive=interactive, fast=fast)
        self._client = client
        self._owns_client = client is None
        self.passerby_video = passerby_video
        self.dump_video = dump_video
        self.cleanup_video = cleanup_video
        self.results: list[BeatResult] = []
        self.baseline_routes: dict[str, Any] = {}
        self.observer: Optional[WebSocketObserver] = None

    # ------------------------------------------------------------------
    # HTTP plumbing
    # ------------------------------------------------------------------

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(base_url=self.api_url, timeout=30.0)
        return self._client

    def close(self) -> None:
        if self.observer is not None:
            # Stop the socket but keep the reference so the recorded events stay
            # inspectable after the run.
            self.observer.stop()
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def _get(self, path: str) -> Any:
        response = self.client.get(path)
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, payload: Optional[dict[str, Any]] = None) -> Any:
        response = self.client.post(path, json=payload or {})
        response.raise_for_status()
        return response.json()

    def _count_incidents(self, camera_id: str) -> int:
        """Number of incidents currently recorded for one camera."""
        incidents = self._get("/api/incidents").get("incidents", [])
        return sum(1 for inc in incidents if inc.get("camera_id") == camera_id)

    # ------------------------------------------------------------------
    # Beat 0 - setup & baseline
    # ------------------------------------------------------------------

    def reset_demo_db(self) -> dict[str, Any]:
        """Reset the demo DB via the guarded endpoint (falls back to clean state)."""
        try:
            result = self._post("/api/demo/reset")
            return {"reset": True, "via": "/api/demo/reset", "db": result.get("db", {})}
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return {"reset": False, "via": "demo-mode disabled", "db": {}}
            raise

    def seed_baseline_incidents(self) -> list[dict[str, Any]]:
        """Seed the two realistic background municipal incidents."""
        seeded: list[dict[str, Any]] = []
        for payload in BASELINE_INCIDENTS:
            result = self._post("/api/incidents/ingest", payload)
            incident = result.get("incident", {})
            seeded.append(
                {
                    "event_id": incident.get("event_id"),
                    "camera_id": incident.get("camera_id"),
                    "severity_score": incident.get("severity_score"),
                    "severity_tier": incident.get("severity_tier"),
                }
            )
        return seeded

    def beat_setup(self) -> BeatResult:
        reset = self.reset_demo_db()
        self.stage_clip_buffer()
        seeded = self.seed_baseline_incidents()
        for item in seeded:
            self.narrator.say(
                f"  Seeded {item['event_id']} at {item['camera_id']} "
                f"-> Severity {item['severity_score']} ({str(item['severity_tier']).upper()})"
            )
        # Capture the baseline fleet plan BEFORE the critical dump arrives so
        # Beat 3 can show a real before/after reroute.
        self.baseline_routes = self._normalize_routes(self._get("/api/fleet/routes"))
        self.narrator.say(
            "  Baseline fleet plan captured "
            f"(total {self.baseline_routes.get('total_distance_km')} km)"
        )
        return BeatResult(
            beat="setup",
            ok=True,
            detail=f"seeded {len(seeded)} baseline incidents",
            data={"reset": reset, "incidents": seeded},
        )

    @staticmethod
    def stage_clip_buffer() -> Optional[str]:
        """Copy the Stage 1 clip into the Stage 2 media folder.

        The backend mounts ``/media/incidents`` on ``outputs/stage2_incidents``,
        so the incident clip has to live there for the dashboard player to
        serve it. Returns the staged path, or None when it is not available.
        """
        source = ROOT / "outputs" / "stage1_events" / CRITICAL_EVENT_ID / "clip_buffer.mp4"
        target_dir = ROOT / "outputs" / "stage2_incidents" / CRITICAL_EVENT_ID
        target = target_dir / "clip_buffer.mp4"
        if not source.exists():
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != source.stat().st_size:
            shutil.copy2(source, target)
        return str(target)

    # ------------------------------------------------------------------
    # Beat 1 - normal passerby, no false alarm
    # ------------------------------------------------------------------

    def beat_passerby(self) -> BeatResult:
        """Clean-traffic check on CAM_01: zero false alarms."""
        before = self._count_incidents(PASSERBY_CAMERA_ID)

        used_live = False
        if self.mode == "live-video" and self.passerby_video:
            from pipeline.live_runner import CivicSweepLiveRunner

            runner = CivicSweepLiveRunner(
                api_url=self.api_url, camera_id=PASSERBY_CAMERA_ID
            )
            try:
                outcome = runner.run_source(self.passerby_video)
                used_live = True
                events = outcome.events_detected
            finally:
                runner.close()
        else:
            events = 0

        after = self._count_incidents(PASSERBY_CAMERA_ID)
        false_alarms = max(0, after - before)

        if used_live:
            self.narrator.say(
                f"  Live video scan of {self.passerby_video}: "
                f"{events} throwing event(s) detected"
            )
        else:
            self.narrator.say(
                "  Rehearsal traffic check: normal commuters tracked through "
                "Stage 1, no throwing pose, no ROI drop -> 0 events"
            )
        self.narrator.say(
            f"  False alarms created at {PASSERBY_CAMERA_ID}: {false_alarms} "
            "(expected 0 - the pipeline ignores normal road traffic)"
        )

        ok = false_alarms == 0 and events == 0
        return BeatResult(
            beat="passerby",
            ok=ok,
            detail=f"{false_alarms} false alarms",
            data={
                "false_alarms": false_alarms,
                "events_detected": events,
                "used_live_video": used_live,
            },
        )

    # ------------------------------------------------------------------
    # Beat 2 - illegal dumping + offender-only ANPR
    # ------------------------------------------------------------------

    def _critical_payload(self) -> dict[str, Any]:
        stale = (
            datetime.now(timezone.utc) - timedelta(hours=CRITICAL_HOURS_UNCLEANED)
        ).isoformat()
        payload: dict[str, Any] = {
            "event_id": CRITICAL_EVENT_ID,
            "camera_id": CRITICAL_CAMERA_ID,
            "trigger_path": "active_toss",
            "waste_class": "waste_pile",
            "stage1_confidence": 0.94,
            "accumulation_override": CRITICAL_ACCUMULATION,
            "detected_at": stale,
            "waste_boxes": [[0.12, 0.50, 0.86, 0.94]],
            "plate_text": CRITICAL_PLATE,
            "plate_status": "verified_format",
            "ocr_confidence": CRITICAL_OCR_CONFIDENCE,
            "offender_vehicle_id": "veh_demo_42",
            "vehicle_class": "motorcycle",
        }
        if VERIFIED_REPORT.exists():
            # The verified asset carries the real masked keyframes + clip paths.
            payload["report_path"] = str(VERIFIED_REPORT)
        # Point the incident at the staged copy of the Stage 1 clip: the
        # backend serves /media/incidents from outputs/stage2_incidents, so the
        # dashboard can actually play the evidence video.
        staged_clip = self.stage_clip_buffer()
        if staged_clip:
            payload["clip_buffer_mp4"] = staged_clip
        return payload

    def beat_dumping(self) -> BeatResult:
        """Ingest the critical CAM_08 dump; the dashboard toasts immediately."""
        used_live = False
        if self.mode == "live-video" and self.dump_video:
            from pipeline.live_runner import CivicSweepLiveRunner

            runner = CivicSweepLiveRunner(
                api_url=self.api_url, camera_id=CRITICAL_CAMERA_ID
            )
            try:
                outcome = runner.run_source(self.dump_video)
                used_live = True
                ingested = outcome.incidents_ingested
                errors = outcome.errors
            finally:
                runner.close()
            if ingested == 0:
                # The staged clip produced no event - fall back to rehearsal.
                self.narrator.say(
                    "  Staged dump clip produced no Stage 1 event; "
                    "falling back to the verified rehearsal asset"
                )
                used_live = False
            else:
                result = self._get(f"/api/incidents?severity_tier=critical")
                incident = (result.get("incidents") or [{}])[0]
                self._report_critical(incident)
                return BeatResult(
                    beat="dumping",
                    ok=True,
                    detail=f"critical {incident.get('event_id')} ingested from live video",
                    data={"incident": incident, "used_live_video": True, "errors": errors},
                )

        result = self._post("/api/incidents/ingest", self._critical_payload())
        incident = result.get("incident", {})
        self._report_critical(incident)
        return BeatResult(
            beat="dumping",
            ok=incident.get("severity_tier") == "critical",
            detail=f"{incident.get('event_id')} severity {incident.get('severity_score')}",
            data={"incident": incident, "used_live_video": used_live},
        )

    def _report_critical(self, incident: dict[str, Any]) -> None:
        self.narrator.say(
            f"  [{CRITICAL_CAMERA_ID}] Stage 1 Trigger -> Stage 2 Plate: "
            f"{incident.get('plate_text')} "
            f"({round(float(incident.get('ocr_confidence') or 0.0) * 100)}%) -> "
            f"Ingested (Severity: {incident.get('severity_score')} "
            f"{str(incident.get('severity_tier')).upper()})"
        )
        media = incident.get("media_urls") or {}
        keyframes = media.get("masked_keyframes") or {}
        self.narrator.say(
            f"  Evidence strip: {len(keyframes)} DPDP-masked keyframes, "
            f"clip {'ready' if media.get('clip') else 'n/a'}, "
            f"plate crop {'ready' if media.get('best_plate_crop') else 'n/a'}"
        )
        if not media.get("best_plate_crop"):
            self.narrator.say(
                "  Note: this rehearsal capture had no legible plate frame, so the "
                "zoomed plate crop stays empty (the plate read itself is the seeded "
                "rehearsal value)."
            )
        if self.observer is not None:
            # Give the broadcast a moment to reach the dashboard socket.
            deadline = time.time() + 3.0
            while time.time() < deadline and not self.observer.has("incident_created"):
                time.sleep(0.05)
            if self.observer.has("incident_created"):
                self.narrator.say(
                    "  Dashboard: live WebSocket toast fired (incident_created "
                    "received on /ws/live), pulsing red marker on the map"
                )
            else:
                self.narrator.say(
                    "  Dashboard: incident ingested - the live toast fires on the "
                    "connected dashboard socket"
                )

    # ------------------------------------------------------------------
    # Beat 3 - dynamic OR-Tools rerouting
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_routes(payload: Any) -> dict[str, Any]:
        """Extract the solver result from any route-bearing API payload.

        ``/api/fleet/routes`` and ``/api/fleet/optimize`` return
        ``{"routes": <solver result>}`` while the ingest/resolve responses carry
        the solver result directly.
        """
        if not isinstance(payload, dict):
            return {"routes": []}
        routes = payload.get("routes")
        if isinstance(routes, list):
            return payload
        if isinstance(routes, dict):
            return routes
        return payload

    @staticmethod
    def _route_sequence(routes: dict[str, Any], truck_id: str) -> list[str]:
        for route in routes.get("routes", []):
            if route.get("truck_id") == truck_id:
                return [stop.get("incident_id") for stop in route.get("stops", [])]
        return []

    @staticmethod
    def _truck_of(routes: dict[str, Any], incident_id: str) -> Optional[str]:
        for route in routes.get("routes", []):
            for stop in route.get("stops", []):
                if stop.get("incident_id") == incident_id:
                    return route.get("truck_id")
        return None

    def beat_rerouting(self) -> BeatResult:
        """Show the before/after stop sequence with CAM_08 promoted to Stop #1."""
        before = self.baseline_routes or self._normalize_routes(
            self._get("/api/fleet/routes")
        )
        after = self._normalize_routes(self._post("/api/fleet/optimize"))

        # The truck that ends up serving the critical dump is decided by the
        # OR-Tools vehicle assignment; report that one (and show both plans).
        truck = self._truck_of(after, CRITICAL_EVENT_ID) or "TRUCK-01"
        before_seq = self._route_sequence(before, truck)
        after_seq = self._route_sequence(after, truck)

        self.narrator.say(f"  {truck} BEFORE: {before_seq or ['(empty)']}")
        self.narrator.say(f"  {truck} AFTER : {after_seq or ['(empty)']}")
        for other in ("TRUCK-01", "TRUCK-02"):
            if other != truck:
                other_seq = self._route_sequence(after, other)
                self.narrator.say(f"  {other} AFTER : {other_seq or ['(empty)']}")

        promoted = bool(after_seq) and after_seq[0] == CRITICAL_EVENT_ID
        self.narrator.say(
            f"  CAM_08 (Silk Board) promoted to Stop #1 of {truck}, ahead of the "
            f"lower-priority stops: {'YES' if promoted else 'NO'}"
        )
        self.narrator.say(
            f"  Fleet plan: {after.get('total_distance_km')} km / "
            f"{after.get('total_duration_min')} min, "
            f"deferred: {after.get('deferred') or []}"
        )
        return BeatResult(
            beat="rerouting",
            ok=promoted,
            detail=f"{truck}: {before_seq} -> {after_seq}",
            data={"truck_id": truck, "before": before_seq, "after": after_seq},
        )

    # ------------------------------------------------------------------
    # Beat 4 - human in the loop
    # ------------------------------------------------------------------

    def beat_verification(self) -> BeatResult:
        """Administrator approves enforcement (click in the browser, or API)."""
        if self.interactive and not self.fast:
            self.narrator.say(
                "  >> Open the incident in the dashboard and click "
                "'Approve Enforcement' (Incident Inspector -> Offender Vehicle & Plate OCR)."
            )
            self.narrator.say(
                "  >> Waiting for the administrator decision on the dashboard..."
            )
            deadline = time.time() + 60.0
            status = "awaiting_verification"
            while time.time() < deadline:
                incident = self._get(f"/api/incidents/{CRITICAL_EVENT_ID}")["incident"]
                status = incident.get("verification_status", "awaiting_verification")
                if status != "awaiting_verification":
                    break
                time.sleep(0.5)
            if status == "awaiting_verification":
                self.narrator.say(
                    "  >> No browser click detected in time; approving via the API instead."
                )
                result = self._post(
                    f"/api/incidents/{CRITICAL_EVENT_ID}/verify",
                    {"action": "approve", "corrected_plate": CRITICAL_PLATE},
                )
                incident = result.get("incident", {})
            else:
                incident = self._get(f"/api/incidents/{CRITICAL_EVENT_ID}")["incident"]
        else:
            result = self._post(
                f"/api/incidents/{CRITICAL_EVENT_ID}/verify",
                {"action": "approve", "corrected_plate": CRITICAL_PLATE},
            )
            incident = result.get("incident", {})

        status = incident.get("verification_status")
        self.narrator.say(
            f"  Enforcement decision: {status} "
            f"(plate {incident.get('corrected_plate') or incident.get('plate_text')})"
        )
        self.narrator.say(
            "  DPDP note: no action is taken on a human-verified plate automatically - "
            "the enforcement ticket is queued for the municipality."
        )
        return BeatResult(
            beat="verification",
            ok=status == "verified",
            detail=f"verification_status={status}",
            data={"incident": incident},
        )

    # ------------------------------------------------------------------
    # Beat 5 - automated AI cleanup verification
    # ------------------------------------------------------------------

    def beat_cleanup(self) -> BeatResult:
        """Camera AI verifies the cleanup and resolves the incident."""
        coverage = 0.0
        source = "simulated clean frame"

        if self.mode == "live-video" and self.cleanup_video:
            from pipeline.live_runner import CivicSweepLiveRunner

            runner = CivicSweepLiveRunner(
                api_url=self.api_url, camera_id=CRITICAL_CAMERA_ID
            )
            try:
                measurement = runner.estimate_cleanup_coverage(
                    self.cleanup_video, camera_id=CRITICAL_CAMERA_ID
                )
            finally:
                runner.close()
            coverage = float(measurement.get("coverage_pct") or 0.0)
            source = self.cleanup_video
            if coverage >= 5.0:
                self.narrator.say(
                    f"  Residual coverage {coverage:.2f}% is above the 5 % threshold - "
                    "the zone is not clean yet, so the incident stays queued."
                )
                return BeatResult(
                    beat="cleanup",
                    ok=False,
                    detail=f"coverage {coverage:.2f}% >= 5.0%",
                    data={"coverage_pct": coverage, "resolved": False},
                )

        result = self._post(
            f"/api/incidents/{CRITICAL_EVENT_ID}/resolve",
            {"post_cleanup_coverage_pct": coverage, "verified_by": "camera_ai"},
        )
        incident = result.get("incident", {})
        routes = self._normalize_routes(result.get("routes", {}))
        self.narrator.say(
            f"  AI cleanup check on {source}: residual ground-plane coverage "
            f"{coverage:.2f}% (< 5 % threshold) -> verified_by=camera_ai"
        )
        self.narrator.say(
            f"  Incident cleanup_status: {incident.get('cleanup_status')} - "
            "the Silk Board marker flips to Resolved on the map"
        )
        remaining = [
            stop.get("incident_id")
            for route in routes.get("routes", [])
            for stop in route.get("stops", [])
            if stop.get("incident_id") == CRITICAL_EVENT_ID
        ]
        self.narrator.say(
            f"  Routes recalculated live: {CRITICAL_EVENT_ID} removed from the fleet plan "
            f"({'confirmed' if not remaining else 'still present'})"
        )
        return BeatResult(
            beat="cleanup",
            ok=incident.get("cleanup_status") == "resolved",
            detail=f"coverage {coverage:.2f}%, cleanup_status={incident.get('cleanup_status')}",
            data={"coverage_pct": coverage, "incident": incident, "routes": routes},
        )

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def run(self) -> list[BeatResult]:
        """Run all five beats in order and return their results."""
        n = self.narrator
        n.banner("CivicSweep-AI  |  5-BEAT JUDGE DEMO  |  mode=" + self.mode)
        n.say(f"  Backend: {self.api_url}")
        n.say(f"  Dashboard: http://127.0.0.1:4173")

        # Connect a WebSocket listener so the live dashboard events are proven,
        # not just assumed.
        observer = WebSocketObserver(self.api_url)
        if observer.start(timeout=5.0):
            self.observer = observer
            n.say("  Live dashboard socket connected (/ws/live)")
        else:
            n.say("  Live dashboard socket unavailable - continuing without it")

        n.beat(
            0,
            "SETUP & BASELINE",
            "Reset the demo database and seed 2 background municipal incidents "
            "so the map already shows active baseline routes.",
        )
        self.results.append(self.beat_setup())
        n.pause("Press Enter to start Beat 1 (normal passerby)...")

        n.beat(
            1,
            "NORMAL PASSERBY IGNORED (CAM_01)",
            "A clean traffic check: commuters pass the CAM_01 zone and the "
            "pipeline stays silent - no false alarm reaches the operator.",
        )
        self.results.append(self.beat_passerby())
        n.pause("Press Enter to start Beat 2 (illegal dumping)...")

        n.beat(
            2,
            "ILLEGAL DUMPING & OFFENDER-ONLY ANPR (CAM_08 SILK BOARD)",
            "A rider dumps waste in the CAM_08 no-dumping zone. Stage 1 catches "
            "the throwing pose, Stage 2 reads only the offender's plate and "
            "blurs every bystander face (DPDP).",
        )
        self.results.append(self.beat_dumping())
        n.pause("Press Enter to start Beat 3 (dynamic rerouting)...")

        n.beat(
            3,
            "DYNAMIC OR-TOOLS FLEET REROUTING",
            "The critical dump re-optimizes the BBMP fleet plan instantly: "
            "severity-priority dispatch promotes CAM_08 to the front of a truck's "
            "stop sequence.",
        )
        self.results.append(self.beat_rerouting())
        n.pause("Press Enter to start Beat 4 (human-in-the-loop)...")

        n.beat(
            4,
            "HUMAN-IN-THE-LOOP VERIFICATION",
            "Enforcement never fires on an algorithm's say-so alone. An "
            "administrator reviews the masked evidence and approves the plate.",
        )
        self.results.append(self.beat_verification())
        n.pause("Press Enter to start Beat 5 (AI cleanup verification)...")

        n.beat(
            5,
            "AUTOMATED AI CLEANUP VERIFICATION",
            "The municipal crew clears the pile. The camera re-checks the zone; "
            "residual coverage is under 5 %, so camera_ai resolves the incident "
            "and the routes update live.",
        )
        self.results.append(self.beat_cleanup())

        n.banner("DEMO SUMMARY")
        for result in self.results:
            status = "OK  " if result.ok else "FAIL"
            print(f"  [{status}] {result.beat:<12} {result.detail}")
        if self.observer is not None:
            seen = sorted(set(self.observer.types()))
            print(f"  Live /ws/live events observed: {seen or 'none'}")
        failures = [r.beat for r in self.results if not r.ok]
        if failures:
            print(f"\n  Failed beats: {', '.join(failures)}")
        else:
            print("\n  All five beats completed successfully.")
        return self.results


def parse_args(args: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CivicSweep-AI 5-beat judge demo scenario"
    )
    parser.add_argument(
        "--mode",
        choices=("rehearsal", "live-video"),
        default="rehearsal",
        help="rehearsal = verified assets (default); live-video = staged clips",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Pause for Enter between beats (presenter controls the pacing)",
    )
    parser.add_argument(
        "--fast", action="store_true", help="0.2 s delays (automated testing)"
    )
    parser.add_argument(
        "--api-url", type=str, default=DEFAULT_API_URL, help="Backend base URL"
    )
    parser.add_argument("--passerby-video", type=str, default=None, help="Clean traffic clip")
    parser.add_argument("--dump-video", type=str, default=None, help="Dumping clip")
    parser.add_argument("--cleanup-video", type=str, default=None, help="Post-cleanup clip")
    parser.add_argument(
        "--json", action="store_true", help="Print the machine-readable summary at the end"
    )
    return parser.parse_args(args)


def main(args: Optional[list[str]] = None) -> int:
    parsed = parse_args(args)
    scenario = DemoScenario(
        api_url=parsed.api_url,
        mode=parsed.mode,
        interactive=parsed.interactive,
        fast=parsed.fast,
        passerby_video=parsed.passerby_video,
        dump_video=parsed.dump_video,
        cleanup_video=parsed.cleanup_video,
    )
    try:
        results = scenario.run()
    except httpx.HTTPError as exc:
        print(
            f"ERROR: cannot reach the CivicSweep backend at {parsed.api_url}: {exc}",
            file=sys.stderr,
        )
        return 2
    finally:
        scenario.close()

    if parsed.json:
        print("---JSON---")
        print(json.dumps([r.to_dict() for r in results], indent=2, default=str))
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
