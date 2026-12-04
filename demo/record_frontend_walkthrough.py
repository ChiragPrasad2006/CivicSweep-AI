"""Automated 1080p Frontend Walkthrough Capture for CivicSweep-AI."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
CAPTURE_DIR = ROOT / "outputs" / "demo_pack" / "frontend_capture"
SCREENSHOT_DIR = ROOT / "outputs" / "demo_pack" / "screenshots"
CLIPS_DIR = ROOT / "outputs" / "demo_pack" / "clips"
DB_PATH = ROOT / "outputs" / "civicsweep_capture.db"

BACKEND_URL = "http://127.0.0.1:8000"
FRONTEND_URL = "http://127.0.0.1:4173"


def http_json(method: str, url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"HTTP {e.code} on {method} {url}: {body}")
        raise


def wait_for_http(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.4)
    raise TimeoutError(f"Timed out waiting for {url}")


def kill_tree(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        pass


def _iso_hours_ago(hours: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()


def _find_stage2_media() -> tuple[dict[str, str], str | None, str | None]:
    """Locate existing Stage 2 masked keyframes, clip buffer, and plate crop."""
    candidate = "evt_69_person_1"
    s2_dir = ROOT / "outputs" / "stage2_incidents" / candidate
    kf_dir = s2_dir / "masked_keyframes"
    if kf_dir.exists() and (kf_dir / "post_throw.jpg").exists():
        keyframes = {
            k: str((kf_dir / f"{k}.jpg").relative_to(ROOT)).replace("\\", "/")
            for k in ("pre_throw", "mid_throw", "post_throw")
            if (kf_dir / f"{k}.jpg").exists()
        }
        clip_path = s2_dir / "clip_buffer.mp4"
        clip_rel = str(clip_path.relative_to(ROOT)).replace("\\", "/") if clip_path.exists() else None
        crop_path = s2_dir / "plate_crops" / "crop_000069_enhanced.jpg"
        crop_rel = str(crop_path.relative_to(ROOT)).replace("\\", "/") if crop_path.exists() else None
        return keyframes, clip_rel, crop_rel
    return {}, None, None


def main() -> int:
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    for old in CAPTURE_DIR.glob("*.webm"):
        old.unlink()
    if DB_PATH.exists():
        DB_PATH.unlink()

    env = os.environ.copy()
    env["CIVICSWEEP_OFFLINE"] = "1"
    env["CIVICSWEEP_DEMO_MODE"] = "1"
    env["CIVICSWEEP_DB_PATH"] = str(DB_PATH)

    # Ensure frontend dependencies exist & always rebuild teammate's frontend/dist
    # with keyless OpenStreetMap tiles (zero "API KEY REQUIRED" watermarks).
    if not (FRONTEND_DIR / "node_modules").exists():
        print("Installing frontend dependencies...")
        subprocess.run("npm install", cwd=str(FRONTEND_DIR), shell=True, check=True)

    dist_dir = FRONTEND_DIR / "dist"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)

    build_env = os.environ.copy()
    build_env["VITE_TILE_URL"] = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
    build_env["VITE_TILE_ATTRIBUTION"] = "&copy; OpenStreetMap contributors"
    print("Building teammate frontend/dist with keyless OSM street tiles...")
    subprocess.run("npm run build", cwd=str(FRONTEND_DIR), env=build_env, shell=True, check=True)

    keyframes, clip_rel, crop_rel = _find_stage2_media()

    backend_proc = None
    frontend_proc = None
    try:
        print("Starting uvicorn backend...")
        backend_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        print("Starting vite preview frontend...")
        frontend_proc = subprocess.Popen(
            "npx vite preview --host 127.0.0.1 --port 4173",
            cwd=str(FRONTEND_DIR),
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        wait_for_http(f"{BACKEND_URL}/api/health", timeout_s=30)
        wait_for_http(FRONTEND_URL, timeout_s=30)
        print("Both backend and frontend are healthy.")

        # Reset demo state and seed 2 baseline incidents (CAM_02 Medium, CAM_04 Low)
        http_json("POST", f"{BACKEND_URL}/api/demo/reset", {})
        http_json(
            "POST",
            f"{BACKEND_URL}/api/incidents/ingest",
            {
                "event_id": "EVT-DEMO-01",
                "camera_id": "CAM_02",
                "waste_class": "garbage_bag",
                "accumulation_override": 48.0,
                "detected_at": _iso_hours_ago(4.5),
                "plate_text": "KA05MN1122",
                "plate_status": "verified_format",
                "ocr_confidence": 0.91,
            },
        )
        http_json(
            "POST",
            f"{BACKEND_URL}/api/incidents/ingest",
            {
                "event_id": "EVT-DEMO-02",
                "camera_id": "CAM_04",
                "waste_class": "loose_litter",
                "accumulation_override": 14.0,
                "detected_at": _iso_hours_ago(0.5),
                "plate_text": "KA03AB7741",
                "plate_status": "verified_format",
                "ocr_confidence": 0.88,
            },
        )

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1920, "height": 1080},
                record_video_dir=str(CAPTURE_DIR),
                record_video_size={"width": 1920, "height": 1080},
            )
            page = context.new_page()

            # Scene A: Command Map & Baseline Fleet
            page.goto(FRONTEND_URL, wait_until="networkidle")
            page.wait_for_timeout(3500)
            page.screenshot(path=str(SCREENSHOT_DIR / "01_command_map_hero.png"))
            print("Saved 01_command_map_hero.png")

            # Scene B: Live Critical Dump & WebSocket Rerouting at Silk Board
            crit = http_json(
                "POST",
                f"{BACKEND_URL}/api/incidents/ingest",
                {
                    "event_id": "evt_69_person_1",
                    "camera_id": "CAM_08",
                    "trigger_path": "pose_and_separation",
                    "waste_class": "waste_pile",
                    "accumulation_override": 82.0,
                    "detected_at": _iso_hours_ago(10.0),
                    "plate_text": "KA01MJ4829",
                    "plate_status": "verified_format",
                    "ocr_confidence": 0.94,
                    "masked_keyframes": keyframes,
                    "clip_buffer_mp4": clip_rel,
                    "best_plate_crop": crop_rel,
                },
            )
            crit_id = crit.get("event_id", "evt_69_person_1")
            page.wait_for_timeout(3000)
            page.screenshot(path=str(SCREENSHOT_DIR / "02_live_reroute.png"))
            print("Saved 02_live_reroute.png")

            # Scene C: Incident Inspector (open & show evidence, plate OCR, A/D/E/O)
            case_btn = page.locator(f'li[data-case="{crit_id}"] button')
            if case_btn.count() == 0:
                all_tab = page.locator('[role="tab"]', has_text="All")
                if all_tab.count() > 0:
                    all_tab.first.click()
                    page.wait_for_timeout(400)
            case_btn.first.click()
            page.wait_for_timeout(2000)
            page.screenshot(path=str(SCREENSHOT_DIR / "03_incident_inspector.png"))
            print("Saved 03_incident_inspector.png")

            # Smoothly scroll inspector to show plate OCR & action controls, then approve
            insp = page.locator('[aria-label^="Case details"]')
            if insp.count() > 0:
                insp.first.evaluate("el => el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })")
                page.wait_for_timeout(1200)

            approve_btn = page.get_by_role("button", name="Approve enforcement")
            if approve_btn.count() > 0:
                approve_btn.first.click()
                page.wait_for_timeout(1500)

            # Scene D: CCTV Zones Tab (visited while all 3 incidents remain open)
            page.get_by_role("button", name="CCTV zones").click()
            page.wait_for_timeout(2500)
            page.screenshot(path=str(SCREENSHOT_DIR / "04_cctv_zones.png"))
            print("Saved 04_cctv_zones.png")

            # Return to Command, mark cleanup verified, then visit Routing Analytics
            page.get_by_role("button", name="Command").click()
            page.wait_for_timeout(1200)
            clear_btn = page.get_by_role("button", name="Mark cleared")
            if clear_btn.count() > 0:
                clear_btn.first.click()
                page.wait_for_timeout(1500)
            else:
                http_json(
                    "POST",
                    f"{BACKEND_URL}/api/incidents/{crit_id}/resolve",
                    {"post_cleanup_coverage_pct": 0.0, "verified_by": "admin"},
                )
                page.wait_for_timeout(1500)

            # Scene E: Routing Analytics Tab
            page.get_by_role("button", name="Routing analytics").click()
            page.wait_for_timeout(3000)
            page.screenshot(path=str(SCREENSHOT_DIR / "05_routing_analytics.png"))
            print("Saved 05_routing_analytics.png")

            video_path = page.video.path() if page.video else None
            context.close()
            browser.close()

        webm_files = list(CAPTURE_DIR.glob("*.webm"))
        src_webm = Path(video_path) if video_path and Path(video_path).exists() else (webm_files[0] if webm_files else None)
        if src_webm is None:
            raise FileNotFoundError("No .webm recording found in frontend_capture/")

        out_mp4 = CLIPS_DIR / "frontend_walkthrough_1080p.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src_webm),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "30",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            check=True,
        )
        print(f"Saved {out_mp4} ({out_mp4.stat().st_size} bytes)")
        return 0
    finally:
        kill_tree(frontend_proc)
        kill_tree(backend_proc)


if __name__ == "__main__":
    raise SystemExit(main())
