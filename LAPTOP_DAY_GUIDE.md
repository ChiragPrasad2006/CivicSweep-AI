# CivicSweep-AI — RTX 4050 (6 GB) Live Pitch Day Guide

**Venue slot:** 12:18–12:20 PM (2 minutes live on stage)  
**Hardware:** Ryzen 7 + NVIDIA RTX 4050 (6 GB VRAM) Windows laptop

---

## 1. Morning Setup (on fresh laptop)

```powershell
git clone https://github.com/Kmai1/CivicSweep-AI.git
cd CivicSweep-AI
.\setup_laptop.ps1
```

`setup_laptop.ps1` automatically checks Python 3.10–3.12, Node.js, and `nvidia-smi`, creates `.venv\`, installs CUDA PyTorch + CPU PaddlePaddle/PaddleOCR + FastAPI + OR-Tools, caches `yolo26s-pose.pt`, `yolo26n.pt`, and PaddleOCR weights, builds `frontend/`, and prints `READY FOR STAGE`.

> **Power & GPU tip:** Plug in the AC charger, set Windows Power Mode to **Best performance**, and close Chrome tabs / Discord / IDE windows before going on stage so the 6 GB RTX 4050 stays dedicated to CivicSweep-AI.

---

## 2. One-Command Pre-Stage & Live Launch (`12:10–12:20 PM`)

Inside `CivicSweep-AI\`, run **one command**:

```powershell
.\start_civicsweep.ps1 -DemoController
```

What this single command does automatically:
1. Starts the FastAPI backend (`CIVICSWEEP_OFFLINE=1`, `CIVICSWEEP_DEMO_MODE=1`, isolated `outputs/civicsweep_demo.db`) and Vite frontend preview (`http://127.0.0.1:4173`).
2. Waits for HTTP 200 on both and opens the dashboard in your default browser (maximize the window on the **Command** tab).
3. Warms up all 5 AI models (`yolo26s-pose.pt`, `yolo26n.pt`, `waste_yolo26s.pt`, `plates_yolo26n.pt`, and CPU PaddleOCR) in RAM/VRAM (~12 s once) and drops straight into the **`[1]`–`[6]`** stage menu.
4. When you press **`[0]`** or **`Ctrl+C`**, cleanly terminates both backend and frontend processes with zero orphans.

- Press **`[1]`** once before walking on stage so the dashboard opens already populated with Bengaluru's baseline shift (`CAM_02` Whitefield + `CAM_04` Koramangala) and real thumbnails on the **CCTV zones** tab.

*(Optional 2-terminal mode: run `.\start_civicsweep.ps1` in Terminal 1 and `.\.venv\Scripts\python.exe -m demo.live_stage_controller --api-url http://127.0.0.1:8000 --warmup` in Terminal 2.)*

---

## 3. Live 2-Minute Stage Hotkeys (`12:18–12:20 PM`)

| Key | Action | What happens on screen & what to say |
|---|---|---|
| **`[1]`** | **Reset & Seed Bengaluru Baseline Shift** | Resets DB + loads `demo_data/preloaded_shift.json` (`CAM_02` Whitefield Medium + `CAM_04` Koramangala Low with real masked thumbnails). |
| **`[2]`** | **LIVE Stage 1 + Stage 2 Video Detection** | Opens live OpenCV skeleton + ROI preview on `03_vehicle_dump.mp4`, detects the scooter rider's active throw (frame 56), binds the offender `motorcycle`, blurs bystander faces (DPDP), runs Stage 2 ANPR, and POSTs to FastAPI -> red alert banner pops via WebSocket & OR-Tools promotes Silk Board to **Stop #1**. *(Follow with **`[3]`** if you want the verified HD `AP 40 A 5577` plate crop on Silk Board, then click **Approve enforcement**!)* |
| **`[3]`** | **Instant Critical Fallback (0.2s)** | Immediately pushes the verified, plate-matched critical Silk Board incident (`AP 40 A 5577`, 99.9% OCR) over WebSockets if time is tight. |
| **`[4]`** | **LIVE Indian ANPR Showcase** | Runs `PlateDetector` + `PlateOCR` on `demo_data/plates_samples/` and prints a crisp terminal table (`AP 31 TE 0962`, `AP 39 WC 1223`, `AP 40 A 5577`). |
| **`[5]`** | **LIVE Multi-Factor Severity Scorer** | Runs `waste_yolo26s.pt` + homography on `low.jpg`, `medium.jpg`, `critical.jpg` and prints `A / D / E / O / P / kg`. |
| **`[6]`** | **LIVE AI Cleanup Verification** | Scans `04_post_cleanup_clean.mp4` (`< 1%` coverage < `5%` threshold) -> calls `/resolve` -> Silk Board flips to **Cleared** live on the map! |
| **`[0]`** | **Quit cleanly** | Closes HTTP client and OpenCV windows. |

---

## 4. Network & Leaflet Map Tiles Note

- **Backend routing & AI inference are 100% offline:** `CIVICSWEEP_OFFLINE=1` is set automatically by `start_civicsweep.ps1`, so OR-Tools CVRP uses `backend/data/bengaluru_osrm_cache.json` (real OSRM road polylines) and **all YOLO/PaddleOCR weights are cached locally**.
- **Map tiles:** Leaflet fetches OpenStreetMap/Carto basemap tiles in the browser. Connect the laptop to a **phone hotspot** (takes < 5 KB/s once cached by the browser) before walking on stage so the Bengaluru street map tiles stay sharp. Once loaded in the browser tab, avoid hard-refreshing (`Ctrl+F5`) so tiles stay in browser cache.

---

## 5. Emergency Offline / Fallback Checklist

| Issue | Immediate Action |
|---|---|
| OpenCV window steals focus or stalls | Run controller with `--no-window`, or press **`[3]`** for instant 0.2s WebSocket critical dump. |
| No internet / map tiles blank | Route polylines, markers, CCTV zones, and routing analytics still work 100% offline. |
| Port 8000 or 4173 already in use | Press `Ctrl+C` in Terminal 1, or run `Get-Process python, node \| Stop-Process -Force` and relaunch `.\start_civicsweep.ps1`. |
| Need a clean reset mid-rehearsal | Press **`[1]`** in Terminal 2 — DB resets and reseeds in < 0.3 s. |
