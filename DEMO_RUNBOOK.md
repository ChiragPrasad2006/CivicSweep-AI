# CivicSweep-AI — Saturday Demo Runbook

**Event:** BBMP illegal-dumping pitch · **Stack:** YOLO26 pose/vehicle/waste → offender-only ANPR → DPDP masking → severity engine → OR-Tools CVRP → React live dashboard

---

## 1. Pre-stage (do this at home, not on stage)

| # | Task | Command / action |
|---|---|---|
| 1 | Plug in the charger and disable sleep | `powercfg /change standby-timeout-ac 0` |
| 2 | Switch to the **High performance** power plan | `powercfg /setactive SCHEME_MIN` |
| 3 | Verify the GPU is visible | `nvidia-smi` (expect the RTX 5060 Ti) |
| 4 | Build the frontend once | `cd frontend; npm install; npm run build` |
| 5 | Regenerate the pitch charts | `D:\MLops\.venv\Scripts\python.exe -m demo.generate_pitch_charts` |
| 6 | Stage the live clips (optional) | drop MP4s into `demo\staged_clips\` as `passerby.mp4`, `dump.mp4`, `cleanup.mp4` |
| 7 | Close everything else | browser tabs, IDE, Discord — free the GPU |

> The GPU is the only hard dependency. If the laptop is on battery or thermally
> throttled, the demo still runs — only the live-video mode gets slower.

---

## 2. Launch (one command)

```powershell
cd C:\Users\Kmai1\Documents\GitHub\CivicSweep-AI
.\start_civicsweep.ps1
```

What it does, in order:

1. sets `CIVICSWEEP_OFFLINE=1`, `CIVICSWEEP_DEMO_MODE=1` and points the DB at `outputs\civicsweep_demo.db`;
2. starts `uvicorn backend.app:app` on **127.0.0.1:8000**;
3. builds `frontend/dist` only if it is missing, then starts `npm run preview` on **127.0.0.1:4173**;
4. polls `/api/health` and the dashboard until both return HTTP 200;
5. opens the dashboard in the default browser;
6. prints the exact demo command (see below).

Useful switches:

| Switch | Effect |
|---|---|
| `-Dev` | Vite dev server on 5173 with hot reload (for pre-stage debugging) |
| `-Offline:$false` | allow the public OSRM server (default is fully offline) |
| `-DemoDb $false` | share `outputs\civicsweep.db` instead of the isolated demo DB |
| `-NoBrowser` | do not open the browser automatically |
| `-BackendPort 8100` / `-FrontendPort 4300` | move the services off the defaults |

**Ctrl+C in the launcher window stops both services** (try/finally kills the
child processes — no orphan uvicorn or node).

---

## 3. Run the 5-beat demo (second terminal)

```powershell
cd C:\Users\Kmai1\Documents\GitHub\CivicSweep-AI
& 'D:\MLops\.venv\Scripts\python.exe' -m demo.run_demo_scenario --mode rehearsal --interactive
```

`--interactive` pauses with **Press Enter** between beats so you control the
pacing. `--fast` removes the pauses (for automated testing).

### The five beats and what to say

| Beat | What happens on screen | One-line narration |
|---|---|---|
| **0 — Setup & baseline** | Map shows 2 amber/blue baseline incidents at Whitefield + Koramangala | *"BBMP already has two active accumulations logged — the city is dispatching on severity, not on a fixed sweep."* |
| **1 — Normal passerby (CAM_01)** | Nothing happens — **0 false alarms** | *"Normal traffic at KR Market: zero false alarms. The ROI gate plus the throwing-pose kinematics reject commuters before they ever reach an operator."* |
| **2 — Illegal dumping (CAM_08)** | Red toast + pulsing marker, masked 3-frame strip, clip, plate crop | *"A rider dumps waste in the Silk Board no-dumping zone. Stage 1 catches the throwing pose, Stage 2 reads only the offender's plate and blurs every bystander face — DPDP compliant by construction."* |
| **3 — Dynamic rerouting** | Fleet plan re-optimizes; the critical dump jumps to Stop #1 | *"Severity-priority dispatch: the new critical dump is promoted to the front of a truck's route, ahead of lower-priority stops — the fixed sweep would have reached Silk Board last."* |
| **4 — Human in the loop** | Click **Approve Enforcement** in the Incident Inspector | *"No ticket is raised on an algorithm's say-so alone. An administrator reviews the masked evidence and approves the plate."* |
| **5 — AI cleanup verification** | Marker flips to **Resolved**, routes update live | *"After the crew clears the pile, the camera re-checks the zone. Residual ground-plane coverage is under 5 %, so camera_ai closes the case and the routes update live — the loop closes without a human."* |

Beat 4 waits up to 60 s for your browser click, then falls back to approving
through the API so the demo never deadlocks on stage.

---

## 4. Live-video mode (only if the clips are staged and rehearsed)

```powershell
& 'D:\MLops\.venv\Scripts\python.exe' -m demo.run_demo_scenario --mode live-video --interactive `
    --passerby-video demo\staged_clips\passerby.mp4 `
    --dump-video     demo\staged_clips\dump.mp4 `
    --cleanup-video  demo\staged_clips\cleanup.mp4
```

Each clip is optional: any clip you omit falls back to the verified rehearsal
asset, so the demo degrades one clip at a time instead of failing outright.

---

## 5. Offline / fallback checklist

The whole demo runs **fully offline** — `CIVICSWEEP_OFFLINE=1` pins routing to
`backend/data/bengaluru_osrm_cache.json`, so no request ever leaves the laptop.

| Symptom | What it means | Fix |
|---|---|---|
| Dashboard shows "Failed to connect to CivicSweep backend" | backend is down or on another port | `Invoke-WebRequest http://127.0.0.1:8000/api/health`; restart the launcher |
| `/api/health` returns 200 but the map is empty | demo DB was never seeded | run `… -m demo.run_demo_scenario --mode rehearsal --fast` once (Beat 0 seeds the baselines) |
| Toast does not appear | WebSocket blocked by a proxy/firewall | the dashboard falls back to polling on reload; check `http://127.0.0.1:4173` loads directly |
| "cannot open video source" | staged clip path is wrong | verify `demo\staged_clips\` contents |
| Pitch charts missing | charts were never generated | `… -m demo.generate_pitch_charts` (writes `outputs\pitch_charts\*.png`) |
| GPU busy / low FPS | another process is using the GPU | close the IDE and browsers, then relaunch |
| Port 8000 already in use | an old uvicorn is still running | `Get-Process python \| Stop-Process -Force` |

**Absolute fallback:** if everything else fails, kill both services, delete
`outputs\civicsweep_demo.db`, relaunch with `.\start_civicsweep.ps1`, and re-run
the rehearsal mode. It is deterministic — no camera, no network, no staged clips.

---

## 6. After the demo

```powershell
# stop the launcher with Ctrl+C, then
Remove-Item outputs\civicsweep_demo.db, outputs\civicsweep_demo.db-wal, outputs\civicsweep_demo.db-shm -ErrorAction SilentlyContinue
```

The pitch charts live in `outputs\pitch_charts\`:
`routing_comparison.png` and `system_latency_architecture.png` (300 DPI, dark).
