# CivicSweep-AI

**Closed-Loop Illegal Dumping Detection, Privacy-First Enforcement & Dynamic Fleet Dispatch**

CivicSweep-AI is an end-to-end municipal waste intelligence platform designed for urban local bodies (benchmarked on a Bengaluru BBMP shift). It pairs real-time edge vision with severity-aware vehicle routing to close the loop from illegal dumping detection to verified cleanup:

1. **Detection (Approach A — Pose + Object Temporal Trigger):** Tracks human throwing-pose kinematics and waste deposition inside configurable no-dumping ROI zones, rejecting normal commuters and passersby before triggering an alert.
2. **Offender-Only Indian ANPR & DPDP Privacy Masking:** Extracts vehicle crops from the confirmed offender, runs Indian license plate detection and OCR, and automatically blurs all non-offender bystander faces and unrelated plates in compliance with India's DPDP Act.
3. **Severity Scoring & Human-in-the-Loop Enforcement:** Scores incidents by waste class, volume, and zone criticality, routing evidence strips and plate crops to an operator dashboard for human approval.
4. **Dynamic Google OR-Tools CVRP Fleet Dispatch:** Re-optimizes compactor routes on the fly when critical dumps occur, prioritizing SLA compliance and skipping clean zones.

---

## Verified Benchmark Results (Bengaluru BBMP Shift)

Evaluated across an 8-zone Bengaluru shift (KR Market, Whitefield, Indiranagar, Koramangala, Shivajinagar, Jayanagar, Hebbal, and Silk Board) with 2 × 2500 kg compactors and a mid-shift critical dump at Silk Board ([full report](outputs/PHASE4_BENCHMARK.md)):

| Metric | Fixed Municipal Route | CivicSweep Dynamic CVRP | Improvement |
|---|---|---|---|
| Total distance (km) | 100.33 | 61.15 | **39.05% reduction** |
| Fuel consumed (L, 3.5 km/L compactor) | 28.67 | 17.47 | **11.19 L saved (39.05%)** |
| Avg time to clear critical incidents (min) | 33.2 | 12.4 | **62.63% faster** |
| Unnecessary stops at clean zones | 3 | 0 | **3 stops avoided** |
| Critical incidents cleared within 60-min SLA | 66.7% | 100.0% | **100% SLA** |

![Fixed Municipal Route vs. CivicSweep Dynamic CVRP](outputs/pitch_charts/routing_comparison.png)

![Measured Pipeline Latency on RTX 5060 Ti](outputs/pitch_charts/system_latency_architecture.png)

---

## Architecture & Tech Stack

- **Vision & Tracking:** YOLO26 (`waste_yolo26s.pt`, `plates_yolo26n.pt`, `yolo26s-pose.pt`) + ByteTrack multi-object tracking + ROI & throwing-pose kinematics
- **ANPR & Privacy:** Offender-only Indian license plate OCR via PaddleOCR + DPDP-compliant face/plate blurring
- **Backend & Real-Time State:** FastAPI + SQLite (WAL mode) + WebSockets for live incident & fleet updates
- **Routing & Optimization:** Google OR-Tools CVRP solver + OSRM distance/duration matrix with an offline Bengaluru cache (`backend/data/bengaluru_osrm_cache.json`)
- **Frontend Dashboard:** React + Vite + TypeScript + Tailwind CSS + Leaflet live map & Incident Inspector

---

## Quick Start

### 1. One-Command Launch (Fully Offline)

Starts the FastAPI backend (`127.0.0.1:8000`), builds/serves the React dashboard (`127.0.0.1:4173`), and opens the browser:

```powershell
.\start_civicsweep.ps1
```

### 2. Run the Interactive 5-Beat Demo

In a second terminal, run the interactive rehearsal scenario (baseline → passerby zero-false-alarm → Silk Board dumping → dynamic CVRP reroute → human approval → AI cleanup verification):

```powershell
D:\MLops\.venv\Scripts\python.exe -m demo.run_demo_scenario --mode rehearsal --interactive
```

For pre-stage checklist, live-video switches, and offline troubleshooting, see **[`DEMO_RUNBOOK.md`](DEMO_RUNBOOK.md)**.

---

## Future Roadmap

- **Approach B — End-to-End Video Action / VLM Verifier:** Temporal video-language verification layer to disambiguate complex multi-person occlusion and edge-case dumping behaviors.
- **Predictive Hotspot Forecasting (XGBoost):** Spatio-temporal hotspot prediction using historical incident logs, land-use features, and collection schedules to pre-position compactors before illegal dumps accumulate.
