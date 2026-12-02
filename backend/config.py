"""Central configuration for the CivicSweep-AI Phase 4 backend."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT_DIR / "outputs"
STAGE2_INCIDENTS_DIR = OUTPUTS_DIR / "stage2_incidents"
STAGE1_EVENTS_DIR = OUTPUTS_DIR / "stage1_events"
BACKEND_DATA_DIR = Path(__file__).resolve().parent / "data"

# SQLite (override with CIVICSWEEP_DB_PATH for isolated tests).
DB_PATH = Path(os.environ.get("CIVICSWEEP_DB_PATH", str(OUTPUTS_DIR / "civicsweep.db")))

# Isolated database used by the one-command demo launcher / rehearsal runs.
DEMO_DB_PATH = Path(os.environ.get("CIVICSWEEP_DEMO_DB_PATH", str(OUTPUTS_DIR / "civicsweep_demo.db")))

# OSRM public demo server; every call falls back to the local cache /
# road-factor Haversine when unreachable, so the system works fully offline.
OSRM_BASE_URL = os.environ.get("CIVICSWEEP_OSRM_URL", "https://router.project-osrm.org")
OSRM_TIMEOUT_S = float(os.environ.get("CIVICSWEEP_OSRM_TIMEOUT", "10"))
CIVICSWEEP_OFFLINE = os.environ.get("CIVICSWEEP_OFFLINE", "0") == "1"

# Demo mode enables the /api/demo/reset endpoint used between rehearsals.
CIVICSWEEP_DEMO_MODE = os.environ.get("CIVICSWEEP_DEMO_MODE", "0") == "1"


def offline_enabled() -> bool:
    """True when the ``CIVICSWEEP_OFFLINE`` env flag is set.

    Re-read from the environment on every call so the flag also works when it
    is set after this module was imported (tests, embedded servers).
    """
    return os.environ.get("CIVICSWEEP_OFFLINE", "0") == "1" or CIVICSWEEP_OFFLINE


def demo_mode_enabled() -> bool:
    """True when the ``CIVICSWEEP_DEMO_MODE`` env flag is set."""
    return os.environ.get("CIVICSWEEP_DEMO_MODE", "0") == "1" or CIVICSWEEP_DEMO_MODE

# Ground-plane canvas side (px) for the homography coverage engine.
CANVAS_SIZE = 200

# Truck fleet defaults.
TRUCK_CAPACITY_KG = 2500.0
NUM_TRUCKS = 2

# Routing / benchmark constants.
ROAD_FACTOR = 1.35            # Haversine -> urban road distance multiplier
URBAN_SPEED_KMH = 25.0        # Bengaluru municipal compactor average speed
FUEL_KM_PER_L = 3.5           # municipal compactor truck economy
MAX_WASTE_KG = 1200.0
MIN_WASTE_KG = 50.0

# Severity weights: P = 0.35A + 0.25D + 0.20E + 0.20O
W_ACCUMULATION = 0.35
W_DURATION = 0.25
W_ENV_RISK = 0.20
W_OBSTRUCTION = 0.20

# Duration score saturates at 12 hours uncleaned.
DURATION_SATURATION_H = 12.0

# Severity tiers.
TIER_CRITICAL_MIN = 75.0
TIER_MEDIUM_MIN = 45.0
