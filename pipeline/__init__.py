"""CivicSweep-AI Phase 6 unified pipeline package.

Exposes the live bridge that chains Stage 1 detection -> Stage 2 ANPR ->
FastAPI ingest -> AI cleanup verification.
"""

from __future__ import annotations

__all__ = ["live_runner"]
