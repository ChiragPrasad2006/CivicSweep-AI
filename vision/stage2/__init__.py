"""Stage 2: offender-only ANPR, privacy masking and evidence bundle.

Consumes a Stage 1 event directory (outputs/stage1_events/<event_id>/) and
produces an incident report with license-plate evidence and sanitised
keyframes, ready for Phase 4 (FastAPI) and Phase 5 (admin dashboard).
"""

from __future__ import annotations
