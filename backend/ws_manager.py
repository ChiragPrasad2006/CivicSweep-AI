"""Async WebSocket connection manager broadcasting live CivicSweep events."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger(__name__)


def _event_payload(event_type: str, data: Any) -> str:
    return json.dumps(
        {
            "type": event_type,
            "data": data,
            "ts": datetime.now(timezone.utc).isoformat(),
        },
        default=str,
    )


class ConnectionManager:
    """Tracks connected dashboard clients and broadcasts JSON events."""

    def __init__(self) -> None:
        self.active: list[WebSocket] = []
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self.active.append(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            if websocket in self.active:
                self.active.remove(websocket)

    async def broadcast(self, event_type: str, data: Any) -> None:
        """Send an event to every connected client; drop dead sockets."""
        message = _event_payload(event_type, data)
        async with self._lock:
            sockets = list(self.active)
        for websocket in sockets:
            try:
                await websocket.send_text(message)
            except Exception:  # socket closed mid-send
                await self.disconnect(websocket)
                logger.debug("Dropped dead websocket during broadcast")

    async def broadcast_safe(self, event_type: str, data: Any) -> None:
        """broadcast() guarded for use from sync contexts via anyio portals."""
        try:
            await self.broadcast(event_type, data)
        except Exception:
            logger.exception("WebSocket broadcast failed for %s", event_type)

    @property
    def connection_count(self) -> int:
        return len(self.active)
