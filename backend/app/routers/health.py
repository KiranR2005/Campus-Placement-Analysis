"""
System health endpoint backed by existing SQLite/monitoring modules.
"""

from __future__ import annotations

from fastapi import APIRouter

from src.monitoring.system_monitor import get_system_health_snapshot

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health_check() -> dict:
    """Return live backend, SQLite, ML artifact, and Hugging Face status."""
    snapshot = get_system_health_snapshot()
    return {
        "status": "ok" if snapshot.get("application_healthy") else "degraded",
        "version": "2.0",
        "health": snapshot,
    }
