"""
FastAPI REST API entrypoint for CampusPlacementAI + Mini Search Engine (v2.0).

Wraps the existing Python backend modules (`database/`, `src/`, `mini_search_engine/src/`)
without duplicating analytical, ML, or DSA business logic in JavaScript.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.routers import (
    ai_agent,
    dashboard,
    datasets,
    health,
    predictions,
    reports_monitoring,
    search,
    sql_lab,
)

app = FastAPI(
    title="CampusPlacementAI & Mini Search Engine API",
    version="2.0.0",
    description="REST API wrapping SQLite analytics, Data Quality, ML pipelines, DSA Search, AI, and Reports.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return structured JSON errors without exposing sensitive traces."""
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error ({type(exc).__name__}). Check system logs."},
    )


@app.get("/")
def api_root() -> dict:
    """Basic API discovery endpoint."""
    return {
        "service": "CampusPlacementAI & Mini Search Engine REST API",
        "version": "2.0.0",
        "docs_url": "/docs",
        "health_url": "/api/health",
    }


app.include_router(health.router)
app.include_router(dashboard.router)
app.include_router(datasets.router)
app.include_router(predictions.router)
app.include_router(search.router)
app.include_router(sql_lab.router)
app.include_router(ai_agent.router)
app.include_router(reports_monitoring.router)
