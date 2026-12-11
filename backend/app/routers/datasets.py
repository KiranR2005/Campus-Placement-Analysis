"""
Dataset management, CSV upload/mapping/import, rollback, and quality assessment endpoints.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, File, HTTPException, Response, UploadFile

from backend.app.schemas.models import DatasetImportRequest, DatasetPreviewRequest, RollbackRequest
from backend.app.services.dataset_service import (
    activate_dataset_version,
    get_active_quality_payload,
    get_dataset_history_payload,
    handle_csv_upload,
    import_mapped_upload,
    preview_mapped_upload,
)
from database.repositories.student_repository import log_audit_event

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.post("/upload")
async def upload_csv(file: UploadFile = File(...)) -> dict:
    """Upload a CSV file, parse it, auto-detect column mapping, and return preview payload."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    try:
        return handle_csv_upload(file.filename, raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc


@router.post("/preview")
def preview_dataset_mapping(payload: DatasetPreviewRequest) -> dict:
    """Apply column mapping to an uploaded CSV and inspect quality checks prior to import."""
    try:
        return preview_mapped_upload(payload.upload_id, payload.mapping)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/import")
def import_dataset_version(payload: DatasetImportRequest) -> dict:
    """Validate and import the mapped CSV into SQLite as a versioned dataset."""
    try:
        return import_mapped_upload(
            upload_id=payload.upload_id,
            mapping=payload.mapping,
            version_label=payload.version_label,
            is_synthetic=payload.is_synthetic,
            notes=payload.notes,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dataset import failed: {exc}") from exc


@router.get("/history")
def read_dataset_history() -> dict:
    """Return SQLite dataset_versions and import_history tables."""
    return get_dataset_history_payload()


@router.get("/quality")
def read_dataset_quality() -> dict:
    """Return rule-based quality score (0-100), validation breakdown, and IQR outlier review."""
    return get_active_quality_payload()


@router.get("/quality/download")
def download_quality_report() -> Response:
    """Download the active dataset quality report as formatted JSON."""
    payload = get_active_quality_payload()
    log_audit_event("export", "download_quality_json", {"rows": payload.get("row_count")}, status="SUCCESS")
    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="data_quality_report.json"'},
    )


@router.post("/rollback")
def rollback_dataset_version(payload: RollbackRequest) -> dict:
    """Activate a previously imported SQLite dataset version and refresh the search index."""
    try:
        res = activate_dataset_version(payload.version_id)
        if not res:
            raise HTTPException(status_code=404, detail=f"Dataset version {payload.version_id} not found.")
        return {"status": "ok", "activated_version": res}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
