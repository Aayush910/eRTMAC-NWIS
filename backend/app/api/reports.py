"""PDF report downloads."""
from dataclasses import asdict
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import require_login
from app.config import settings
from app.database.connection import get_db
from app.database.models import QueryHistory, Well
from app.intelligence.nearby_wells import find_nearby_wells
from app.services import report_service

router = APIRouter(prefix="/reports", tags=["Reports"], dependencies=[Depends(require_login)])


def _pdf(content: bytes, filename: str) -> Response:
    return Response(content=content, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/well/{well_id}")
def well_report(well_id: int, db: Session = Depends(get_db)):
    well = db.scalars(select(Well).where(Well.id == well_id).options(
        selectinload(Well.formations), selectinload(Well.incidents), selectinload(Well.lithology_records))).first()
    if well is None:
        raise HTTPException(404, "Well not found")
    data = {
        "well_code": well.well_code, "name": well.name, "field_name": well.field_name, "latitude": well.latitude,
        "longitude": well.longitude, "coordinate_crs": well.coordinate_crs, "total_depth": well.total_depth,
        "depth_unit": well.depth_unit, "depth_reference": well.depth_reference, "status": well.status,
        "spud_date": str(well.spud_date) if well.spud_date else None, "data_source": well.data_source,
        "is_synthetic": bool(well.is_synthetic),
        "formations": [{"name": f.name, "top_depth": f.top_depth, "base_depth": f.base_depth}
                       for f in sorted(well.formations, key=lambda f: f.top_depth)],
        "lithology": [{"lithology_type": r.lithology_type, "depth_start": r.depth_start, "depth_end": r.depth_end}
                      for r in sorted(well.lithology_records, key=lambda r: r.depth_start)],
        "incidents": [{"incident_type": i.incident_type, "depth_start": i.depth_start, "depth_end": i.depth_end,
                       "severity": i.severity, "description": i.description}
                      for i in sorted(well.incidents, key=lambda i: (i.depth_start is None, i.depth_start))],
    }
    return _pdf(report_service.build_well_report(data), f"well_{well.well_code}.pdf")


@router.get("/nearby")
def nearby_report(
    latitude: float = Query(..., ge=-90, le=90), longitude: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(settings.nearby_default_radius_km, gt=0, le=settings.nearby_max_radius_km),
    incident_type: Optional[str] = None, db: Session = Depends(get_db),
):
    try:
        result = find_nearby_wells(db, latitude, longitude, radius_km, incident_type=incident_type, limit=100)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    data = asdict(result)
    data["center"] = {"latitude": latitude, "longitude": longitude}
    return _pdf(report_service.build_nearby_report(data), "offset_wells.pdf")


@router.get("/query/{query_id}")
def query_report(query_id: int, db: Session = Depends(get_db)):
    """An answer with its evidence, from the saved question history."""
    q = db.get(QueryHistory, query_id)
    if q is None:
        raise HTTPException(404, "Query not found")
    data = {"id": q.id, "question": q.question, "answer": q.answer, "sources": q.sources or [],
            "model_name": q.model_name, "latency_ms": q.latency_ms,
            "created_at": q.created_at.isoformat() if q.created_at else None}
    return _pdf(report_service.build_query_report(data), f"query_{q.id}.pdf")
