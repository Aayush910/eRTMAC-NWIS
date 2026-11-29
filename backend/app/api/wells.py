"""Well endpoints. (Authentication will be added in the security stage.)"""
from dataclasses import asdict
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.config import settings
from app.database.connection import get_db
from app.database.constants import INCIDENT_TYPES
from app.database.models import Well
from app.database.nearby_schemas import NearbyResponse
from app.database.schemas import WellDetail, WellRead
from app.intelligence.nearby_wells import find_nearby_wells
from app.services import well_service

router = APIRouter(prefix="/wells", tags=["Wells"])


def _nearby(db: Session, latitude: float, longitude: float, radius_km: float, *, incident_type, formation,
            lithology, status, limit, exclude_well_id=None, label=None) -> dict:
    if incident_type and incident_type not in INCIDENT_TYPES:
        raise HTTPException(status_code=422, detail=f"incident_type must be one of {INCIDENT_TYPES}")
    try:
        result = find_nearby_wells(
            db, latitude, longitude, radius_km, incident_type=incident_type, formation=formation,
            lithology=lithology, status=status, exclude_well_id=exclude_well_id, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    data = asdict(result)
    data["center"] = {"latitude": latitude, "longitude": longitude, "label": label}
    data["returned"] = len(result.wells)
    return data


@router.get("", response_model=list[WellRead])
def read_wells(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    return well_service.list_wells(db, skip=skip, limit=limit)


# NOTE: "/nearby" must be declared BEFORE "/{well_id}", otherwise "nearby" would be read as a well id.
@router.get("/nearby", response_model=NearbyResponse)
def nearby_wells(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(settings.nearby_default_radius_km, gt=0, le=settings.nearby_max_radius_km),
    incident_type: Optional[str] = None,
    formation: Optional[str] = Query(None, max_length=100),
    lithology: Optional[str] = Query(None, max_length=50),
    status: Optional[str] = Query(None, max_length=50),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    """Registered wells within a radius of a proposed location, nearest first."""
    return _nearby(db, latitude, longitude, radius_km, incident_type=incident_type, formation=formation,
                   lithology=lithology, status=status, limit=limit, label="Proposed location")


@router.get("/{well_id}/nearby", response_model=NearbyResponse)
def offset_wells(
    well_id: int,
    radius_km: float = Query(settings.nearby_default_radius_km, gt=0, le=settings.nearby_max_radius_km),
    incident_type: Optional[str] = None,
    formation: Optional[str] = Query(None, max_length=100),
    lithology: Optional[str] = Query(None, max_length=50),
    status: Optional[str] = Query(None, max_length=50),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    """Offset wells of an existing well (the well itself is excluded)."""
    well = db.get(Well, well_id)
    if well is None:
        raise HTTPException(status_code=404, detail="Well not found")
    return _nearby(db, well.latitude, well.longitude, radius_km, incident_type=incident_type, formation=formation,
                   lithology=lithology, status=status, limit=limit, exclude_well_id=well.id, label=well.well_code)


@router.get("/{well_id}", response_model=WellDetail)
def read_well(well_id: int, db: Session = Depends(get_db)):
    well = well_service.get_well_detail(db, well_id)
    if well is None:
        raise HTTPException(status_code=404, detail="Well not found")
    return well