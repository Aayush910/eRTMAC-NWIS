"""Well endpoints. (Authentication will be added in the security stage.)"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database.schemas import WellDetail, WellRead
from app.services import well_service

router = APIRouter(prefix="/wells", tags=["Wells"])


@router.get("", response_model=list[WellRead])
def read_wells(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    return well_service.list_wells(db, skip=skip, limit=limit)


@router.get("/{well_id}", response_model=WellDetail)
def read_well(well_id: int, db: Session = Depends(get_db)):
    well = well_service.get_well_detail(db, well_id)
    if well is None:
        raise HTTPException(status_code=404, detail="Well not found")
    return well