"""Well comparison and similarity endpoints.

main.py must include this router BEFORE the wells router, so that /wells/compare is not read as a well id.
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.config import settings
from app.database.connection import get_db
from app.intelligence import similarity

router = APIRouter(prefix="/wells", tags=["Comparison"])


@router.get("/compare")
def compare(well_ids: list[int] = Query(..., description="2 to 5 well ids, e.g. ?well_ids=1&well_ids=2"),
            db: Session = Depends(get_db)):
    """Side-by-side comparison of 2-5 wells with pairwise geological similarity."""
    try:
        return similarity.compare_wells(db, well_ids)
    except similarity.WellNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/{well_id}/similar")
def similar(well_id: int,
            limit: int = Query(10, ge=1, le=100),
            min_score: float = Query(0.0, ge=0, le=1),
            radius_km: Optional[float] = Query(None, gt=0, le=settings.nearby_max_radius_km),
            db: Session = Depends(get_db)):
    """Wells ranked by geological similarity to this well (optionally only within a radius)."""
    try:
        return similarity.similar_wells(db, well_id, limit=limit, min_score=min_score, radius_km=radius_km)
    except similarity.WellNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
