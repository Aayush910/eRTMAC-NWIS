"""Business logic for wells (routers call these functions)."""
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database.models import Well


def list_wells(db: Session, skip: int = 0, limit: int = 100) -> list[Well]:
    stmt = select(Well).order_by(Well.well_code).offset(skip).limit(limit)
    return list(db.scalars(stmt))


def get_well_detail(db: Session, well_id: int) -> Optional[Well]:
    stmt = (
        select(Well)
        .where(Well.id == well_id)
        .options(
            selectinload(Well.formations),
            selectinload(Well.lithology_records),
            selectinload(Well.incidents),
        )
    )
    return db.scalars(stmt).first()