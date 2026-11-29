"""Dashboard data for the overview page (also useful on its own as a quick health check of the data)."""
from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import require_login
from app.database.connection import get_db
from app.database.models import Document, DocumentChunk, Incident, QueryHistory, Well

router = APIRouter(prefix="/dashboard", tags=["Dashboard"], dependencies=[Depends(require_login)])


def _count(db: Session, model, *where) -> int:
    stmt = select(func.count()).select_from(model)
    if where:
        stmt = stmt.where(*where)
    return db.scalar(stmt) or 0


def _grouped(db: Session, column) -> dict:
    return {str(key): int(n) for key, n in db.execute(select(column, func.count()).group_by(column)).all()}


@router.get("/summary")
def summary(include_index: bool = False, db: Session = Depends(get_db)):
    """Counts of wells, documents, incidents and questions. `include_index=true` also reads the vector index."""
    avg_latency = db.scalar(select(func.avg(QueryHistory.latency_ms)))
    recent = db.scalars(select(QueryHistory).order_by(QueryHistory.id.desc()).limit(5)).all()
    data = {
        "wells": {"total": _count(db, Well), "synthetic": _count(db, Well, Well.is_synthetic.is_(True)),
                  "by_status": _grouped(db, Well.status)},
        "documents": {"total": _count(db, Document), "synthetic": _count(db, Document, Document.is_synthetic.is_(True)),
                      "by_status": _grouped(db, Document.status), "chunks": _count(db, DocumentChunk)},
        "incidents": {"total": _count(db, Incident), "by_type": _grouped(db, Incident.incident_type),
                      "by_severity": _grouped(db, Incident.severity)},
        "queries": {"total": _count(db, QueryHistory),
                    "average_latency_ms": round(avg_latency, 1) if avg_latency is not None else None,
                    "recent": [{"id": q.id, "question": q.question, "latency_ms": q.latency_ms,
                                "created_at": q.created_at.isoformat() if q.created_at else None} for q in recent]},
        "note": "Counts include synthetic data where the 'synthetic' fields say so.",
    }
    if include_index:
        try:
            from app.services import indexing_service
            data["index"] = indexing_service.index_stats(db)
        except Exception as exc:   # the index can be unavailable; the rest of the dashboard still works
            data["index"] = {"error": str(exc)}
    return data


@router.get("/map")
def map_markers(db: Session = Depends(get_db)):
    """One marker per well (latitude/longitude and incident count), ready for a map."""
    wells = db.scalars(select(Well).options(selectinload(Well.incidents)).order_by(Well.well_code)).all()
    return {"markers": [{
        "well_id": w.id, "well_code": w.well_code, "name": w.name, "latitude": w.latitude, "longitude": w.longitude,
        "status": w.status, "incident_count": len(w.incidents), "is_synthetic": bool(w.is_synthetic),
    } for w in wells]}
