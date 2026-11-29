"""Question-answering endpoints. (Authentication is added in the security stage.)"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import EmbeddingMismatchError, LLMUnavailableError
from app.database.chat_schemas import ChatAskRequest, ChatResponse, HistoryItem, IndexStats, RetrieveResponse
from app.database.connection import get_db
from app.database.models import QueryHistory
from app.intelligence.nearby_wells import Location
from app.services import chat_service, indexing_service

router = APIRouter(prefix="/chat", tags=["Chat"])


def _location(request: ChatAskRequest) -> Optional[Location]:
    place = request.proposed_location
    return Location(place.latitude, place.longitude, place.radius_km) if place else None


@router.post("/ask", response_model=ChatResponse)
def ask(request: ChatAskRequest, db: Session = Depends(get_db)):
    try:
        return chat_service.answer_question(
            db, request.question, top_k=request.top_k, well_code=request.well_code,
            incident_type=request.incident_type, location=_location(request))
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except EmbeddingMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_only(request: ChatAskRequest, db: Session = Depends(get_db)):
    """Show which evidence would be used, without calling the LLM."""
    try:
        sources, retrieval_ms = chat_service.retrieve_sources(
            db, request.question, top_k=request.top_k, well_code=request.well_code,
            incident_type=request.incident_type, location=_location(request))
    except EmbeddingMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"question": request.question, "sources": sources, "retrieval_ms": retrieval_ms}


@router.get("/history", response_model=list[HistoryItem])
def history(limit: int = Query(20, ge=1, le=200), db: Session = Depends(get_db)):
    stmt = select(QueryHistory).order_by(QueryHistory.id.desc()).limit(limit)
    return list(db.scalars(stmt))


@router.get("/index-stats", response_model=IndexStats)
def index_stats(db: Session = Depends(get_db)):
    return indexing_service.index_stats(db)