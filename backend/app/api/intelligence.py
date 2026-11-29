"""Incident-classifier endpoints. (Authentication is added in the security stage; until then, training is open.)"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.intelligence import incident_classifier as classifier

router = APIRouter(prefix="/intelligence", tags=["Intelligence"])


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=classifier.MAX_TEXT_CHARS)
    top_n: int = Field(default=3, ge=1, le=10)


class TrainRequest(BaseModel):
    page: Optional[int] = Field(default=3, ge=1, description="Report page with the incident text. null = all pages.")
    include_descriptions: bool = False
    confidence_threshold: float = Field(default=classifier.DEFAULT_CONFIDENCE, gt=0, lt=1)


@router.post("/classify-incident")
def classify_incident(request: ClassifyRequest):
    """Predict the incident type described by a piece of text."""
    try:
        return classifier.predict_incident(request.text, top_n=request.top_n)
    except classifier.ModelNotTrainedError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/classifier/train")
def train_classifier(request: TrainRequest, db: Session = Depends(get_db)):
    """Train from the indexed documents and incident records, and return the held-out metrics."""
    try:
        return classifier.train_from_database(
            db, page=request.page, include_descriptions=request.include_descriptions,
            confidence_threshold=request.confidence_threshold)
    except classifier.InsufficientDataError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/classifier")
def classifier_info():
    """Metadata and metrics of the saved model."""
    try:
        return classifier.model_info()
    except classifier.ModelNotTrainedError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
