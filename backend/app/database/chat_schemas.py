"""API shapes for the question-answering endpoints."""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.database.constants import INCIDENT_TYPES
from app.database.nearby_schemas import ProposedLocation


class ChatAskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: Optional[int] = Field(default=None, ge=1, le=15)
    well_code: Optional[str] = Field(default=None, max_length=50)
    incident_type: Optional[str] = None
    proposed_location: Optional[ProposedLocation] = None   # restricts the search to wells near this point

    @field_validator("question")
    @classmethod
    def _clean_question(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("The question is too short.")
        return value

    @field_validator("well_code")
    @classmethod
    def _clean_well_code(cls, value):
        return value.strip().upper() if value else None

    @field_validator("incident_type")
    @classmethod
    def _check_incident_type(cls, value):
        if value is not None and value not in INCIDENT_TYPES:
            raise ValueError(f"incident_type must be one of {INCIDENT_TYPES}")
        return value


class SourceRead(BaseModel):
    number: int
    chunk_id: int
    document_id: int
    document_name: str
    page_number: Optional[int]
    section_label: Optional[str]
    well_code: Optional[str]
    formation_name: Optional[str]
    depth_start: Optional[float]
    depth_end: Optional[float]
    depth_reference: Optional[str]
    incident_type: Optional[str]
    source_type: Optional[str]
    from_ocr: bool
    snippet: str
    score: float                         # final fusion ranking score (not a probability)
    vector_score: Optional[float]        # cosine similarity, if the vector search found this chunk
    keyword_score: Optional[float]       # BM25 score, if the keyword search found this chunk
    rerank_score: Optional[float] = None # cross-encoder score, if reranking is on
    distance_km: Optional[float] = None  # distance of the source's well from the proposed location, if given
    data_source: str
    is_synthetic: bool
    also_in: list[str]
    cited: bool


class LatencyRead(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class AnalysisRead(BaseModel):
    query_type: str
    well_codes: list[str]
    incident_types: list[str]
    formation_terms: list[str]
    depth_range_m: Optional[list[float]]
    wants_nearby: bool
    radius_km: Optional[float]
    unmatched_terms: list[str]
    retrieval_mode: str
    filters_applied: dict
    plan_steps: list[str]
    nearby_search: Optional[dict] = None   # latitude, longitude, radius_km, wells_found, distances_km...


class ChatResponse(BaseModel):
    query_id: int
    question: str
    answer: str
    answer_type: str                      # "generated" or "insufficient_evidence"
    refusal_reason: Optional[str] = None  # no_evidence, no_nearby_wells, parameter_missing, low_relevance, model_refused
    sources: list[SourceRead]
    warnings: list[str]                   # problems found by the automated answer checks
    notes: list[str]                      # information from the search system
    analysis: AnalysisRead
    contains_synthetic_data: bool
    disclaimer: str
    model: Optional[str]
    latency: LatencyRead


class RetrieveResponse(BaseModel):
    question: str
    sources: list[SourceRead]
    retrieval_ms: float


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    question: str
    answer: Optional[str]
    model_name: Optional[str]
    latency_ms: Optional[float]
    sources: Optional[list]
    created_at: datetime


class IndexStats(BaseModel):
    embedding_model: str
    collection: str
    vectors: int
    indexed_documents: int
    documents_waiting_for_index: int