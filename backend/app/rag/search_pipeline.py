"""The whole search side of RAG in one call (no LLM): analyse, plan, retrieve, gate.
Used by the chat service and by the evaluation, so both measure the same thing."""
from dataclasses import dataclass
from typing import Optional

from sqlalchemy.orm import Session

from app.config import settings
from app.rag import evidence_gate, keyword_index
from app.rag.decomposition import Plan, build_plan, run_plan
from app.rag.evidence_gate import GateDecision
from app.rag.hybrid_search import SearchFilters
from app.rag.query_processor import QueryAnalysis, analyze_query
from app.rag.retriever import RetrievedChunk


@dataclass
class SearchOutcome:
    analysis: QueryAnalysis
    filters: SearchFilters
    plan: Plan
    retrieved: list[RetrievedChunk]
    notes: list[str]
    gate: GateDecision


def run_search(
    db: Session, question: str, *, top_k: Optional[int] = None, well_code: Optional[str] = None,
    incident_type: Optional[str] = None, document_ids: Optional[list[int]] = None,
    mode: Optional[str] = None, rerank: Optional[bool] = None,
) -> SearchOutcome:
    top_k = top_k or settings.rag_top_k
    analysis = analyze_query(question, keyword_index.get_index(db))
    filters = SearchFilters(
        well_codes=[well_code] if well_code else list(analysis.well_codes),   # an explicit API choice wins
        incident_type=incident_type,
        document_ids=list(document_ids or []),
        depth_range=analysis.depth_range,
        prefer_incident_types=list(analysis.incident_types),
        prefer_formation_terms=list(analysis.formation_terms),
    )
    notes = list(analysis.notes)
    if analysis.unmatched_terms:
        notes.append("These words from the question appear in none of the indexed documents: "
                     + ", ".join(analysis.unmatched_terms) + ".")

    plan = build_plan(analysis, filters, top_k, mode)
    retrieved, plan_notes = run_plan(db, plan, question, analysis.bm25_text, mode=mode, rerank=rerank)
    notes.extend(plan_notes)

    gate = evidence_gate.decide(question, retrieved)
    notes.extend(gate.notes)
    return SearchOutcome(analysis, filters, plan, retrieved, notes, gate)