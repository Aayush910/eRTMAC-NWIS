"""Hybrid RAG: analyse the question, retrieve, build context, generate, validate, save."""
import time
from typing import Optional

from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import QueryHistory
from app.rag import citations, generator, keyword_index
from app.rag.context_builder import build_context
from app.rag.hybrid_search import SearchFilters
from app.rag.prompt_templates import (
    DISCLAIMER, INSUFFICIENT_MESSAGE, SYSTEM_PROMPT, build_user_prompt,
)
from app.rag.query_processor import QueryAnalysis, analyze_query
from app.rag.response_validator import is_refusal, strip_refusal_token, validate_answer
from app.rag.retriever import retrieve


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _prepare(db: Session, question: str, well_code: Optional[str], incident_type: Optional[str]):
    """Analyse the question and turn the result into search filters and notes."""
    analysis = analyze_query(question, keyword_index.get_index(db))
    filters = SearchFilters(
        well_codes=[well_code] if well_code else list(analysis.well_codes),   # an explicit API choice wins
        incident_type=incident_type,
        depth_range=analysis.depth_range,
        prefer_incident_types=list(analysis.incident_types),
        prefer_formation_terms=list(analysis.formation_terms),
    )
    notes = list(analysis.notes)
    if analysis.unmatched_terms:
        notes.append("These words from the question appear in none of the indexed documents: "
                     + ", ".join(analysis.unmatched_terms) + ".")
    return analysis, filters, notes


def _filters_summary(filters: SearchFilters) -> dict:
    return {
        "well_codes": filters.well_codes,
        "incident_type": filters.incident_type,
        "depth_range_m": list(filters.depth_range) if filters.depth_range else None,
    }


def retrieve_sources(db: Session, question: str, *, top_k=None, well_code=None, incident_type=None) -> tuple[list[dict], float]:
    """Evidence only, no LLM. Useful for debugging retrieval."""
    step = time.perf_counter()
    analysis, filters, _ = _prepare(db, question, well_code, incident_type)
    retrieved = retrieve(db, question, top_k=top_k, filters=filters, bm25_text=analysis.bm25_text)
    sources = citations.build_sources(build_context(retrieved).used) if retrieved else []
    return sources, _ms(step)


def _analysis_block(analysis: QueryAnalysis, filters: SearchFilters) -> dict:
    return {
        "query_type": analysis.query_type,
        "well_codes": analysis.well_codes,
        "incident_types": analysis.incident_types,
        "formation_terms": analysis.formation_terms,
        "depth_range_m": list(analysis.depth_range) if analysis.depth_range else None,
        "wants_nearby": analysis.wants_nearby,
        "radius_km": analysis.radius_km,
        "unmatched_terms": analysis.unmatched_terms,
        "retrieval_mode": settings.rag_retrieval_mode,
        "filters_applied": _filters_summary(filters),
    }


def answer_question(
    db: Session, question: str, *, top_k: Optional[int] = None, well_code: Optional[str] = None,
    incident_type: Optional[str] = None, user_id: Optional[int] = None,
) -> dict:
    total_start = time.perf_counter()
    analysis, filters, notes = _prepare(db, question, well_code, incident_type)

    step = time.perf_counter()
    retrieved = retrieve(db, question, top_k=top_k, filters=filters, bm25_text=analysis.bm25_text)
    retrieval_ms = _ms(step)

    sources: list[dict] = []
    warnings: list[str] = []
    generation_ms = 0.0
    model_name = None

    if not retrieved:
        # Nothing found: do not even ask the LLM.
        answer, answer_type = INSUFFICIENT_MESSAGE, "insufficient_evidence"
    else:
        context = build_context(retrieved)
        sources = citations.build_sources(context.used)
        step = time.perf_counter()
        generation = generator.generate(SYSTEM_PROMPT, build_user_prompt(context.text, question, notes))
        generation_ms = _ms(step)
        model_name = generation.model

        if is_refusal(generation.text):
            answer, answer_type = INSUFFICIENT_MESSAGE, "insufficient_evidence"
        else:
            text = generation.text
            stripped = strip_refusal_token(text)
            if stripped != text.strip():
                warnings.append("The model also wrote INSUFFICIENT_EVIDENCE; part of the question may be unanswered.")
            result = validate_answer(stripped, len(sources), context.text)
            answer, answer_type = result.answer, "generated"
            warnings.extend(result.warnings)
            for source in sources:
                source["cited"] = source["number"] in result.cited

    total_ms = _ms(total_start)
    history = QueryHistory(
        user_id=user_id, question=question, query_type=analysis.query_type, answer=answer,
        sources=sources, filters=_filters_summary(filters), model_name=model_name, latency_ms=total_ms,
    )
    db.add(history)
    db.commit()
    db.refresh(history)

    return {
        "query_id": history.id,
        "question": question,
        "answer": answer,
        "answer_type": answer_type,
        "sources": sources,
        "warnings": warnings,
        "notes": notes,
        "analysis": _analysis_block(analysis, filters),
        "contains_synthetic_data": any(s["is_synthetic"] for s in sources),
        "disclaimer": DISCLAIMER,
        "model": model_name,
        "latency": {"retrieval_ms": retrieval_ms, "generation_ms": generation_ms, "total_ms": total_ms},
    }