"""Hybrid RAG: search (analyse, plan, retrieve, gate), generate, validate, save."""
import time
from typing import Optional

from sqlalchemy.orm import Session

from app.database.models import QueryHistory
from app.rag import citations, generator
from app.rag.context_builder import build_context
from app.rag.prompt_templates import (
    DISCLAIMER, INSUFFICIENT_MESSAGE, SYSTEM_PROMPT, build_user_prompt,
)
from app.rag.response_validator import is_refusal, strip_refusal_token, validate_answer
from app.rag.search_pipeline import SearchOutcome, run_search
from app.config import settings


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _filters_summary(outcome: SearchOutcome) -> dict:
    f = outcome.filters
    return {
        "well_codes": f.well_codes,
        "incident_type": f.incident_type,
        "depth_range_m": list(f.depth_range) if f.depth_range else None,
    }


def _analysis_block(outcome: SearchOutcome) -> dict:
    a = outcome.analysis
    return {
        "query_type": a.query_type,
        "well_codes": a.well_codes,
        "incident_types": a.incident_types,
        "formation_terms": a.formation_terms,
        "depth_range_m": list(a.depth_range) if a.depth_range else None,
        "wants_nearby": a.wants_nearby,
        "radius_km": a.radius_km,
        "unmatched_terms": a.unmatched_terms,
        "retrieval_mode": settings.rag_retrieval_mode,
        "filters_applied": _filters_summary(outcome),
        "plan_steps": outcome.plan.steps,
    }


def _refusal_text(outcome: SearchOutcome) -> str:
    gate = outcome.gate
    if gate.reason == "parameter_missing":
        return f"{INSUFFICIENT_MESSAGE} The indexed documents contain no information on: {gate.detail}."
    return INSUFFICIENT_MESSAGE


def retrieve_sources(db: Session, question: str, *, top_k=None, well_code=None, incident_type=None) -> tuple[list[dict], float]:
    """Evidence only, no LLM. Useful for debugging retrieval."""
    step = time.perf_counter()
    outcome = run_search(db, question, top_k=top_k, well_code=well_code, incident_type=incident_type)
    sources = citations.build_sources(build_context(outcome.retrieved).used) if outcome.retrieved else []
    return sources, _ms(step)


def answer_question(
    db: Session, question: str, *, top_k: Optional[int] = None, well_code: Optional[str] = None,
    incident_type: Optional[str] = None, user_id: Optional[int] = None,
) -> dict:
    total_start = time.perf_counter()

    step = time.perf_counter()
    outcome = run_search(db, question, top_k=top_k, well_code=well_code, incident_type=incident_type)
    retrieval_ms = _ms(step)

    context = build_context(outcome.retrieved) if outcome.retrieved else None
    sources = citations.build_sources(context.used) if context else []   # sources stay visible even on refusal
    warnings: list[str] = []
    generation_ms = 0.0
    model_name = None
    refusal_reason = None

    if outcome.gate.refuse:
        # Decided BEFORE generation: the LLM is not called.
        answer, answer_type, refusal_reason = _refusal_text(outcome), "insufficient_evidence", outcome.gate.reason
    else:
        step = time.perf_counter()
        generation = generator.generate(SYSTEM_PROMPT, build_user_prompt(context.text, question, outcome.notes))
        generation_ms = _ms(step)
        model_name = generation.model

        if is_refusal(generation.text):
            answer, answer_type, refusal_reason = INSUFFICIENT_MESSAGE, "insufficient_evidence", "model_refused"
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
        user_id=user_id, question=question, query_type=outcome.analysis.query_type, answer=answer,
        sources=sources, filters=_filters_summary(outcome), model_name=model_name, latency_ms=total_ms,
    )
    db.add(history)
    db.commit()
    db.refresh(history)

    return {
        "query_id": history.id,
        "question": question,
        "answer": answer,
        "answer_type": answer_type,
        "refusal_reason": refusal_reason,
        "sources": sources,
        "warnings": warnings,
        "notes": outcome.notes,
        "analysis": _analysis_block(outcome),
        "contains_synthetic_data": any(s["is_synthetic"] for s in sources),
        "disclaimer": DISCLAIMER,
        "model": model_name,
        "latency": {"retrieval_ms": retrieval_ms, "generation_ms": generation_ms, "total_ms": total_ms},
    }